//! Typed buffer accesses as the console's buffer unit makes them, after
//! cool_fox 9a6c829d6 (whose `valu_tests` these follow):
//!
//! - Normalized buffer codes load as the float nearest their quotient
//!   (`lower.rs` `norm_quotient`, `exact_norm`; VIctory da82e444). The
//!   method itself is checked for every code of every width it takes, on
//!   the CPU, by a model of the emitted arithmetic (`u32` integers,
//!   conversions of integers below 2^24 to `f32`).
//! - d16 data through a typed view of an integer format the program picks
//!   from the view heap keeps its 16 bits (`lower.rs` `integer_view`,
//!   `shader.rs` `VIEW_INTEGER`; VIctory 4243a96a).
//!
//! On Windows, synthetic console programs are translated and run on the
//! host GPU and on WARP, their results compared bit for bit.

// The test program's Agility SDK exports: here, not in lib.rs, which
// feeds the translator's cache key (`crate::sources`).
larp_core::agility_for_tests!();

/// `(Q, r)`: `Q = floor(a * 2^32 / d)` as the translation computes it in
/// 32 bits, `d = 2^w - 1`, and the remainder of `a * (2^32 mod d)` by `d`.
fn quotient(a: u32, w: u32) -> (u32, u32) {
    let d = (1u64 << w) - 1;
    let (kk, r) = ((1u64 << 32) / d, (1u64 << 32) % d);
    let mut q = a.wrapping_mul(kk as u32);
    let mut rem = a;
    if r != 1 {
        let t = a.wrapping_mul(r as u32);
        q = q.wrapping_add(t / d as u32);
        rem = t % d as u32;
    }
    (q, rem)
}

/// A model of `Lower::norm_quotient` (widths but 11 and 12).
fn model_quotient(a: u32, w: u32) -> u32 {
    let (q, _) = quotient(a, w);
    let top = ((q >> 8) as f32).to_bits();
    let e = top >> 23;
    let shift = if q < 1 << 24 { 0 } else { e.wrapping_sub(127 + 15) };
    let up = (q << 1) >> shift & 1;
    let m = (q >> shift) + up;
    let scale = f32::from_bits((shift + 127 - 32) << 23);
    (m as f32 * scale).to_bits()
}

/// A model of `Lower::exact_norm`.
fn model_exact(a: u32, w: u32) -> u32 {
    let d = (1u64 << w) - 1;
    let kk = (1u64 << 32) / d;
    let (mut q, mut rem) = quotient(a, w);
    let mut bias = 127 + 23 - 32u32;
    if kk < 1 << 24 && q < 1 << 24 {
        let t = rem << 8;
        q = (q << 8) | (t / d as u32);
        rem = t % d as u32;
        bias = 127 + 23 - 40;
    }
    let shift = 1 + (25..32).filter(|&bit| q >= 1 << bit).count() as u32;
    let mant = q >> shift;
    let half = q >> (shift - 1) & 1;
    let rest = (q & ((1 << (shift - 1)) - 1)) | rem;
    let up = half & if rest != 0 { 1 } else { mant & 1 };
    let mant = mant + up;
    let carry = mant >> 24;
    let mant = mant >> carry;
    let bits = (bias + shift + carry) << 23 | (mant & 0x7F_FFFF);
    if a == 0 { 0 } else { bits }
}

/// The bits of the float nearest to `a / d`, ties to even, by exact
/// integer comparison of the candidates around the host's quotient.
fn nearest(a: u32, d: u32) -> u32 {
    if a == 0 {
        return 0;
    }
    let f = (f64::from(a) / f64::from(d)) as f32;
    // |m * 2^e * d - a| as an exact rational over 2^-e: compare
    // |m * d - a * 2^-e| at a common scale (the floats here lie in (0, 1)).
    let error = |bits: u32| -> u128 {
        let (exp, frac) = (bits >> 23 & 0xFF, bits & 0x7F_FFFF);
        let m = u128::from(frac | 0x80_0000);
        let k = 150 - exp; // value = m / 2^k
        let lhs = m * u128::from(d);
        let rhs = u128::from(a) << k;
        lhs.abs_diff(rhs)
    };
    let b = f.to_bits();
    let mut best = b;
    for c in [b - 1, b + 1] {
        let (ec, eb) = (error(c), error(best));
        if ec < eb || (ec == eb && c & 1 == 0) {
            best = c;
        }
    }
    best
}

/// Runs a GPU test on the hardware adapter and WARP, skipping a backend whose
/// device cannot be opened or does not report SM 6.6.
///
/// Only opening the device may skip: once a backend has yielded a host,
/// `execute` must run its assertions. An error from it (pipeline creation,
/// dispatch, validation) is returned with the backend's name, and the caller
/// panics on it as it does on an assertion.
pub(super) fn run_on_capable_backends<H>(
    mut open: impl FnMut(bool) -> Result<H, String>,
    mut execute: impl FnMut(&str, &H) -> Result<(), String>,
) -> Result<(), String> {
    let mut ran = false;
    for (label, warp) in [("hardware", false), ("warp", true)] {
        let host = match open(warp) {
            Ok(host) => host,
            Err(e) => {
                eprintln!("no SM 6.6 {label} device ({e}); skipped");
                continue;
            }
        };
        execute(label, &host).map_err(|e| format!("{label}: {e}"))?;
        ran = true;
    }
    if !ran {
        eprintln!("no SM 6.6 device; skipped");
    }
    Ok(())
}

/// An unsupported backend is skipped, a capable backend runs its assertions,
/// and a capable backend's execution or validation error is still a failure.
#[test]
fn unsupported_backends_skip_but_capable_backend_failures_do_not() {
    run_on_capable_backends(
        |_| Err::<(), _>("SM 0x65 only".to_owned()),
        |_, ()| unreachable!("no backend opened"),
    )
    .expect("two unsupported backends skip cleanly");

    let mut executed = 0;
    run_on_capable_backends(
        |warp| {
            if warp {
                Err("SM 0x62 only".to_owned())
            } else {
                Ok(())
            }
        },
        |label, ()| {
            assert_eq!(label, "hardware");
            executed += 1;
            Ok(())
        },
    )
    .expect("the supported backend runs");
    assert_eq!(executed, 1);

    // The flag picks the backend: only WARP opens, and only WARP runs.
    let mut warp_runs = 0;
    run_on_capable_backends(
        |warp| {
            if warp {
                Ok(())
            } else {
                Err("SM 0x65 only".to_owned())
            }
        },
        |label, ()| {
            assert_eq!(label, "warp");
            warp_runs += 1;
            Ok(())
        },
    )
    .expect("the supported backend runs");
    assert_eq!(warp_runs, 1);

    let failed = run_on_capable_backends(
        |_| Ok::<(), String>(()),
        |_, ()| Err("pipeline creation failed".to_owned()),
    );
    assert_eq!(
        failed,
        Err("hardware: pipeline creation failed".to_owned()),
        "a capable backend's failure must not become a skip"
    );

    // The first backend passing does not hide a failure on the second.
    let late = run_on_capable_backends(
        |_| Ok::<(), String>(()),
        |label, ()| {
            if label == "warp" {
                Err("validation failed".to_owned())
            } else {
                Ok(())
            }
        },
    );
    assert_eq!(
        late,
        Err("warp: validation failed".to_owned()),
        "a failure on the second backend must not be hidden by the first passing"
    );
}

/// Every code of every width from 2 to 16 gives the nearest float by the
/// method `norm_quotient` takes for its width, and by `exact_norm` for any.
#[test]
fn normalized_quotients_are_nearest_for_every_code() {
    for w in 2..=16u32 {
        let d = (1u32 << w) - 1;
        for a in 0..d {
            let want = nearest(a, d);
            let exact = model_exact(a, w);
            assert_eq!(exact, want, "exact_norm: {w}-bit code {a}: {exact:#010x}, want {want:#010x}");
            if !matches!(w, 11 | 12) {
                let got = model_quotient(a, w);
                assert_eq!(got, want, "norm_quotient: {w}-bit code {a}: {got:#010x}, want {want:#010x}");
            }
        }
    }
}

#[cfg(windows)]
pub(super) mod gpu {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;
    use windows::Win32::Graphics::Dxgi::*;
    use windows::core::Interface;

    use super::super::host::Host;
    use super::super::{HostShader, lower, validator};
    use super::run_on_capable_backends;
    use crate::native::{ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource};
    use crate::{ShaderError, io, ir, resource, structure};

    const S_ENDPGM: u32 = 0xBF81_0000;

    /// SOP2 `op sdst, ssrc0, ssrc1`.
    const fn sop2(op: u8, sdst: u8, ssrc0: u8, ssrc1: u8) -> u32 {
        0x8000_0000
            | (op as u32 & 0x7F) << 23
            | (sdst as u32 & 0x7F) << 16
            | (ssrc1 as u32) << 8
            | ssrc0 as u32
    }

    /// SOPC `op ssrc0, ssrc1`.
    const fn sopc(op: u8, ssrc0: u8, ssrc1: u8) -> u32 {
        0xBF00_0000 | (op as u32 & 0x7F) << 16 | (ssrc1 as u32) << 8 | ssrc0 as u32
    }

    /// SOPP `op simm16` (signed branch offset in 32-bit words from PC+4).
    const fn sopp(op: u8, simm16: i16) -> u32 {
        0xBF80_0000 | (op as u32 & 0x7F) << 16 | (simm16 as u16) as u32
    }

    /// SOP1 `s_mov_b32 sdst, src0`.
    const fn s_mov_b32(sdst: u8, src0: u8) -> u32 {
        0xBE80_0000 | (sdst as u32) << 16 | 0x03 << 8 | src0 as u32
    }

    /// SMEM `s_load_dwordx4 s[dst:dst+3], s[base:base+1], 0` (soffset = null).
    const fn s_load_dwordx4(dst: u8, base: u8) -> [u32; 2] {
        [0x3D << 26 | 0x02 << 18 | (dst as u32) << 6 | (base as u32 >> 1), 125 << 25]
    }

    /// VOP1 `op vdst, src0` (`src0`: 0..105 = SGPR, 256..511 = VGPR).
    const fn vop1(op: u16, vdst: u8, src0: u16) -> u32 {
        0x7E00_0000 | (vdst as u32) << 17 | (op as u32) << 9 | (src0 as u32 & 0x1FF)
    }

    /// MUBUF `buffer_store_dword vdata, off, s[srsrc:srsrc+3], 0 offset:byte_off`.
    const fn buffer_store_dword(vdata: u8, srsrc: u8, byte_off: u16) -> [u32; 2] {
        [
            0x38 << 26 | 0x1C << 18 | (byte_off as u32 & 0xFFF),
            0x80 << 24 | ((srsrc as u32 >> 2) & 0x1F) << 16 | (vdata as u32) << 8,
        ]
    }

    /// MTBUF `op vdata, off, s[srsrc:srsrc+3], 0 format:format` (at byte 0).
    const fn mtbuf(op: u8, vdata: u8, srsrc: u8, format: u8) -> [u32; 2] {
        [
            0x3A << 26 | (format as u32 & 0x7F) << 19 | (op as u32 & 7) << 16,
            0x80 << 24 | (op as u32 >> 3 & 1) << 21 | (srsrc as u32 >> 2 & 0x1F) << 16 | (vdata as u32) << 8,
        ]
    }

    const fn sgpr(n: u8) -> u16 {
        n as u16
    }

    const fn vgpr(n: u8) -> u16 {
        256 + n as u16
    }

    /// MUBUF `op vdata, vaddr, s[srsrc:srsrc+3], 0 [idxen] offset:byte_off`
    /// (soffset the inline constant 0).
    const fn mubuf(op: u8, vdata: u8, vaddr: u8, srsrc: u8, idxen: bool, byte_off: u16) -> [u32; 2] {
        [
            0x38 << 26 | (op as u32 >> 7 & 1) << 25 | (op as u32 & 0x7F) << 18 | (idxen as u32) << 13 | (byte_off as u32 & 0xFFF),
            0x80 << 24 | ((srsrc as u32 >> 2) & 0x1F) << 16 | (vdata as u32) << 8 | vaddr as u32,
        ]
    }

    /// SMEM `s_load_dwordx4 s[dst:dst+3], s[base:base+1], s<soffset>`.
    const fn s_load_dwordx4_at(dst: u8, base: u8, soffset: u8) -> [u32; 2] {
        [0x3D << 26 | 0x02 << 18 | (dst as u32) << 6 | (base as u32 >> 1), (soffset as u32) << 25]
    }

    /// A one-thread console compute program: 4 dwords of root constants in
    /// `s0..s3` (copied to `v1..v4`), the descriptor of a raw buffer from a
    /// table (user data `s4`) in `s[8:11]`; runs `body`, then stores `v0` to
    /// byte 0 of the buffer. Translated, and validated where `dxil.dll` is.
    fn build_valu_cs(body: &[u32]) -> HostShader {
        build_cs(body, false)
    }

    /// [`build_valu_cs`], with `heap` the view heap's address in `s6` (a
    /// `ResourceHeap` parameter; the body sets `s7`), for descriptors the
    /// body picks from it.
    fn build_cs(body: &[u32], heap: bool) -> HostShader {
        build_cs_full(
            body,
            heap,
            test_cs_io([1, 1, 1]),
            false,
            false,
            None,
            0,
            (|_| {}, |_| {}),
        )
    }

    /// [`build_cs`] with assertion hooks on tracked [`resource::Resources`]
    /// and [`lower::Lowered`].
    fn build_cs_checked(
        body: &[u32],
        heap: bool,
        check_res: impl FnOnce(&resource::Resources),
        check_lowered: impl FnOnce(&lower::Lowered),
    ) -> HostShader {
        build_cs_full(
            body,
            heap,
            test_cs_io([1, 1, 1]),
            false,
            false,
            None,
            0,
            (check_res, check_lowered),
        )
    }

    /// Validates `dxil` where a validator loads; a validator named by `LARP_DXIL` that
    /// does not load fails the test instead of skipping the check.
    fn validate_dxil(dxil: &[u8], what: &str) {
        match validator::Validator::load(validator::Validator::default_path().as_deref()) {
            Ok(mut v) => {
                let mut copy = dxil.to_vec();
                if let Err(e) = v.validate(&mut copy) {
                    panic!("{what}: DXIL validation failed: {e}");
                }
            }
            Err(e) => assert!(
                std::env::var_os("LARP_DXIL").is_none(),
                "{what}: LARP_DXIL is set but its validator does not load: {e}"
            ),
        }
    }

    /// [`build_cs`] for `threads`, a wave64 program with `wave64`; `emitted`: through
    /// [`super::super::emit`] (its retries included, such as taking per-lane branches
    /// wave-wide), else lowered once.
    fn build_cs_with(
        body: &[u32],
        heap: bool,
        threads: [u32; 3],
        wave64: bool,
        emitted: bool,
    ) -> HostShader {
        build_cs_full(
            body,
            heap,
            test_cs_io(threads),
            wave64,
            emitted,
            None,
            0,
            (|_| {}, |_| {}),
        )
    }

    fn build_cs_with_table_entry(
        body: &[u32],
        heap: bool,
        extra_view: Option<(u32, ResourceType)>,
        check: impl FnOnce(&lower::Lowered),
    ) -> HostShader {
        build_cs_full(
            body,
            heap,
            test_cs_io([1, 1, 1]),
            false,
            false,
            extra_view,
            0,
            (|_| {}, check),
        )
    }

    // A barrier can order global memory without using LDS. Only fixtures
    // accessing shared memory should request it in COMPUTE_PGM_RSRC2.
    fn test_cs_io(threads: [u32; 3]) -> ComputeIo {
        ComputeIo { rsrc2: 5 << 1, threads } // user SGPRs s0..s4
    }

    /// The console program [`build_cs_full`] translates: user data in `s0..s4`, `body`, then
    /// every lane stores `v0`. `lds_bytes` of group memory.
    fn cs_native(
        body: &[u32],
        heap: bool,
        compute: ComputeIo,
        wave64: bool,
        extra_view: Option<(u32, ResourceType)>,
        lds_bytes: u32,
    ) -> NativeProgram {
        let lds = lds_bytes.div_ceil(512) << 15;
        let mut words = vec![s_mov_b32(5, 0x80)];
        words.extend_from_slice(&s_load_dwordx4(8, 4));
        for i in 0..4u8 {
            words.push(vop1(0x001, i + 1, sgpr(i)));
        }
        words.extend_from_slice(body);
        words.extend_from_slice(&buffer_store_dword(0, 8, 0));
        words.push(S_ENDPGM);
        let mut native = NativeProgram {
            stage: HwStage::Cs,
            wave64,
            vgprs: 8,
            layout: vec![
                RootParam {
                    root: RootType::Constants,
                    table_offset_dwords: 0,
                    sgprs: 4,
                    base_register: 0,
                    user_data: 0,
                    slot: 0,
                },
                RootParam {
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    sgprs: 1,
                    base_register: 0,
                    user_data: 4,
                    slot: 1,
                },
            ],
            used: vec![UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 4,
                slot: 1,
            }],
            io: StageIo::Cs(ComputeIo {
                rsrc2: compute.rsrc2 | lds,
                ..compute
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        if let Some((table_offset_dwords, kind)) = extra_view {
            native.used.push(UsedResource { table_offset_dwords, kind, ..native.used[0] });
        }
        if heap {
            native.layout.push(RootParam {
                root: RootType::ResourceHeap,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 6,
                slot: 2,
            });
            native.io = StageIo::Cs(ComputeIo {
                rsrc2: (compute.rsrc2 & !(0x1f << 1)) | (8 << 1) | lds, // user SGPRs s0..s7
                ..compute
            });
        }
        native
    }

    /// A container with no parts, for translating a program built here.
    fn no_container() -> crate::dxbc::Container<'static> {
        crate::dxbc::Container {
            digest: [0; 16],
            version: (0, 0),
            size: 0,
            parts: Vec::new(),
            raw: &[],
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_cs_full(
        body: &[u32],
        heap: bool,
        compute: ComputeIo,
        wave64: bool,
        emitted: bool,
        extra_view: Option<(u32, ResourceType)>,
        lds_bytes: u32,
        checks: (
            impl FnOnce(&resource::Resources),
            impl FnOnce(&lower::Lowered),
        ),
    ) -> HostShader {
        let _limit = VIEW_LIMIT_LOCK.read().unwrap_or_else(|e| e.into_inner());
        let native = cs_native(body, heap, compute, wave64, extra_view, lds_bytes);
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
        (checks.0)(&res);
        let io = io::raise(&p, &native).expect("io::raise");
        if emitted {
            let shader =
                super::super::emit(&no_container(), &native, &p, &st, &io, &res).expect("emit");
            if let Ok(mut v) =
                validator::Validator::load(validator::Validator::default_path().as_deref())
            {
                let mut copy = shader.dxil.clone();
                v.validate(&mut copy).expect("DXIL validation failed");
            }
            return shader;
        }
        let l = lower::lower(&lower::Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh_stride: 0,
        })
        .expect("lower");
        (checks.1)(&l);
        let shader = HostShader {
            stage: HwStage::Cs,
            dxil: l.dxil,
            user_data: l.user_data,
            static_samplers: Vec::new(),
            samplers: l.samplers,
            root_cbvs: l.root_cbvs,
            root_srvs: l.root_srvs,
            root_uavs: l.root_uavs,
            root_indexed_views: res.root_indexed_views.clone(),
            half_views: l.half_views,
            half_accesses: l.half_accesses,
            lds_meetings: l.lds_meetings,
            constant_reads: l.constant_reads,
            slot_views: l.slot_views,
        };
        if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
            let mut copy = shader.dxil.clone();
            v.validate(&mut copy).expect("DXIL validation failed");
        }
        shader
    }

    /// Stores `v1` to the buffer, then reads it back into `v0` with the
    /// tbuffer load `op` in buffer format `format`.
    fn tbuffer_load_of_v1(op: u8, format: u8) -> HostShader {
        let mut body = buffer_store_dword(1, 8, 0).to_vec();
        body.extend(mtbuf(op, 0, 8, format));
        build_valu_cs(&body)
    }

    #[test]
    fn scalar_table_srv_reads_at_computed_offsets_take_a_bounded_view_by_hash() {
        use super::super::by_hash::{Lowering, enter_lowering};

        let mut descriptor = s_load_dwordx4(12, 4);
        descriptor[1] |= 32; // table slot 1, entry 1
        // s_buffer_load_dwordx2 s[16:17], s[12:15], immediate 8 or register s0.
        for listed in [false, true] {
            let _lowering = enter_lowering(Lowering {
                bounded_scalar_reads: listed,
                ..Lowering::default()
            });
            for (offset, computed) in [((125 << 25) | 8, false), (0, true)] {
                let mut body = descriptor.to_vec();
                body.extend([0xf424_0406, offset]);
                body.push(vop1(0x001, 0, sgpr(17)));
                build_cs_with_table_entry(&body, false, Some((8, ResourceType::Srv)), |lowered| {
                    // Only a read the code places may pass the view's end, and only a
                    // program `by_hash` names is bound by it: every other keeps the heap form.
                    assert_eq!(
                        lowered.slot_views.contains(&(1, 1)),
                        listed && computed,
                        "listed {listed}, computed {computed}"
                    );
                });
                build_cs_with_table_entry(&body, false, Some((8, ResourceType::Cbv)), |lowered| {
                    assert!(!lowered.slot_views.contains(&(1, 1)));
                });
            }
        }
    }

    #[test]
    fn scalar_uint_table_uav_emits_integer_load_and_full_mask_store() {
        use super::super::by_hash::{Lowering, enter_lowering};

        let _lowering = enter_lowering(Lowering {
            uint_buffer: Some((4, 480)),
            ..Lowering::default()
        });
        for (dword, format, ty) in [(480, 0x105, "i32"), (484, 0x409, "f32")] {
            let mut body = vec![vop1(0x001, 5, 128)]; // element 0
            let mut descriptor = s_load_dwordx4(12, 4);
            descriptor[1] |= dword * 4;
            body.extend(descriptor);
            body.extend(mubuf(0x07, 1, 5, 12, true, 0));
            body.extend(mubuf(0x00, 0, 5, 12, true, 0));
            // Put the next descriptor inside the same declared UAV range; it is not the UINT view.
            build_cs_with_table_entry(&body, false, Some((480, ResourceType::Uav)), |lowered| {
                assert_eq!(
                    lowered.typed_buffer_accesses,
                    [
                        (format!("dx.op.bufferStore.{ty}"), [0x100a, format], Some(15)),
                        (format!("dx.op.bufferLoad.{ty}"), [0x100a, format], None),
                    ],
                    "table dword {dword}"
                );
            });
        }
    }

    /// Serializes tests that temporarily modify global `VIEW_LIMIT` / `TITLE_LIMIT`
    /// against concurrent shader-lowering tests in this module.
    static VIEW_LIMIT_LOCK: std::sync::RwLock<()> = std::sync::RwLock::new(());

    pub(in crate::emit) fn device(warp: bool) -> Result<Host, String> {
        let err = |e: windows::core::Error| e.message().to_string();
        // SAFETY: plain D3D12/DXGI calls with valid out pointers.
        unsafe {
            let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).map_err(err)?;
            let mut device: Option<ID3D12Device> = None;
            if warp {
                let adapter = Host::warp_adapter(&factory)?;
                D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device).map_err(err)?;
            } else {
                D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device).map_err(err)?;
                if let Some(made) = &device
                    && let Ok(adapter) = factory.EnumAdapterByLuid::<IDXGIAdapter1>(made.GetAdapterLuid())
                    && let Ok(desc) = adapter.GetDesc1()
                    && (desc.Flags & 2 != 0 || (desc.VendorId == 0x1414 && desc.DeviceId == 0x8c))
                {
                    return Err("the default device is the software adapter".to_owned());
                }
            }
            let device = device.ok_or("no device")?;
            let mut sm = D3D12_FEATURE_DATA_SHADER_MODEL { HighestShaderModel: D3D_SHADER_MODEL_6_6 };
            device
                .CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, (&raw mut sm).cast(), size_of_val(&sm) as u32)
                .map_err(err)?;
            if sm.HighestShaderModel.0 < D3D_SHADER_MODEL_6_6.0 {
                return Err(format!("SM {:#x} only", sm.HighestShaderModel.0));
            }
            Ok(Host { device })
        }
    }

    fn buffer(device: &ID3D12Device, bytes: u64, heap: D3D12_HEAP_TYPE, state: D3D12_RESOURCE_STATES) -> ID3D12Resource {
        let props = D3D12_HEAP_PROPERTIES { Type: heap, ..Default::default() };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: bytes,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: if heap == D3D12_HEAP_TYPE_DEFAULT {
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
            } else {
                D3D12_RESOURCE_FLAG_NONE
            },
            ..Default::default()
        };
        let mut r: Option<ID3D12Resource> = None;
        // SAFETY: valid descriptions and out pointer.
        unsafe { device.CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut r) }
            .expect("CreateCommittedResource");
        r.expect("a buffer")
    }

    fn transition(r: &ID3D12Resource, from: D3D12_RESOURCE_STATES, to: D3D12_RESOURCE_STATES) -> D3D12_RESOURCE_BARRIER {
        D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    // SAFETY: a borrowed pointer the barrier never releases.
                    pResource: unsafe { std::mem::transmute_copy(r) },
                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    StateBefore: from,
                    StateAfter: to,
                }),
            },
        }
    }

    /// What the view heap holds besides the raw view of the buffer at slot
    /// 0: at `slot`, a view of `format` (`view` says which), and the host's
    /// table of strides by slot ([`super::super::SLOT_STRIDES`]) its
    /// `stride` there.
    #[derive(Clone, Copy)]
    pub(in crate::emit) struct Typed {
        slot: u32,
        format: DXGI_FORMAT,
        stride: u32,
        view: TestView,
    }

    /// The view at [`Typed::slot`].
    #[derive(Clone, Copy)]
    enum TestView {
        /// An unordered view of 4 elements of the buffer from byte 64 (for
        /// stores; the translation reads a view the program picks from the
        /// heap and does not write as a shader resource).
        Store,
        /// A shader resource view of 4 elements of other memory whose first
        /// two dwords are these.
        Read([u32; 2]),
        /// A shader resource view of a one-row texture `width` wide at level
        /// 0, with `levels` levels, whose texel x holds x at every level (so a
        /// sample tells which texel it read).
        Texture { width: u32, levels: u16 },
    }

    /// Runs `shader` once per case (the case in its root constants) on
    /// `host`; the dword it stores, per case. The table's list (t252), the
    /// shifts (t253) and every other root view the translation declares
    /// read zeros (the table's descriptor is the raw view at heap slot 0),
    /// but the table of strides, which holds `typed`'s.
    pub(in crate::emit) fn run(host: &Host, shader: &HostShader, cases: &[[u32; 4]], typed: Option<Typed>) -> Result<Vec<u32>, String> {
        run_and_read(host, shader, cases, typed, 1)
    }

    pub(in crate::emit) fn wave_hosts(width: u32) -> Vec<(String, Host)> {
        let mut hosts = Vec::new();
        unsafe {
            let factory: IDXGIFactory4 = CreateDXGIFactory2(Default::default()).unwrap();
            for index in 0.. {
                let Ok(adapter) = factory.EnumAdapters1(index) else { break };
                let desc = adapter.GetDesc1().unwrap();
                if desc.Flags & 2 != 0 { continue; }
                let mut device: Option<ID3D12Device> = None;
                if D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device).is_err() { continue; }
                let device = device.unwrap();
                let mut caps = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
                if device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1, (&raw mut caps).cast(), size_of_val(&caps) as u32).is_err()
                    || !caps.WaveOps.as_bool() || !(caps.WaveLaneCountMin..=caps.WaveLaneCountMax).contains(&width) { continue; }
                let end = desc.Description.iter().position(|&unit| unit == 0).unwrap_or(desc.Description.len());
                hosts.push((String::from_utf16_lossy(&desc.Description[..end]), Host { device }));
            }
        }
        hosts
    }

    pub(in crate::emit) fn run_words(host: &Host, shader: &HostShader, case: [u32; 4], words: usize) -> Result<Vec<u32>, String> {
        run_and_read(host, shader, &[case], None, words)
    }

    fn run_and_read(host: &Host, shader: &HostShader, cases: &[[u32; 4]], typed: Option<Typed>, words: usize) -> Result<Vec<u32>, String> {
        assert!((1..=1024).contains(&words));
        let bytes = 4 * words as u64;
        let (root, pso) = host.compute_pipeline(shader)?;
        let device = &host.device;
        let n = cases.len() as u64;
        // SAFETY: D3D12 calls on live objects with valid descriptions; the
        // list's resources outlive its execution (waited for below).
        unsafe {
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .map_err(|e| e.to_string())?;
            let alloc: ID3D12CommandAllocator =
                device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).map_err(|e| e.to_string())?;
            let list: ID3D12GraphicsCommandList = device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)
                .map_err(|e| e.to_string())?;
            let target = buffer(device, bytes.max(256), D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            let zeros = buffer(device, 1 << 16, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
            let back = buffer(device, bytes * n.max(1), D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
            let heap: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 16,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .map_err(|e| e.to_string())?;
            let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_UAV {
                        FirstElement: 0,
                        NumElements: words.max(64) as u32,
                        Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                        ..Default::default()
                    },
                },
            };
            let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
            let cpu = heap.GetCPUDescriptorHandleForHeapStart();
            device.CreateUnorderedAccessView(&target, None, Some(&uav), cpu);
            for k in 1..16 {
                let at = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu.ptr + k * step };
                device.CreateUnorderedAccessView(&target, None, Some(&uav), at);
            }
            let strides = buffer(device, 1 << 16, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
            let mut p = std::ptr::null_mut();
            strides.Map(0, None, Some(&mut p)).map_err(|e| e.to_string())?;
            std::ptr::write_bytes(p.cast::<u8>(), 0, 1 << 16);
            let mut _source = Vec::new();
            if let Some(t) = typed {
                p.cast::<u32>().add(t.slot as usize).write(t.stride);
                let at = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu.ptr + t.slot as usize * step };
                match t.view {
                    TestView::Texture { width, levels } => {
                        let desc = D3D12_RESOURCE_DESC {
                            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                            Width: u64::from(width),
                            Height: 1,
                            DepthOrArraySize: 1,
                            MipLevels: levels,
                            Format: t.format,
                            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                            ..Default::default()
                        };
                        let props = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
                        let mut tex: Option<ID3D12Resource> = None;
                        device
                            .CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut tex)
                            .map_err(|e| e.to_string())?;
                        let tex = tex.ok_or("a texture")?;
                        for mip in 0..levels {
                            let width = (width >> mip).max(1);
                            let pitch = (4 * width).next_multiple_of(256);
                            let up = buffer(device, u64::from(pitch), D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
                            let mut q = std::ptr::null_mut();
                            up.Map(0, None, Some(&mut q)).map_err(|e| e.to_string())?;
                            for x in 0..width {
                                q.cast::<f32>().add(x as usize).write(x as f32);
                            }
                            up.Unmap(0, None);
                            let footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                                Offset: 0,
                                Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                    Format: t.format,
                                    Width: width,
                                    Height: 1,
                                    Depth: 1,
                                    RowPitch: pitch,
                                },
                            };
                            let src = D3D12_TEXTURE_COPY_LOCATION {
                                // SAFETY: borrowed pointers the copy never releases.
                                pResource: std::mem::transmute_copy(&up),
                                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
                            };
                            let dst = D3D12_TEXTURE_COPY_LOCATION {
                                // SAFETY: as above.
                                pResource: std::mem::transmute_copy(&tex),
                                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: mip.into() },
                            };
                            list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
                            _source.push(up);
                        }
                        list.ResourceBarrier(&[transition(
                            &tex,
                            D3D12_RESOURCE_STATE_COPY_DEST,
                            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                        )]);
                        device.CreateShaderResourceView(&tex, None, at);
                        _source.push(tex);
                    }
                    TestView::Store => {
                        let view = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                            Format: t.format,
                            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                                Buffer: D3D12_BUFFER_UAV { FirstElement: 8, NumElements: 4, ..Default::default() },
                            },
                        };
                        device.CreateUnorderedAccessView(&target, None, Some(&view), at);
                    }
                    TestView::Read(words) => {
                        let b = buffer(device, 256, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
                        let mut q = std::ptr::null_mut();
                        b.Map(0, None, Some(&mut q)).map_err(|e| e.to_string())?;
                        std::ptr::write_bytes(q.cast::<u8>(), 0, 256);
                        std::ptr::copy_nonoverlapping(words.as_ptr(), q.cast::<u32>(), 2);
                        b.Unmap(0, None);
                        let view = D3D12_SHADER_RESOURCE_VIEW_DESC {
                            Format: t.format,
                            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                                Buffer: D3D12_BUFFER_SRV { FirstElement: 0, NumElements: 4, ..Default::default() },
                            },
                        };
                        device.CreateShaderResourceView(&b, Some(&view), at);
                        _source.push(b);
                    }
                }
            }
            strides.Unmap(0, None);
            list.SetDescriptorHeaps(&[Some(heap.clone())]);
            list.SetComputeRootSignature(&root);
            list.SetPipelineState(&pso);
            // Root views after the user data, by slot then kind, as
            // `Host::root_signature_for` declares them.
            let mut views: Vec<(u8, u8)> = shader
                .root_cbvs
                .iter()
                .map(|&r| (r, 0))
                .chain(shader.root_srvs.iter().map(|&r| (r, 1)))
                .chain(shader.root_uavs.iter().map(|&r| (r, 2)))
                .collect();
            views.sort_unstable();
            views.dedup();
            let zero_va = zeros.GetGPUVirtualAddress();
            let mut scratch = Vec::new();
            for (k, &(slot, kind)) in views.iter().enumerate() {
                let param = 1 + k as u32;
                match kind {
                    0 => list.SetComputeRootConstantBufferView(param, zero_va),
                    1 if slot == super::super::SLOT_STRIDES => {
                        list.SetComputeRootShaderResourceView(param, strides.GetGPUVirtualAddress())
                    }
                    1 if slot == super::super::SLOT_MEMORY => {
                        // Map guest page zero to the target UAV in slot 1, byte zero.
                        let pages = buffer(device, 256, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
                        let mut data = std::ptr::null_mut();
                        pages.Map(0, None, Some(&mut data)).map_err(|e| e.to_string())?;
                        data.cast::<[u32; 2]>().write([1, 0]);
                        pages.Unmap(0, None);
                        list.SetComputeRootShaderResourceView(param, pages.GetGPUVirtualAddress());
                        scratch.push(pages);
                    }
                    1 => list.SetComputeRootShaderResourceView(param, zero_va),
                    _ => {
                        let b = buffer(device, 1 << 16, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                        list.SetComputeRootUnorderedAccessView(param, b.GetGPUVirtualAddress());
                        scratch.push(b);
                    }
                }
            }
            let dwords = shader.user_data_dwords().max(1) as usize;
            for (i, case) in cases.iter().enumerate() {
                let mut ud = vec![0u32; dwords];
                for u in &shader.user_data {
                    ud[u.index as usize] = match (u.root, u.slot) {
                        (RootType::Constants, 0) => case[u.dword as usize],
                        (RootType::Table, 1) | (RootType::ResourceHeap, 2) => 0,
                        (RootType::Other(crate::emit::USER_MEMORY_BASE), 0) => 0,
                        (RootType::Other(crate::emit::USER_ZERO), 0) => 0,
                        other => return Err(format!("unexpected user data {other:?}")),
                    };
                }
                list.SetComputeRoot32BitConstants(0, ud.len() as u32, ud.as_ptr().cast(), 0);
                list.Dispatch(1, 1, 1);
                list.ResourceBarrier(&[transition(
                    &target,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
                list.CopyBufferRegion(&back, bytes * i as u64, &target, 0, bytes);
                list.ResourceBarrier(&[transition(
                    &target,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                )]);
            }
            list.Close().map_err(|e| e.to_string())?;
            queue.ExecuteCommandLists(&[Some(list.cast().map_err(|e| e.to_string())?)]);
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).map_err(|e| e.to_string())?;
            queue.Signal(&fence, 1).map_err(|e| e.to_string())?;
            let start = std::time::Instant::now();
            while fence.GetCompletedValue() < 1 {
                if let Err(e) = device.GetDeviceRemovedReason() {
                    return Err(format!("device removed: {e}"));
                }
                if start.elapsed().as_secs() > 60 {
                    return Err("the dispatches did not complete".to_owned());
                }
                std::thread::yield_now();
            }
            let mut p = std::ptr::null_mut();
            back.Map(0, None, Some(&mut p)).map_err(|e| e.to_string())?;
            let out = std::slice::from_raw_parts(p.cast::<u32>(), words * cases.len()).to_vec();
            back.Unmap(0, None);
            Ok(out)
        }
    }

    /// [`run`] on the hardware adapter and WARP (those there are), checking
    /// each result with `check(backend, case, result)`.
    fn run_cases(shader: &HostShader, cases: &[[u32; 4]], check: impl FnMut(&str, [u32; 4], u32)) {
        run_cases_with(shader, cases, None, check);
    }

    /// [`run_cases`] with a typed view in the heap ([`Typed`]).
    fn run_cases_with(
        shader: &HostShader,
        cases: &[[u32; 4]],
        typed: Option<Typed>,
        mut check: impl FnMut(&str, [u32; 4], u32),
    ) {
        let _one = super::super::host::GPU_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        run_on_capable_backends(device, |label, host| {
            let got = run(host, shader, cases, typed)?;
            for (case, got) in cases.iter().zip(got) {
                check(label, *case, got);
            }
            Ok(())
        })
        .unwrap_or_else(|e| panic!("{e}"));
    }

    fn integer_median_words(signed: bool, sources: [u16; 3]) -> [u32; 2] {
        let opcode = if signed { 0x158 } else { 0x159 };
        let [a, b, c] = sources.map(u32::from);
        [0x35 << 26 | opcode << 16, a | b << 9 | c << 18]
    }

    #[test]
    fn integer_median_with_one_extreme_matches_the_median_of_three() {
        let cases = [
            [0, u32::MAX, 0x8000_0000, 0], [0x7fff_ffff, 0x8000_0000, 1, 0],
            [5, 5, 3, 0], [3, 5, 5, 0], [5, 3, 5, 0], [u32::MAX; 4],
        ];
        for signed in [false, true] {
            let (floor, ceiling) = if signed { (i32::MIN as u32, i32::MAX as u32) } else { (0, u32::MAX) };
            for wave64 in [false, true] {
                for (slot, literal) in [
                    (0, None), (1, Some(11)), (0, Some(floor)), (1, Some(floor)), (2, Some(floor)),
                    (0, Some(ceiling)), (1, Some(ceiling)), (2, Some(ceiling)),
                ] {
                    let mut sources = [vgpr(1), vgpr(2), vgpr(3)];
                    if literal.is_some() {
                        sources[slot] = 255; // VOP3 literal follows the instruction.
                    }
                    let mut body = integer_median_words(signed, sources).to_vec();
                    body.extend(literal);
                    let shader = build_cs_with(&body, false, [1, 1, 1], wave64, false);
                    run_cases(&shader, &cases, |backend, [a, b, c, _], got| {
                        let mut values = [a, b, c];
                        if let Some(k) = literal {
                            values[slot] = k;
                        }
                        values.sort_by_key(|&v| if signed { i64::from(v as i32) } else { i64::from(v) });
                        assert_eq!(got, values[1], "{backend} signed={signed} sources={sources:?} wave64={wave64}");
                    });
                }
            }
        }
    }

    #[test]
    fn integer_median_folds_constant_bounds_in_every_position() {
        let cases = [0x8000_0000, u32::MAX, 0, 3, 4, 5, 0x7fff_ffff].map(|x| [x, 0, 0, 0]);
        let (x, four, minus_one) = (vgpr(1), 132, 193);
        for wave64 in [false, true] {
            for signed in [false, true] {
                for sources in [
                    [x, four, minus_one], [x, minus_one, four], [four, x, minus_one],
                    [minus_one, x, four], [four, minus_one, x], [minus_one, four, x],
                ] {
                    let body = integer_median_words(signed, sources);
                    let shader = build_cs_with(&body, false, [1, 1, 1], wave64, false);
                    run_cases(&shader, &cases, |backend, [value, ..], got| {
                        let want = if signed { (value as i32).clamp(-1, 4) as u32 } else { value.max(4) };
                        assert_eq!(got, want, "{backend} signed={signed} sources={sources:?} wave64={wave64}");
                    });
                }
                for (sources, expected) in [
                    ([four, x, four], 4), ([four, minus_one, four], 4),
                    ([four, minus_one, 128], if signed { 0 } else { 4 }),
                ] {
                    let body = integer_median_words(signed, sources);
                    let shader = build_cs_with(&body, false, [1, 1, 1], wave64, false);
                    run_cases(&shader, &cases, |backend, _, got| {
                        assert_eq!(got, expected, "{backend} signed={signed} sources={sources:?} wave64={wave64}");
                    });
                }
                let body = integer_median_words(signed, [x, 128, minus_one]);
                let shader = build_cs_with(&body, false, [1, 1, 1], wave64, false);
                run_cases(&shader, &cases, |backend, [value, ..], got| {
                    let expected = if signed { (value as i32).clamp(-1, 0) as u32 } else { value };
                    assert_eq!(got, expected, "{backend} signed={signed} wave64={wave64}");
                });
            }
        }
    }

    /// Codes of the normalized formats sampled below: every code of up to
    /// 10 bits; for 16 bits a stride, the RX 6700 XT's division misses
    /// (257, 261, ...) and the ends.
    fn normalized_codes(bits: u32) -> Vec<u32> {
        if bits <= 10 {
            return (0..1 << bits).collect();
        }
        let edges = [1, 2, 3, 255, 256, 257, 261, 265, 269, 511, 512, 1000, 0x7FFF, 0x8000, 0x8001, 0xFFFE, 0xFFFF];
        (0..=0xFFFF).step_by(257).chain(edges).collect()
    }

    /// A normalized format's ends load as exactly 1.0 and -1.0, the signed
    /// formats' two lowest codes both -1.0.
    #[test]
    fn normalized_buffer_formats_load_their_ends_exactly() {
        // tbuffer_load_format_x; (format, dword stored, value loaded).
        let cases: &[(u8, u32, f32)] = &[
            (1, 0xFF, 1.0),   // 8_UNORM
            (7, 0xFFFF, 1.0), // 16_UNORM
            (2, 0x7F, 1.0),   // 8_SNORM: the top, the one above the lowest, the lowest
            (2, 0x81, -1.0),
            (2, 0x80, -1.0),
            (8, 0x7FFF, 1.0), // 16_SNORM
            (8, 0x8001, -1.0),
            (8, 0x8000, -1.0),
        ];
        for &(format, stored, want) in cases {
            let shader = tbuffer_load_of_v1(0, format);
            run_cases(&shader, &[[stored, 0, 0, 0]], |backend, _, got| {
                assert_eq!(got, want.to_bits(), "{backend}: format {format} of {stored:#x} = {got:#010x}, want {want}");
            });
        }
    }

    /// Every normalized code loads as the float nearest its exact quotient,
    /// as the console's buffer unit converts it, not as the host divides:
    /// unsigned and signed, 8, 10 (the x channel of 2_10_10_10) and 16
    /// bits, the signed formats' two lowest codes -1.0.
    #[test]
    fn normalized_buffer_formats_load_correctly_rounded_quotients() {
        // (format, bits, signed): 8_UNORM, 16_UNORM, 8_SNORM, 16_SNORM,
        // 2_10_10_10_UNORM and _SNORM.
        for (format, bits, signed) in [(1u8, 8u32, false), (7, 16, false), (2, 8, true), (8, 16, true), (50, 10, false), (51, 10, true)] {
            let shader = tbuffer_load_of_v1(0, format);
            let cases: Vec<[u32; 4]> = normalized_codes(bits).iter().map(|&a| [a, 0, 0, 0]).collect();
            run_cases(&shader, &cases, |backend, [a, ..], got| {
                // The magnitude's nearest quotient, its sign; the ends 1.0
                // and -1.0 (and the lowest code -1.0 too).
                let (m, d, negative) = if signed {
                    let top = (1i32 << (bits - 1)) - 1;
                    let s = (((a << (32 - bits)) as i32) >> (32 - bits)).max(-top);
                    (s.unsigned_abs(), top as u32, s < 0)
                } else {
                    (a, (1u32 << bits) - 1, false)
                };
                let q = if m == d { 1.0f32.to_bits() } else { super::nearest(m, d) };
                let want = if negative { q | 0x8000_0000 } else { q };
                let sign = if signed { "signed" } else { "unsigned" };
                assert_eq!(got, want, "{backend}: {bits}-bit {sign} normalized {a:#x} loads as {got:#010x}, want {want:#010x}");
            });
        }
    }

    /// A title truncates `x * (2^n - 1)` back to the code it stored (a
    /// material index read from a vertex colour's alpha, as
    /// `v_mul_legacy_f32` by 255.0 then `v_cvt_u32_f32`): every code comes
    /// back as itself, which a quotient one ulp low breaks.
    #[test]
    fn normalized_codes_truncate_back_to_themselves() {
        for (format, bits) in [(1u8, 8u32), (7, 16)] {
            let scale = (((1u32 << bits) - 1) as f32).to_bits();
            let mut body = buffer_store_dword(1, 8, 0).to_vec();
            body.extend(mtbuf(0, 0, 8, format));
            // v_mul_legacy_f32 v0, literal, v0; v_cvt_u32_f32 v0, v0.
            body.extend([0x07 << 25 | 0xFF, scale]);
            body.push(vop1(0x07, 0, vgpr(0)));
            let shader = build_valu_cs(&body);
            let cases: Vec<[u32; 4]> = normalized_codes(bits).iter().map(|&a| [a, 0, 0, 0]).collect();
            run_cases(&shader, &cases, |backend, [a, ..], got| {
                assert_eq!(got, a, "{backend}: {bits}-bit code {a} comes back as {got}");
            });
        }
    }

    /// d16 data through a typed view the program picks from the view heap,
    /// as the face network keeps its tensors (`R16G16B16A16_UINT`): stored
    /// (`buffer_store_format_d16_xyzw` at element 0 of the unordered view at
    /// slot 1, then the memory read back raw) and loaded
    /// (`buffer_load_format_d16_xyzw` of the view at slot 2), each channel's
    /// 16 bits through a view of an integer format, unsigned or signed, as
    /// they are; through a float view (`R16G16B16A16_FLOAT`) halves, as
    /// before.
    #[test]
    fn d16_data_of_integer_views_picked_from_the_heap_keeps_its_bits() {
        use super::super::{VIEW_INTEGER, VIEW_SIGNED};
        // s7 = 0, the heap address's high half; v_mov_b32 v5, 0: element 0;
        // s[12:15] the descriptor at byte s3 of the view heap.
        let program = |access: [u32; 2], out: [u32; 2]| {
            let mut body = vec![s_mov_b32(7, 0x80), vop1(0x001, 5, 128)];
            body.extend(s_load_dwordx4_at(12, 6, 3));
            body.extend(access);
            // The stored bytes are read back raw through another view of the
            // same memory: an s_barrier (a UAV fence on the host) makes the
            // typed view's store visible to it, as the console's waits before
            // a barrier do. Without it the read is unordered, and
            // vkd3d-proton (Proton, NVIDIA and RADV) returns the old bytes.
            body.push(S_BARRIER);
            body.extend(out);
            build_cs(&body, true)
        };
        // buffer_store_format_d16_xyzw v[1:2], v5, s[12:15] idxen, then
        // buffer_load_dword v0, off, s[8:11] offset:64 / 68.
        let store = mubuf(0x87, 1, 5, 12, true, 0);
        let stores = [mubuf(0x0C, 0, 0, 8, false, 64), mubuf(0x0C, 0, 0, 8, false, 68)];
        // buffer_load_format_d16_xyzw v[6:7], v5, s[12:15] idxen, then
        // v_mov_b32 v0, v6 / v7 (and once more, for two words).
        let load = mubuf(0x83, 6, 5, 12, true, 0);
        let loads = [6, 7].map(|r| [vop1(0x001, 0, vgpr(r)), vop1(0x001, 0, vgpr(r))]);
        // (format, the table's dword, two dwords of data)
        let views = [
            (DXGI_FORMAT_R16G16B16A16_UINT, 8 | VIEW_INTEGER, [0xBEEF_1234u32, 0x8001_7FFF]),
            (DXGI_FORMAT_R16G16B16A16_SINT, 8 | VIEW_INTEGER | VIEW_SIGNED, [0xBEEF_1234, 0x8001_7FFF]),
            (DXGI_FORMAT_R16G16B16A16_FLOAT, 8, [0x4000_3C00, 0x3555_C200]),
        ];
        let mut wrong = Vec::new();
        for (format, stride, data) in views {
            for k in 0..2 {
                for (what, slot, access, out, view) in [
                    ("stored", 1u32, store, stores[k], TestView::Store),
                    ("loaded", 2, load, loads[k], TestView::Read(data)),
                ] {
                    let typed = Typed { slot, format, stride, view };
                    let case = [data[0], data[1], 0, 32 * slot];
                    run_cases_with(&program(access, out), &[case], Some(typed), |backend, _, got| {
                        let want = data[k];
                        if got != want {
                            wrong.push(format!(
                                "{backend}: {format:?} ({stride:#x}), dword {k} {what}: {got:#010x}, want {want:#010x}"
                            ));
                        }
                    });
                }
            }
        }
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }

    /// In a program `by_hash::ROUNDED_POINT_SAMPLES` names (the test stands in for one with
    /// an override), a point sample through an immediate sampler whose truncation bit is clear
    /// reads the texel a 1/256 grid of a texel rounds to (ties to even, then truncated): at
    /// u = n * (1 / w), the corners the title's shadow min/max mips read (the host read n - 1
    /// there for most n on NVIDIA), and below each edge by 1/1024 and 1/560 of a texel (texel
    /// n) and by 1/480 and 1/256 (texel n - 1). Any truncating host, WARP too, reads n - 1 at
    /// the first two without the move, and a step outside 1/560 to 1/480 misses one pair. Each
    /// at the level the host reads: named (`image_sample_l`) or 0 (`image_sample_lz`), with the
    /// sampler's bias, within the sampler's levels, and within a view of fewer levels.
    #[test]
    fn point_samples_on_a_texel_edge_read_the_texel_after_it() {
        use super::super::by_hash::{Lowering, set_test_lowering};

        struct Restore(Option<Lowering>);
        impl Drop for Restore {
            fn drop(&mut self) {
                set_test_lowering(self.0);
            }
        }
        let listed = Lowering { rounded_points: true, ..Lowering::default() };
        let _restore = Restore(set_test_lowering(Some(listed)));
        // A 1D row in a 2D texture. Its mips have widths 80, 40 and 20.
        let typed = Typed {
            slot: 1,
            format: DXGI_FORMAT_R32_FLOAT,
            stride: 0,
            view: TestView::Texture { width: 80, levels: 3 },
        };
        let mut wrong = Vec::new();
        // (`_lz`, named LOD, bias in 1/256 units, minimum mip, maximum mip, expected mip).
        for (lz, lod, bias, min_mip, max_mip, mip) in [
            (false, 0.0f32, 0, 0, 2, 0),
            (false, 2.0, 0, 0, 2, 2),
            (false, 0.5, 0, 0, 2, 1),
            (false, 0.0, 512, 0, 2, 2),
            (false, 0.0, 0, 2, 2, 2),
            (false, 2.0, 0, 0, 1, 1),
            (false, 8.0, 0, 0, 12, 2),
            (true, 0.0, 0, 0, 2, 0),
            (true, 0.0, 512, 0, 2, 2),
            (true, 0.0, 0, 2, 2, 2),
        ] {
            // Load the image from the heap, then sample at (v1, v2), level v3 unless `_lz`,
            // through an immediate clamp sampler with point filters.
            let mut body = vec![s_mov_b32(7, 0x80)];
            body.extend([0x3D << 26 | 0x03 << 18 | 12 << 6 | 6 >> 1, 3 << 25]);
            let words = [(20, 0x92), (21, min_mip << 8 | max_mip << 20), (22, 1 << 26 | bias)];
            for (reg, word) in words {
                body.extend([s_mov_b32(reg, 0xFF), word]);
            }
            body.push(s_mov_b32(23, 0x80));
            let op: u32 = if lz { 0x27 } else { 0x24 };
            body.extend([0x3C << 26 | op << 18 | 0x108, 1 | 3 << 16 | 5 << 21]);
            let shader = build_cs_full(
                &body,
                true,
                test_cs_io([1, 1, 1]),
                false,
                true,
                None,
                0,
                (|_| {}, |_| {}),
            );

            let width = (80 >> mip) as u32;
            let w = width as f32;
            let case = |u: f32| [u.to_bits(), 0.5f32.to_bits(), lod.to_bits(), 32];
            let below = [1024.0, 560.0, 480.0, 256.0];
            let cases: Vec<_> = (0..width)
                .map(|n| case(n as f32 * (1.0 / w)))
                .chain((1..width).flat_map(|n| below.map(|d| case((n as f32 - 1.0 / d) / w))))
                .collect();
            let name = if lz { "_lz" } else { "_l" };
            run_cases_with(&shader, &cases, Some(typed), |backend, [u, ..], got| {
                let u = f32::from_bits(u);
                let scaled = f64::from(u) * f64::from(width);
                let texel = ((scaled * 256.0).round_ties_even() / 256.0).floor() as f32;
                if got != texel.to_bits() {
                    let got = f32::from_bits(got);
                    wrong.push(format!(
                        "{backend}: image_sample{name} lod={lod} bias={bias}/256 \
                         range={min_mip}..{max_mip} mip={mip} u={u}: read {got}, expected {texel}"
                    ));
                }
            });
        }
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }

    #[test]
    fn gather4_l_honors_border_address_mode_and_clamps_mip() {
        let typed = Typed {
            slot: 1,
            format: DXGI_FORMAT_R32_FLOAT,
            stride: 0,
            view: TestView::Texture { width: 8, levels: 2 },
        };
        // (address_xy_bits, border_type, dmask, lod, u, expected_v0_x)
        let cases_spec = [
            // BORDER transparent black (0.0) out-of-bounds left & right
            (0x36u32, 0u32, 0x1u32, 0.0f32, -0.25f32, 0.0f32),
            (0x36, 0, 0x1, 0.0, 1.25, 0.0),
            // BORDER opaque white (1.0) out-of-bounds
            (0x36, 2, 0x1, 0.0, 1.25, 1.0),
            // BORDER opaque black: R=0.0, A(ch=3, dmask=0x8)=1.0
            (0x36, 1, 0x1, 0.0, 1.25, 0.0),
            (0x36, 1, 0x8, 0.0, 1.25, 1.0),
            // CLAMP inversion: out-of-bounds right clamps to texel 7 (mip 0) or 3 (mip 1, lod=20.0 clamped)
            (0x12, 0, 0x1, 0.0, 1.25, 7.0),
            (0x12, 0, 0x1, 20.0, 1.25, 3.0),
        ];
        for (addr, border, dmask, lod, u, expected) in cases_spec {
            let mut body = vec![s_mov_b32(7, 0x80)];
            body.extend([0x3D << 26 | 0x03 << 18 | 12 << 6 | 6 >> 1, 3 << 25]);
            let words = [
                (20, addr),
                (21, 12u32 << 20), // min_lod=0, max_lod=12
                (22, 1 << 26),     // mip point filter
                (23, border << 30),
            ];
            for (reg, word) in words {
                body.extend([s_mov_b32(reg, 0xFF), word]);
            }
            // image_gather4_l v[4..7], v1, s[12:19], s[20:23] dmask:<dmask>
            // v4 receives (u0,v1); run_cases_with returns v0, so move v4 -> v0 after s_waitcnt.
            body.extend([
                0x3C << 26 | 0x44 << 18 | (dmask << 8) | 0x8,
                1 | (4 << 8) | (3 << 16) | (5 << 21),
                0xBF8C_0F70, // s_waitcnt vmcnt(0)
                0x7E00_0304, // v_mov_b32 v0, v4
            ]);
            let shader = build_cs_full(
                &body,
                true,
                test_cs_io([1, 1, 1]),
                false,
                true,
                None,
                0,
                (|_| {}, |_| {}),
            );
            let cases = [[u.to_bits(), 0.5f32.to_bits(), lod.to_bits(), 32]];
            run_cases_with(&shader, &cases, Some(typed), |backend, _, got| {
                assert_eq!(
                    got,
                    expected.to_bits(),
                    "{backend}: addr={addr:#x} border={border} dmask={dmask:#x} lod={lod} u={u}: got {}, expected {expected}",
                    f32::from_bits(got)
                );
            });
        }
    }

    mod host_float_tests {
        use super::*;

        struct ResetFloatBits(Option<u32>);
        impl Drop for ResetFloatBits {
            fn drop(&mut self) {
                crate::emit::lower::set_test_host_float_bits(self.0);
            }
        }

        pub(super) fn with_float_bits<R>(bits: u32, f: impl FnOnce() -> R) -> R {
            let prev = crate::emit::lower::set_test_host_float_bits(Some(bits));
            let _guard = ResetFloatBits(prev);
            f()
        }

        pub(super) const fn vop2(op: u32, vdst: u8, vsrc1: u8, src0: u16) -> u32 {
            (op << 25) | ((vdst as u32) << 17) | ((vsrc1 as u32) << 9) | (src0 as u32 & 0x1FF)
        }

        const fn v_mov_lit(vdst: u8, lit: u32) -> [u32; 2] {
            [vop1(0x01, vdst, 0xFF), lit]
        }

        const fn vop3_med3(vdst: u8, src0: u16, src1: u16, src2: u16) -> [u32; 2] {
            [
                (0x35 << 26) | (0x157 << 16) | (vdst as u32),
                ((src2 as u32) << 18) | ((src1 as u32) << 9) | (src0 as u32),
            ]
        }

        pub(super) fn eval_shader(bits: u32, body: &[u32], cases: &[[u32; 4]]) -> Vec<(&'static str, Vec<u32>)> {
            let shader = with_float_bits(bits, || build_valu_cs(body));
            let mut by_backend: Vec<(&'static str, Vec<u32>)> = Vec::new();
            run_cases(&shader, cases, |label, _, got| {
                let static_label: &'static str = match label {
                    "hardware" => "hardware",
                    "warp" => "warp",
                    other => panic!("unexpected backend {other}"),
                };
                if let Some((_, vec)) = by_backend.iter_mut().find(|(l, _)| *l == static_label) {
                    vec.push(got);
                } else {
                    let mut vec = Vec::with_capacity(cases.len());
                    vec.push(got);
                    by_backend.push((static_label, vec));
                }
            });
            by_backend
        }

        const EDGE_F32: [u32; 13] = [
            0x0000_0000, // +0.0
            0x8000_0000, // -0.0
            0x3F80_0000, // 1.0
            0xBF80_0000, // -1.0
            0x3F00_0000, // 0.5
            0x4000_0000, // 2.0
            f32::MIN_POSITIVE.to_bits(),
            0x0000_0001, // +subnormal
            0x8000_0001, // -subnormal
            f32::INFINITY.to_bits(),
            f32::NEG_INFINITY.to_bits(),
            0x7FC0_0000, // +qNaN
            0xFFC0_0001, // -qNaN
        ];

        fn bits_match_nan_aware(got: u32, want: u32) -> bool {
            if f32::from_bits(got).is_nan() && f32::from_bits(want).is_nan() {
                true
            } else {
                got == want
            }
        }

        #[test]
        fn bitmask_isolates_each_fast_path_in_emitted_dxil() {
            // 1. FMax/FMin: only bit 0 changes emitted DXIL.
            let max_body = [vop2(0x10, 0, 2, vgpr(1))];
            let dxil_0 = with_float_bits(0, || build_valu_cs(&max_body).dxil);
            let dxil_1 = with_float_bits(1, || build_valu_cs(&max_body).dxil);
            let dxil_2 = with_float_bits(2, || build_valu_cs(&max_body).dxil);
            let dxil_4 = with_float_bits(4, || build_valu_cs(&max_body).dxil);
            assert_ne!(dxil_0, dxil_1, "bit 0 must affect v_max_f32 lowering");
            assert_eq!(dxil_0, dxil_2, "bit 1 must not affect v_max_f32 lowering");
            assert_eq!(dxil_0, dxil_4, "bit 2 must not affect v_max_f32 lowering");

            // 2. legacy_mul (dynamic): bit 1 only optimizes constant factors; two dynamic operands stay unchanged.
            let mul_body = [vop2(0x07, 0, 2, vgpr(1))];
            let m0 = with_float_bits(0, || build_valu_cs(&mul_body).dxil);
            let m1 = with_float_bits(1, || build_valu_cs(&mul_body).dxil);
            let m2 = with_float_bits(2, || build_valu_cs(&mul_body).dxil);
            let m4 = with_float_bits(4, || build_valu_cs(&mul_body).dxil);
            assert_eq!(m0, m1, "bit 0 must not affect v_mul_legacy_f32 lowering");
            assert_eq!(m0, m2, "bit 1 must leave dynamic v_mul_legacy_f32 unchanged");
            assert_eq!(m0, m4, "bit 2 must not affect v_mul_legacy_f32 lowering");

            // 3. legacy_mul with inline normal constant vs subnormal literal:
            // normal constant skips its own zero check; subnormal literal must NOT.
            let sub_const_body = [vop2(0x07, 0, 1, 0xFF), 0x0000_0001];
            let norm_const_body = [vop2(0x07, 0, 1, 244)]; // 2.0 inline float
            let sub_dxil = with_float_bits(2, || build_valu_cs(&sub_const_body).dxil);
            let norm_base = with_float_bits(0, || build_valu_cs(&norm_const_body).dxil);
            let norm_dxil = with_float_bits(2, || build_valu_cs(&norm_const_body).dxil);
            assert_ne!(sub_dxil, norm_dxil, "subnormal constant must not use normal-constant shortcut");
            assert!(norm_dxil.len() <= norm_base.len(), "bit 1 constant shortcut must not bloat DXIL");

            // 4. med3 with two non-NaN inline constants in all 3 permutations: only bit 2 changes emitted DXIL.
            for perm in [
                [vgpr(1), 128u16, 242u16], // (v, 0.0, 1.0)
                [128u16, vgpr(1), 242u16], // (0.0, v, 1.0)
                [128u16, 242u16, vgpr(1)], // (0.0, 1.0, v)
            ] {
                let med_body = vop3_med3(0, perm[0], perm[1], perm[2]);
                let d0 = with_float_bits(0, || build_valu_cs(&med_body).dxil);
                let d1 = with_float_bits(1, || build_valu_cs(&med_body).dxil);
                let d2 = with_float_bits(2, || build_valu_cs(&med_body).dxil);
                let d4 = with_float_bits(4, || build_valu_cs(&med_body).dxil);
                assert_eq!(d0, d1, "bit 0 must not affect med3 lowering");
                assert_eq!(d0, d2, "bit 1 must not affect med3 lowering");
                assert_ne!(d0, d4, "bit 2 must affect two-constant med3 lowering");
            }

            // 5. med3 with a NaN constant or 3 dynamic operands stays byte-identical under bit 2.
            let mut nan_med = v_mov_lit(2, 0x7FC0_0000).to_vec();
            nan_med.extend_from_slice(&v_mov_lit(3, 1.0f32.to_bits()));
            nan_med.extend_from_slice(&vop3_med3(0, vgpr(1), vgpr(2), vgpr(3)));
            assert_eq!(
                with_float_bits(0, || build_valu_cs(&nan_med).dxil),
                with_float_bits(4, || build_valu_cs(&nan_med).dxil),
                "NaN constant in med3 must fall back to baseline lowering"
            );
            let dyn_med = vop3_med3(0, vgpr(1), vgpr(2), vgpr(3));
            assert_eq!(
                with_float_bits(0, || build_valu_cs(&dyn_med).dxil),
                with_float_bits(4, || build_valu_cs(&dyn_med).dxil),
                "dynamic med3 must fall back to baseline lowering"
            );
        }

        #[test]
        fn fmax_fmin_bit0_matches_baseline_across_edge_cases() {
            let mut cases = Vec::new();
            for &a in &EDGE_F32 {
                for &b in &EDGE_F32 {
                    cases.push([a, b, 0, 0]);
                }
            }
            for (op, name) in [(0x10u32, "v_max_f32"), (0x0F, "v_min_f32")] {
                let body = [vop2(op, 0, 2, vgpr(1))];
                let base = eval_shader(0, &body, &cases);
                let fast = eval_shader(1, &body, &cases);
                for ((label_b, b_res), (label_f, f_res)) in base.iter().zip(fast.iter()) {
                    assert_eq!(label_b, label_f);
                    for (idx, (&[a, b, ..], (&g0, &g1))) in cases.iter().zip(b_res.iter().zip(f_res.iter())).enumerate() {
                        let both_zero = (a & 0x7FFF_FFFF) == 0 && (b & 0x7FFF_FFFF) == 0;
                        if both_zero && *label_f == "warp" {
                            // DXIL FMax/FMin leaves +0 vs -0 sign unspecified when both inputs are zero;
                            // verify both results are zero.
                            assert_eq!(g1 & 0x7FFF_FFFF, 0, "warp {name} case {idx} ({a:#010x}, {b:#010x}): got {g1:#010x}");
                        } else {
                            assert!(
                                bits_match_nan_aware(g1, g0),
                                "{label_f} {name} mismatch at ({a:#010x}, {b:#010x}): fast={g1:#010x}, base={g0:#010x}"
                            );
                        }
                    }
                }
            }
        }

        /// The console orders -0 below +0 (RDNA2 ISA, `v_max_f32` / `v_min_f32`): the max of
        /// two zeros is +0 unless both are -0, the min -0 unless both are +0. A reciprocal of
        /// the max carries that sign into an infinity, so a max that gives -0 where the console
        /// gives +0 turns +inf into -inf.
        ///
        /// Under `bits = 0` (the emulated form), every backend must match the console's exact
        /// signed bits. Under `bits = 1` (native DXIL `FMax`/`FMin`), DXIL leaves the zero sign
        /// of two zeros open on any driver, so only the magnitude is guaranteed.
        #[test]
        fn fmax_fmin_bit0_signed_zero_and_rcp_match_rdna2_contract() {
            const P: u32 = 0x0000_0000; // +0.0
            const N: u32 = 0x8000_0000; // -0.0
            const PINF: u32 = 0x7F80_0000;
            const NINF: u32 = 0xFF80_0000;
            let cases = [[P, P, 0, 0], [P, N, 0, 0], [N, P, 0, 0], [N, N, 0, 0]];
            // v0 = op(v1, v2); for the reciprocal, v0 = v_rcp_f32(v_max_f32(v1, v2)).
            let max = [vop2(0x10, 0, 2, vgpr(1))];
            let min = [vop2(0x0F, 0, 2, vgpr(1))];
            let rcp_of_max = [vop2(0x10, 0, 2, vgpr(1)), vop1(0x2A, 0, vgpr(0))];
            // (name, body, the console's result per case, the result's magnitude)
            let programs: [(&str, &[u32], [u32; 4], u32); 3] = [
                ("v_max_f32", &max, [P, P, P, N], 0),
                ("v_min_f32", &min, [P, N, N, N], 0),
                ("v_rcp_f32(v_max_f32)", &rcp_of_max, [PINF, PINF, PINF, NINF], PINF),
            ];
            for bits in [0, 1] {
                for (name, body, want, magnitude) in programs {
                    for (label, got) in eval_shader(bits, body, &cases) {
                        for ((&[a, b, ..], &g), &w) in cases.iter().zip(&got).zip(&want) {
                            if bits == 1 {
                                // DXIL leaves the sign of FMax / FMin of two zeros open on any
                                // driver, so only the magnitude is the contract for the native form.
                                assert_eq!(
                                    g & 0x7FFF_FFFF,
                                    magnitude,
                                    "{label} bits={bits} {name} ({a:#010x}, {b:#010x}): got {g:#010x}"
                                );
                            } else {
                                assert_eq!(
                                    g, w,
                                    "{label} bits={bits} {name} ({a:#010x}, {b:#010x}): got {g:#010x}, console {w:#010x}"
                                );
                            }
                        }
                    }
                }
            }
        }

        #[test]
        fn legacy_mul_bit1_matches_baseline_across_edge_cases_and_constants() {
            let mut pair_cases = Vec::new();
            for &a in &EDGE_F32 {
                for &b in &EDGE_F32 {
                    pair_cases.push([a, b, 0, 0]);
                }
            }
            let dyn_body = [vop2(0x07, 0, 2, vgpr(1))];
            let base = eval_shader(0, &dyn_body, &pair_cases);
            let fast = eval_shader(2, &dyn_body, &pair_cases);
            for ((label_b, b_res), (label_f, f_res)) in base.iter().zip(fast.iter()) {
                assert_eq!(label_b, label_f);
                for (&[a, b, ..], (&g0, &g1)) in pair_cases.iter().zip(b_res.iter().zip(f_res.iter())) {
                    assert!(
                        bits_match_nan_aware(g1, g0),
                        "{label_f} dynamic legacy_mul ({a:#010x}, {b:#010x}): fast={g1:#010x}, base={g0:#010x}"
                    );
                }
            }

            let single_cases: Vec<[u32; 4]> = EDGE_F32.iter().map(|&a| [a, 0, 0, 0]).collect();
            for (cname, cbits) in [
                ("normal +2.0", 2.0f32.to_bits()),
                ("normal -0.5", (-0.5f32).to_bits()),
                ("subnormal", 0x0000_0001),
                ("zero", 0.0f32.to_bits()),
                ("inf", f32::INFINITY.to_bits()),
                ("qNaN", 0x7FC0_0000),
            ] {
                let body = [vop2(0x07, 0, 1, 0xFF), cbits];
                let base_c = eval_shader(0, &body, &single_cases);
                let fast_c = eval_shader(2, &body, &single_cases);
                for ((_, b_res), (label_f, f_res)) in base_c.iter().zip(fast_c.iter()) {
                    for (&[a, ..], (&g0, &g1)) in single_cases.iter().zip(b_res.iter().zip(f_res.iter())) {
                        // Under bit 1, normal-constant `legacy_mul` emits plain `fmul`,
                        // matching baseline on every non-zero/Inf/NaN/subnormal value and
                        // allowing signed zero (-0.0 vs +0.0) when the input is zero.
                        if (g0 & 0x7FFF_FFFF) == 0 && (g1 & 0x7FFF_FFFF) == 0 {
                            continue;
                        }
                        assert!(
                            bits_match_nan_aware(g1, g0),
                            "{label_f} const({cname}) legacy_mul ({a:#010x}): fast={g1:#010x}, base={g0:#010x}"
                        );
                    }
                }
            }
        }

        #[test]
        fn med3_ieee_observes_signaling_nan_order_and_ignores_omod() {
            let snan = 0x7F81_2345;
            let neg_snan = 0xFF82_3456;
            let neg_one = (-1.0f32).to_bits();
            let neg_two = (-2.0f32).to_bits();
            let (zero, quarter, half, one) = (0, 0.25f32.to_bits(), 0.5f32.to_bits(), 1.0f32.to_bits());

            // Raw operands, IEEE-off results [unscaled, mul:2], and the IEEE-on result.
            // Native MED3 quiets a signaling NaN in src2 while retaining its sign and payload.
            let samples = [
                ([snan, neg_one, one, 0], [neg_one, neg_two], one),
                ([neg_one, snan, one, 0], [neg_one, neg_two], one),
                ([neg_one, one, snan, 0], [neg_one, neg_two], 0x7FC1_2345),
                ([neg_snan, neg_one, one, 0], [neg_one, neg_two], one),
                ([neg_one, neg_snan, one, 0], [neg_one, neg_two], one),
                ([neg_one, one, neg_snan, 0], [neg_one, neg_two], 0xFFC2_3456),
                ([neg_one, quarter, one, 0], [quarter, half], quarter),
                ([neg_one, zero, one, 0], [zero, zero], zero),
            ];
            let inputs = samples.map(|(input, _, _)| input);
            let [op, sources] = vop3_med3(0, vgpr(1), vgpr(2), vgpr(3));
            // The single-thread shader has no wave operations. Both guest wave sizes
            // can use the normal arithmetic path on any SM 6.6 device, including WARP.
            for (guest_wave, wave64) in [(32, false), (64, true)] {
                for (scale, omod) in [0, 1 << 27].into_iter().enumerate() {
                    for ieee in [0, 1] {
                        // s_setreg_imm32_b32 hwreg(HW_REG_MODE, 9, 1), ieee; s_nop 7; v_med3_f32.
                        let body = [0xBA80_0241, ieee, 0xBF80_0007, op, sources | omod];
                        let shader = with_float_bits(0, || build_cs_with(&body, false, [1, 1, 1], wave64, true));
                        run_cases(&shader, &inputs, |backend, input, actual| {
                            let &(_, off, on) = samples.iter().find(|(bits, _, _)| *bits == input).unwrap();
                            let expected = if ieee == 0 { off[scale] } else { on };
                            assert_eq!(
                                actual, expected,
                                "{backend} guest wave{guest_wave} MODE.IEEE={ieee} scale={} inputs {input:08x?}: got {actual:08x}, expected {expected:08x}",
                                1 << scale,
                            );
                        });
                    }
                }
            }
        }

        #[test]
        fn med3_ieee_result_classes_with_fixed_denorm_mode() {
            let snan = 0x7F81_2345;
            let qnan = f32::NAN.to_bits();
            let inf = f32::INFINITY.to_bits();
            let neg_inf = f32::NEG_INFINITY.to_bits();
            let neg_zero = (-0.0f32).to_bits();
            let one = 1.0f32.to_bits();
            let neg_one = (-1.0f32).to_bits();
            // Raw operands and results for IEEE clear/set, checked on native RDNA2.
            let cases = [
                ([snan, neg_inf, inf], [neg_inf, inf]),
                ([neg_inf, snan, inf], [neg_inf, inf]),
                ([neg_inf, inf, snan], [neg_inf, qnan]),
                ([snan, neg_one, one], [neg_one, one]),
                ([snan, neg_inf, neg_zero], [neg_inf, neg_zero]),
                ([snan, neg_inf, 0], [neg_inf, 0]),
                ([inf, neg_zero, neg_inf], [neg_zero, neg_zero]),
                ([inf, 0, neg_inf], [0, 0]),
                ([snan, one, qnan], [one, qnan]),
            ];
            let [op, sources] = vop3_med3(0, vgpr(1), vgpr(2), vgpr(3));
            for (guest_wave, wave64) in [(32, false), (64, true)] {
                for ieee in [0, 1] {
                    // Set FP_DENORM32=0 and then IEEE, waiting after each register write.
                    let body = [
                        0xBA80_0901, 0, 0xBF80_0007, 0xBA80_0241, ieee, 0xBF80_0007, op, sources,
                    ];
                    let shader = with_float_bits(0, || {
                        build_cs_with(&body, false, [1, 1, 1], wave64, true)
                    });
                    let inputs = cases.map(|([a, b, c], expected)| [a, b, c, expected[ieee as usize]]);
                    run_cases(&shader, &inputs, |backend, [a, b, c, expected], actual| {
                        assert!(
                            bits_match_nan_aware(actual, expected),
                            "{backend} guest wave{guest_wave} IEEE={ieee} \
                             ({a:08x}, {b:08x}, {c:08x}): got {actual:08x}, expected {expected:08x}",
                        );
                    });
                }
            }
        }

        #[test]
        fn med3_ieee_follows_sgpr_mode_writes() {
            let one = 1.0f32.to_bits();
            let neg_one = (-1.0f32).to_bits();
            let snan = 0x7F81_2345;
            let neg_snan = 0xFF82_3456;
            // s3 holds the requested bit. Exercise 0 -> 1 -> 0 on the same
            // pipeline, then check that writes of 2 and 3 use only the low bit.
            let samples = [
                ([snan, neg_one, one, 0], neg_one),
                ([snan, neg_one, one, 1], one),
                ([snan, neg_one, one, 0], neg_one),
                ([snan, neg_one, one, 2], neg_one),
                ([snan, neg_one, one, 3], one),
                ([neg_one, one, neg_snan, 0], neg_one),
                ([neg_one, one, neg_snan, 1], 0xFFC2_3456),
            ];
            let inputs = samples.map(|(input, _)| input);
            let [med3, sources] = vop3_med3(0, vgpr(1), vgpr(2), vgpr(3));
            // s_setreg_b32 hwreg(HW_REG_MODE, 9, 1), s3; s_nop 7.
            let write_ieee = 0xB983_0241;
            let wait = 0xBF80_0007;
            let arithmetic = [write_ieee, wait, med3, sources];
            // s_getreg_b32 s6, hwreg(HW_REG_MODE, 9, 1); v_mov_b32 v0, s6.
            let read_ieee = [write_ieee, wait, 0xB906_0241, vop1(0x001, 0, sgpr(6))];

            // These single-thread shaders require no physical wave size.
            for (guest_wave, wave64) in [(32, false), (64, true)] {
                let build = |body: &[u32]| with_float_bits(0, || build_cs_with(body, false, [1, 1, 1], wave64, true));
                run_cases(&build(&arithmetic), &inputs, |backend, input, actual| {
                    let &(_, expected) = samples.iter().find(|(bits, _)| *bits == input).unwrap();
                    assert_eq!(
                        actual, expected,
                        "{backend} guest wave{guest_wave} MED3 inputs {input:08x?}: got {actual:08x}, expected {expected:08x}",
                    );
                });
                run_cases(&build(&read_ieee), &inputs, |backend, input, actual| {
                    assert_eq!(
                        actual, input[3] & 1,
                        "{backend} guest wave{guest_wave} MODE.IEEE read after writing s3={:08x}", input[3],
                    );
                });
            }
        }

        #[test]
        fn med3_bit2_matches_baseline_for_all_permutations_and_edge_cases() {
            let single_cases: Vec<[u32; 4]> = EDGE_F32.iter().map(|&a| [a, 0, 0, 0]).collect();
            let configs: [(&str, u32, u32, [u32; 2]); 5] = [
                ("perm0 (v, 0, 1)", 0.0f32.to_bits(), 1.0f32.to_bits(), vop3_med3(0, vgpr(1), 128, 242)),
                ("perm1 (0, v, 1)", 0.0f32.to_bits(), 1.0f32.to_bits(), vop3_med3(0, 128, vgpr(1), 242)),
                ("perm2 (0, 1, v)", 0.0f32.to_bits(), 1.0f32.to_bits(), vop3_med3(0, 128, 242, vgpr(1))),
                ("reversed (v, 1, -1)", 1.0f32.to_bits(), (-1.0f32).to_bits(), vop3_med3(0, vgpr(1), 242, 243)),
                ("signed zeros (v, -0, +0)", 0x8000_0000, 0x0000_0000, vop3_med3(0, vgpr(1), 240, 128)),
            ];
            for (label, c1, c2, body) in configs {
                // For the signed-zeros check use v_mov_lit(-0.0) + inline +0.0 (`128`);
                // for the first four inline-constant configs, emit `vop3_med3` directly.
                let body_vec: Vec<u32> = if c1 == 0x8000_0000 {
                    let mut v = v_mov_lit(2, 0x8000_0000).to_vec();
                    v.extend_from_slice(&vop3_med3(0, vgpr(1), vgpr(2), 128));
                    v
                } else {
                    body.to_vec()
                };
                let base = eval_shader(0, &body_vec, &single_cases);
                let fast = eval_shader(4, &body_vec, &single_cases);
                let lo_bits = if f32::from_bits(c1).total_cmp(&f32::from_bits(c2)).is_le() { c1 } else { c2 };
                for ((_, b_res), (backend, f_res)) in base.iter().zip(fast.iter()) {
                    for (&[a, ..], (&g0, &g1)) in single_cases.iter().zip(b_res.iter().zip(f_res.iter())) {
                        if f32::from_bits(a).is_nan() {
                            if (c1 & 0x7FFF_FFFF) == 0 && (c2 & 0x7FFF_FFFF) == 0 {
                                // The clamp ends in FMin(-0.0, +0.0), whose zero sign DXIL leaves open:
                                // WARP and hardware (RX 6950 XT: +0.0) may return either.
                                assert_eq!(g1 & 0x7FFF_FFFF, 0, "{backend} med3 {label} NaN input {a:#010x}: got {g1:#010x}");
                            } else {
                                // For med3(NaN, lo, hi), clamp yields lo (the non-NaN minimum), matching RDNA2.
                                assert_eq!(
                                    g1, lo_bits,
                                    "{backend} med3 {label} NaN input {a:#010x}: expected lo={lo_bits:#010x}, got {g1:#010x}"
                                );
                            }
                        } else if (g0 & 0x7FFF_FFFF) == 0
                            && (g1 & 0x7FFF_FFFF) == 0
                            && (*backend == "warp" || ((c1 & 0x7FFF_FFFF) == 0 && (c2 & 0x7FFF_FFFF) == 0))
                        {
                            // WARP's DXIL FMax/FMin and raw hardware FMin(FMax)/FMax(FMin) on (-0.0, +0.0)
                            // may differ in zero sign.
                        } else {
                            assert_eq!(
                                g1, g0,
                                "{backend} med3 {label} input {a:#010x}: fast={g1:#010x}, base={g0:#010x}"
                            );
                        }
                    }
                }
            }
        }

        #[test]
        fn all_bitmask_combinations_match_baseline_on_combined_shader() {
            // Exercises v_max_f32, v_min_f32, v_mul_legacy_f32, and med3(x, -1.0, 1.0) together.
            let body = [
                vop2(0x10, 5, 2, vgpr(1)), // v5 = max(v1, v2)
                vop2(0x0F, 6, 2, vgpr(1)), // v6 = min(v1, v2)
                vop2(0x07, 7, 6, vgpr(5)), // v7 = legacy_mul(v5, v6)
                vop3_med3(0, vgpr(7), 243, 242)[0], // v0 = med3(v7, -1.0, 1.0)
                vop3_med3(0, vgpr(7), 243, 242)[1],
            ];

            let mut cases = Vec::new();
            for &a in &EDGE_F32 {
                for &b in &EDGE_F32 {
                    cases.push([a, b, 0, 0]);
                }
            }
            let base = eval_shader(0, &body, &cases);
            for mask in 1..=7u32 {
                let fast = eval_shader(mask, &body, &cases);
                for ((_, b_res), (backend, f_res)) in base.iter().zip(fast.iter()) {
                    for (&[a, b, ..], (&g0, &g1)) in cases.iter().zip(b_res.iter().zip(f_res.iter())) {
                        // When bit 2 is set and v7 is NaN, clamp produces -1.0 while baseline returns min = -1.0 too;
                        // if WARP leaves +/-0 sign unspecified under bit 0, check magnitude for all-zero pairs.
                        let both_zero = (a & 0x7FFF_FFFF) == 0 && (b & 0x7FFF_FFFF) == 0;
                        if both_zero && *backend == "warp" && (mask & 1 != 0) {
                            assert_eq!(g1 & 0x7FFF_FFFF, 0);
                        } else if f32::from_bits(g0).is_nan() && (mask & 4 != 0) {
                            assert_eq!(g1, (-1.0f32).to_bits());
                        } else {
                            assert!(
                                bits_match_nan_aware(g1, g0),
                                "{backend} combined mask={mask} ({a:#010x}, {b:#010x}): fast={g1:#010x}, base={g0:#010x}"
                            );
                        }
                    }
                }
            }
        }

        #[test]
        fn wave32_non_nvidia_keeps_host_float_disabled_while_nvidia_enables_it() {
            assert_eq!(crate::emit::lower::resolve_host_float_bits(0b111, false), 0);
            assert_eq!(crate::emit::lower::resolve_host_float_bits(0b111, true), 0b111);
            assert_eq!(crate::emit::lower::resolve_host_float_bits(0b101, true), 0b101);

            let max_body = [vop2(0x10, 0, 2, vgpr(1))];
            let prev_wave = crate::emit::lower::TEST_HOST_WAVE32.replace(Some(true));
            let base_w32 = with_float_bits(0, || build_valu_cs(&max_body).dxil);
            let non_nv_w32 = with_float_bits(
                crate::emit::lower::resolve_host_float_bits(0b111, false),
                || build_valu_cs(&max_body).dxil,
            );
            let nv_w32 = with_float_bits(
                crate::emit::lower::resolve_host_float_bits(0b111, true),
                || build_valu_cs(&max_body).dxil,
            );
            crate::emit::lower::TEST_HOST_WAVE32.set(prev_wave);

            assert_eq!(base_w32, non_nv_w32, "wave32 non-NVIDIA must match baseline DXIL");
            assert_ne!(base_w32, nv_w32, "wave32 NVIDIA with LARP_HOST_FLOAT must emit optimized DXIL");
        }
    }

    const VCC_LO: u32 = 106;
    const EXEC_LO: u32 = 126;
    /// VOPC `v_cmp_eq_u32 vcc_lo, k, v0` (`k` an inline constant 0..=64; v0: the thread's id).
    const fn v_cmp_eq_v0(k: u32) -> u32 {
        0x7C00_0000 | 0xC2 << 17 | (128 + k)
    }
    /// SOP1 `s_and_saveexec_b32 s<sdst>, vcc_lo`.
    const fn s_and_saveexec_vcc(sdst: u32) -> u32 {
        0xBE80_0000 | sdst << 16 | 0x3C << 8 | VCC_LO
    }
    /// SOP2 `s_or_b32 exec_lo, exec_lo, s<s>`.
    const fn s_or_exec(s: u32) -> u32 {
        0x8000_0000 | 0x10 << 23 | EXEC_LO << 16 | s << 8 | EXEC_LO
    }
    /// SOPP `s_cbranch_execz` `skip` dwords ahead of the next instruction.
    const fn s_cbranch_execz(skip: u32) -> u32 {
        0xBF80_0000 | 8 << 16 | skip
    }

    /// SOPP `s_barrier`.
    const S_BARRIER: u32 = 0xBF8A_0000;
    /// SOP1 `s_and_saveexec_b64 s[sdst:sdst+1], vcc`.
    const fn s_and_saveexec_vcc64(sdst: u32) -> u32 {
        0xBE80_0000 | sdst << 16 | 0x24 << 8 | VCC_LO
    }
    /// SOP2 `s_or_b64 exec, exec, s[s:s+1]`.
    const fn s_or_exec64(s: u32) -> u32 {
        0x8000_0000 | 0x11 << 23 | EXEC_LO << 16 | s << 8 | EXEC_LO
    }

    #[test]
    fn entry_barrier_then_scalar_join_is_not_a_loop() {
        // The first EXECZ guards only a barrier. Its appended meeting block jumps
        // back in storage order, not in control flow. The second guards an SGPR.
        let words = [v_cmp_eq_v0(0), s_and_saveexec_vcc64(20), s_cbranch_execz(1),
            S_BARRIER, s_or_exec64(20), s_mov_b32(16, 129), v_cmp_eq_v0(32),
            s_and_saveexec_vcc64(20), s_cbranch_execz(1), s_mov_b32(16, 130),
            s_or_exec64(20), vop1(1, 0, 16)];
        let code = words.iter().copied().chain([S_ENDPGM]).flat_map(u32::to_le_bytes).collect::<Vec<_>>();
        let p = ir::build(&code, true, 8).unwrap();
        let mut rewritten = ir::reconverge_entry_barrier(&p).unwrap();
        let st = structure::structure(&rewritten).unwrap();
        let wide = lower::escaping_execz_branches(&rewritten, &st);
        assert_eq!(wide.len(), 1);
        assert!(!lower::unsafe_scalar_widening(&rewritten, &wide));
        // A real back edge to the entry must still fail closed.
        let end = rewritten.blocks.iter_mut().find(|b| b.exit == ir::Exit::End).unwrap();
        end.exit = ir::Exit::Jump(0);
        assert!(lower::unsafe_scalar_widening(&rewritten, &wide));
        for wave32 in [true, false] {
            let was = lower::TEST_HOST_WAVE32.replace(Some(wave32));
            build_cs_with(&words, false, [128, 1, 1], true, true);
            lower::TEST_HOST_WAVE32.set(was);
        }
    }

    /// `LARP_GROUP_SYNC=1` drops the group wait only where a thread may not arrive: a barrier
    /// behind a lane branch (some lanes skip its block) is one; a barrier every lane runs, in a
    /// program without a loop, is not.
    #[test]
    fn only_a_barrier_behind_a_lane_branch_is_one_a_thread_may_miss() {
        let build = |words: &[u32]| {
            let code: Vec<u8> = words.iter().copied().flat_map(u32::to_le_bytes).collect();
            let p = ir::build(&code, true, 8).unwrap();
            let st = structure::structure(&p).unwrap();
            let barriers: Vec<usize> = (0..p.blocks.len())
                .filter(|&b| p.blocks[b].insts.iter().any(|i| i.name() == "s_barrier"))
                .collect();
            (lower::barriers_a_thread_may_miss(&p, &st), barriers)
        };
        let (missed, barriers) = build(&[S_BARRIER, S_ENDPGM]);
        assert_eq!(barriers.len(), 1);
        assert!(missed.is_empty(), "{missed:?}");
        let (missed, barriers) =
            build(&[v_cmp_eq_v0(0), s_and_saveexec_vcc64(20), s_cbranch_execz(1), S_BARRIER, s_or_exec64(20), S_ENDPGM]);
        assert_eq!(barriers.len(), 1);
        assert_eq!(missed, barriers.into_iter().collect(), "the barrier only lanes with v0 == 0 reach");
    }

    #[test]
    fn non_entry_scalar_join_cannot_widen_over_a_group_barrier() {
        // The first (scalar) branch puts the EXECZ in a non-entry block. The
        // scalar is live at the join; only the fallthrough arm has the barrier.
        let words = [s_mov_b32(16, 129), 0xbf06_8000, 0xbf84_0001, vop1(1, 2, 128),
            v_cmp_eq_v0(0), s_and_saveexec_vcc64(20), s_cbranch_execz(2),
            s_mov_b32(16, 130), S_BARRIER, s_or_exec64(20), vop1(1, 5, 16), S_ENDPGM];
        let native = NativeProgram { stage: HwStage::Cs, wave64: true, vgprs: 8, layout: vec![], used: vec![],
            io: StageIo::Cs(ComputeIo { threads: [128, 1, 1], rsrc2: 1 << 15 }),
            code: words.into_iter().flat_map(u32::to_le_bytes).collect() };
        let p = ir::build(&native.code, true, 8).unwrap();
        assert!(ir::reconverge_entry_barrier(&p).is_none());
        let st = structure::structure(&p).unwrap();
        let wide = lower::escaping_execz_branches(&p, &st);
        assert_eq!(wide.len(), 1);
        assert!(!wide.contains(&0));
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let io = io::raise(&p, &native).unwrap();
        let c = crate::dxbc::Container { digest: [0; 16], version: (0, 0), size: 0, parts: Vec::new(), raw: &[] };
        for host_wave32 in [true, false] {
            let was = lower::TEST_HOST_WAVE32.replace(Some(host_wave32));
            let result = super::super::emit(&c, &native, &p, &st, &io, &res);
            lower::TEST_HOST_WAVE32.set(was);
            assert!(matches!(result, Err(crate::ShaderError::Unsupported { what: "a wave-wide EXECZ branch can bypass a group barrier", .. })), "host_wave32={host_wave32}: {:?}", result.err());
        }
    }

    #[test]
    fn single_guard_scalar_and_barrier_preserve_both_wave_decisions() {
        let body = [
            s_mov_b32(16, 129), v_cmp_eq_v0(32), s_and_saveexec_vcc64(20), s_cbranch_execz(2),
            s_mov_b32(16, 130), S_BARRIER, s_or_exec64(20), vop1(1, 0, 16),
        ];
        // Both the original guard and the retest after the unconditional
        // meeting must be wide. Neither is an independent scalar join now.
        for host_wave32 in [true, false] {
            let (_, widened) = translated(&body, 128, true, host_wave32);
            assert_eq!(widened, 2, "host_wave32={host_wave32}");
        }
    }

    #[test]
    fn execz_scalar_and_group_barrier_readback() {
        if larp_core::agility::tests_lack_shader_model_6_6() {
            return;
        }
        let _lock = super::super::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        for width in [32, 64] {
            let hosts = wave_hosts(width);
            if hosts.is_empty() {
                eprintln!("EXECZ readback skipped: no D3D12 adapter supporting wave{width}");
                continue;
            }
            let previous = lower::TEST_HOST_WAVE32.replace(Some(width == 32));
            for (adapter, host) in hosts {
                for (selected, barrier) in [0, 32, 64, 255].into_iter().flat_map(|lane| [(lane, false), (lane, true)]) {
                    let compare = if selected == 255 { 0x7d84_00c1 } else { v_cmp_eq_v0(selected) };
                    let mut words = vec![s_mov_b32(16, 129), compare, s_and_saveexec_vcc64(20), s_cbranch_execz(1 + u32::from(barrier)), s_mov_b32(16, 130)];
                    if barrier { words.push(S_BARRIER); }
                    words.extend([s_or_exec64(20), vop1(1, 5, 16), 0x340c_0082]);
                    let mut store = mubuf(0x1c, 5, 6, 8, false, 4);
                    store[0] |= 1 << 12;
                    words.extend(store);
                    let shader = build_cs_with(&words, false, [128, 1, 1], true, true);
                    let result = run_words(&host, &shader, [0; 4], 129).unwrap();
                    for lane in 0..128 { assert_eq!(result[lane+1], if lane as u32 / 64 == selected / 64 {2} else {1}, "{adapter} {width} selected {selected} barrier {barrier} lane {lane}"); }
                }
                let mut body = vec![0x340c_0082, 0x3a0e_00c0, 0x340e_0e82, 0xd834_0000, 0x0000_0006, 0x360a_0081, 0x7d84_0a80,
                    s_and_saveexec_vcc64(20), s_cbranch_execz(1), S_BARRIER, s_or_exec64(20), 0xd8d8_0000, 0x0500_0007, 0xbf8c_c07f];
                let mut store = mubuf(0x1c, 5, 6, 8, false, 4);
                store[0] |= 1 << 12;
                body.extend(store);
                let mut compute = test_cs_io([128, 1, 1]);
                compute.rsrc2 |= 1 << 15; // 128 LDS dwords for the cross-wave exchange
                let shader =
                    build_cs_full(&body, false, compute, true, true, None, 0, (|_| {}, |_| {}));
                let result = run_words(&host, &shader, [0; 4], 129).unwrap();
                for lane in 0..128 {
                    assert_eq!(
                        result[lane + 1],
                        (lane ^ 64) as u32,
                        "{adapter} {width} lane {lane}"
                    );
                }
                eprintln!(
                    "EXECZ scalar and group barrier readbacks passed: {adapter}, wave{width} target"
                );
            }
            lower::TEST_HOST_WAVE32.set(previous);
        }
    }

    /// The heap handles (`(sampler, nonuniform)`) that translating `body` (a wave64 program
    /// with `wave64`) in a group of `threads` as `emit` does makes, and how many branches it
    /// took wave-wide. `host_wave32`: on a host whose widest wave is 32 lanes.
    fn translated(body: &[u32], threads: u32, wave64: bool, host_wave32: bool) -> (Vec<(bool, bool)>, usize) {
        super::super::shader::HEAP_HANDLES.with(|h| h.borrow_mut().clear());
        super::super::WIDENED.set(0);
        let was = lower::TEST_HOST_WAVE32.replace(Some(host_wave32));
        build_cs_with(body, false, [threads, 1, 1], wave64, true);
        lower::TEST_HOST_WAVE32.set(was);
        let handles = super::super::shader::HEAP_HANDLES.with(|h| h.take());
        assert!(!handles.is_empty(), "no heap handle made");
        (handles, super::super::WIDENED.get())
    }

    /// [`translated`] for a wave32 program in a group of 32 threads.
    fn handles_of(body: &[u32]) -> (Vec<(bool, bool)>, usize) {
        translated(body, 32, false, false)
    }

    fn all_uniform(handles: &[(bool, bool)]) -> bool {
        handles.iter().all(|&(_, nonuniform)| !nonuniform)
    }

    fn all_non_uniform(handles: &[(bool, bool)]) -> bool {
        handles.iter().all(|&(_, nonuniform)| nonuniform)
    }

    /// A descriptor loaded again in a region that lanes skip on their own (`s_and_saveexec`
    /// of a per-lane compare, `s_cbranch_execz`), used after the join: a phi of two edges,
    /// the skip's and the region's.
    fn per_lane_skip() -> Vec<u32> {
        let mut body = vec![v_cmp_eq_v0(0), s_and_saveexec_vcc(20), s_cbranch_execz(2)];
        body.extend_from_slice(&s_load_dwordx4(8, 4));
        body.push(s_or_exec(20));
        body
    }

    /// [`per_lane_skip`] in wave64 form (`s_and_saveexec_b64`, `s_or_b64 exec`).
    fn per_lane_skip64() -> Vec<u32> {
        let mut body = vec![v_cmp_eq_v0(0), s_and_saveexec_vcc64(20), s_cbranch_execz(2)];
        body.extend_from_slice(&s_load_dwordx4(8, 4));
        body.push(s_or_exec64(20));
        body
    }

    /// [`per_lane_skip`]: the descriptor phi joins the skip's edge and the region's. On the
    /// console the region's scalar load runs once for the wave; the lowering asks for the skip
    /// to be the wave's, the retry takes that one branch wave-wide, and the joined descriptor
    /// is the wave's one, a uniform handle.
    #[test]
    fn a_descriptor_joined_from_two_edges_after_a_per_lane_skip_takes_the_skip_wave_wide() {
        let (handles, widened) = handles_of(&per_lane_skip());
        assert_eq!(widened, 1, "{handles:?}");
        assert!(all_uniform(&handles), "{handles:?}");
    }

    /// Per-lane skips one inside the other, each loading the descriptor: both taken
    /// wave-wide, uniform.
    #[test]
    fn a_descriptor_joined_after_nested_per_lane_skips_takes_both_wave_wide() {
        let mut body = vec![v_cmp_eq_v0(0), s_and_saveexec_vcc(20), s_cbranch_execz(8)];
        body.extend_from_slice(&s_load_dwordx4(8, 4));
        body.extend([v_cmp_eq_v0(1), s_and_saveexec_vcc(21), s_cbranch_execz(2)]);
        body.extend_from_slice(&s_load_dwordx4(8, 4));
        body.extend([s_or_exec(21), s_or_exec(20)]);
        let (handles, widened) = handles_of(&body);
        assert_eq!(widened, 2, "{handles:?}");
        assert!(all_uniform(&handles), "{handles:?}");
    }

    /// A wave32 program on a wave32 host in a group of one wave: the console wave is the
    /// host's, the skip is taken wave-wide.
    #[test]
    fn a_wave32_join_on_a_wave32_host_takes_the_skip_wave_wide() {
        let (handles, widened) = translated(&per_lane_skip(), 32, false, true);
        assert_eq!(widened, 1, "{handles:?}");
        assert!(all_uniform(&handles), "{handles:?}");
    }

    /// A wave64 program on a host of 64-lane waves in a group of one wave: the console wave is
    /// the host's, the skip is taken wave-wide.
    #[test]
    fn a_wave64_join_on_a_wave64_host_takes_the_skip_wave_wide() {
        let (handles, widened) = translated(&per_lane_skip64(), 64, true, false);
        assert_eq!(widened, 1, "{handles:?}");
        assert!(all_uniform(&handles), "{handles:?}");
    }

    /// The same joins in groups of several console waves (four of 32 lanes, on either host;
    /// two of 64 on a wave64 host): each wave would take the skip on its own, so it is not
    /// taken wave-wide. Each lane keeps its own descriptor (non-uniform), nothing is asked of
    /// the retry, and the program is still translated.
    #[test]
    fn a_join_in_a_group_of_several_waves_falls_back_to_non_uniform() {
        for (body, threads, wave64, host_wave32) in [
            (per_lane_skip(), 128, false, true),
            (per_lane_skip(), 128, false, false),
            (per_lane_skip64(), 128, true, false),
        ] {
            let (handles, widened) = translated(&body, threads, wave64, host_wave32);
            let case = format!("{threads} threads, wave64 {wave64}, wave32 host {host_wave32}");
            assert_eq!(widened, 0, "{case}: {handles:?}");
            assert!(all_non_uniform(&handles), "{case}: {handles:?}");
        }
    }

    /// [`per_lane_skip`] with a group barrier (`s_barrier`) in the skipped region, in a group of
    /// four waves: taking the skip wave-wide would leave the barrier to the waves with a lane
    /// in the region, and the group would wait for the others forever. Not widened: each
    /// lane's own descriptor, non-uniform, and still a translation.
    #[test]
    fn a_join_after_a_skip_holding_a_group_barrier_in_several_waves_falls_back_to_non_uniform() {
        let mut body = vec![v_cmp_eq_v0(0), s_and_saveexec_vcc(20), s_cbranch_execz(3)];
        body.extend_from_slice(&s_load_dwordx4(8, 4));
        body.extend([S_BARRIER, s_or_exec(20)]);
        for host_wave32 in [true, false] {
            let (handles, widened) = translated(&body, 128, false, host_wave32);
            assert_eq!(widened, 0, "wave32 host {host_wave32}: {handles:?}");
            assert!(all_non_uniform(&handles), "wave32 host {host_wave32}: {handles:?}");
        }
    }

    /// Exercise the real process-wide switch and the same program hash at emission and cache lookup.
    #[test]
    fn wide_joins_any_group() {
        use super::super::{WIDENED, WIDEN_PASSES, by_hash, shader::HEAP_HANDLES, translate_structured};
        const EXPECT: &str = "TEST_WIDE_JOINS_EXPECT";
        const SWITCH: &str = "LARP_WIDE_JOINS_ANY_GROUP";
        let Ok(expected) = std::env::var(EXPECT) else {
            for value in [None, Some("0"), Some("all"), Some("1")] {
                let mut cmd = std::process::Command::new(std::env::current_exe().expect("test binary"));
                cmd.args(["--exact", "emit::buffer_tests::gpu::wide_joins_any_group"])
                    .env(EXPECT, if value == Some("1") { "on" } else { "off" })
                    .env_remove(SWITCH);
                if let Some(value) = value {
                    cmd.env(SWITCH, value);
                }
                let out = cmd.output().expect("run the isolated switch test");
                let stdout = String::from_utf8_lossy(&out.stdout);
                assert!(
                    out.status.success() && stdout.contains("test result: ok. 1 passed;"),
                    "{SWITCH}={value:?}: {stdout}{}", String::from_utf8_lossy(&out.stderr)
                );
            }
            return;
        };

        let enabled = expected == "on";
        let check = |hash, body: &[u32], wave64, host_wave32, wide: bool| {
            let native = cs_native(body, false, test_cs_io([128, 1, 1]), wave64, None, 0);
            let p = ir::build(&native.code, wave64, native.vgprs).expect("build join");
            lower::TEST_HOST_WAVE32.set(Some(host_wave32));
            WIDENED.set(0);
            WIDEN_PASSES.set(0);
            let shader = translate_structured(&no_container(), hash, &native, &p).expect("translate join");
            let handles = HEAP_HANDLES.take();
            let case = format!("{hash:016x}, wave64 {wave64}, host_wave32 {host_wave32}");
            assert_eq!(WIDENED.get(), usize::from(wide), "{case}: {handles:?}");
            assert!(!handles.is_empty(), "{case}: no handle");
            assert!(if wide { all_uniform(&handles) } else { all_non_uniform(&handles) }, "{case}: {handles:?}");
            validate_dxil(&shader.dxil, &case);
        };
        const SKY: u64 = 0x5451_38fd_b1d9_4e1b;
        for hash in [SKY, 0x8cb2_7ccf_2d50_c606, 0xc309_eb1b_2234_e63c, SKY ^ 1] {
            let wide = enabled && hash != (SKY ^ 1);
            check(hash, &per_lane_skip(), false, true, wide);
            check(hash, &per_lane_skip(), false, false, wide);
            check(hash, &per_lane_skip64(), true, false, wide);
            let key = if wide { *blake3::hash(&40u64.to_le_bytes()).as_bytes() } else { by_hash::NO_RULES };
            assert_eq!(by_hash::static_rules_for(&no_container(), hash), key, "{hash:016x}");
            let facts = by_hash::ProgramFacts::from_bits(0).expect("no scoped subsystems");
            assert_eq!(by_hash::rules_for_with_code(&no_container(), hash, None, facts), key);
        }
        check(SKY, &per_lane_skip64(), true, true, false);
        assert_eq!(WIDEN_PASSES.get(), 0, "split wave64 must not request widening");
        // Keep the skip out of the entry block: reconverge_entry_barrier would move
        // the barrier out of the skipped region before the widening check.
        for barrier in [false, true] {
            let mut guarded = vec![
                sopc(6, 0, 128), sopp(4, 1), vop1(1, 2, 128),
                v_cmp_eq_v0(0), s_and_saveexec_vcc(20), s_cbranch_execz(2 + u32::from(barrier)),
            ];
            guarded.extend(s_load_dwordx4(8, 4));
            if barrier {
                guarded.push(S_BARRIER);
            }
            guarded.push(s_or_exec(20));
            check(SKY, &guarded, false, true, enabled && !barrier);
            assert_eq!(WIDEN_PASSES.get() > 0, enabled, "barrier {barrier}: retry attempted");
        }
        lower::with_split_joins(|| check(SKY, &per_lane_skip(), false, true, false));

        // An indirect exit itself cannot be emitted. Check the join's request before the
        // terminator fails, with the same direct exit as a positive control.
        let _hash = by_hash::enter_hash(SKY);
        let native = cs_native(&per_lane_skip(), false, test_cs_io([128, 1, 1]), false, None, 0);
        let p = ir::build(&native.code, false, native.vgprs).expect("build join");
        let mut st = structure::structure(&p).expect("structure join");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("track descriptor");
        let io = io::raise(&p, &native).expect("raise IO");
        for indirect in [false, true] {
            if indirect {
                *st.exits.last_mut().expect("exit after store") = structure::LaneExit::Indirect;
            }
            lower::take_needs();
            let result = lower::lower(&lower::Parts {
                native: &native, p: &p, st: &st, io: &io, res: &res,
                inputs: Vec::new(), outputs: Vec::new(), prims: Vec::new(), mesh_stride: 0,
            });
            assert_eq!(!lower::take_needs().is_empty(), !indirect && enabled);
            if indirect {
                assert!(matches!(result, Err(ShaderError::Unsupported { what: "an indirect jump", .. })));
            }
        }
    }

    /// A panic inside [`lower::with_split_joins`] (caught, as a compile worker does) leaves the
    /// setting it found: the next program on the thread is widened again, and inside an outer
    /// `with_split_joins` it stays per-lane.
    #[test]
    fn a_panic_inside_with_split_joins_restores_the_setting_before() {
        let caught = std::panic::catch_unwind(|| lower::with_split_joins(|| panic!("a lowering that panics")));
        assert!(caught.is_err());
        let (handles, widened) = handles_of(&per_lane_skip());
        assert_eq!(widened, 1, "{handles:?}");
        assert!(all_uniform(&handles), "{handles:?}");
        lower::with_split_joins(|| {
            let caught = std::panic::catch_unwind(|| lower::with_split_joins(|| panic!("a lowering that panics")));
            assert!(caught.is_err());
            let (handles, widened) = handles_of(&per_lane_skip());
            assert_eq!(widened, 0, "{handles:?}");
            assert!(all_non_uniform(&handles), "{handles:?}");
        });
    }

    /// A loop each lane leaves on its own. It reads a dword of group memory and adds to another
    /// one, like the slot ring of CS_Emit_Dynamic_Model_Skinned (ae0deeafe219c15c) at
    /// 0x1c00-0x1c5c. The first round skips the loop's head, and a lane leaves when the dword it
    /// read is below the one its add found.
    fn slot_ring_loop() -> Vec<u32> {
        let mut body = vec![
            vop1(0x001, 5, 128), // v_mov_b32 v5, 0
            0xBE8E_047E,         // s_mov_b64 s[14:15], exec
            0xBE8C_047E,         // s_mov_b64 s[12:13], exec
            0xBF82_0001,         // s_branch past the head
            0x87FE_0C00,         // head: s_and_b64 exec, s[0:1], s[12:13]
        ];
        body.extend([0xD8D8_0014, 0x0600_0005]); // ds_read_b32 v6, v5 offset:20
        body.extend([0xD880_0040, 0x0700_0005]); // ds_add_rtn_u32 v7, v5, v0 offset:64
        let below = 0x7C00_0000 | 0xC1 << 17 | 7 << 9 | vgpr(6) as u32;
        body.extend([
            0xBF8C_C07F,             // s_waitcnt lgkmcnt(0)
            below,                   // v_cmp_lt_u32 vcc, v6, v7
            s_and_saveexec_vcc64(0), // s_and_saveexec_b64 s[0:1], vcc
            0x8A8C_7E0C,             // s_andn2_b64 s[12:13], s[12:13], exec
            0xBF85_FFF6,             // s_cbranch_scc1 head
            0xBEFE_040E,             // s_mov_b64 exec, s[14:15]
        ]);
        body
    }

    /// [`slot_ring_loop`] in a group of 64 lanes with 68 bytes of group memory. With `emitted`,
    /// `emit` builds it and tries its forms. Without, it is lowered once.
    fn slot_ring(emitted: bool) -> HostShader {
        let body = slot_ring_loop();
        build_cs_full(
            &body,
            false,
            test_cs_io([64, 1, 1]),
            true,
            emitted,
            None,
            68,
            (|_| {}, |_| {}),
        )
    }

    /// [`slot_ring_loop`] in a group of one console wave on a host of 32-lane waves. Lowered once
    /// as two host waves, the loop keeps a barrier for each access inside it. `emit` takes the
    /// program as lane pairs instead, so the group is one host wave and makes no LDS meeting.
    #[test]
    fn group_memory_in_a_loop_each_lane_leaves_on_its_own_takes_lane_pairs() {
        let was = lower::TEST_HOST_WAVE32.replace(Some(true));
        lower::take_loop_barriers();
        let split = slot_ring(false);
        let kept = lower::take_loop_barriers();
        let paired = slot_ring(true);
        lower::TEST_HOST_WAVE32.set(was);
        let meetings = split.lds_meetings;
        assert!(kept, "split meetings {meetings:?}");
        assert!(meetings[0] > 0, "split meetings {meetings:?}");
        assert_eq!(paired.lds_meetings, [0, 0]);
    }

    /// Through `emit` on a host of 32-lane waves, lane pairs are taken only for the shape above:
    /// a group of one console wave whose group memory accesses are in no loop each lane leaves
    /// on its own keeps the form of two host waves, which meet at its group memory accesses.
    #[test]
    fn group_memory_outside_such_a_loop_keeps_two_host_waves() {
        let straight = [
            0xD765_0005,
            126 | 128 << 9, // v_mbcnt_lo_u32_b32 v5, exec_lo, 0
            0xD766_0005,
            127 | 261 << 9, // v_mbcnt_hi_u32_b32 v5, exec_hi, v5
            0x340C_0A82,    // v_lshlrev_b32 v6, 2, v5
            0xD834_0000,
            0x0000_0506, // ds_write_b32 v6, v5
            0xD8D8_0000,
            0x0900_0006, // ds_read_b32 v9, v6
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        ];
        let was = lower::TEST_HOST_WAVE32.replace(Some(true));
        let shader = build_cs_full(
            &straight,
            false,
            test_cs_io([64, 1, 1]),
            true,
            true,
            None,
            256,
            (|_| {}, |_| {}),
        );
        lower::TEST_HOST_WAVE32.set(was);
        assert!(
            shader.lds_meetings[0] > 0,
            "meetings {:?}",
            shader.lds_meetings
        );
    }

    /// A loop each lane leaves on its own whose test counts the lanes still going around below
    /// each lane (`v_mbcnt` of `exec`). The lowest of them leaves each round, so console lanes
    /// 0..31 are gone after 32 rounds and lanes 32..63 go around 32 more.
    fn rank_loop() -> Vec<u32> {
        let mut body = vec![
            0xBE8E_047E, // s_mov_b64 s[14:15], exec
            0xBE8C_047E, // s_mov_b64 s[12:13], exec
            0xBF82_0001, // s_branch past the head
            0x87FE_0C00, // head: s_and_b64 exec, s[0:1], s[12:13]
        ];
        body.extend([0xD765_0008, 126 | 128 << 9]); // v_mbcnt_lo_u32_b32 v8, exec_lo, 0
        body.extend([0xD766_0008, 127 | 264 << 9]); // v_mbcnt_hi_u32_b32 v8, exec_hi, v8
        let first = 0x7C00_0000 | 0xC2 << 17 | 8 << 9 | 128;
        body.extend([
            first,                   // v_cmp_eq_u32 vcc, 0, v8
            s_and_saveexec_vcc64(0), // s_and_saveexec_b64 s[0:1], vcc
            0x8A8C_7E0C,             // s_andn2_b64 s[12:13], s[12:13], exec
            0xBF85_FFF7,             // s_cbranch_scc1 head
            0xBEFE_040E,             // s_mov_b64 exec, s[14:15]
        ]);
        body
    }

    /// [`rank_loop`] in a group of one console wave on a host of 32-lane waves. Lowered once as
    /// two host waves, the halves exchange their lane masks in the loop's test behind a group
    /// barrier. `emit` takes the program as lane pairs instead.
    #[test]
    fn a_lane_count_in_a_loop_each_lane_leaves_on_its_own_takes_lane_pairs() {
        let body = rank_loop();
        let threads = [64, 1, 1];
        let was = lower::TEST_HOST_WAVE32.replace(Some(true));
        lower::take_loop_barriers();
        build_cs_full(
            &body,
            false,
            test_cs_io(threads),
            true,
            false,
            None,
            0,
            (|_| {}, |l| assert_eq!(l.wave_size, Some(32))),
        );
        let kept = lower::take_loop_barriers();
        let emitted = build_cs_full(
            &body,
            false,
            test_cs_io(threads),
            true,
            true,
            None,
            0,
            (|_| {}, |_| {}),
        );
        lower::TEST_HOST_WAVE32.set(was);
        let native = cs_native(&body, false, test_cs_io(threads), true, None, 0);
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let (paired, wave) = super::super::lane_pairs(
            &no_container(),
            super::super::by_hash::hash(&no_container()),
            &native,
            &p,
        )
        .expect("lane pairs");
        assert!(kept);
        assert_eq!(wave, Some(32));
        assert_eq!(emitted.dxil, paired.dxil);
    }

    /// [`rank_loop`] as above, with its lane pairs refused. The form `emit` chose runs the
    /// console wave as two host waves that meet in the loop's test, which can hang the GPU, so
    /// the program is refused, and the error names the program and both causes. Each refusal
    /// is given as the lowering returns it: the one `pair_lanes` gives a write to memory other
    /// than the group's (`OTHER_MEMORY` in `bitcode/pairs.rs`), and resource tracking's of a
    /// per-lane descriptor written where some lanes may keep the old one. The controls: the
    /// same form with the pairing that succeeds gives the paired form, a paired form of 64-lane
    /// waves is refused too, and without a pairing (no loop barriers kept) the chosen form is
    /// kept. On a 64-lane host's retry with the forms for 32 lanes, a pairing that succeeds
    /// gives the paired form, and one that is refused, or asks for 64-lane waves, gives the
    /// chosen form. The test gives the forms to [`super::super::paired_or_refused`] rather than
    /// building programs `emit` refuses for each reason.
    #[test]
    fn a_loop_barrier_form_whose_lane_pairs_are_refused_is_refused() {
        const OTHER_MEMORY: &str = "lane pairs: a write to memory other than the thread group's";
        const PER_LANE_DESCRIPTOR: &str =
            "a per-lane descriptor written where some lanes may keep the old one";
        let body = rank_loop();
        let threads = [64, 1, 1];
        let was = lower::TEST_HOST_WAVE32.replace(Some(true));
        lower::take_loop_barriers();
        let split = build_cs_full(
            &body,
            false,
            test_cs_io(threads),
            true,
            false,
            None,
            0,
            (|_| {}, |_| {}),
        );
        let kept = lower::take_loop_barriers();
        lower::TEST_HOST_WAVE32.set(was);
        assert!(kept, "the split form keeps a group barrier in the loop");
        let native = cs_native(&body, false, test_cs_io(threads), true, None, 0);
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let paired = super::super::lane_pairs(
            &no_container(),
            super::super::by_hash::hash(&no_container()),
            &native,
            &p,
        );
        let hash = 0x0123_4567_89ab_cdef;
        let refusal = ShaderError::Unsupported {
            offset: 0,
            what: OTHER_MEMORY,
        };

        let descriptor = ShaderError::Unsupported {
            offset: 0,
            what: PER_LANE_DESCRIPTOR,
        };
        for (refusal, reason) in [(refusal, OTHER_MEMORY), (descriptor, PER_LANE_DESCRIPTOR)] {
            let got =
                super::super::paired_or_refused(Ok(split.clone()), Some(Err(refusal)), hash, true);
            let Err(ShaderError::Unsupported { what, .. }) = &got else {
                panic!(
                    "{reason}: expected a refusal, got {:?}",
                    got.map(|s| (s.dxil.len(), s.lds_meetings))
                );
            };
            for cause in [
                "0123456789abcdef",
                "a loop each lane leaves on its own",
                "32-lane",
                reason,
            ] {
                assert!(what.contains(cause), "{cause:?} not in {what:?}");
            }
        }

        let (pairs, wave) = paired.expect("lane pairs");
        assert_eq!(wave, Some(32));
        let paired = Some(Ok((pairs.clone(), wave)));
        let got = super::super::paired_or_refused(Ok(split.clone()), paired, hash, true);
        assert_eq!(got.map(|s| s.dxil), Ok(pairs.dxil.clone()));
        let wide = Some(Ok((pairs.clone(), Some(64))));
        let got = super::super::paired_or_refused(Ok(split.clone()), wide, hash, true);
        assert!(
            matches!(&got, Err(ShaderError::Unsupported { what, .. }) if what.contains("64-lane waves")),
            "a paired form of 64-lane waves: {:?}",
            got.map(|s| s.dxil.len())
        );
        let kept_form = super::super::paired_or_refused(Ok(split.clone()), None, hash, true);
        assert_eq!(kept_form, Ok(split.clone()));

        // A 64-lane host's retry with the forms for 32 lanes keeps a pairing that succeeded, and
        // falls back to the chosen form where the pairing is refused or asks for 64-lane waves;
        // the 32-lane host's refusals above are its own.
        let retry =
            |paired| super::super::paired_or_refused(Ok(split.clone()), Some(paired), hash, false);
        let refused = ShaderError::Unsupported {
            offset: 0,
            what: OTHER_MEMORY,
        };
        assert_eq!(
            retry(Ok((pairs.clone(), Some(32)))).map(|s| s.dxil),
            Ok(pairs.dxil.clone()),
            "a successful pairing gives the paired form"
        );
        assert_eq!(retry(Err(refused)), Ok(split.clone()), "a refused pairing");
        let wide = (split.clone(), Some(64));
        assert_eq!(
            retry(Ok(wide)),
            Ok(split.clone()),
            "a pairing of 64-lane waves"
        );
    }

    /// [`rank_loop`] with the program's own `s_barrier` at the top of the loop's head, a block of
    /// the loop other than its test. Lowered as two host waves, the barrier waits there while
    /// lanes 32..63 go around 32 rounds after lanes 0..31 have left; `emit` takes the program as
    /// lane pairs instead.
    #[test]
    fn a_barrier_in_a_loop_each_lane_leaves_on_its_own_takes_lane_pairs() {
        let mut body = vec![
            0xBE8E_047E, // s_mov_b64 s[14:15], exec
            0xBE8C_047E, // s_mov_b64 s[12:13], exec
            0xBF82_0001, // s_branch past the head
            0x87FE_0C00, // head: s_and_b64 exec, s[0:1], s[12:13]
            0xBF8A_0000, // s_barrier
            0xBF82_0000, // s_branch to the next instruction (the barrier keeps a block of its own)
        ];
        body.extend([0xD765_0008, 126 | 128 << 9]); // v_mbcnt_lo_u32_b32 v8, exec_lo, 0
        body.extend([0xD766_0008, 127 | 264 << 9]); // v_mbcnt_hi_u32_b32 v8, exec_hi, v8
        let first = 0x7C00_0000 | 0xC2 << 17 | 8 << 9 | 128;
        body.extend([
            first,                   // v_cmp_eq_u32 vcc, 0, v8
            s_and_saveexec_vcc64(0), // s_and_saveexec_b64 s[0:1], vcc
            0x8A8C_7E0C,             // s_andn2_b64 s[12:13], s[12:13], exec
            0xBF85_FFF5,             // s_cbranch_scc1 head
            0xBEFE_040E,             // s_mov_b64 exec, s[14:15]
        ]);
        let threads = [64, 1, 1];
        let was = lower::TEST_HOST_WAVE32.replace(Some(true));
        let emitted = build_cs_full(
            &body,
            false,
            test_cs_io(threads),
            true,
            true,
            None,
            0,
            (|_| {}, |_| {}),
        );
        lower::TEST_HOST_WAVE32.set(was);
        let native = cs_native(&body, false, test_cs_io(threads), true, None, 0);
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let (paired, wave) = super::super::lane_pairs(
            &no_container(),
            super::super::by_hash::hash(&no_container()),
            &native,
            &p,
        )
        .expect("lane pairs");
        assert_eq!(wave, Some(32));
        assert_eq!(emitted.dxil, paired.dxil);
    }

    fn counter_forms_for(body: &[u32], threads: [u32; 3], wave32: bool) -> (HostShader, HostShader) {
        let build = |emitted| {
            let mut compute = test_cs_io(threads);
            if threads[1] > 1 {
                compute.rsrc2 |= 1 << 11;
            }
            let mut native = cs_native(body, false, compute, true, None, 16);
            if threads[1] > 1 {
                let clobber_v1 = vop1(0x001, 1, sgpr(0)).to_le_bytes();
                assert_eq!(&native.code[12..16], &clobber_v1);
                native.code.drain(12..16);
            }
            let _limit = VIEW_LIMIT_LOCK.read().unwrap_or_else(|e| e.into_inner());
            let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
            let st = structure::structure(&p).expect("structure");
            let res = resource::track(&p, &native.layout, native.stage, Some(&st))
                .expect("resource::track");
            let io = io::raise(&p, &native).expect("io::raise");
            if emitted {
                let shader =
                    super::super::emit(&no_container(), &native, &p, &st, &io, &res).expect("emit");
                if let Ok(mut v) =
                    validator::Validator::load(validator::Validator::default_path().as_deref())
                {
                    let mut copy = shader.dxil.clone();
                    v.validate(&mut copy).expect("DXIL validation failed");
                }
                return shader;
            }
            let l = lower::lower(&lower::Parts {
                native: &native,
                p: &p,
                st: &st,
                io: &io,
                res: &res,
                inputs: Vec::new(),
                outputs: Vec::new(),
                prims: Vec::new(),
                mesh_stride: 0,
            })
            .expect("lower");
            let shader = HostShader {
                stage: HwStage::Cs,
                dxil: l.dxil,
                user_data: l.user_data,
                static_samplers: Vec::new(),
                samplers: l.samplers,
                root_cbvs: l.root_cbvs,
                root_srvs: l.root_srvs,
                root_uavs: l.root_uavs,
                root_indexed_views: res.root_indexed_views.clone(),
                half_views: l.half_views,
                half_accesses: l.half_accesses,
                lds_meetings: l.lds_meetings,
                constant_reads: l.constant_reads,
                slot_views: l.slot_views,
            };
            if let Ok(mut v) =
                validator::Validator::load(validator::Validator::default_path().as_deref())
            {
                let mut copy = shader.dxil.clone();
                v.validate(&mut copy).expect("DXIL validation failed");
            }
            shader
        };
        let was = lower::TEST_HOST_WAVE32.replace(Some(wave32));
        let forms = (build(false), build(true));
        lower::TEST_HOST_WAVE32.set(was);
        forms
    }

    fn counter_forms(body: &[u32], wave32: bool) -> (HostShader, HostShader) {
        counter_forms_for(body, [64, 1, 1], wave32)
    }

    #[test]
    fn multiple_returning_lds_counter_atomics_take_lane_pairs() {
        let body = &[
            0x7E0A_0280, // v_mov_b32 v5, 0
            0x4A0C_0181, // v_add_nc_u32 v6, 1, v0
            0xD880_0008,
            0x0700_0005, // ds_add_rtn_u32 v7, v5, v0 offset:8
            0xD880_000C,
            0x0800_0605, // ds_add_rtn_u32 v8, v5, v6 offset:12
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0x4A00_1107, // v_add_nc_u32 v0, v7, v8
        ];
        let (split, emitted) = counter_forms(body, true);
        let (wide, wide_emitted) = counter_forms(body, false);
        assert_eq!(wide.dxil, wide_emitted.dxil);
        assert_ne!(split.dxil, emitted.dxil);
        let native = cs_native(body, false, test_cs_io([64, 1, 1]), true, None, 16);
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("IR");
        let (paired, wave) = super::super::lane_pairs(
            &no_container(),
            super::super::by_hash::hash(&no_container()),
            &native,
            &p,
        )
        .expect("lane pairs");
        assert_eq!(wave, Some(32));
        assert_eq!(emitted.dxil, paired.dxil);
    }

    #[test]
    fn lane_private_returning_lds_atomics_with_float_min_keep_split_form() {
        let body = &[
            0x340E_0082, // v_lshlrev_b32 v7, 2, v0 (4 * tid.x)
            0x7E0A_0280, // v_mov_b32 v5, 0 (unrelated intervening instruction)
            0xD880_0000,
            0x0800_0007, // ds_add_rtn_u32 v8, v7, v0
            0x7E0A_0280, // v_mov_b32 v5, 0
            0xD880_0000,
            0x0900_0607, // ds_add_rtn_u32 v9, v7, v6
            0xD848_0000,
            0x0000_0507, // ds_min_f32 v7, v5 (emits CAS loop refused by lane_pairs)
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0x4A00_1308, // v_add_nc_u32 v0, v8, v9
        ];
        let (split, emitted) = counter_forms(body, true);
        assert_eq!(emitted.dxil, split.dxil);
    }

    #[test]
    fn shared_same_address_returning_lds_atomics_still_take_lane_pairs() {
        let body = &[
            0x7E0A_0280, // v_mov_b32 v5, 0 (shared counter address)
            0xD880_0008,
            0x0700_0005, // ds_add_rtn_u32 v7, v5, v0 offset:8
            0xD880_0008,
            0x0800_0605, // ds_add_rtn_u32 v8, v5, v6 offset:8
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0x4A00_1107, // v_add_nc_u32 v0, v7, v8
        ];
        let (split, emitted) = counter_forms(body, true);
        assert_ne!(emitted.dxil, split.dxil);
    }

    #[test]
    fn shared_distinct_high_byte_offset_lds_atomics_still_take_lane_pairs() {
        let body = &[
            0x7E0A_0280, // v_mov_b32 v5, 0 (shared base)
            0xD880_0000,
            0x0700_0005, // ds_add_rtn_u32 v7, v5, v0 offset:0
            0xD880_0100,
            0x0800_0605, // ds_add_rtn_u32 v8, v5, v6 offset:256
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0x4A00_1107, // v_add_nc_u32 v0, v7, v8
        ];
        let (split, emitted) = counter_forms(body, true);
        assert_ne!(emitted.dxil, split.dxil);
    }

    #[test]
    fn same_address_after_a_register_redefinition_still_takes_lane_pairs() {
        let body = &[
            0x7E0A_0200, // v_mov_b32 v5, v0 (lane-private address)
            0xD880_0008,
            0x0700_0005, // ds_add_rtn_u32 v7, v5, v0 offset:8
            0x7E0A_0201, // v_mov_b32 v5, v1
            0xD880_0008,
            0x0800_0605, // ds_add_rtn_u32 v8, v5, v6 offset:8
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0x4A00_1107, // v_add_nc_u32 v0, v7, v8
        ];
        let (split, emitted) = counter_forms(body, true);
        assert_ne!(emitted.dxil, split.dxil);
    }

    #[test]
    fn single_returning_lds_counter_atomic_keeps_two_host_waves() {
        let body = &[
            0x7E0A_0280, // v_mov_b32 v5, 0
            0xD880_0008,
            0x0700_0005, // ds_add_rtn_u32 v7, v5, v0 offset:8
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0x7E00_0307, // v_mov_b32 v0, v7
        ];
        let (split, emitted) = counter_forms(body, true);
        assert_eq!(emitted.dxil, split.dxil);
    }

    #[test]
    fn shared_row_strided_counters_in_32x2x1_and_32x1x2_take_lane_pairs() {
        let body = &[
            0x340E_0082, // v_lshlrev_b32 v7, 2, v0 (4 * tid.x; repeats across rows)
            0xD880_0000,
            0x0800_0007, // ds_add_rtn_u32 v8, v7, v0
            0xD880_0080,
            0x0900_0607, // ds_add_rtn_u32 v9, v7, v6 offset:128
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0x4A00_1308, // v_add_nc_u32 v0, v8, v9
        ];
        for threads in [[32, 2, 1], [32, 1, 2]] {
            let (split, emitted) = counter_forms_for(body, threads, true);
            assert_ne!(emitted.dxil, split.dxil, "threads={threads:?} must pair shared 4*x counters");
        }
    }

    #[test]
    fn private_y_strided_counters_in_1x64x1_keep_split_form() {
        let body = &[
            0x340E_0282, // v_lshlrev_b32 v7, 2, v1 (4 * tid.y)
            0x7E0A_0280, // v_mov_b32 v5, 0
            0xD880_0000,
            0x0800_0007, // ds_add_rtn_u32 v8, v7, v0
            0xD880_0000,
            0x0900_0607, // ds_add_rtn_u32 v9, v7, v6
            0xD848_0000,
            0x0000_0507, // ds_min_f32 v7, v5 (emits CAS loop refused by lane_pairs)
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0x4A00_1308, // v_add_nc_u32 v0, v8, v9
        ];
        let (split, emitted) = counter_forms_for(body, [1, 64, 1], true);
        assert_eq!(emitted.dxil, split.dxil);
    }

    #[test]
    fn private_flattened_32x2x1_counters_keep_split_form() {
        let body = &[
            0x340A_0285, // v_lshlrev_b32 v5, 5, v1 (32 * tid.y)
            0x4A0A_0B00, // v_add_nc_u32 v5, v0, v5 (x + 32 * y)
            0x340E_0A82, // v_lshlrev_b32 v7, 2, v5 (4 * (x + 32 * y))
            0x7E0A_0280, // v_mov_b32 v5, 0
            0xD880_0000,
            0x0800_0007, // ds_add_rtn_u32 v8, v7, v0
            0xD880_0000,
            0x0900_0607, // ds_add_rtn_u32 v9, v7, v6
            0xD848_0000,
            0x0000_0507, // ds_min_f32 v7, v5 (emits CAS loop refused by lane_pairs)
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0x4A00_1308, // v_add_nc_u32 v0, v8, v9
        ];
        let (split, emitted) = counter_forms_for(body, [32, 2, 1], true);
        assert_eq!(emitted.dxil, split.dxil);
    }

    #[test]
    fn private_flattened_32x2x1_v_add_lshl_counters_keep_split_form_and_shared_refuses() {
        // v_add_lshl_u32 v7, v0, v11, 2 with v11 = 32 * tid.y -> 4 * (x + 32 * y).
        let private_body = &[
            0x3416_0285, // v_lshlrev_b32 v11, 5, v1 (32 * tid.y)
            0xD747_0007,
            (256u32) | (267u32 << 9) | (130u32 << 18), // v_add_lshl_u32 v7, v0, v11, 2
            0x7E0A_0280, // v_mov_b32 v5, 0
            0xD880_0000,
            0x0800_0007, // ds_add_rtn_u32 v8, v7, v0
            0xD880_0000,
            0x0900_0607, // ds_add_rtn_u32 v9, v7, v6
            0xD848_0000,
            0x0000_0507, // ds_min_f32 v7, v5 (CAS loop refused by lane_pairs)
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0x4A00_1308, // v_add_nc_u32 v0, v8, v9
        ];
        let (split, emitted) = counter_forms_for(private_body, [32, 2, 1], true);
        assert_eq!(emitted.dxil, split.dxil);

        // Shared flat index (4 * (x + x) = 8 * x, collides across y=0/1) must still pair and refuse ds_min_f32.
        let shared_body = &[
            0xD747_0007,
            (256u32) | (256u32 << 9) | (130u32 << 18), // v_add_lshl_u32 v7, v0, v0, 2
            0x7E0A_0280, // v_mov_b32 v5, 0
            0xD880_0000,
            0x0800_0007, // ds_add_rtn_u32 v8, v7, v0
            0xD880_0000,
            0x0900_0607, // ds_add_rtn_u32 v9, v7, v6
            0xD848_0000,
            0x0000_0507, // ds_min_f32 v7, v5
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0x4A00_1308, // v_add_nc_u32 v0, v8, v9
        ];
        let native = cs_native(shared_body, false, test_cs_io([32, 2, 1]), true, None, 16);
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st))
            .expect("resource::track");
        let io = io::raise(&p, &native).expect("io::raise");
        let was = lower::TEST_HOST_WAVE32.replace(Some(true));
        let shared_res = super::super::emit(&no_container(), &native, &p, &st, &io, &res);
        lower::TEST_HOST_WAVE32.set(was);
        assert!(matches!(shared_res, Err(ShaderError::Unsupported { .. })));
    }

    #[test]
    fn exec_masked_lds_address_and_move_take_lane_pairs() {
        let v_cmp_lt_u32_vcc_v1_v10 = 0x7C00_0000 | (0xC1 << 17) | (10 << 9) | 257;
        let s_and_saveexec_s20_vcc = 0xBE80_0000 | (20 << 16) | (0x24 << 8) | 106;
        let s_mov_exec_s20 = 0xBEFE_0414;

        // Masked v_lshlrev_b32 v7, 2, v1 under y < 32.
        let masked_shift = &[
            0x7E0E_0280, // v_mov_b32 v7, 0
            0x7E14_02A0, // v_mov_b32 v10, 32
            v_cmp_lt_u32_vcc_v1_v10,
            s_and_saveexec_s20_vcc,
            0x340E_0282, // v_lshlrev_b32 v7, 2, v1 (guarded 4*y)
            s_mov_exec_s20,
            0xD880_0000,
            0x0800_0007, // ds_add_rtn_u32 v8, v7, v0
            0xD880_0100,
            0x0900_0607, // ds_add_rtn_u32 v9, v7, v6 offset:256
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0x4A00_1308, // v_add_nc_u32 v0, v8, v9
        ];
        let (split, emitted) = counter_forms_for(masked_shift, [1, 64, 1], true);
        assert_ne!(emitted.dxil, split.dxil, "masked address write must pair");

        // Masked v_mov_b32 v7, v11 after computing v11 = 4*y unconditionally.
        let masked_move = &[
            0x7E0E_0280, // v_mov_b32 v7, 0
            0x3416_0282, // v_lshlrev_b32 v11, 2, v1 (4*y)
            0x7E14_02A0, // v_mov_b32 v10, 32
            v_cmp_lt_u32_vcc_v1_v10,
            s_and_saveexec_s20_vcc,
            0x7E0E_030B, // v_mov_b32 v7, v11 (guarded move)
            s_mov_exec_s20,
            0xD880_0000,
            0x0800_0007, // ds_add_rtn_u32 v8, v7, v0
            0xD880_0100,
            0x0900_0607, // ds_add_rtn_u32 v9, v7, v6 offset:256
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0x4A00_1308, // v_add_nc_u32 v0, v8, v9
        ];
        let (split_mv, emitted_mv) = counter_forms_for(masked_move, [1, 64, 1], true);
        assert_ne!(emitted_mv.dxil, split_mv.dxil, "masked address move must pair");
    }

    /// Lane `n` of a console wave writes `n + v2` to its dword of group memory under a mask, and
    /// the next instruction, under the same mask, reads the dword of its peer: the lane that
    /// `peer` leaves in `v8`, from the lane's own number in `v5`. The mask holds the lanes below
    /// `v1`. `v1` and `v2` are the first two root constants. Then every lane leaves in `v0` the
    /// number of lanes that did not read their peer's number plus `v2`.
    fn peer_exchange(peer: &[u32]) -> Vec<u32> {
        let mut body = Vec::new();
        body.extend([0xD765_0005, 126 | 128 << 9]); // v_mbcnt_lo_u32_b32 v5, exec_lo, 0
        body.extend([0xD766_0005, 127 | 261 << 9]); // v_mbcnt_hi_u32_b32 v5, exec_hi, v5
        let in_mask = 0x7C00_0000 | 0xC1 << 17 | 1 << 9 | vgpr(5) as u32;
        let wrong = 0x7C00_0000 | 0xC5 << 17 | 10 << 9 | vgpr(9) as u32;
        body.extend([
            0x340C_0A82, // v_lshlrev_b32 v6, 2, v5
            0x4A0E_0B02, // v_add_nc_u32 v7, v2, v5
        ]);
        body.extend_from_slice(peer);
        body.extend([
            0x4A14_1102,              // v_add_nc_u32 v10, v2, v8
            0x3410_1082,              // v_lshlrev_b32 v8, 2, v8
            in_mask,                  // v_cmp_lt_u32 vcc, v5, v1
            s_and_saveexec_vcc64(12), // s_and_saveexec_b64 s[12:13], vcc
        ]);
        body.extend([0xD834_0000, 0x0000_0706]); // ds_write_b32 v6, v7
        body.extend([0xD8D8_0000, 0x0900_0008]); // ds_read_b32 v9, v8
        body.extend([
            0xBF8C_C07F,              // s_waitcnt lgkmcnt(0)
            0xBEFE_040C,              // s_mov_b64 exec, s[12:13]
            wrong,                    // v_cmp_ne_u32 vcc, v9, v10
            0xBE90_106A,              // s_bcnt1_i32_b64 s16, vcc
            vop1(0x001, 0, sgpr(16)), // v_mov_b32 v0, s16
        ]);
        body
    }

    /// Whether `host` runs waves of `lanes` lanes (between its `WaveLaneCountMin` and
    /// `WaveLaneCountMax`).
    fn takes_waves_of(host: &Host, lanes: u32) -> bool {
        let mut o = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
        // SAFETY: a plain feature query with a valid out pointer.
        let asked = unsafe {
            host.device.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS1,
                (&raw mut o).cast(),
                size_of_val(&o) as u32,
            )
        };
        asked.is_ok() && (o.WaveLaneCountMin..=o.WaveLaneCountMax).contains(&lanes)
    }

    /// [`peer_exchange`] with `peer` in a group of one console wave, as lane pairs, run with
    /// every lane in the mask on the devices that run waves of 32. A host thread holds console
    /// lanes `n` and `n + 32`, and the mask guards the write and the read each on its own, once
    /// per lane of the pair. Every write must land before any lane reads, and each lane that
    /// read too early counts. The second dispatch writes other values, so a read of what the
    /// first one left in group memory counts too.
    fn exchange_on_waves_of_32(peer: &[u32]) {
        let body = peer_exchange(peer);
        let native = cs_native(&body, false, test_cs_io([64, 1, 1]), true, None, 256);
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let (paired, wave) = super::super::lane_pairs(
            &no_container(),
            super::super::by_hash::hash(&no_container()),
            &native,
            &p,
        )
        .expect("lane pairs");
        assert_eq!(wave, Some(32));
        if let Ok(mut v) =
            validator::Validator::load(validator::Validator::default_path().as_deref())
        {
            let mut copy = paired.dxil.clone();
            v.validate(&mut copy).expect("DXIL validation failed");
        }
        let _one = super::super::host::GPU_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        // (a device that runs no waves of 32 cannot take the paired form: skipped)
        let open = |warp| {
            let host = device(warp)?;
            if takes_waves_of(&host, 32) {
                Ok(host)
            } else {
                Err("it runs no waves of 32".to_owned())
            }
        };
        run_on_capable_backends(open, |label, host| {
            let got = run(host, &paired, &[[64, 1000, 0, 0], [64, 2000, 0, 0]], None)?;
            assert_eq!(
                got,
                [0, 0],
                "{label}: lanes that did not read their peer's write"
            );
            Ok(())
        })
        .unwrap_or_else(|e| panic!("{e}"));
    }

    /// The peer is lane `n ^ 32`, in the other half of the wave. It runs on the same host thread
    /// as lane `n`, so the pair's two writes must both land before either of its reads.
    #[test]
    fn a_masked_group_memory_write_reaches_the_other_half_before_the_next_read() {
        exchange_on_waves_of_32(&[0x3A10_0AA0]); // v_xor_b32 v8, 32, v5
    }

    /// The peer is lane `(n + 1) & 63`, which always runs on another host thread. The paired form
    /// has no barrier between the write and the read, as the console has none in a group of one
    /// wave, so the other thread's write must reach group memory while the host wave runs as one.
    #[test]
    fn a_masked_group_memory_write_reaches_a_lane_on_another_host_thread_before_the_next_read() {
        exchange_on_waves_of_32(&[
            0x4A10_0A81, // v_add_nc_u32 v8, 1, v5
            0x3610_10BF, // v_and_b32 v8, 63, v8
        ]);
    }

    /// A console mesh program of one wave of 32 lanes with a raw buffer view in its table (user
    /// data 0, so `s8` after the 8 system SGPRs: [`HwStage::user_sgpr`]): `s[12:15]` holds the
    /// view's descriptor, the lane's number is in `v0`, then `body` runs and every lane stores
    /// `v0` through `s[12:15]`. It exports nothing. Translated as `emit` does, and validated
    /// where `dxil.dll` is. The heap handles it made.
    fn mesh_handles_of(body: &[u32]) -> Vec<(bool, bool)> {
        let mut words = vec![s_mov_b32(9, 0x80)];
        words.extend_from_slice(&s_load_dwordx4(12, 8));
        // v_mbcnt_lo_u32_b32 v0, -1, 0
        words.extend([0xD765_0000, 193 | 128 << 9]);
        words.extend_from_slice(body);
        words.extend_from_slice(&buffer_store_dword(0, 12, 0));
        words.push(S_ENDPGM);
        let native = NativeProgram {
            stage: HwStage::Ms,
            wave64: false,
            vgprs: 8,
            layout: vec![RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 0,
                slot: 0,
            }],
            used: vec![UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 0,
                slot: 0,
            }],
            io: StageIo::Ms(crate::native::MeshIo {
                outputs: Vec::new(),
                clip_cntl: 0,
                threads: 32,
                max_vertices: 3,
                max_primitives: 1,
                topology: 2,
                lds_bytes: 0,
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
        let io = io::raise(&p, &native).expect("io::raise");
        let c = crate::dxbc::Container { digest: [0; 16], version: (0, 0), size: 0, parts: Vec::new(), raw: &[] };
        super::super::shader::HEAP_HANDLES.with(|h| h.borrow_mut().clear());
        super::super::WIDENED.set(0);
        let shader = super::super::emit(&c, &native, &p, &st, &io, &res).expect("emit");
        assert_eq!(shader.stage, HwStage::Ms);
        assert_eq!(super::super::WIDENED.get(), 0, "a mesh program is not widened");
        if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
            let mut copy = shader.dxil.clone();
            v.validate(&mut copy).expect("DXIL validation failed");
        }
        let handles = super::super::shader::HEAP_HANDLES.with(|h| h.take());
        assert!(!handles.is_empty(), "no heap handle made");
        handles
    }

    /// A console mesh program of `threads` lanes (waves of 64 lanes with `wave64`) that
    /// numbers its lanes with `v_mbcnt_lo/hi_u32_b32 v0, -1, ...` and exports `v0` as its
    /// position and as its primitive's indices, translated as `emit` does on a host whose
    /// widest wave is 32 lanes (`host_wave32`) or 64, and validated where `dxil.dll` is.
    /// Whether the translation folded it to one wave of 32 (`Shader::try_fold_mesh_wave32`).
    fn mesh_export_folds(threads: u32, wave64: bool, host_wave32: bool) -> bool {
        // v_mbcnt_lo_u32_b32 v0, -1, 0
        let mut words = vec![0xD765_0000, 193 | 128 << 9];
        if wave64 {
            // v_mbcnt_hi_u32_b32 v0, -1, v0
            words.extend([0xD766_0000, 193 | 256 << 9]);
        }
        // exp pos0 v0, v0, v0, v0 done; exp prim v0 done
        let exp = |target: u32, en: u32| [0xF800_0000 | 1 << 11 | target << 4 | en, 0];
        words.extend(exp(12, 0xF));
        words.extend(exp(20, 0x1));
        words.push(S_ENDPGM);
        let native = NativeProgram {
            stage: HwStage::Ms,
            wave64,
            vgprs: 8,
            layout: Vec::new(),
            used: Vec::new(),
            io: StageIo::Ms(crate::native::MeshIo {
                outputs: Vec::new(),
                clip_cntl: 0,
                threads,
                max_vertices: threads,
                max_primitives: threads,
                topology: 2,
                lds_bytes: 0,
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let was = lower::TEST_HOST_WAVE32.replace(Some(host_wave32));
        let was_intel = lower::TEST_HOST_INTEL.replace(Some(true));
        let folds_before = super::super::shader::MESH_FOLDS.get();
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st))
            .expect("resource::track");
        let io = io::raise(&p, &native).expect("io::raise");
        let c = crate::dxbc::Container {
            digest: [0; 16],
            version: (0, 0),
            size: 0,
            parts: Vec::new(),
            raw: &[],
        };
        let shader = super::super::emit(&c, &native, &p, &st, &io, &res);
        lower::TEST_HOST_WAVE32.set(was);
        lower::TEST_HOST_INTEL.set(was_intel);
        let shader = shader.expect("emit");
        assert_eq!(shader.stage, HwStage::Ms);
        if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
            let mut copy = shader.dxil.clone();
            v.validate(&mut copy).expect("DXIL validation failed");
        }
        super::super::shader::MESH_FOLDS.get() > folds_before
    }

    /// A 128-lane console mesh program goes through `emit` into the fold on waves of 32, for
    /// console waves of 32 and of 64 (both arms of the `v_mbcnt` shortcut), and stays as it
    /// is on waves of 64; a group of one host wave has nothing to fold.
    #[test]
    fn a_console_mesh_program_of_128_lanes_folds_through_emit_on_waves_of_32() {
        for wave64 in [false, true] {
            assert!(mesh_export_folds(128, wave64, true), "wave64 {wave64}, host wave32");
            assert!(!mesh_export_folds(128, wave64, false), "wave64 {wave64}, host wave64");
        }
        assert!(!mesh_export_folds(32, false, true), "one host wave");
    }

    /// [`per_lane_skip`] in a mesh program (the descriptor `s[12:15]`, loaded again in the
    /// region from the table at `s[8:9]`): only compute programs take a skip wave-wide, so each
    /// lane keeps its own descriptor (non-uniform) and the mesh program still translates.
    #[test]
    fn a_descriptor_joined_after_a_per_lane_skip_in_a_mesh_program_is_non_uniform() {
        let mut body = vec![v_cmp_eq_v0(0), s_and_saveexec_vcc(20), s_cbranch_execz(2)];
        body.extend_from_slice(&s_load_dwordx4(12, 8));
        body.push(s_or_exec(20));
        let handles = mesh_handles_of(&body);
        assert!(all_non_uniform(&handles), "{handles:?}");
    }

    /// The control for [`a_descriptor_joined_after_a_per_lane_skip_in_a_mesh_program_is_non_uniform`]:
    /// the same mesh program without the skip makes a uniform handle.
    #[test]
    fn a_descriptor_loaded_once_in_a_mesh_program_is_uniform() {
        let handles = mesh_handles_of(&[]);
        assert!(all_uniform(&handles), "{handles:?}");
    }

    /// A wave64 program on a wave32 host, in a group of one console wave and of two: each
    /// console wave is two host waves, and such programs go through the forms of their own
    /// (`emit_forms`), so the skip is not taken wave-wide. Each lane keeps its own descriptor
    /// (non-uniform), nothing is asked of the retry, and the program is still translated.
    #[test]
    fn a_wave64_join_split_across_wave32_halves_falls_back_to_non_uniform() {
        for threads in [64, 128] {
            let (handles, widened) = translated(&per_lane_skip64(), threads, true, true);
            assert_eq!(widened, 0, "{threads} threads: {handles:?}");
            assert!(all_non_uniform(&handles), "{threads} threads: {handles:?}");
        }
    }

    /// [`per_lane_skip`] where the skip is not taken wave-wide (the form after the retry
    /// failed): each lane's own descriptor, a non-uniform handle, and still a translation.
    #[test]
    fn a_descriptor_joined_after_a_skip_left_per_lane_falls_back_to_non_uniform() {
        let (handles, widened) = lower::with_split_joins(|| handles_of(&per_lane_skip()));
        assert_eq!(widened, 0, "{handles:?}");
        assert!(all_non_uniform(&handles), "{handles:?}");
    }

    /// The same join after a branch on SCC of a scalar compare: the whole wave goes one way;
    /// uniform, nothing asked.
    #[test]
    fn a_descriptor_joined_after_a_scalar_branch_stays_uniform() {
        let mut body = vec![
            // s_cmp_eq_u32 s0, 0
            0xBF00_0000 | 0x06 << 16 | 128 << 8,
            // s_cbranch_scc0 over the load
            0xBF80_0000 | 4 << 16 | 2,
        ];
        body.extend_from_slice(&s_load_dwordx4(8, 4));
        let (handles, widened) = handles_of(&body);
        assert_eq!(widened, 0, "{handles:?}");
        assert!(all_uniform(&handles), "{handles:?}");
    }

    /// [`per_lane_skip`] with another scalar the region writes (`s12`) read past the join: with
    /// the skip the wave's, every lane holds the wave's `s12` as on the console; uniform.
    #[test]
    fn a_descriptor_joined_beside_another_escaping_scalar_is_uniform_once_the_skip_is_the_waves() {
        let mut body = vec![s_mov_b32(12, 128), v_cmp_eq_v0(0), s_and_saveexec_vcc(20), s_cbranch_execz(3)];
        body.extend_from_slice(&s_load_dwordx4(8, 4));
        body.extend([s_mov_b32(12, 133), s_or_exec(20), vop1(0x001, 0, sgpr(12))]);
        let (handles, widened) = handles_of(&body);
        assert_eq!(widened, 1, "{handles:?}");
        assert!(all_uniform(&handles), "{handles:?}");
    }

    /// [`per_lane_skip`] taken by `s_cbranch_execnz` (the region runs only when no lane is left
    /// in the mask): wave-wide too, uniform.
    #[test]
    fn a_descriptor_joined_after_an_execnz_skip_is_uniform_once_the_skip_is_the_waves() {
        let mut body = vec![v_cmp_eq_v0(0), s_and_saveexec_vcc(20), 0xBF80_0000 | 9 << 16 | 2];
        body.extend_from_slice(&s_load_dwordx4(8, 4));
        body.push(s_or_exec(20));
        let (handles, widened) = handles_of(&body);
        assert_eq!(widened, 1, "{handles:?}");
        assert!(all_uniform(&handles), "{handles:?}");
    }

    /// VOP3 `op dst, src0, src1, src2`.
    const fn vop3(op: u16, vdst: u8, src0: u16, src1: u16, src2: u16) -> [u32; 2] {
        [
            0xD400_0000 | (op as u32 & 0x3FF) << 16 | vdst as u32,
            src0 as u32 & 0x1FF | (src1 as u32 & 0x1FF) << 9 | (src2 as u32 & 0x1FF) << 18,
        ]
    }

    /// A scalar `s_cbranch_scc0` on a uniform root constant, `v_readfirstlane_b32`, or
    /// `v_readlane_b32` with a uniform lane selector inside an outer per-lane skip resolves to
    /// one wave-wide descriptor at its join without widening the outer skip or marking the
    /// handle non-uniform (across one-wave compute, multi-wave compute, and mesh).
    #[test]
    fn a_scalar_branch_inside_an_outer_per_lane_skip_stays_uniform_without_widening() {
        let mut cs_body = Vec::new();
        cs_body.extend_from_slice(&s_load_dwordx4(12, 4));
        cs_body.extend([
            v_cmp_eq_v0(0),
            s_and_saveexec_vcc(20),
            s_cbranch_execz(6),
            // s_cmp_eq_u32 s0, 0; s_cbranch_scc0 +2
            0xBF00_0000 | 0x06 << 16 | 128 << 8,
            0xBF80_0000 | 4 << 16 | 2,
        ]);
        cs_body.extend_from_slice(&s_load_dwordx4(12, 4));
        cs_body.extend_from_slice(&buffer_store_dword(0, 12, 4));
        cs_body.push(s_or_exec(20));

        for threads in [32, 128] {
            let (handles, widened) = translated(&cs_body, threads, false, true);
            assert_eq!(widened, 0, "{threads} threads: {handles:?}");
            assert!(all_uniform(&handles), "{threads} threads: {handles:?}");
        }

        let mut ms_body = Vec::new();
        ms_body.extend_from_slice(&s_load_dwordx4(16, 8));
        ms_body.extend([
            v_cmp_eq_v0(0),
            s_and_saveexec_vcc(20),
            s_cbranch_execz(6),
            // s_cmp_eq_u32 s8, 0; s_cbranch_scc0 +2
            0xBF00_0000 | 0x06 << 16 | 128 << 8 | 8,
            0xBF80_0000 | 4 << 16 | 2,
        ]);
        ms_body.extend_from_slice(&s_load_dwordx4(16, 8));
        ms_body.extend_from_slice(&buffer_store_dword(0, 16, 4));
        ms_body.push(s_or_exec(20));
        let ms_handles = mesh_handles_of(&ms_body);
        assert!(all_uniform(&ms_handles), "{ms_handles:?}");

        // Also test a `v_readfirstlane_b32` scalar test with an unrelated inner per-lane skip
        // inside the taken arm before the descriptor join.
        let mut rf_body = Vec::new();
        rf_body.extend_from_slice(&s_load_dwordx4(12, 4));
        rf_body.extend([
            v_cmp_eq_v0(0),
            s_and_saveexec_vcc(20),
            s_cbranch_execz(12),
            // v_readfirstlane_b32 s16, v0; s_cmp_eq_u32 s16, 0; s_cbranch_scc0 +7
            0x7E00_0000 | 16 << 17 | 0x02 << 9 | u32::from(vgpr(0)),
            0xBF00_0000 | 0x06 << 16 | 128 << 8 | 16,
            0xBF80_0000 | 4 << 16 | 7,
            // inner unrelated per-lane skip that rejoins before the outer scalar join
            v_cmp_eq_v0(1),
            s_and_saveexec_vcc(21),
            s_cbranch_execz(1),
            vop1(0x001, 2, 129),
            s_or_exec(21),
        ]);
        rf_body.extend_from_slice(&s_load_dwordx4(12, 4));
        rf_body.extend_from_slice(&buffer_store_dword(0, 12, 4));
        rf_body.push(s_or_exec(20));
        for threads in [32, 128] {
            let (handles, widened) = translated(&rf_body, threads, false, true);
            assert_eq!(widened, 0, "readfirstlane {threads} threads: {handles:?}");
            assert!(all_uniform(&handles), "readfirstlane {threads} threads: {handles:?}");
        }

        // Also test `v_readlane_b32` with a constant (uniform) lane selector in compute.
        let mut rl_body = Vec::new();
        rl_body.extend_from_slice(&s_load_dwordx4(12, 4));
        rl_body.extend([
            v_cmp_eq_v0(0),
            s_and_saveexec_vcc(20),
            s_cbranch_execz(8),
        ]);
        // v_readlane_b32 s16, v0, 0
        rl_body.extend_from_slice(&vop3(0x360, 16, vgpr(0), 128, 0));
        rl_body.extend([
            // s_cmp_eq_u32 s16, 0; s_cbranch_scc0 +2
            0xBF00_0000 | 0x06 << 16 | 128 << 8 | 16,
            0xBF80_0000 | 4 << 16 | 2,
        ]);
        rl_body.extend_from_slice(&s_load_dwordx4(12, 4));
        rl_body.extend_from_slice(&buffer_store_dword(0, 12, 4));
        rl_body.push(s_or_exec(20));
        for threads in [32, 128] {
            let (handles, widened) = translated(&rl_body, threads, false, true);
            assert_eq!(widened, 0, "readlane {threads} threads: {handles:?}");
            assert!(all_uniform(&handles), "readlane {threads} threads: {handles:?}");
        }
    }

    /// Soundness guard: if an `s_cbranch_scc0` inside an outer per-lane skip tests an SGPR that
    /// escaped from an earlier per-lane skip (`s16`), lanes can disagree on SCC at that branch,
    /// so its descriptor join must NOT be treated as wave-uniform.
    #[test]
    fn a_branch_on_an_escaping_per_lane_scalar_is_not_mistaken_for_a_uniform_join() {
        let mut body = Vec::new();
        body.extend_from_slice(&s_load_dwordx4(12, 4));
        body.extend([
            s_mov_b32(16, 128),
            v_cmp_eq_v0(0),
            s_and_saveexec_vcc(20),
            s_cbranch_execz(1),
            s_mov_b32(16, 129),
            s_or_exec(20),
            v_cmp_eq_v0(1),
            s_and_saveexec_vcc(21),
            s_cbranch_execz(6),
            // s_cmp_eq_u32 s16, 0; s_cbranch_scc0 +2
            0xBF00_0000 | 0x06 << 16 | 128 << 8 | 16,
            0xBF80_0000 | 4 << 16 | 2,
        ]);
        body.extend_from_slice(&s_load_dwordx4(12, 4));
        body.extend_from_slice(&buffer_store_dword(0, 12, 4));
        body.push(s_or_exec(21));

        let (handles_1w, widened_1w) = translated(&body, 32, false, true);
        assert!(widened_1w >= 1, "expected widening on 1-wave CS: {handles_1w:?}");
        assert!(all_uniform(&handles_1w), "{handles_1w:?}");

        let (handles_4w, widened_4w) = translated(&body, 128, false, true);
        assert_eq!(widened_4w, 0, "{handles_4w:?}");
        assert!(
            handles_4w.iter().any(|&(_, nonuniform)| nonuniform),
            "expected non-uniform handle on multi-wave CS: {handles_4w:?}"
        );
    }

    /// Several independent per-lane descriptor joins in one compute shader gather all split-join
    /// predecessors in a single lowering scan and widen together in one `widen` iteration.
    #[test]
    fn multiple_sequential_per_lane_descriptor_joins_widen_in_a_single_pass() {
        let mut body = Vec::new();
        for k in 0..4u32 {
            body.extend([v_cmp_eq_v0(k), s_and_saveexec_vcc(20), s_cbranch_execz(2)]);
            body.extend_from_slice(&s_load_dwordx4(8, 4));
            body.push(s_or_exec(20));
            body.extend_from_slice(&buffer_store_dword(0, 8, (4 * (k + 1)) as u16));
        }
        super::super::WIDEN_PASSES.set(0);
        let (handles, widened) = handles_of(&body);
        assert_eq!(widened, 4, "{handles:?}");
        assert_eq!(super::super::WIDEN_PASSES.get(), 1, "expected 1 widened pass");
        assert!(all_uniform(&handles), "{handles:?}");
    }

    /// A one-wave compute program that both joins a descriptor across a per-lane skip and needs
    /// `threading::constant_edges` to separate an unsupported SGPR on a mutually exclusive path
    /// widens cleanly on the threaded form without falling back to non-uniform handles.
    #[test]
    fn a_per_lane_descriptor_join_widens_cleanly_after_constant_edge_threading() {
        let mut body = per_lane_skip();
        body.extend([
            // v6 = 0; v7 = 0
            vop1(0x001, 6, 128),
            vop1(0x001, 7, 128),
            // s_cmp_eq_u32 s0, 0; s_cbranch_scc0 +2
            0xBF00_0000 | 0x06 << 16 | 128 << 8,
            0xBF80_0000 | 4 << 16 | 2,
            // taken arm: v6 = 1; v7 = s30 (unsupported hardware SGPR unless threaded away)
            vop1(0x001, 6, 129),
            vop1(0x001, 7, sgpr(30)),
            // join: if (v6 == 0) v0 = v7
            0x7C00_0000 | 0xC2 << 17 | 6 << 9 | 128,
            s_and_saveexec_vcc(22),
            s_cbranch_execz(1),
            vop1(0x001, 0, vgpr(7)),
            s_or_exec(22),
        ]);
        let (handles, widened) = handles_of(&body);
        assert_eq!(widened, 1, "{handles:?}");
        assert!(all_uniform(&handles), "{handles:?}");
    }

    /// Negative control (bug 1): lane-mask reads (`vcc_lo` ballot mask and `exec_lo`) must fail
    /// closed as non-uniform in `UniformJoins` rather than proving an inner scalar join uniform.
    #[test]
    fn a_lane_mask_read_branch_is_not_treated_as_a_uniform_join() {
        // Case A: ballot-popcount on `vcc_lo` inside an outer per-lane skip.
        let mut vcc_body = Vec::new();
        vcc_body.extend_from_slice(&s_load_dwordx4(12, 4));
        vcc_body.extend([
            v_cmp_eq_v0(0),
            s_and_saveexec_vcc(20),
            s_cbranch_execz(8),
            v_cmp_eq_v0(0),
            // s_bcnt1_i32_b32 s16, vcc_lo; s_cmp_eq_u32 s16, 0; s_cbranch_scc0 +2
            0xBE80_0000 | 16 << 16 | 0x0F << 8 | VCC_LO,
            0xBF00_0000 | 0x06 << 16 | 128 << 8 | 16,
            0xBF80_0000 | 4 << 16 | 2,
        ]);
        vcc_body.extend_from_slice(&s_load_dwordx4(12, 4));
        vcc_body.extend_from_slice(&buffer_store_dword(0, 12, 4));
        vcc_body.push(s_or_exec(20));

        // Case B: direct `exec_lo` popcount inside an outer per-lane skip.
        let mut exec_body = Vec::new();
        exec_body.extend_from_slice(&s_load_dwordx4(12, 4));
        exec_body.extend([
            v_cmp_eq_v0(0),
            s_and_saveexec_vcc(20),
            s_cbranch_execz(7),
            // s_bcnt1_i32_b32 s16, exec_lo; s_cmp_eq_u32 s16, 0; s_cbranch_scc0 +2
            0xBE80_0000 | 16 << 16 | 0x0F << 8 | EXEC_LO,
            0xBF00_0000 | 0x06 << 16 | 128 << 8 | 16,
            0xBF80_0000 | 4 << 16 | 2,
        ]);
        exec_body.extend_from_slice(&s_load_dwordx4(12, 4));
        exec_body.extend_from_slice(&buffer_store_dword(0, 12, 4));
        exec_body.push(s_or_exec(20));

        for (label, body) in [("vcc_lo", &vcc_body), ("exec_lo", &exec_body)] {
            let (handles_4w, widened_4w) = translated(body, 128, false, true);
            assert_eq!(widened_4w, 0, "{label} 128t: {handles_4w:?}");
            assert!(
                handles_4w.iter().any(|&(_, nonuniform)| nonuniform),
                "{label} 128t: lane-mask read must fail closed as non-uniform: {handles_4w:?}"
            );

            let (handles_1w, widened_1w) = translated(body, 32, false, true);
            assert!(
                widened_1w >= 1,
                "{label} 32t: lane-mask read must not bypass widening: {handles_1w:?}"
            );
        }
    }

    /// A minimal pixel shader (wave32) with root constants `s0..s3`, table UAV at `s4`,
    /// per-lane `v0` from `v_mbcnt_lo_u32_b32`, initial descriptor in `s[8:11]`, running `body`
    /// and exporting `mrt0`. Returns the heap handles emitted.
    fn pixel_handles_of(body: &[u32]) -> Vec<(bool, bool)> {
        let mut words = vec![s_mov_b32(5, 0x80)];
        words.extend_from_slice(&s_load_dwordx4(8, 4));
        // v_mbcnt_lo_u32_b32 v0, -1, 0 (per-lane value, not in `vgpr_uniform`)
        words.extend([0xD765_0000, 193 | 128 << 9]);
        words.extend_from_slice(body);
        words.extend_from_slice(&[0xF800_180F, 0x0000_0000, S_ENDPGM]);
        let native = NativeProgram {
            stage: HwStage::Ps,
            wave64: false,
            vgprs: 8,
            layout: vec![
                RootParam {
                    root: RootType::Constants,
                    table_offset_dwords: 0,
                    sgprs: 4,
                    base_register: 0,
                    user_data: 0,
                    slot: 0,
                },
                RootParam {
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    sgprs: 1,
                    base_register: 0,
                    user_data: 4,
                    slot: 1,
                },
            ],
            used: vec![UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 4,
                slot: 1,
            }],
            io: StageIo::Ps {
                inputs: Vec::new(),
                input_addr: 0,
                db_shader_control: 0,
                cb_shader_mask: 0xf,
                patches: Vec::new(),
            },
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
        let io = io::raise(&p, &native).expect("io::raise");
        let c = crate::dxbc::Container { digest: [0; 16], version: (0, 0), size: 0, parts: Vec::new(), raw: &[] };
        super::super::shader::HEAP_HANDLES.with(|h| h.borrow_mut().clear());
        super::super::WIDENED.set(0);
        let shader = super::super::emit(&c, &native, &p, &st, &io, &res).expect("emit");
        assert_eq!(shader.stage, HwStage::Ps);
        assert_eq!(super::super::WIDENED.get(), 0, "a pixel program is not widened");
        if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
            let mut copy = shader.dxil.clone();
            v.validate(&mut copy).expect("DXIL validation failed");
        }
        let handles = super::super::shader::HEAP_HANDLES.with(|h| h.take());
        assert!(!handles.is_empty(), "no heap handle made");
        handles
    }

    /// Negative controls (bug 2): in a pixel shader, BOTH `v_readfirstlane_b32` and
    /// `v_readlane_b32` on a per-lane VGPR (`v0`) must fail closed due to helper-lane divergence,
    /// and `v_readlane_b32` with a non-uniform lane selector must fail closed in compute too.
    #[test]
    fn pixel_shader_readfirstlane_and_readlane_on_per_lane_vgpr_are_not_uniform_joins() {
        // PS control: uniform root constant `s0` inside an outer per-lane skip stays uniform.
        let mut ps_uniform = Vec::new();
        ps_uniform.extend_from_slice(&s_load_dwordx4(12, 4));
        ps_uniform.extend([
            v_cmp_eq_v0(0),
            s_and_saveexec_vcc(20),
            s_cbranch_execz(6),
            0xBF00_0000 | 0x06 << 16 | 128 << 8,
            0xBF80_0000 | 4 << 16 | 2,
        ]);
        ps_uniform.extend_from_slice(&s_load_dwordx4(12, 4));
        ps_uniform.extend_from_slice(&buffer_store_dword(0, 12, 4));
        ps_uniform.push(s_or_exec(20));
        let ctrl = pixel_handles_of(&ps_uniform);
        assert!(all_uniform(&ctrl), "PS uniform root-constant control: {ctrl:?}");

        // PS negative control A: `v_readfirstlane_b32 s16, v0` on per-lane `v0`.
        let mut ps_rf = Vec::new();
        ps_rf.extend_from_slice(&s_load_dwordx4(12, 4));
        ps_rf.extend([
            v_cmp_eq_v0(0),
            s_and_saveexec_vcc(20),
            s_cbranch_execz(7),
            // v_readfirstlane_b32 s16, v0; s_cmp_eq_u32 s16, 0; s_cbranch_scc0 +2
            0x7E00_0000 | 16 << 17 | 0x02 << 9 | u32::from(vgpr(0)),
            0xBF00_0000 | 0x06 << 16 | 128 << 8 | 16,
            0xBF80_0000 | 4 << 16 | 2,
        ]);
        ps_rf.extend_from_slice(&s_load_dwordx4(12, 4));
        ps_rf.extend_from_slice(&buffer_store_dword(0, 12, 4));
        ps_rf.push(s_or_exec(20));
        let rf_handles = pixel_handles_of(&ps_rf);
        assert!(
            rf_handles.iter().any(|&(_, nonuniform)| nonuniform),
            "PS v_readfirstlane_b32 on per-lane VGPR must fail closed: {rf_handles:?}"
        );

        // PS negative control B: `v_readlane_b32 s16, v0, s0` on per-lane `v0` with wave-uniform
        // dynamic lane selector `s0` (lowers to `WaveReadLaneAt` in PS; helper lanes can diverge).
        let mut ps_rl = Vec::new();
        ps_rl.extend_from_slice(&s_load_dwordx4(12, 4));
        ps_rl.extend([
            v_cmp_eq_v0(0),
            s_and_saveexec_vcc(20),
            s_cbranch_execz(8),
        ]);
        ps_rl.extend_from_slice(&vop3(0x360, 16, vgpr(0), sgpr(0), 0));
        ps_rl.extend([
            0xBF00_0000 | 0x06 << 16 | 128 << 8 | 16,
            0xBF80_0000 | 4 << 16 | 2,
        ]);
        ps_rl.extend_from_slice(&s_load_dwordx4(12, 4));
        ps_rl.extend_from_slice(&buffer_store_dword(0, 12, 4));
        ps_rl.push(s_or_exec(20));
        let rl_handles = pixel_handles_of(&ps_rl);
        assert!(
            rl_handles.iter().any(|&(_, nonuniform)| nonuniform),
            "PS v_readlane_b32 on per-lane VGPR must fail closed: {rl_handles:?}"
        );

        // CS negative control C: `v_readlane_b32 s16, v0, s17` with non-uniform escaping `s17`.
        let mut cs_rl_nonuniform = Vec::new();
        cs_rl_nonuniform.extend_from_slice(&s_load_dwordx4(12, 4));
        cs_rl_nonuniform.extend([
            s_mov_b32(17, 128),
            v_cmp_eq_v0(0),
            s_and_saveexec_vcc(20),
            s_cbranch_execz(1),
            s_mov_b32(17, 129),
            s_or_exec(20),
            v_cmp_eq_v0(1),
            s_and_saveexec_vcc(21),
            s_cbranch_execz(8),
        ]);
        cs_rl_nonuniform.extend_from_slice(&vop3(0x360, 16, vgpr(0), sgpr(17), 0));
        cs_rl_nonuniform.extend([
            0xBF00_0000 | 0x06 << 16 | 128 << 8 | 16,
            0xBF80_0000 | 4 << 16 | 2,
        ]);
        cs_rl_nonuniform.extend_from_slice(&s_load_dwordx4(12, 4));
        cs_rl_nonuniform.extend_from_slice(&buffer_store_dword(0, 12, 4));
        cs_rl_nonuniform.push(s_or_exec(21));
        let (handles_4w, widened_4w) = translated(&cs_rl_nonuniform, 128, false, true);
        assert_eq!(widened_4w, 0, "{handles_4w:?}");
        assert!(
            handles_4w.iter().any(|&(_, nonuniform)| nonuniform),
            "CS v_readlane_b32 with non-uniform lane selector must fail closed: {handles_4w:?}"
        );
    }

    /// Negative controls (bug 4): `UniformJoins` must be disabled for wave64-on-wave32,
    /// `LOCAL_WAVES`, and `LANE_PAIRS` forms (matching the `split_join` comment 100%).
    #[test]
    fn wave64_on_wave32_local_waves_and_lane_pairs_disable_uniform_joins() {
        // Wave64 uniform-join body.
        let mut body64 = Vec::new();
        body64.extend_from_slice(&s_load_dwordx4(12, 4));
        body64.extend([
            v_cmp_eq_v0(0),
            s_and_saveexec_vcc64(20),
            s_cbranch_execz(6),
            0xBF00_0000 | 0x06 << 16 | 128 << 8,
            0xBF80_0000 | 4 << 16 | 2,
        ]);
        body64.extend_from_slice(&s_load_dwordx4(12, 4));
        body64.extend_from_slice(&buffer_store_dword(0, 12, 4));
        body64.push(s_or_exec64(20));

        // Control: wave64 on wave64 host keeps the join uniform with 0 widening.
        for threads in [64, 128] {
            let (handles, widened) = translated(&body64, threads, true, false);
            assert_eq!(widened, 0, "w64/w64 {threads}t: {handles:?}");
            assert!(all_uniform(&handles), "w64/w64 {threads}t: {handles:?}");
        }
        // Negative control: wave64 on wave32 host excludes `UniformJoins` -> non-uniform.
        for threads in [64, 128] {
            let (handles, widened) = translated(&body64, threads, true, true);
            assert_eq!(widened, 0, "w64/w32 {threads}t: {handles:?}");
            assert!(
                handles.iter().any(|&(_, nonuniform)| nonuniform),
                "w64/w32 {threads}t must disable UniformJoins: {handles:?}"
            );
        }

        // Wave32 uniform-join body under `with_local_waves` and `with_lane_pairs`.
        let mut body32 = Vec::new();
        body32.extend_from_slice(&s_load_dwordx4(12, 4));
        body32.extend([
            v_cmp_eq_v0(0),
            s_and_saveexec_vcc(20),
            s_cbranch_execz(6),
            0xBF00_0000 | 0x06 << 16 | 128 << 8,
            0xBF80_0000 | 4 << 16 | 2,
        ]);
        body32.extend_from_slice(&s_load_dwordx4(12, 4));
        body32.extend_from_slice(&buffer_store_dword(0, 12, 4));
        body32.push(s_or_exec(20));

        let (local_handles, local_widened) =
            lower::with_local_waves(|| translated(&body32, 32, false, true));
        assert_eq!(local_widened, 0, "local_waves: {local_handles:?}");
        assert!(
            local_handles.iter().any(|&(_, nonuniform)| nonuniform),
            "with_local_waves must disable UniformJoins: {local_handles:?}"
        );

        // Lane-pairs control: wave64 on wave64 host (`wave64 && host_uses_wave32()` is false, so
        // ONLY `LANE_PAIRS` disables `UniformJoins`), with `v_mbcnt_lo` so `wave_size == Some(64)`.
        let mut body64_pairs = vec![0xD765_0005, 193 | 128 << 9];
        body64_pairs.extend_from_slice(&body64);
        let (pair_ctrl_handles, pair_ctrl_widened) = translated(&body64_pairs, 64, true, false);
        assert_eq!(pair_ctrl_widened, 0, "lane_pairs control: {pair_ctrl_handles:?}");
        assert!(all_uniform(&pair_ctrl_handles), "lane_pairs control: {pair_ctrl_handles:?}");

        let (pair_handles, pair_widened) =
            lower::with_lane_pairs(|| translated(&body64_pairs, 64, true, false));
        assert_eq!(pair_widened, 0, "lane_pairs: {pair_handles:?}");
        assert!(
            pair_handles.iter().any(|&(_, nonuniform)| nonuniform),
            "with_lane_pairs must disable UniformJoins: {pair_handles:?}"
        );
    }

    /// Negative controls: a barrier inside a per-lane skip in multi-wave compute and a
    /// waterfall-loop descriptor load inside a per-lane/uniform region must stay non-uniform.
    #[test]
    fn barrier_and_waterfall_inside_per_lane_region_are_not_uniform_joins() {
        // Barrier negative control: outer per-lane skip + inner per-lane skip holding `s_barrier`
        // + descriptor load in 128-thread (4-wave) compute.
        let mut barrier_body = Vec::new();
        barrier_body.extend_from_slice(&s_load_dwordx4(12, 4));
        barrier_body.extend([
            v_cmp_eq_v0(0),
            s_and_saveexec_vcc(20),
            s_cbranch_execz(9),
            v_cmp_eq_v0(1),
            s_and_saveexec_vcc(21),
            s_cbranch_execz(3),
        ]);
        barrier_body.extend_from_slice(&s_load_dwordx4(12, 4));
        barrier_body.extend([S_BARRIER, s_or_exec(21)]);
        barrier_body.extend_from_slice(&buffer_store_dword(0, 12, 4));
        barrier_body.push(s_or_exec(20));
        for host_wave32 in [true, false] {
            let (handles, widened) = translated(&barrier_body, 128, false, host_wave32);
            assert_eq!(widened, 0, "barrier host32={host_wave32}: {handles:?}");
            assert!(
                handles.iter().any(|&(_, nonuniform)| nonuniform),
                "barrier host32={host_wave32} must stay non-uniform: {handles:?}"
            );
        }

        // Waterfall negative control: outer per-lane skip + inner uniform branch whose arm
        // runs a single-block waterfall loop (`v_readfirstlane_b32`, `v_cmp_eq_u32`,
        // `s_and_saveexec_b32`, `s_load_dwordx4`, `buffer_store_dword`, `s_xor_b32`,
        // `s_cbranch_execnz`) indexing the table per lane (`v5 = v0 << 5`).
        let mut wf_body = Vec::new();
        wf_body.extend([
            // v5 = v0 << 5 (v_lshlrev_b32 v5, 5, v0)
            0x1A << 25 | 5 << 17 | (128 + 5),
            v_cmp_eq_v0(0),
            s_and_saveexec_vcc(20),
            s_cbranch_execz(14),
            // s_cmp_eq_u32 s0, 0; s_cbranch_scc0 +11
            0xBF00_0000 | 0x06 << 16 | 128 << 8,
            0xBF80_0000 | 4 << 16 | 11,
            // s_mov_b32 s22, exec_lo
            s_mov_b32(22, EXEC_LO as u8),
            // waterfall loop block (9 dwords):
            // 0: v_readfirstlane_b32 s17, v5
            0x7E00_0000 | 17 << 17 | 0x02 << 9 | u32::from(vgpr(5)),
            // 1: v_cmp_eq_u32 vcc_lo, s17, v5
            0x7C00_0000 | 0xC2 << 17 | 5 << 9 | 17,
            // 2: s_and_saveexec_b32 s23, vcc_lo
            s_and_saveexec_vcc(23),
        ]);
        // 3..5: s_load_dwordx4 s[12:15], s[4:5], s17
        wf_body.extend_from_slice(&s_load_dwordx4_at(12, 4, 17));
        // 5..7: buffer_store_dword v0, 0, s[12:15], 0 offset:4
        wf_body.extend_from_slice(&buffer_store_dword(0, 12, 4));
        wf_body.extend([
            // 7: s_xor_b32 exec_lo, exec_lo, s23
            0x8000_0000 | 0x12 << 23 | EXEC_LO << 16 | 23 << 8 | EXEC_LO,
            // 8: s_cbranch_execnz -9 (back to v_readfirstlane_b32)
            0xBF80_0000 | 9 << 16 | ((-9i16) as u16 as u32),
            // restore exec_lo from s22
            s_mov_b32(EXEC_LO as u8, 22),
            // close outer skip
            s_or_exec(20),
        ]);

        // Verify `resource::track` actually recognized the waterfall load in this shader.
        let mut wf_words = vec![s_mov_b32(5, 0x80)];
        wf_words.extend_from_slice(&s_load_dwordx4(8, 4));
        for i in 0..4u8 {
            wf_words.push(vop1(0x001, i + 1, sgpr(i)));
        }
        wf_words.extend_from_slice(&wf_body);
        wf_words.extend_from_slice(&buffer_store_dword(0, 8, 0));
        wf_words.push(S_ENDPGM);
        let wf_code: Vec<u8> = wf_words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let wf_p = ir::build(&wf_code, false, 8).expect("ir::build");
        let wf_st = structure::structure(&wf_p).expect("structure");
        let wf_layout = vec![
            RootParam { root: RootType::Constants, table_offset_dwords: 0, sgprs: 4, base_register: 0, user_data: 0, slot: 0 },
            RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 4, slot: 1 },
        ];
        let wf_res = resource::track(&wf_p, &wf_layout, HwStage::Cs, Some(&wf_st)).expect("resource::track");
        assert!(
            !wf_res.waterfall.loads.is_empty(),
            "test setup: expected a proved waterfall load"
        );

        for threads in [32, 128] {
            let (handles, widened) = translated(&wf_body, threads, false, true);
            assert_eq!(widened, 0, "waterfall {threads}t: {handles:?}");
            assert!(
                handles.iter().any(|&(_, nonuniform)| nonuniform),
                "waterfall {threads}t must emit a non-uniform handle: {handles:?}"
            );
        }
    }

    /// Negative control (bug 5): an internal cycle inside one arm of a dominator hammock that
    /// does NOT touch `dom` or `join` violates the acyclic-hammock invariant and must fail closed.
    #[test]
    fn internal_hammock_loop_cycle_not_touching_dom_or_join_is_not_uniform() {
        let build_body = |with_internal_cycle: bool| {
            let mut body = Vec::new();
            body.extend_from_slice(&s_load_dwordx4(12, 4));
            body.extend([
                v_cmp_eq_v0(0),
                s_and_saveexec_vcc(20),
                s_cbranch_execz(10),
                // dom: s_cmp_eq_u32 s0, 0; s_cbranch_scc0 +6 (to join)
                0xBF00_0000 | 0x06 << 16 | 128 << 8,
                0xBF80_0000 | 4 << 16 | 6,
                // arm entry (separate from dom so the internal loop touches neither dom nor join):
                // s_mov_b32 s16, 1
                s_mov_b32(16, 129),
                // internal loop L (3 dwords): s_sub_u32 s16, s16, 1; s_cmp_lg_u32 s16, 0; s_cbranch_scc1 -3
                0x8000_0000 | 0x01 << 23 | 16 << 16 | 129 << 8 | 16,
                0xBF00_0000 | 0x07 << 16 | 128 << 8 | 16,
                if with_internal_cycle {
                    // s_cbranch_scc1 -3 (back to s_sub_u32, not touching dom or join)
                    0xBF80_0000 | 5 << 16 | ((-3i16) as u16 as u32)
                } else {
                    // s_nop 0 (acyclic control)
                    0xBF80_0000
                },
                // post-loop load before join (2 dwords):
            ]);
            body.extend_from_slice(&s_load_dwordx4(12, 4));
            // join:
            body.extend_from_slice(&buffer_store_dword(0, 12, 4));
            body.push(s_or_exec(20));
            body
        };

        // Acyclic control: stays uniform with 0 widening on both 32 and 128 threads.
        let acyclic = build_body(false);
        for threads in [32, 128] {
            let (handles, widened) = translated(&acyclic, threads, false, true);
            assert_eq!(widened, 0, "acyclic control {threads}t: {handles:?}");
            assert!(all_uniform(&handles), "acyclic control {threads}t: {handles:?}");
        }

        // Internal cycle: must be rejected by strict 3-color DFS acyclicity check!
        let cyclic = build_body(true);
        let (handles_4w, widened_4w) = translated(&cyclic, 128, false, true);
        assert_eq!(widened_4w, 0, "cyclic 128t: {handles_4w:?}");
        assert!(
            handles_4w.iter().any(|&(_, nonuniform)| nonuniform),
            "cyclic hammock (not touching dom/join) must fail closed on 128t: {handles_4w:?}"
        );
        let (handles_1w, widened_1w) = translated(&cyclic, 32, false, true);
        assert!(
            widened_1w >= 1,
            "cyclic hammock (not touching dom/join) must widen on 32t instead of being proved uniform: {handles_1w:?}"
        );
    }

    /// Negative control (bug 6): a genuine `Stop::Fail` after a deferred split-join must be
    /// preserved with its real error and non-zero byte offset, NEVER rewritten to `LANE_MASK`
    /// at offset `0`.
    #[test]
    fn genuine_stop_fail_after_deferred_split_join_is_not_rewritten_to_lane_mask() {
        // Construct a 1-wave (32-thread) CS where:
        // 1. `per_lane_skip()` + `buffer_store_dword` triggers `split_join` (`split_join_needed = true`).
        // 2. A subsequent effect instruction reads an unsupported hardware SGPR (`s108` / `ttmp0`
        //    -> `v2` -> `buffer_store_dword`), triggering a genuine `Stop::Fail` at
        //    `expected_offset > 0` with `what == "a hardware SGPR input"`.
        let mut words = vec![s_mov_b32(5, 0x80)];
        words.extend_from_slice(&s_load_dwordx4(8, 4));
        words.extend_from_slice(&per_lane_skip());
        words.extend_from_slice(&buffer_store_dword(0, 8, 4));
        words.push(vop1(0x001, 2, sgpr(108)));
        let expected_offset = words.len() * 4;
        words.extend_from_slice(&buffer_store_dword(2, 8, 8));
        words.push(S_ENDPGM);

        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 8,
            layout: vec![
                RootParam { root: RootType::Constants, table_offset_dwords: 0, sgprs: 4, base_register: 0, user_data: 0, slot: 0 },
                RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 4, slot: 1 },
            ],
            used: vec![UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 4,
                slot: 1,
            }],
            io: StageIo::Cs(ComputeIo { rsrc2: 5 << 1, threads: [32, 1, 1] }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
        let io = io::raise(&p, &native).expect("io::raise");
        let c = crate::dxbc::Container { digest: [0; 16], version: (0, 0), size: 0, parts: Vec::new(), raw: &[] };

        // Direct `lower::lower` check:
        lower::take_needs();
        let lower_err = lower::lower(&lower::Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh_stride: 0,
        })
        .err()
        .expect("expected genuine failure from lower::lower");
        assert!(
            !lower::take_needs().is_empty(),
            "test setup: split_join must have recorded needs before the genuine failure"
        );
        match lower_err {
            crate::ShaderError::Unsupported { offset, what } => {
                assert_eq!(offset, expected_offset, "real failure offset must not be zeroed");
                assert_ne!(what, lower::LANE_MASK, "real Stop::Fail must not be rewritten to LANE_MASK");
                assert_eq!(what, "a hardware SGPR input");
            }
            other => panic!("unexpected error variant: {other:?}"),
        }

        // End-to-end `emit` check:
        let emit_err = super::super::emit(&c, &native, &p, &st, &io, &res)
            .expect_err("expected genuine failure from emit");
        match emit_err {
            crate::ShaderError::Unsupported { offset, what } => {
                assert_eq!(offset, expected_offset, "emit must preserve real failure offset");
                assert_ne!(what, lower::LANE_MASK, "emit must not rewrite Stop::Fail to LANE_MASK");
                assert_eq!(what, "a hardware SGPR input");
            }
            other => panic!("unexpected error variant: {other:?}"),
        }
    }

    /// GPU + WARP output-equivalence test: a compute shader with an outer per-lane skip
    /// (`v0 < 16`) and two inner wave-uniform scalar descriptor joins (`s0 == 0` -> View B,
    /// `s0 == 1` -> stays View A) produces bit-for-bit identical output across:
    /// 1. `UniformJoins` fast-path (`widened == 0`, uniform handles)
    /// 2. Widened fallback (`TEST_DISABLE_UNIFORM_JOINS = true`, `widened >= 1`, uniform handles)
    /// 3. Split-joins non-uniform fallback (`TEST_DISABLE_UNIFORM_JOINS = true` + `with_split_joins`)
    ///
    /// Runs on both hardware D3D12 and WARP, checking exact expected View A / View B contents.
    #[test]
    fn uniform_join_matches_widened_fallback_bit_for_bit_on_gpu_and_warp() {
        if larp_core::agility::tests_lack_shader_model_6_6() {
            return;
        }
        let gbv = std::env::var_os("LARP_TEST_GBV").is_some();
        let body = [
            // Copy initial View A descriptor s[8:11] -> s[12:15] (by loading View A into s[12:15])
            // and prepare table offset s13 = 32 (View B).
            s_mov_b32(13, 128 + 32),
            // v1 = (v0 + 1) * 4 (byte offset for lane v0)
            0x1A << 25 | 1 << 17 | (128 + 2),          // v_lshlrev_b32 v1, 2, v0
            0x25 << 25 | 1 << 17 | 1 << 9 | (128 + 4), // v_add_nc_u32 v1, 4, v1
            // Outer per-lane skip: only lanes 0..15 enter (`v_cmp_gt_u32 vcc_lo, 16, v0`).
            0x7C00_0000 | 0xC4 << 17 | (128 + 16),
            s_and_saveexec_vcc(20),
            s_cbranch_execz(17),
            // First inner uniform scalar branch: `s0 == 0` is true (root constant 0 is 0),
            // so fallthrough loads View B (offset 32) into s[8:11].
            0xBF00_0000 | 0x06 << 16 | 128 << 8, // s_cmp_eq_u32 s0, 0
            0xBF80_0000 | 4 << 16 | 2,           // s_cbranch_scc0 +2
            s_load_dwordx4_at(8, 4, 13)[0],      // s_load_dwordx4 s[8:11], s[4:5], s13 (View B)
            s_load_dwordx4_at(8, 4, 13)[1],
            // v2 = v0 + 17; store v2 through joined s[8:11] (View B) at byte `v1`
            0x25 << 25 | 2 << 17 | (128 + 17), // v_add_nc_u32 v2, 17, v0
            0x38 << 26 | 0x1C << 18 | 1 << 12, // buffer_store_dword v2, v1, s[8:11], 0 offen
            0x80 << 24 | (8 >> 2) << 16 | 2 << 8 | 1,
            // Reload View A into s[8:11] for the second uniform join test.
            s_load_dwordx4(8, 4)[0],
            s_load_dwordx4(8, 4)[1],
            // Second inner uniform scalar branch: `s0 == 1` is false, so branch skips loading
            // View B and keeps View A.
            0xBF00_0000 | 0x06 << 16 | 129 << 8, // s_cmp_eq_u32 s0, 1
            0xBF80_0000 | 4 << 16 | 2,           // s_cbranch_scc0 +2
            s_load_dwordx4_at(8, 4, 13)[0],      // skipped
            s_load_dwordx4_at(8, 4, 13)[1],
            // v3 = v0 + 49; store v3 through joined s[8:11] (View A) at byte `v1`
            0x25 << 25 | 3 << 17 | (128 + 49), // v_add_nc_u32 v3, 49, v0
            0x38 << 26 | 0x1C << 18 | 1 << 12, // buffer_store_dword v3, v1, s[8:11], 0 offen
            0x80 << 24 | (8 >> 2) << 16 | 3 << 8 | 1,
            // Rejoin outer per-lane skip.
            s_or_exec(20),
        ];

        // 1. Uniform-join path (`widened == 0`, uniform handles).
        super::super::shader::HEAP_HANDLES.with(|h| h.borrow_mut().clear());
        super::super::WIDENED.set(0);
        let uniform_shader = build_two_view_cs(&body);
        let uniform_handles = super::super::shader::HEAP_HANDLES.with(|h| h.take());
        assert_eq!(super::super::WIDENED.get(), 0, "uniform-join path must not widen");
        assert!(all_uniform(&uniform_handles), "uniform-join handles: {uniform_handles:?}");

        // 2. Widened-fallback path (`UniformJoins` disabled -> widens outer skip).
        // 3. Split-joins non-uniform fallback path (`UniformJoins` disabled + `with_split_joins`).
        // Restore `TEST_DISABLE_UNIFORM_JOINS` via a `Drop` guard so panics cannot leak it.
        let (widened_shader, widened_handles, widened_count, split_shader, split_handles, split_widened) = {
            struct DisableUniformJoinsGuard(bool);
            impl Drop for DisableUniformJoinsGuard {
                fn drop(&mut self) {
                    lower::TEST_DISABLE_UNIFORM_JOINS.set(self.0);
                }
            }
            let _guard = DisableUniformJoinsGuard(lower::TEST_DISABLE_UNIFORM_JOINS.replace(true));
            super::super::shader::HEAP_HANDLES.with(|h| h.borrow_mut().clear());
            super::super::WIDENED.set(0);
            let widened_shader = build_two_view_cs(&body);
            let widened_handles = super::super::shader::HEAP_HANDLES.with(|h| h.take());
            let widened_count = super::super::WIDENED.get();

            super::super::shader::HEAP_HANDLES.with(|h| h.borrow_mut().clear());
            super::super::WIDENED.set(0);
            let split_shader = lower::with_split_joins(|| build_two_view_cs(&body));
            let split_handles = super::super::shader::HEAP_HANDLES.with(|h| h.take());
            let split_widened = super::super::WIDENED.get();
            (widened_shader, widened_handles, widened_count, split_shader, split_handles, split_widened)
        };

        assert!(widened_count >= 1, "widened fallback must widen: {widened_handles:?}");
        assert!(all_uniform(&widened_handles), "widened fallback handles: {widened_handles:?}");
        assert_eq!(split_widened, 0, "split-joins fallback must not widen");
        assert!(
            split_handles.iter().any(|&(_, nonuniform)| nonuniform),
            "split-joins fallback must emit non-uniform handles: {split_handles:?}"
        );

        let mut expected = vec![0u32; 128];
        for lane in 0..16u32 {
            expected[(lane + 1) as usize] = lane + 49; // View A
            expected[(64 + lane + 1) as usize] = lane + 17; // View B
        }

        let mut wrong = Vec::new();
        let mut ran = Vec::new();
        let mut skipped = Vec::new();
        for (backend, warp) in [("hardware", false), ("WARP", true)] {
            let _one = super::super::host::GPU_TEST_LOCK
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let host = match checked_device(warp) {
                Ok(host) => host,
                Err(e) => {
                    eprintln!("{backend}: no device: {e}");
                    skipped.push(format!("{backend}: no device: {e}"));
                    continue;
                }
            };
            clear_debug_messages(&host);
            let uniform_out = match run_two_views(&host, &uniform_shader) {
                Ok(out) => out,
                Err(e) => {
                    eprintln!("{backend}: uniform_shader failed/refused: {e}");
                    skipped.push(format!("{backend}: uniform: {e}"));
                    continue;
                }
            };
            let widened_out = match run_two_views(&host, &widened_shader) {
                Ok(out) => out,
                Err(e) => {
                    // WARP may refuse WaveSize(32) required by widened_shader; still verify
                    // uniform_shader vs expected and split_shader on WARP!
                    eprintln!("{backend}: widened_shader refused (e.g. wave size on WARP): {e}");
                    let split_out = run_two_views(&host, &split_shader)
                        .unwrap_or_else(|se| panic!("{backend}: split_shader failed: {se}"));
                    if uniform_out != expected {
                        wrong.push(format!("{backend}: uniform_out != expected"));
                    }
                    if uniform_out != split_out {
                        wrong.push(format!("{backend}: uniform_out != split_out"));
                    }
                    ran.push(backend);
                    continue;
                }
            };
            let split_out = run_two_views(&host, &split_shader)
                .unwrap_or_else(|e| panic!("{backend}: split_shader failed: {e}"));
            let messages = match debug_messages(&host) {
                Ok(messages) => messages,
                Err(e) if gbv => panic!("{backend}: LARP_TEST_GBV: {e}"),
                Err(_) => Vec::new(),
            };
            for (severity, m) in messages {
                eprintln!("{backend} debug layer ({severity}): {m}");
                if gbv && severity <= 2 {
                    wrong.push(format!("{backend}: debug layer message of severity {severity}: {m}"));
                }
            }
            ran.push(backend);
            if uniform_out != expected {
                wrong.push(format!("{backend}: uniform_out != expected"));
            }
            if uniform_out != widened_out {
                wrong.push(format!("{backend}: uniform_out != widened_out"));
            }
            if uniform_out != split_out {
                wrong.push(format!("{backend}: uniform_out != split_out"));
            }
        }
        assert!(
            !ran.is_empty(),
            "expected at least one GPU/WARP backend to execute ({})",
            skipped.join("; ")
        );
        if gbv {
            assert!(
                ran.contains(&"hardware"),
                "LARP_TEST_GBV: hardware backend did not run ({})",
                skipped.join("; ")
            );
        }
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }

    /// Regression test (Critical #1): a hammock with a side-exit cycle `B -> y -> dom`
    /// (`y ∉ masks`, `y != join`) must be rejected by `hammock_is_uniform` even when every
    /// branch inside `masks` is uniform, `masks` itself is acyclic, and `join` cannot reach `dom`.
    #[test]
    fn hammock_side_exit_cycle_back_to_dom_is_not_uniform() {
        let build_body = |side_exit_loops_to_dom: bool| {
            let mut body = Vec::new();
            body.extend_from_slice(&s_load_dwordx4(12, 4));
            body.extend([
                v_cmp_eq_v0(0),
                s_and_saveexec_vcc(20),
                // Outer skip jumps over indices 0..11 to `s_or_exec(20)` at 11.
                s_cbranch_execz(11),
                // 0 (dom): s_cmp_eq_u32 s0, 0
                0xBF00_0000 | 0x06 << 16 | 128 << 8,
                // 1: s_cbranch_scc0 +7 (-> join at 9)
                0xBF80_0000 | 4 << 16 | 7,
                // 2 (B): s_cmp_eq_u32 s1, 0
                0xBF00_0000 | 0x06 << 16 | 128 << 8 | 1,
                // 3: s_cbranch_scc0 +3 (-> side-exit y at 7)
                0xBF80_0000 | 4 << 16 | 3,
            ]);
            // 4..6 (B2): s_load_dwordx4 s[12:15], s[4:5], 0
            body.extend_from_slice(&s_load_dwordx4(12, 4));
            body.extend([
                // 6: s_branch +2 (-> join at 9)
                0xBF80_0000 | 2 << 16 | 2,
                // 7 (y): s_nop 0
                0xBF80_0000,
                // 8: s_branch -9 (back to dom at 0) OR s_branch +2 (forward to s_or_exec at 11)
                if side_exit_loops_to_dom {
                    0xBF80_0000 | 2 << 16 | ((-9i16) as u16 as u32)
                } else {
                    0xBF80_0000 | 2 << 16 | 2
                },
            ]);
            // 9..11 (join): buffer_store_dword v0, 0, s[12:15], 0 offset:4
            body.extend_from_slice(&buffer_store_dword(0, 12, 4));
            // 11: s_or_exec(20)
            body.push(s_or_exec(20));
            body
        };

        // Positive control: forward side exit `B -> y -> after_join` stays uniform with 0 widening.
        let acyclic = build_body(false);
        for threads in [32, 128] {
            let (handles, widened) = translated(&acyclic, threads, false, true);
            assert_eq!(widened, 0, "acyclic side-exit {threads}t: {handles:?}");
            assert!(all_uniform(&handles), "acyclic side-exit {threads}t: {handles:?}");
        }

        // Negative control: side-exit cycle `B -> y -> dom` must fail closed.
        let cyclic = build_body(true);
        let (handles_4w, widened_4w) = translated(&cyclic, 128, false, true);
        assert_eq!(widened_4w, 0, "side-exit cycle 128t: {handles_4w:?}");
        assert!(
            handles_4w.iter().any(|&(_, nonuniform)| nonuniform),
            "side-exit cycle B -> y -> dom must fail closed on 128t: {handles_4w:?}"
        );
        let (handles_1w, widened_1w) = translated(&cyclic, 32, false, true);
        assert!(
            widened_1w >= 1,
            "side-exit cycle B -> y -> dom must widen on 32t: {handles_1w:?}"
        );
    }

    /// Regression test (High #2): in a pixel shader, copying a non-uniform SGPR (from a rejected
    /// `v_readfirstlane_b32` or a lane-mask `s_bcnt1_i32_b32`) into a VGPR via `v_mov_b32 v2, s16`
    /// and reading it back via `v_readfirstlane_b32 s17, v2` must NOT bypass `ps_src0_is_uniform`
    /// and enter `wave_uniform`, while copying a genuine uniform SGPR (`s0`) stays uniform.
    #[test]
    fn pixel_shader_nonuniform_sgpr_copied_through_vgpr_is_not_uniform() {
        // Positive control: uniform root constant `s0` -> `v_mov_b32 v2, s0` -> `v_readfirstlane_b32 s17, v2`.
        let mut ps_uniform = Vec::new();
        ps_uniform.extend_from_slice(&s_load_dwordx4(12, 4));
        ps_uniform.extend([
            v_cmp_eq_v0(0),
            s_and_saveexec_vcc(20),
            s_cbranch_execz(8),
            vop1(0x001, 2, sgpr(0)),
            0x7E00_0000 | 17 << 17 | 0x02 << 9 | u32::from(vgpr(2)),
            0xBF00_0000 | 0x06 << 16 | 128 << 8 | 17,
            0xBF80_0000 | 4 << 16 | 2,
        ]);
        ps_uniform.extend_from_slice(&s_load_dwordx4(12, 4));
        ps_uniform.extend_from_slice(&buffer_store_dword(0, 12, 4));
        ps_uniform.push(s_or_exec(20));
        let ctrl = pixel_handles_of(&ps_uniform);
        assert!(all_uniform(&ctrl), "PS uniform s0 -> v2 -> s17 control: {ctrl:?}");

        // Negative control A: rejected `v_readfirstlane_b32 s16, v0` -> `v_mov_b32 v2, s16` -> `v_readfirstlane_b32 s17, v2`.
        let mut ps_rf_bounce = Vec::new();
        ps_rf_bounce.extend_from_slice(&s_load_dwordx4(12, 4));
        ps_rf_bounce.extend([
            v_cmp_eq_v0(0),
            s_and_saveexec_vcc(20),
            s_cbranch_execz(9),
            0x7E00_0000 | 16 << 17 | 0x02 << 9 | u32::from(vgpr(0)),
            vop1(0x001, 2, sgpr(16)),
            0x7E00_0000 | 17 << 17 | 0x02 << 9 | u32::from(vgpr(2)),
            0xBF00_0000 | 0x06 << 16 | 128 << 8 | 17,
            0xBF80_0000 | 4 << 16 | 2,
        ]);
        ps_rf_bounce.extend_from_slice(&s_load_dwordx4(12, 4));
        ps_rf_bounce.extend_from_slice(&buffer_store_dword(0, 12, 4));
        ps_rf_bounce.push(s_or_exec(20));
        let rf_handles = pixel_handles_of(&ps_rf_bounce);
        assert!(
            rf_handles.iter().any(|&(_, nonuniform)| nonuniform),
            "PS rejected v_readfirstlane -> v_mov -> v_readfirstlane must fail closed: {rf_handles:?}"
        );

        // Negative control B: lane-mask `s_bcnt1_i32_b32 s16, vcc_lo` -> `v_mov_b32 v2, s16` -> `v_readfirstlane_b32 s17, v2`.
        let mut ps_bcnt_bounce = Vec::new();
        ps_bcnt_bounce.extend_from_slice(&s_load_dwordx4(12, 4));
        ps_bcnt_bounce.extend([
            v_cmp_eq_v0(0),
            s_and_saveexec_vcc(20),
            s_cbranch_execz(10),
            v_cmp_eq_v0(0),
            0xBE80_0000 | 16 << 16 | 0x0F << 8 | VCC_LO,
            vop1(0x001, 2, sgpr(16)),
            0x7E00_0000 | 17 << 17 | 0x02 << 9 | u32::from(vgpr(2)),
            0xBF00_0000 | 0x06 << 16 | 128 << 8 | 17,
            0xBF80_0000 | 4 << 16 | 2,
        ]);
        ps_bcnt_bounce.extend_from_slice(&s_load_dwordx4(12, 4));
        ps_bcnt_bounce.extend_from_slice(&buffer_store_dword(0, 12, 4));
        ps_bcnt_bounce.push(s_or_exec(20));
        let bcnt_handles = pixel_handles_of(&ps_bcnt_bounce);
        assert!(
            bcnt_handles.iter().any(|&(_, nonuniform)| nonuniform),
            "PS s_bcnt1(vcc_lo) -> v_mov -> v_readfirstlane must fail closed: {bcnt_handles:?}"
        );
    }

    /// Regression test (High #3): an escaping per-lane scalar (`s16`) driving a whole-wave
    /// `s_cbranch_scc0` around `s_mov_b32 s17, 1` must NOT let `s17_phi` enter `wave_uniform`
    /// even though both incoming values are constants and `all_lane_blocks` marks both
    /// predecessors `whole`.
    #[test]
    fn escaping_per_lane_scalar_branch_does_not_poison_whole_wave_scalar_phi() {
        let build_body = |use_escaping_scalar: bool| {
            let mut body = Vec::new();
            body.extend_from_slice(&s_load_dwordx4(12, 4));
            body.extend([
                s_mov_b32(16, 128),
                v_cmp_eq_v0(0),
                s_and_saveexec_vcc(20),
                s_cbranch_execz(1),
                s_mov_b32(16, 129),
                s_or_exec(20),
                s_mov_b32(17, 128),
                0xBF00_0000 | 0x06 << 16 | 128 << 8 | if use_escaping_scalar { 16 } else { 0 },
                0xBF80_0000 | 4 << 16 | 1,
                s_mov_b32(17, 129),
                v_cmp_eq_v0(1),
                s_and_saveexec_vcc(21),
                s_cbranch_execz(6),
                0xBF00_0000 | 0x06 << 16 | 128 << 8 | 17,
                0xBF80_0000 | 4 << 16 | 2,
            ]);
            body.extend_from_slice(&s_load_dwordx4(12, 4));
            body.extend_from_slice(&buffer_store_dword(0, 12, 4));
            body.push(s_or_exec(21));
            body
        };

        // Positive control: uniform `s0` driving `s_cbranch_scc0` around `s_mov_b32 s17, 1`.
        let uniform = build_body(false);
        for threads in [32, 128] {
            let (handles, widened) = translated(&uniform, threads, false, true);
            assert_eq!(widened, 0, "uniform scalar phi {threads}t: {handles:?}");
            assert!(all_uniform(&handles), "uniform scalar phi {threads}t: {handles:?}");
        }

        // Negative control: escaping per-lane `s16` driving `s_cbranch_scc0` around `s_mov_b32 s17, 1`.
        let poisoned = build_body(true);
        let (handles_4w, widened_4w) = translated(&poisoned, 128, false, true);
        assert_eq!(widened_4w, 0, "poisoned scalar phi 128t: {handles_4w:?}");
        assert!(
            handles_4w.iter().any(|&(_, nonuniform)| nonuniform),
            "escaping per-lane s16 branch must not put s17_phi into wave_uniform on 128t: {handles_4w:?}"
        );
        let (handles_1w, widened_1w) = translated(&poisoned, 32, false, true);
        assert!(
            widened_1w >= 1,
            "escaping per-lane s16 branch must widen on 32t: {handles_1w:?}"
        );
    }

    /// Regression test (Medium #4, end-to-end): a standalone `Source::Select { scc, .. }` inside
    /// a per-lane skip (`!whole[at_block]`) with a non-uniform `scc` must emit a non-uniform
    /// handle, while the same `Source::Select` with a uniform `scc` stays uniform. (Nested
    /// `Source::Select` inside `Source::Phi` is also tested directly on `Lower::joined_alike_at`
    /// in `lower::tests::source_select_with_nonuniform_scc_inside_phi_is_rejected_by_joined_alike_at`.)
    #[test]
    fn source_select_with_nonuniform_scc_inside_per_lane_skip_is_nonuniform() {
        const fn s_cselect_b64(sdst: u8, src0: u8, src1: u8) -> u32 {
            0x8000_0000 | 0x0B << 23 | (sdst as u32) << 16 | (src1 as u32) << 8 | src0 as u32
        }
        let build_body = |nonuniform_scc: bool| {
            let mut body = Vec::new();
            body.push(s_mov_b32(23, 128 + 32));
            body.extend_from_slice(&s_load_dwordx4(12, 4));
            body.extend_from_slice(&s_load_dwordx4_at(16, 4, 23));
            body.extend([
                s_mov_b32(22, 128),
                v_cmp_eq_v0(0),
                s_and_saveexec_vcc(20),
                s_cbranch_execz(1),
                s_mov_b32(22, 129),
                s_or_exec(20),
                v_cmp_eq_v0(1),
                s_and_saveexec_vcc(21),
                s_cbranch_execz(5),
                // Select condition inside per-lane skip (`!whole[at_block]`): non-uniform `s22` vs uniform `s1`.
                0xBF00_0000 | 0x06 << 16 | 128 << 8 | if nonuniform_scc { 22 } else { 1 },
                s_cselect_b64(12, 16, 12),
                s_cselect_b64(14, 18, 14),
            ]);
            body.extend_from_slice(&buffer_store_dword(0, 12, 4));
            body.push(s_or_exec(21));
            body
        };

        // Both descriptor loads are read as operands of `s_cselect_b64`, so `size_view_handle`
        // emits two non-uniform size-query handles regardless; the `Source::Select` store handle
        // itself is uniform for `s1` (2 uniform handles total) and non-uniform for `s22` (1 total).
        let uniform = build_body(false);
        let nonuniform = build_body(true);
        for threads in [32, 128] {
            let (u_handles, u_widened) = translated(&uniform, threads, false, true);
            assert_eq!(u_widened, 0, "uniform standalone select {threads}t: {u_handles:?}");
            let (nu_handles, nu_widened) = translated(&nonuniform, threads, false, true);
            assert_eq!(nu_widened, 0, "nonuniform standalone select {threads}t: {nu_handles:?}");
            let u_uniform_count = u_handles.iter().filter(|&&(_, nu)| !nu).count();
            let nu_uniform_count = nu_handles.iter().filter(|&&(_, nu)| !nu).count();
            assert_eq!(
                u_uniform_count, 2,
                "uniform standalone Source::Select must emit a uniform store handle on {threads}t: {u_handles:?}"
            );
            assert_eq!(
                nu_uniform_count, 1,
                "non-uniform standalone Source::Select must emit a non-uniform store handle on {threads}t: {nu_handles:?}"
            );
        }
    }

    /// Regression test (Medium #5): `SMEM` loads with `cache.glc`, loads targeting writable
    /// `MEMORY` UAVs (`Address::param == MEMORY`), and `s_buffer_load_*` reading a `ResourceType::Uav`
    /// must be excluded from `wave_uniform`, while non-`glc` read-only `CODE` and `ResourceType::Srv`
    /// `SMEM` loads remain uniform.
    #[test]
    fn smem_glc_memory_and_uav_loads_are_excluded_from_wave_uniform() {
        const fn s_getpc_b64(sdst: u8) -> u32 {
            0xBE80_0000 | (sdst as u32) << 16 | 0x1F << 8
        }
        const fn s_load_dword(dst: u8, base: u8, glc: bool) -> [u32; 2] {
            [
                0x3D << 26 | (glc as u32) << 16 | (dst as u32) << 6 | (base as u32 >> 1),
                125 << 25,
            ]
        }
        const fn s_buffer_load_dword(dst: u8, base: u8, glc: bool) -> [u32; 2] {
            [
                0x3D << 26
                    | 0x08 << 18
                    | (glc as u32) << 16
                    | (dst as u32) << 6
                    | (base as u32 >> 1),
                125 << 25,
            ]
        }

        let wrap_branch_on_s16 = |load_s16: &[u32]| {
            let mut body = Vec::new();
            body.extend_from_slice(&s_load_dwordx4(12, 4));
            body.extend_from_slice(load_s16);
            body.extend([
                v_cmp_eq_v0(0),
                s_and_saveexec_vcc(20),
                s_cbranch_execz(6),
                0xBF00_0000 | 0x06 << 16 | 128 << 8 | 16,
                0xBF80_0000 | 4 << 16 | 2,
            ]);
            body.extend_from_slice(&s_load_dwordx4(12, 4));
            body.extend_from_slice(&buffer_store_dword(0, 12, 4));
            body.push(s_or_exec(20));
            body
        };

        // 1. Read-only CODE `s_load_dword` without `glc` (positive control) vs with `glc` (rejected).
        let mut code_no_glc = vec![s_getpc_b64(24)];
        code_no_glc.extend_from_slice(&s_load_dword(16, 24, false));
        let body_code_ok = wrap_branch_on_s16(&code_no_glc);
        for threads in [32, 128] {
            let (handles, widened) = translated(&body_code_ok, threads, false, true);
            assert_eq!(widened, 0, "CODE s_load_dword no-glc {threads}t: {handles:?}");
            assert!(all_uniform(&handles), "CODE s_load_dword no-glc {threads}t: {handles:?}");
        }

        let mut code_glc = vec![s_getpc_b64(24)];
        code_glc.extend_from_slice(&s_load_dword(16, 24, true));
        let body_code_glc = wrap_branch_on_s16(&code_glc);
        let (glc_4w, glc_w4) = translated(&body_code_glc, 128, false, true);
        assert_eq!(glc_w4, 0, "CODE s_load_dword glc 128t: {glc_4w:?}");
        assert!(
            glc_4w.iter().any(|&(_, nu)| nu),
            "SMEM cache.glc must be excluded from wave_uniform on 128t: {glc_4w:?}"
        );
        let (glc_1w, glc_w1) = translated(&body_code_glc, 32, false, true);
        assert!(glc_w1 >= 1, "SMEM cache.glc must widen on 32t: {glc_1w:?}");

        // 2. Writable MEMORY UAV `s_load_dword s16, s[0:1], 0` (`s[0:1]` are root constants -> `MEMORY`).
        let body_memory = wrap_branch_on_s16(&s_load_dword(16, 0, false));
        let mut mem_words = vec![s_mov_b32(5, 0x80)];
        mem_words.extend_from_slice(&s_load_dwordx4(8, 4));
        mem_words.extend_from_slice(&body_memory);
        mem_words.extend_from_slice(&buffer_store_dword(0, 8, 0));
        mem_words.push(S_ENDPGM);
        let mem_code: Vec<u8> = mem_words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let mem_p = ir::build(&mem_code, false, 8).expect("ir::build");
        let mem_st = structure::structure(&mem_p).expect("structure");
        let mem_layout = vec![
            RootParam { root: RootType::Constants, table_offset_dwords: 0, sgprs: 4, base_register: 0, user_data: 0, slot: 0 },
            RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 4, slot: 1 },
        ];
        let mem_res =
            resource::track(&mem_p, &mem_layout, HwStage::Cs, Some(&mem_st)).expect("resource::track");
        assert!(
            mem_res.scalar.iter().any(|&(_, a)| a.param == crate::resource::MEMORY),
            "test setup: expected s_load_dword targeting MEMORY"
        );
        let (mem_4w, mem_w4) = translated(&body_memory, 128, false, true);
        assert_eq!(mem_w4, 0, "MEMORY s_load_dword 128t: {mem_4w:?}");
        assert!(
            mem_4w.iter().any(|&(_, nu)| nu),
            "MEMORY s_load_dword must be excluded from wave_uniform on 128t: {mem_4w:?}"
        );
        let (mem_1w, mem_w1) = translated(&body_memory, 32, false, true);
        assert!(mem_w1 >= 1, "MEMORY s_load_dword must widen on 32t: {mem_1w:?}");

        // 3. `s_buffer_load_dword` from `ResourceType::Srv` (no-glc uniform, glc rejected) vs
        //    `ResourceType::Uav` (rejected even without glc).
        let run_sbuf = |kind: ResourceType, glc: bool, threads: u32| -> (Vec<(bool, bool)>, usize) {
            let mut load = vec![s_mov_b32(23, 128 + 32)];
            load.extend_from_slice(&s_load_dwordx4_at(24, 4, 23));
            load.extend_from_slice(&s_buffer_load_dword(16, 24, glc));
            let body = wrap_branch_on_s16(&load);
            let mut words = vec![s_mov_b32(5, 0x80)];
            words.extend_from_slice(&s_load_dwordx4(8, 4));
            words.extend_from_slice(&body);
            words.extend_from_slice(&buffer_store_dword(0, 8, 0));
            words.push(S_ENDPGM);
            let native = NativeProgram {
                stage: HwStage::Cs,
                wave64: false,
                vgprs: 8,
                layout: vec![
                    RootParam { root: RootType::Constants, table_offset_dwords: 0, sgprs: 4, base_register: 0, user_data: 0, slot: 0 },
                    RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 4, slot: 1 },
                ],
                used: vec![
                    UsedResource { kind: ResourceType::Uav, root: RootType::Table, table_offset_dwords: 0, lower_bound: 0, stride: 0, dwords: 4, user_data: 4, slot: 1 },
                    UsedResource { kind, root: RootType::Table, table_offset_dwords: 8, lower_bound: 1, stride: 0, dwords: 4, user_data: 4, slot: 1 },
                ],
                io: StageIo::Cs(ComputeIo { rsrc2: 5 << 1, threads: [threads, 1, 1] }),
                code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
            };
            let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
            let st = structure::structure(&p).expect("structure");
            let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
            let io = io::raise(&p, &native).expect("io::raise");
            let c = crate::dxbc::Container { digest: [0; 16], version: (0, 0), size: 0, parts: Vec::new(), raw: &[] };
            super::super::shader::HEAP_HANDLES.with(|h| h.borrow_mut().clear());
            super::super::WIDENED.set(0);
            let shader = super::super::emit(&c, &native, &p, &st, &io, &res).expect("emit");
            if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
                let mut copy = shader.dxil.clone();
                v.validate(&mut copy).expect("DXIL validation failed");
            }
            (super::super::shader::HEAP_HANDLES.with(|h| h.take()), super::super::WIDENED.get())
        };

        for threads in [32, 128] {
            let (srv_h, srv_w) = run_sbuf(ResourceType::Srv, false, threads);
            assert_eq!(srv_w, 0, "SRV s_buffer_load no-glc {threads}t: {srv_h:?}");
            assert!(all_uniform(&srv_h), "SRV s_buffer_load no-glc {threads}t: {srv_h:?}");
        }
        let (srv_glc_h, srv_glc_w) = run_sbuf(ResourceType::Srv, true, 128);
        assert_eq!(srv_glc_w, 0, "SRV s_buffer_load glc 128t: {srv_glc_h:?}");
        assert!(
            srv_glc_h.iter().any(|&(_, nu)| nu),
            "SRV s_buffer_load with glc must fail closed on 128t: {srv_glc_h:?}"
        );
        let (uav_4w, uav_w4) = run_sbuf(ResourceType::Uav, false, 128);
        assert_eq!(uav_w4, 0, "UAV s_buffer_load 128t: {uav_4w:?}");
        assert!(
            uav_4w.iter().any(|&(_, nu)| nu),
            "UAV s_buffer_load must be excluded from wave_uniform on 128t: {uav_4w:?}"
        );
        let (uav_1w, uav_w1) = run_sbuf(ResourceType::Uav, false, 32);
        assert!(uav_w1 >= 1, "UAV s_buffer_load must widen on 32t: {uav_1w:?}");
    }

    /// A one-group console compute program of 32 threads (wave32) with two raw buffer views in
    /// its table, at table bytes 0 and 32 (`s4` the table, `s0..s3` root constants): `s[8:11]`
    /// holds the first view's descriptor, then `body` runs. Translated as `emit` does, and
    /// validated where `dxil.dll` is.
    fn build_two_view_cs(body: &[u32]) -> HostShader {
        let mut words = vec![s_mov_b32(5, 0x80)];
        words.extend_from_slice(&s_load_dwordx4(8, 4));
        words.extend_from_slice(body);
        words.push(S_ENDPGM);
        let used = |at: u32| UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: at,
            lower_bound: at / 8,
            stride: 0,
            dwords: 4,
            user_data: 4,
            slot: 1,
        };
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 8,
            layout: vec![
                RootParam { root: RootType::Constants, table_offset_dwords: 0, sgprs: 4, base_register: 0, user_data: 0, slot: 0 },
                RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 4, slot: 1 },
            ],
            used: vec![used(0), used(8)],
            io: StageIo::Cs(ComputeIo { rsrc2: 5 << 1, threads: [32, 1, 1] }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
        let io = io::raise(&p, &native).expect("io::raise");
        // (as `emit` translates it, its retries included)
        let c = crate::dxbc::Container { digest: [0; 16], version: (0, 0), size: 0, parts: Vec::new(), raw: &[] };
        let shader = super::super::emit(&c, &native, &p, &st, &io, &res).expect("emit");
        if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
            let mut copy = shader.dxil.clone();
            v.validate(&mut copy).expect("DXIL validation failed");
        }
        shader
    }

    /// A device as [`device`] makes it, with the debug layer and GPU-based validation on when
    /// `LARP_TEST_GBV` is set: then an error if either cannot be turned on or the device has no
    /// info queue (no debug layer on it), rather than a device without them.
    fn checked_device(warp: bool) -> Result<Host, String> {
        let gbv = std::env::var_os("LARP_TEST_GBV").is_some();
        if gbv {
            // SAFETY: a plain D3D12 call with a valid out pointer, before any device is made.
            unsafe {
                let mut debug: Option<ID3D12Debug1> = None;
                D3D12GetDebugInterface(&mut debug)
                    .map_err(|e| format!("LARP_TEST_GBV: no debug interface: {}", e.message()))?;
                let d = debug.ok_or("LARP_TEST_GBV: no ID3D12Debug1 for GPU-based validation")?;
                d.EnableDebugLayer();
                d.SetEnableGPUBasedValidation(true);
            }
        }
        let host = device(warp)?;
        if gbv {
            host.device
                .cast::<ID3D12InfoQueue>()
                .map_err(|e| format!("LARP_TEST_GBV: the device has no info queue: {}", e.message()))?;
        }
        Ok(host)
    }

    /// Forgets the debug layer's stored messages on `host`'s device.
    fn clear_debug_messages(host: &Host) {
        if let Ok(queue) = host.device.cast::<ID3D12InfoQueue>() {
            // SAFETY: a plain call on a live info queue.
            unsafe { queue.ClearStoredMessages() };
        }
    }

    /// The debug layer's stored messages on `host`'s device (none without it), each with its
    /// severity (`D3D12_MESSAGE_SEVERITY`: 0 corruption, 1 error, 2 warning, 3 info, 4 message).
    /// An error if the device has no info queue (no debug layer).
    fn debug_messages(host: &Host) -> Result<Vec<(i32, String)>, String> {
        let queue = host.device.cast::<ID3D12InfoQueue>().map_err(|e| format!("no info queue: {}", e.message()))?;
        let mut out = Vec::new();
        // SAFETY: the message is read into a buffer of the length the queue reports.
        unsafe {
            for i in 0..queue.GetNumStoredMessages() {
                let mut len = 0usize;
                let _ = queue.GetMessage(i, None, &mut len);
                let mut buffer = vec![0u64; len.div_ceil(8)];
                let m = buffer.as_mut_ptr().cast::<D3D12_MESSAGE>();
                if queue.GetMessage(i, Some(m), &mut len).is_ok() {
                    let m = &*m;
                    let b = std::slice::from_raw_parts(m.pDescription, m.DescriptionByteLength.saturating_sub(1));
                    out.push((m.Severity.0, String::from_utf8_lossy(b).into_owned()));
                }
            }
        }
        Ok(out)
    }

    /// Runs `shader` (from [`build_two_view_cs`]) as one group of 32 threads on `host`, the
    /// table's first view the raw buffer view of bytes 0..256 of a buffer (heap slot 0), the
    /// second that of bytes 256..512 (slot 1); the table's list (t252) names them. The buffer's
    /// 128 dwords after the run.
    fn run_two_views(host: &Host, shader: &HostShader) -> Result<Vec<u32>, String> {
        let (root, pso) = host.compute_pipeline(shader)?;
        let device = &host.device;
        // SAFETY: D3D12 calls on live objects with valid descriptions; the list's resources
        // outlive its execution (waited for below).
        unsafe {
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
                .map_err(|e| e.to_string())?;
            let alloc: ID3D12CommandAllocator =
                device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).map_err(|e| e.to_string())?;
            let list: ID3D12GraphicsCommandList =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).map_err(|e| e.to_string())?;
            let target = buffer(device, 512, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
            let zeros = buffer(device, 1 << 16, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
            let back = buffer(device, 512, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
            let heap: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 2,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .map_err(|e| e.to_string())?;
            // (the root signature indexes the sampler heap too: one must be bound)
            let samplers: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
                    NumDescriptors: 1,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .map_err(|e| e.to_string())?;
            let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
            let cpu = heap.GetCPUDescriptorHandleForHeapStart();
            for k in 0..2u64 {
                let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                    Format: DXGI_FORMAT_R32_TYPELESS,
                    ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                    Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                        Buffer: D3D12_BUFFER_UAV {
                            FirstElement: 64 * k,
                            NumElements: 64,
                            Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                            ..Default::default()
                        },
                    },
                };
                let at = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu.ptr + k as usize * step };
                device.CreateUnorderedAccessView(&target, None, Some(&uav), at);
            }
            // the table's list: the descriptor at table byte b is the view at the slot in dword b / 32
            let lists = buffer(device, 256, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
            let mut p = std::ptr::null_mut();
            lists.Map(0, None, Some(&mut p)).map_err(|e| e.to_string())?;
            std::ptr::write_bytes(p.cast::<u8>(), 0, 256);
            p.cast::<u32>().add(1).write(1);
            lists.Unmap(0, None);
            list.SetDescriptorHeaps(&[Some(heap.clone()), Some(samplers.clone())]);
            list.SetComputeRootSignature(&root);
            list.SetPipelineState(&pso);
            let mut views: Vec<(u8, u8)> = shader
                .root_cbvs
                .iter()
                .map(|&r| (r, 0))
                .chain(shader.root_srvs.iter().map(|&r| (r, 1)))
                .chain(shader.root_uavs.iter().map(|&r| (r, 2)))
                .collect();
            views.sort_unstable();
            views.dedup();
            let zero_va = zeros.GetGPUVirtualAddress();
            let mut scratch = Vec::new();
            for (k, &(slot, kind)) in views.iter().enumerate() {
                let param = 1 + k as u32;
                match kind {
                    0 => list.SetComputeRootConstantBufferView(param, zero_va),
                    1 if slot == super::super::SLOT_TABLES => list.SetComputeRootShaderResourceView(param, lists.GetGPUVirtualAddress()),
                    1 => list.SetComputeRootShaderResourceView(param, zero_va),
                    _ => {
                        let b = buffer(device, 1 << 16, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
                        list.SetComputeRootUnorderedAccessView(param, b.GetGPUVirtualAddress());
                        scratch.push(b);
                    }
                }
            }
            let dwords = shader.user_data_dwords().max(1) as usize;
            let mut ud = vec![0u32; dwords];
            for u in &shader.user_data {
                ud[u.index as usize] = match (u.root, u.slot) {
                    (RootType::Constants, 0) | (RootType::Table, 1) => 0,
                    (RootType::Other(crate::emit::USER_ZERO), 0) => 0,
                    other => return Err(format!("unexpected user data {other:?}")),
                };
            }
            list.SetComputeRoot32BitConstants(0, ud.len() as u32, ud.as_ptr().cast(), 0);
            list.Dispatch(1, 1, 1);
            list.ResourceBarrier(&[transition(&target, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            list.CopyBufferRegion(&back, 0, &target, 0, 512);
            list.Close().map_err(|e| e.to_string())?;
            queue.ExecuteCommandLists(&[Some(list.cast().map_err(|e| e.to_string())?)]);
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).map_err(|e| e.to_string())?;
            queue.Signal(&fence, 1).map_err(|e| e.to_string())?;
            let start = std::time::Instant::now();
            while fence.GetCompletedValue() < 1 {
                if let Err(e) = device.GetDeviceRemovedReason() {
                    return Err(format!("device removed: {e}"));
                }
                if start.elapsed().as_secs() > 60 {
                    return Err("the dispatch did not complete".to_owned());
                }
                std::thread::yield_now();
            }
            let mut p = std::ptr::null_mut();
            back.Map(0, None, Some(&mut p)).map_err(|e| e.to_string())?;
            let out = std::slice::from_raw_parts(p.cast::<u32>(), 128).to_vec();
            back.Unmap(0, None);
            Ok(out)
        }
    }

    /// Lanes 0..7 of a wave of 32 load the table's second descriptor in a region the others
    /// skip (`s_and_saveexec` of `v_cmp_gt_u32 8, v0`, `s_cbranch_execz`), and after the join
    /// every lane stores 1 at byte `4 * (lane + 1)` through `s[8:11]`. On the console the
    /// region's scalar load runs once for the wave, so every lane stores through the second
    /// view. Per backend (hardware, WARP): the view each lane stored through. With
    /// `LARP_TEST_GBV` (the debug layer and GPU-based validation) the hardware backend must run
    /// and the debug layer must report no corruption, error or warning; WARP may refuse the
    /// console's wave size.
    #[test]
    fn lanes_that_skipped_a_region_store_through_the_descriptor_it_loaded() {
        let gbv = std::env::var_os("LARP_TEST_GBV").is_some();
        const VCC_LO: u32 = 106;
        const EXEC_LO: u32 = 126;
        let body = [
            // v_cmp_gt_u32 vcc_lo, 8, v0
            0x7C00_0000 | 0xC4 << 17 | (128 + 8),
            // s_mov_b32 s13, 32
            s_mov_b32(13, 128 + 32),
            // s_and_saveexec_b32 s20, vcc_lo
            0xBE80_0000 | 20 << 16 | 0x3C << 8 | VCC_LO,
            // s_cbranch_execz over the load
            0xBF80_0000 | 8 << 16 | 2,
            // s_load_dwordx4 s[8:11], s[4:5], s13 (the table's second descriptor)
            s_load_dwordx4_at(8, 4, 13)[0],
            s_load_dwordx4_at(8, 4, 13)[1],
            // s_or_b32 exec_lo, exec_lo, s20
            0x8000_0000 | 0x10 << 23 | EXEC_LO << 16 | 20 << 8 | EXEC_LO,
            // v_lshlrev_b32 v1, 2, v0; v_add_nc_u32 v1, 4, v1; v_mov_b32 v2, 1
            0x1A << 25 | 1 << 17 | (128 + 2), // (vsrc1 v0: 0 in bits 9..17)
            0x25 << 25 | 1 << 17 | 1 << 9 | (128 + 4),
            vop1(0x001, 2, 128 + 1),
            // buffer_store_dword v2, v1, s[8:11], 0 offen
            0x38 << 26 | 0x1C << 18 | 1 << 12,
            0x80 << 24 | (8 >> 2) << 16 | 2 << 8 | 1,
        ];
        let shader = build_two_view_cs(&body);
        let mut wrong = Vec::new();
        let mut ran = Vec::new();
        let mut skipped = Vec::new();
        for (backend, warp) in [("hardware", false), ("WARP", true)] {
            let _one = super::super::host::GPU_TEST_LOCK
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let host = match checked_device(warp) {
                Ok(host) => host,
                Err(e) => {
                    eprintln!("{backend}: no device: {e}");
                    skipped.push(format!("{backend}: no device: {e}"));
                    continue;
                }
            };
            // (what the debug layer said of making the device, such as CheckFeatureSupport being
            // superseded under the Agility SDK, is not this program's)
            clear_debug_messages(&host);
            // (WARP's waves are not of 32 lanes: a pipeline that keeps the console's wave of 32
            // is refused there)
            if let Err(e) = host.compute_pipeline(&shader) {
                eprintln!("{backend}: no pipeline: {e}");
                skipped.push(format!("{backend}: no pipeline: {e}"));
                continue;
            }
            let got = run_two_views(&host, &shader);
            let messages = match debug_messages(&host) {
                Ok(messages) => messages,
                Err(e) if gbv => panic!("{backend}: LARP_TEST_GBV: {e}"),
                Err(_) => Vec::new(),
            };
            for (severity, m) in messages {
                eprintln!("{backend} debug layer ({severity}): {m}");
                if gbv && severity <= 2 {
                    wrong.push(format!("{backend}: debug layer message of severity {severity}: {m}"));
                }
            }
            ran.push(backend);
            let words = match got {
                Ok(words) => words,
                Err(e) => panic!("{backend}: {e}"),
            };
            let by: Vec<char> = (0..32)
                .map(|lane| match (words[lane + 1], words[64 + lane + 1]) {
                    (0, 1) => 'B',
                    (1, 0) => 'A',
                    (0, 0) => '-',
                    _ => '?',
                })
                .collect();
            let by: String = by.into_iter().collect();
            eprintln!("{backend}: lanes 0..31 stored through {by}");
            if by != "B".repeat(32) {
                wrong.push(format!("{backend}: a lane that skipped the region stored through another view: {by}"));
            }
        }
        if gbv {
            assert!(ran.contains(&"hardware"), "LARP_TEST_GBV: the hardware backend did not run ({})", skipped.join("; "));
        }
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }

    /// MUBUF `buffer_atomic_add` (0x32) or `buffer_atomic_cmpswap` (0x31)
    /// `vdata, vaddr, s[srsrc:srsrc+3], 0 [idxen]`, returning the memory's
    /// value with `glc`.
    const fn buffer_atomic(op: u8, vdata: u8, vaddr: u8, srsrc: u8, idxen: bool, glc: bool) -> [u32; 2] {
        let [w0, w1] = mubuf(op, vdata, vaddr, srsrc, idxen, 0);
        [w0 | (glc as u32) << 14, w1]
    }

    /// A buffer atomic (`op`) through a view picked from the heap, at
    /// element 1 of the slot in root constant 3, or at byte 0 of the
    /// table's raw view (`heap` false): the `dx.op` calls and handles it
    /// emits.
    fn atomic_ops(op: u8, heap: bool) -> Vec<String> {
        // s7 = 0 (the heap's high dword), v5 = 1 (the element), v0 = 7, v1 = 3.
        let mut body = vec![s_mov_b32(7, 0x80), vop1(0x001, 5, 129), vop1(0x001, 0, 135), vop1(0x001, 1, 131)];
        let srsrc = if heap {
            body.extend(s_load_dwordx4_at(12, 6, 3));
            12
        } else {
            8
        };
        body.extend(buffer_atomic(op, 0, 5, srsrc, heap, true));
        let (_, ops) = super::super::shader::recording(|| build_cs(&body, heap));
        ops
    }

    fn after<'a>(ops: &'a [String], handle: &str) -> Vec<&'a str> {
        let at = ops.iter().position(|o| o == handle).unwrap_or_else(|| panic!("no {handle} in {ops:?}"));
        ops[at + 1..].iter().map(String::as_str).collect()
    }

    /// An atomic through a view the program picks from the heap is a typed
    /// one at the element where the host's table marks the slot's view as
    /// one of a 32-bit integer format (a typed view on the host, unsigned
    /// or signed as the table says), raw
    /// elsewhere; one through the table's view stays raw alone.
    #[test]
    fn heap_atomics_go_typed_through_integer_views_and_raw_elsewhere() {
        for (op, name) in [(0x32, "atomicBinOp.i32"), (0x31, "atomicCompareExchange.i32")] {
            let ops = atomic_ops(op, true);
            for handle in ["handle 0x100a 0x105", "handle 0x100a 0x104"] {
                let typed = after(&ops, handle);
                assert_eq!(typed.iter().find(|o| o.starts_with("atomic")), Some(&name), "{handle}: {ops:?}");
            }
            assert_eq!(ops.iter().filter(|o| *o == name).count(), 3, "two typed and a raw {name}: {ops:?}");
            assert!(ops.iter().any(|o| o == "handle 0x100b 0x0"), "the raw handle: {ops:?}");

            let ops = atomic_ops(op, false);
            assert!(!ops.iter().any(|o| o.starts_with("handle 0x100a")), "no typed handle: {ops:?}");
            assert_eq!(ops.iter().filter(|o| *o == name).count(), 1, "{ops:?}");
        }
    }

    /// With the Intel form for tables' views (`lower::table_atomics`), an atomic through the
    /// table's view is typed where the host's table marks the slot's view as one of a 32-bit
    /// integer format, as one through a view picked from the heap is everywhere; a program
    /// that picks from the heap is lowered as without the form.
    #[test]
    fn table_atomics_go_typed_through_integer_views_with_the_intel_form() {
        use super::super::lower::{INTEL_TABLE_ATOMICS, TEST_INTEL_FORMS};
        for (op, name) in [(0x32, "atomicBinOp.i32"), (0x31, "atomicCompareExchange.i32")] {
            let was = TEST_INTEL_FORMS.replace(Some(0));
            let (plain_heap, plain_table) = (atomic_ops(op, true), atomic_ops(op, false));
            TEST_INTEL_FORMS.set(Some(INTEL_TABLE_ATOMICS));
            let (heap, table) = (atomic_ops(op, true), atomic_ops(op, false));
            TEST_INTEL_FORMS.set(was);
            assert_eq!(plain_table.iter().filter(|o| *o == name).count(), 1, "{plain_table:?}");
            for handle in ["handle 0x100a 0x105", "handle 0x100a 0x104"] {
                let typed = after(&table, handle);
                assert_eq!(typed.iter().find(|o| o.starts_with("atomic")), Some(&name), "{handle}: {table:?}");
            }
            assert_eq!(table.iter().filter(|o| *o == name).count(), 3, "two typed and a raw {name}: {table:?}");
            assert!(table.iter().any(|o| o == "handle 0x100b 0x0"), "the raw handle: {table:?}");
            assert_eq!(heap.iter().filter(|o| *o == name).count(), plain_heap.iter().filter(|o| *o == name).count());
        }
    }

    #[test]
    fn scoped_reachability_witness() {
        let plain: Vec<u32> = Vec::new();
        let skip32 = per_lane_skip();
        let skip64 = per_lane_skip64();
        // `v_mbcnt_lo_u32_b32 v1, -1, 0`: crosses 32-lane halves so wave64>32 on a
        // wave32 host enters split-wave lowering and calls `own_bits::find`.
        let cross_half = [0xD765_0001u32, 193 | (128 << 9)];
        let mut saw_own_positive = false;
        for wave64 in [false, true] {
            let skip = if wave64 { &skip64 } else { &skip32 };
            let bodies: [(&str, &[u32]); 3] = [
                ("plain", &plain),
                ("per_lane_skip", skip),
                ("cross_half", &cross_half),
            ];
            for threads in [32u32, 64, 128] {
                for host_wave32 in [false, true] {
                    for (label, body) in bodies {
                        super::super::own_bits::FIND_HITS.set(0);
                        super::super::alike::FIND_HITS.set(0);
                        lower::rayquery::SYNTHETIC_HITS.set(0);
                        let was = lower::TEST_HOST_WAVE32.replace(Some(host_wave32));
                        let _ = build_cs_with(body, false, [threads, 1, 1], wave64, true);
                        lower::TEST_HOST_WAVE32.set(was);

                        let program = NativeProgram {
                            stage: HwStage::Cs,
                            wave64,
                            vgprs: 8,
                            layout: Vec::new(),
                            used: Vec::new(),
                            io: StageIo::Cs(ComputeIo { rsrc2: 0, threads: [threads, 1, 1] }),
                            code: Vec::new(),
                        };
                        let gate13 = super::super::by_hash::tag13_gate(&program, host_wave32);
                        let own_hits = super::super::own_bits::FIND_HITS.get();
                        let alike_hits = super::super::alike::FIND_HITS.get();
                        let syn_hits = lower::rayquery::SYNTHETIC_HITS.get();
                        assert!(
                            own_hits == 0 || gate13,
                            "own_bits ran without tag 13 gate ({label}, wave64={wave64}, threads={threads}, host32={host_wave32})"
                        );
                        if own_hits > 0 {
                            saw_own_positive = true;
                        }
                        assert_eq!(alike_hits, 0, "alike ran for unlisted shader");
                        assert_eq!(syn_hits, 0, "synthetic ran for unlisted shader");
                    }
                }
            }
        }
        assert!(saw_own_positive, "expected at least one wave64>32 on wave32-host case to run own_bits::find");
    }

    /// The console's integer dot product of four signed bytes: `acc` plus the
    /// products of the bytes of `a` and `b`, wrapping at 32 bits.
    fn dot4_i8_reference(a: u32, b: u32, acc: u32) -> u32 {
        let byte = |x: u32, i: u32| i32::from((x >> (8 * i)) as u8 as i8);
        (0..4).fold(acc as i32, |s, i| s.wrapping_add(byte(a, i) * byte(b, i))) as u32
    }

    /// `v_dot4c_i32_i8` (VOP2: the destination is the accumulator) and
    /// `v_dot4_i32_i8` (VOP3P) add the four signed byte products of the two
    /// sources, wrapping at 32 bits: the float form is exact here (the sum
    /// reaches 2^16), including the halves `op_sel`/`op_sel_hi` pick.
    #[test]
    fn integer_dot4_adds_signed_byte_products_with_wraparound() {
        // v_mov_b32 v0, v3; v_dot4c_i32_i8 v0, v1, v2 (VOP2 opcode 0x0D: the
        // destination is the accumulator).
        let dot4c = build_valu_cs(&[vop1(0x001, 0, vgpr(3)), 0x1A00_0501]);
        // v_dot4_i32_i8 v0, v1, v2, v3 (VOP3P opcode 0x16, op_sel_hi:[1,1,1]).
        let dot4 = build_valu_cs(&[0xCC16_4000, 0x1C0E_0501]);
        // The same, op_sel:[0,1,0] op_sel_hi:[1,0,1]: the halves of v2 swapped.
        let swapped = build_valu_cs(&[0xCC16_5000, 0x0C0E_0501]);
        // The same, op_sel_hi:[1,0,1]: the low half of v2 twice.
        let low_twice = build_valu_cs(&[0xCC16_4000, 0x0C0E_0501]);
        let cases: &[[u32; 4]] = &[
            [0x0102_0304, 0x0506_0708, 10, 0],
            [0x80FF_7F01, 0x80FF_7F01, 0, 0],
            [0x7F7F_7F7F, 0x7F7F_7F7F, 0x7FFF_FFFF, 0],
            [0x8080_8080, 0x7F7F_7F7F, 5, 0],
            [0x12F3_C47A, 0xE5D6_0B91, 0xFFFF_FF00, 0],
            // The largest sum, 4 x (-128 x -128) = 2^16, the exactness limit
            // of the float path.
            [0x8080_8080, 0x8080_8080, 0, 0],
            [0x8080_8080, 0x8080_8080, 0x7FFF_FFFF, 0],
            [0x8000_0080, 0x80FF_8001, 0xFFFF_0000, 0],
        ];
        let shaders: [(&str, &HostShader, fn(u32) -> u32); 4] = [
            ("v_dot4c_i32_i8", &dot4c, |b| b),
            ("v_dot4_i32_i8", &dot4, |b| b),
            ("v_dot4_i32_i8 swapped", &swapped, |b| b.rotate_left(16)),
            ("v_dot4_i32_i8 low twice", &low_twice, |b| b & 0xFFFF | b << 16),
        ];
        for (label, shader, src1) in shaders {
            run_cases(shader, cases, |backend, [a, b, acc, _], got| {
                let want = dot4_i8_reference(a, src1(b), acc);
                assert_eq!(
                    got, want,
                    "{backend}: {label}({a:#010x}, {b:#010x}, {acc:#010x}) = {got:#010x}, want {want:#010x}",
                );
            });
        }
    }

    /// `v_cvt_f16_f32` (to nearest even) through the emitter, on the hardware adapter and
    /// WARP: the conversion-free lowering (`lower.rs` `f16_bits_rne`) gives the bits of its
    /// CPU model (which `rne_tests` holds to the bit path) for every f16 tie and its
    /// neighbours over a stride of halves, both signs, the denormal, overflow and FTZ
    /// edges, infinity and NaN payloads.
    #[test]
    fn f16_narrowing_to_nearest_even_matches_its_model_on_the_gpu() {
        let mut inputs = vec![
            0x0000_0000, 0x0000_0001, 0x007F_FFFF, 0x0080_0000, 0x3300_0000, 0x3300_0001,
            0x3380_0000, 0x387F_E000, 0x387F_F000, 0x3880_0000, 0x3F80_0000, 0x477F_E000,
            0x477F_EFFF, 0x477F_F000, 0x4780_0000, 0x7F7F_FFFF, 0x7F80_0000, 0x7F80_0001,
            0x7FC0_0000, 0x7FBF_E000, 0x7FFF_FFFF, 0x7FA0_2000,
        ];
        for h in (0u32..0x7C00).step_by(37).chain([0x3FF, 0x400, 0x7BFF]) {
            // The f32 value of half h and the tie above it, with their f32 neighbours.
            let v = if h < 0x400 {
                (h as f32 * 2f32.powi(-24)).to_bits()
            } else {
                (h & 0x3FF | 0x400) << 13 & 0x7F_FFFF | ((h >> 10) + 112) << 23
            };
            let tie = ((f32::from_bits(v) as f64 + 2f64.powi(((h >> 10).max(1) as i32) - 26)) as f32).to_bits();
            for b in [v, tie] {
                inputs.extend([b.wrapping_sub(1), b, b + 1]);
            }
        }
        let inputs: Vec<u32> = inputs.iter().flat_map(|&x| [x, x | 0x8000_0000]).collect();
        let cases: Vec<[u32; 4]> = inputs.iter().map(|&x| [x, 0, 0, 0]).collect();
        let shader = build_valu_cs(&[vop1(0x0A, 0, vgpr(1))]);
        let mut wrong = Vec::new();
        run_cases(&shader, &cases, |label, [x, ..], got| {
            let want = crate::emit::lower::f16_bits_rne_model(x, false);
            if got & 0xFFFF != want && wrong.len() < 20 {
                wrong.push(format!("{label}: {x:#010x} -> {:#06x}, want {want:#06x}", got & 0xFFFF));
            }
        });
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }

    /// Reference CPU model of the console's f32 -> f16 conversion (RTZ or RTNE),
    /// as `Lower::f16_bits` emits it.
    fn ref_f16_bits(x: u32, rtz: bool) -> u32 {
        let sign = (x >> 16) & 0x8000;
        let a = x & 0x7FFF_FFFF;
        let infinity = 0x7F80_0000u32;
        if a > infinity {
            return sign | 0x7E00 | ((a >> 13) & 0x3FF);
        }
        if a == infinity {
            return sign | 0x7C00;
        }
        let min_normal = 0x3880_0000u32;
        if a < min_normal {
            let e = a >> 23;
            let s = 126u32.wrapping_sub(e).min(31);
            let mant = if e == 0 { 0 } else { (a & 0x7F_FFFF) | 0x80_0000 };
            let q = mant >> s;
            let den = if rtz {
                q
            } else {
                let s1 = s.wrapping_sub(1);
                let half = (mant >> s1) & 1;
                let below = (1u32 << s1).wrapping_sub(1);
                let rest = u32::from((mant & below) != 0);
                let lsb = q & 1;
                q + (half & (rest | lsb))
            };
            return sign | den;
        }
        let rebased = a.wrapping_sub(0x3800_0000);
        let normal = if rtz {
            rebased >> 13
        } else {
            let lsb = (rebased >> 13) & 1;
            (rebased.wrapping_add(0xFFF).wrapping_add(lsb)) >> 13
        };
        let big = if rtz { 0x7BFF } else { 0x7C00 };
        let r = if normal >= 0x7C00 { big } else { normal };
        sign | r
    }

    /// Both console f32 -> f16 roundings come out with the console's bits on every
    /// backend, the host's own conversion not being used: WARP's `fptrunc` rounds
    /// toward zero where NVIDIA's rounds to nearest, and NaN payloads are the host's
    /// choice there.
    #[test]
    fn a5_f32_to_f16_rtne_and_rtz_keep_the_console_bits_on_gpu() {
        // Cases covering zeros, subnormals, normals, ties, 65504, 65519,
        // 65520, 65536, 1e10, +/-Inf, qNaN.
        let edge_f32: &[u32] = &[
            0x0000_0000, // +0.0
            0x8000_0000, // -0.0
            0x0000_0001, // smallest f32 subnormal
            0x3300_0000, // 2^-25 (halfway to smallest f16 subnormal -> 0 RTNE, 0 RTZ)
            0x3380_0000, // 2^-24 (smallest f16 subnormal -> 1)
            0x33C0_0000, // 1.5 * 2^-24 (tie -> 2 RTNE, 1 RTZ)
            0x3400_0000, // 2^-23 (-> 2)
            0x387F_E000, // largest f16 subnormal (0x03FF)
            0x3880_0000, // smallest f16 normal (2^-14 -> 0x0400)
            0x3F80_0000, // +1.0
            0xBF80_0000, // -1.0
            0x3F80_1000, // 1.0 + 2^-12 (tie to even -> 0x3C00 RTNE, 0x3C00 RTZ)
            0x3F80_3000, // 1.0 + 3*2^-12 (tie to odd -> 0x3C02 RTNE, 0x3C01 RTZ)
            0x3EAA_AAAB, // 1/3
            0x477F_E000, // 65504.0 (max finite f16 -> 0x7BFF)
            0x477F_EF00, // 65519.0 (< 65520 -> 0x7BFF RTNE, 0x7BFF RTZ)
            0x477F_F000, // 65520.0 (midpoint -> 0x7C00 Inf RTNE, 0x7BFF RTZ)
            0x4780_0000, // 65536.0 (overflow -> 0x7C00 Inf RTNE, 0x7BFF RTZ)
            0x5015_02F9, // 1e10 (overflow)
            0xD015_02F9, // -1e10 (overflow)
            0x7F80_0000, // +Inf
            0xFF80_0000, // -Inf
            0x7FC0_0000, // +qNaN
            0xFFC0_0001, // -qNaN
        ];
        let cases: Vec<[u32; 4]> = edge_f32.iter().map(|&x| [x, 0, 0, 0]).collect();
        let mut mismatches = Vec::new();

        // 1. To nearest even: `v_cvt_f16_f32 v0, v1` (VOP1 opcode 0x00A).
        let rtne_shader = build_valu_cs(&[vop1(0x00A, 0, 256 + 1)]);
        validate_dxil(&rtne_shader.dxil, "v_cvt_f16_f32");
        run_cases(&rtne_shader, &cases, |backend, [x, ..], got| {
            let want = ref_f16_bits(x, false);
            if got != want {
                mismatches.push(format!("{backend} RTNE f16({x:#010x}): got {got:#06x}, want {want:#06x}"));
            }
        });

        // 2. Toward zero: `v_cvt_pkrtz_f16_f32 v0, v1, v1` (VOP2 opcode 0x2F), both halves.
        let rtz_shader = build_valu_cs(&[host_float_tests::vop2(0x2F, 0, 1, 256 + 1)]);
        validate_dxil(&rtz_shader.dxil, "v_cvt_pkrtz_f16_f32");
        run_cases(&rtz_shader, &cases, |backend, [x, ..], got| {
            let want = ref_f16_bits(x, true);
            let want = want | want << 16;
            if got != want {
                mismatches.push(format!("{backend} RTZ pk f16({x:#010x}): got {got:#010x}, want {want:#010x}"));
            }
        });
        assert!(mismatches.is_empty(), "f16 mismatches:\n{}", mismatches.join("\n"));
    }

    #[test]
    fn a6_norm_quotient_nvidia_fma_and_w10_shift_exact() {
        // 1. Exhaustive CPU proof: double-word FMA is bit-exact for ALL w=1..=16, 0 <= a < 2^w - 1.
        for w in 1..=16u32 {
            let d = (1u32 << w) - 1;
            let inv = 1.0f64 / f64::from(d);
            let hi = inv as f32;
            let lo = (inv - f64::from(hi)) as f32;
            for a in 0..d {
                let fa = a as f32;
                let got = fa.mul_add(hi, fa * lo).to_bits();
                let want = super::nearest(a, d);
                assert_eq!(got, want, "FMA norm_quotient w={w} a={a}: got {got:#010x}, want {want:#010x}");
            }
        }
        // 2. Universal w=10 identity: floor(4 * a / 1023) == a >> 8 for all 0 <= a < 1023.
        for a in 0..1023u32 {
            assert_eq!((a * 4) / 1023, a >> 8, "w=10 shift identity failed at a={a}");
        }
        // 3. Live RTX 5080 hardware verification of NVIDIA FMA norm_quotient (hardware only;
        // WARP does not guarantee fused FMA for DXIL FMad).
        let _one = super::super::host::GPU_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let Ok(host) = device(false) else {
            return;
        };
        let prev_nv = lower::TEST_HOST_NVIDIA.replace(Some(true));
        for (format, bits, signed) in [
            (1u8, 8u32, false),
            (7, 16, false),
            (2, 8, true),
            (8, 16, true),
            (50, 10, false),
            (51, 10, true),
        ] {
            let shader = tbuffer_load_of_v1(0, format);
            if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
                let mut copy = shader.dxil.clone();
                v.validate(&mut copy)
                    .expect("NVIDIA FMA norm_quotient shader must validate");
            }
            let cases: Vec<[u32; 4]> = normalized_codes(bits).iter().map(|&a| [a, 0, 0, 0]).collect();
            let got = run(&host, &shader, &cases, None).expect("NVIDIA hardware run");
            for ([a, ..], got) in cases.iter().zip(got) {
                let (m, d, negative) = if signed {
                    let top = (1i32 << (bits - 1)) - 1;
                    let s = (((*a << (32 - bits)) as i32) >> (32 - bits)).max(-top);
                    (s.unsigned_abs(), top as u32, s < 0)
                } else {
                    (*a, (1u32 << bits) - 1, false)
                };
                let q = if m == d { 1.0f32.to_bits() } else { super::nearest(m, d) };
                let want = if negative { q | 0x8000_0000 } else { q };
                assert_eq!(got, want, "NVIDIA FMA {bits}-bit signed={signed} {a:#x}: got {got:#010x}, want {want:#010x}");
            }
        }
        lower::TEST_HOST_NVIDIA.set(prev_nv);
    }

    #[test]
    fn a1_s_buffer_load_vectorization_and_cached_listed_shift_i32() {
        // Construct a compute shader with a table SRV loaded via `s_buffer_load_dwordx4` and `x8`.
        // s_load_dwordx4 s[4:7], s[0:1], 0        (load SRV descriptor from table at offset 0)
        // s_buffer_load_dwordx4 s[8:11], s[4:7], 0  (SMEM op 0x0A)
        // s_buffer_load_dwordx8 s[12:19], s[4:7], 16 (SMEM op 0x0B)
        // v_mov_b32 v0, s8; ... sum into v0; buffer_store_dword v0 -> output UAV
        let smem_buf = |op: u32, sdata: u8, sbase: u8, offset: u32| -> [u32; 2] {
            [
                (0x3Du32 << 26) | (op << 18) | (u32::from(sdata) << 6) | u32::from(sbase >> 1),
                (125u32 << 25) | (offset & 0x1F_FFFF),
            ]
        };
        let mut words: Vec<u32> = vec![s_mov_b32(1, 0x80), s_mov_b32(3, 0x80)];
        // s_load_dwordx4 s[4:7], s[0:1], 0 (table 0, entry 0 -> SRV)
        words.extend_from_slice(&s_load_dwordx4(4, 0));
        // s_load_dwordx4 s[20:23], s[2:3], 0 (table 1, entry 0 -> UAV)
        words.extend_from_slice(&s_load_dwordx4(20, 2));
        // s_buffer_load_dwordx4 s[8:11], s[4:7], 0
        words.extend_from_slice(&smem_buf(0x0A, 8, 4, 0));
        // s_buffer_load_dwordx8 s[12:19], s[4:7], 16
        words.extend_from_slice(&smem_buf(0x0B, 12, 4, 16));
        // v0 = s8 + s9 + s10 + s11 + s12 + s15 + s19
        words.push(vop1(0x001, 0, 8));
        for s in [9u16, 10, 11, 12, 15, 19] {
            // v_add_nc_u32 v0, s<s>, v0 (VOP2 op 0x25)
            words.push((0x25u32 << 25) | u32::from(s));
        }
        words.extend_from_slice(&buffer_store_dword(0, 20, 0));
        words.push(S_ENDPGM);

        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 4,
            layout: vec![
                RootParam {
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    sgprs: 1,
                    base_register: 0,
                    user_data: 0,
                    slot: 0,
                },
                RootParam {
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    sgprs: 1,
                    base_register: 0,
                    user_data: 2,
                    slot: 1,
                },
            ],
            used: vec![
                UsedResource {
                    kind: ResourceType::Srv,
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    lower_bound: 0,
                    stride: 0,
                    dwords: 4,
                    user_data: 0,
                    slot: 0,
                },
                UsedResource {
                    kind: ResourceType::Uav,
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    lower_bound: 0,
                    stride: 0,
                    dwords: 4,
                    user_data: 2,
                    slot: 1,
                },
            ],
            io: StageIo::Cs(ComputeIo { rsrc2: 4 << 1, threads: [1, 1, 1] }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource");
        let stage_io = io::raise(&p, &native).expect("io");
        let (lowered, ops) = super::super::shader::recording(|| {
            lower::lower(&lower::Parts {
                native: &native,
                p: &p,
                st: &st,
                io: &stage_io,
                res: &res,
                inputs: Vec::new(),
                outputs: Vec::new(),
                prims: Vec::new(),
                mesh_stride: 0,
            })
            .expect("lower")
        });
        if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
            let mut copy = lowered.dxil.clone();
            v.validate(&mut copy)
                .expect("vectorized s_buffer_load + rawBufferLoad.i32 must pass DXIL validator");
        }
        // Pre-opt rawBufferLoad.i32 calls (straight-line cached handle + shift):
        // - SRV handle (1 t252) + SRV shift (1 t252 word + 1 t253 dword), both reused by dwordx8
        // - dwordx4: 1x mask=15 (was 4x mask=1)
        // - dwordx8: 2x mask=15 (was 8x mask=1)
        // - UAV shift (1 t252 word + 1 t253 dword) + UAV handle (1 t252)
        // Total = 9 pre-opt rawBufferLoad.i32 calls (0 rawBufferLoad.f32): a table
        // word's shift is its slot's t253 dword, never the bits packed into the word.
        let raw_i32 = ops.iter().filter(|o| *o == "rawBufferLoad.i32").count();
        let raw_f32 = ops.iter().filter(|o| *o == "rawBufferLoad.f32").count();
        assert_eq!(raw_f32, 0, "integer raw buffer loads must use rawBufferLoad.i32: {ops:?}");
        assert!(
            lowered.root_srvs.contains(&super::super::SLOT_SHIFTS),
            "a table word's raw-view shift must come from SLOT_SHIFTS (t253): {:?}",
            lowered.root_srvs
        );
        assert_eq!(
            raw_i32, 9,
            "expected 9 pre-opt rawBufferLoad.i32 calls (1x4 + 2x4 + cached t252 handle/shift + one t253 shift a view), got {raw_i32}: {ops:?}"
        );
    }

    #[test]
    fn a4_provably_finite_legacy_mul_and_const_max_min() {
        // 1. Provably-finite non-negative legacy_mul: UIToFP(v1) * UIToFP(v2) -> byte-exact plain fmul even at bits=0!
        // v_cvt_f32_u32 v3, v1; v_cvt_f32_u32 v4, v2; v_mul_legacy_f32 / v_mul_f32 v0, v3, v4
        let finite_legacy = [
            vop1(0x006, 3, 256 + 1),
            vop1(0x006, 4, 256 + 2),
            host_float_tests::vop2(0x07, 0, 4, 256 + 3),
        ];
        let finite_plain = [
            vop1(0x006, 3, 256 + 1),
            vop1(0x006, 4, 256 + 2),
            host_float_tests::vop2(0x08, 0, 4, 256 + 3), // v_mul_f32
        ];
        let d_legacy = host_float_tests::with_float_bits(0, || build_valu_cs(&finite_legacy).dxil);
        let d_plain = host_float_tests::with_float_bits(0, || build_valu_cs(&finite_plain).dxil);
        assert_eq!(d_legacy, d_plain, "UIToFP * UIToFP legacy_mul must emit identical DXIL to plain v_mul_f32");

        // 2. Provably-finite signed legacy_mul under bit 1: SIToFP(v1) * SIToFP(v2) keeps its
        // compares, as `-3 * 0` is -0 where the legacy product is +0
        // (`legacy_mul_of_zero_is_plus_zero_whatever_the_signs` runs it).
        let signed_legacy = [
            vop1(0x005, 3, 256 + 1),
            vop1(0x005, 4, 256 + 2),
            host_float_tests::vop2(0x07, 0, 4, 256 + 3),
        ];
        let signed_plain = [
            vop1(0x005, 3, 256 + 1),
            vop1(0x005, 4, 256 + 2),
            host_float_tests::vop2(0x08, 0, 4, 256 + 3),
        ];
        let ds_legacy = host_float_tests::with_float_bits(2, || build_valu_cs(&signed_legacy).dxil);
        let ds_plain = host_float_tests::with_float_bits(2, || build_valu_cs(&signed_plain).dxil);
        assert_ne!(ds_legacy, ds_plain, "SIToFP * SIToFP legacy_mul under bit 1 must not be a plain v_mul_f32");

        // 3. pow(0, 0) safety: `v_log_f32 v3, v2; v_mul_legacy_f32 v0, v1, v3`
        // log2(0) = -Inf (NOT provably finite!), so `0.0 * log2(0.0)` MUST return +0.0 (not NaN) even with bits=7!
        let pow_body = [
            vop1(0x027, 3, 256 + 2), // v_log_f32 v3, v2
            host_float_tests::vop2(0x07, 0, 3, 256 + 1), // v_mul_legacy_f32 v0, v1, v3
        ];
        let pow_cases = [[0.0f32.to_bits(), 0.0f32.to_bits(), 0, 0]];
        let res = host_float_tests::eval_shader(7, &pow_body, &pow_cases);
        for (backend, out) in res {
            assert_eq!(
                out[0],
                0.0f32.to_bits(),
                "{backend} pow(0,0) safety failed: 0 * log2(0) returned {:#010x}",
                out[0]
            );
        }

        // 4. Unconditional const max_min skip even at bits=0: `v_max_f32 v0, 1.0, v1`
        let max_const = [host_float_tests::vop2(0x10, 0, 1, 242)]; // 242 = 1.0 inline float
        let d0 = host_float_tests::with_float_bits(0, || build_valu_cs(&max_const).dxil);
        let d1 = host_float_tests::with_float_bits(1, || build_valu_cs(&max_const).dxil);
        assert_eq!(d0, d1, "nonzero-const v_max_f32 must skip -0/+0 fixup unconditionally even at bits=0");
    }

    #[test]
    fn a7_mbcnt_all_ones_fast_path_eliminates_countbits() {
        // v_mbcnt_lo_u32_b32 v0, -1, 0; v_mbcnt_hi_u32_b32 v0, -1, v0
        let body = [
            0xD765_0000u32,
            193 | (128 << 9),
            0xD766_0000u32,
            193 | ((256 + 0) << 9),
        ];
        for (wave64, threads) in [(false, 32u32), (true, 64)] {
            let (shader, ops) = super::super::shader::recording(|| {
                build_cs_with(&body, false, [threads, 1, 1], wave64, false)
            });
            if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
                let mut copy = shader.dxil.clone();
                v.validate(&mut copy).expect("mbcnt(-1) shader must validate");
            }
            assert!(
                !ops.iter().any(|o| o == "unaryBits.i32"),
                "v_mbcnt(-1) (wave64={wave64}) must not emit countbits (unaryBits.i32): {ops:?}"
            );
        }
        // Live hardware execution check (WaveSize(32) compute shaders): lane 0 has 0 bits below
        // it -> v_mbcnt_lo(-1, 5) == 5, v_mbcnt_hi(-1, 7) == 7. Every lane stores to the same
        // word, so the lo check runs lane 0 alone: with 32 lanes the word holds whichever lane
        // stored last, lane 0's on the RTX 5080 this was written on, lane 31's (36) on an
        // RX 9060 XT. The hi count is 7 in every lane of a wave of 32.
        let _one = super::super::host::GPU_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Ok(host) = device(false) {
            let lo_body = [0xD765_0000u32, 193 | ((128 + 5) << 9)];
            let (lo_shader, lo_ops) = super::super::shader::recording(|| {
                build_cs_with(&lo_body, false, [1, 1, 1], false, false)
            });
            assert!(
                lo_ops.iter().any(|op| op == "waveGetLaneIndex"),
                "single-thread v_mbcnt_lo must retain the lane-index operation: {lo_ops:?}"
            );
            let got = run(&host, &lo_shader, &[[0, 0, 0, 0]], None).expect("hardware mbcnt_lo");
            assert_eq!(got[0], 5, "hardware v_mbcnt_lo(-1, 5) on lane 0 must be 5");

            let hi_body = [0xD766_0000u32, 193 | ((128 + 7) << 9)];
            let hi_shader = build_cs_with(&hi_body, false, [32, 1, 1], false, false);
            let got = run(&host, &hi_shader, &[[0, 0, 0, 0]], None).expect("hardware mbcnt_hi");
            assert_eq!(got[0], 7, "hardware v_mbcnt_hi(-1, 7) on lane 0 must be 7");
        }
    }

    #[test]
    fn a7_quad_live_uses_quad_op_across_x_and_y() {
        // Pixel shader with `s_and_b32` + `s_cbranch_scc0` + `s_wqm_b32` that triggers `Atom::QuadLive`:
        let words: &[u32] = &[
            // v_cmp_eq_u32 vcc_lo, 0, v0
            v_cmp_eq_v0(0),
            // s_and_b32 s0, exec_lo, vcc_lo (SOP2 op 0x0E)
            0x8000_0000 | (0x0E << 23) | (0 << 16) | (106 << 8) | 126,
            // s_cbranch_scc0 +4 (SOPP op 0x04 -> skips s_wqm, v_mov, exp[2])
            0xBF84_0004,
            // s_wqm_b32 exec_lo, s0 (SOP1 op 0x09)
            0xBE80_0000 | (126 << 16) | (0x09 << 8) | 0,
            // v_mov_b32 v1, 1.0 (inline 242)
            vop1(0x001, 1, 242),
            // exp mrt0 v1, v1, v1, v1 done vm
            0xF800_180F,
            0x0101_0101,
            S_ENDPGM,
        ];
        let native = NativeProgram {
            stage: HwStage::Ps,
            wave64: false,
            vgprs: 4,
            layout: Vec::new(),
            used: Vec::new(),
            io: StageIo::Ps {
                inputs: Vec::new(),
                input_addr: 0,
                db_shader_control: 0,
                cb_shader_mask: 0xf,
                patches: Vec::new(),
            },
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource");
        let stage_io = io::raise(&p, &native).expect("io");
        let target = super::super::container::SigElement {
            name: "SV_Target".into(),
            index: 0,
            kind: 16,
            comp: 9,
            interp: 0,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 15,
            half: false,
        };
        let (lowered, ops) = super::super::shader::recording(|| {
            lower::lower(&lower::Parts {
                native: &native,
                p: &p,
                st: &st,
                io: &stage_io,
                res: &res,
                inputs: Vec::new(),
                outputs: vec![target],
                prims: Vec::new(),
                mesh_stride: 0,
            })
            .expect("lower")
        });
        if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
            let mut copy = lowered.dxil.clone();
            v.validate(&mut copy).expect("quad_live shader must validate");
        }
        assert!(
            !ops.iter().any(|o| o == "quadReadLaneAt.i32"),
            "quad_live must not emit 4x quadReadLaneAt.i32: {ops:?}"
        );
        let quad_ops = ops.iter().filter(|o| *o == "quadOp.i32").count();
        assert_eq!(
            quad_ops, 2,
            "quad_live must emit exactly 2x quadOp.i32 (AcrossX + AcrossY), got {quad_ops}: {ops:?}"
        );
    }

    #[test]
    fn m1_dynamic_deferred_mesh_alloc_and_fallback() {
        let sop2 = |op: u32, sdst: u8, src0: u8, src1: u8| -> u32 {
            (2u32 << 30) | (op << 23) | (u32::from(sdst) << 16) | (u32::from(src1) << 8) | u32::from(src0)
        };
        let sopc = |op: u32, src0: u8, src1: u8| -> u32 {
            0xBF00_0000 | (op << 16) | (u32::from(src1) << 8) | u32::from(src0)
        };
        let lower_mesh = |verts_sgpr: u8, prims_sgpr: u8| -> (lower::Lowered, Vec<String>) {
            let words: &[u32] = &[
                // BB0 (idom, uniform across all 128 threads):
                // s_lshr_b32 s10, s3 (MergedWaveInfo), 24
                sop2(0x20, 10, 3, 128 + 24),
                // s_cmp_eq_u32 s10, 0
                sopc(0x06, 10, 128),
                // s_cbranch_scc0 +4 (waves 1..3 skip BB_alloc's 4 dwords)
                0xBF84_0004,
                // BB1 (BB_alloc, wave 0 only):
                // s_lshl_b32 s11, s<prims>, 12
                sop2(0x1E, 11, prims_sgpr, 128 + 12),
                // s_or_b32 s11, s11, s<verts>
                sop2(0x10, 11, 11, verts_sgpr),
                // s_mov_b32 m0 (124), s11
                s_mov_b32(124, 11),
                // s_sendmsg sendmsg(GS_ALLOC_REQ = 9)
                0xBF90_0009,
                // BB2 (exports):
                // v_mov_b32 v0, 0 (prim indices = 0,0,0)
                vop1(0x001, 0, 128),
                // v_mov_b32 v1, 1.0 (inline 242)
                vop1(0x001, 1, 242),
                // exp prim v0, off, off, off (target 20, en=1)
                0xF800_0141,
                0x0000_0000,
                // exp pos0 v1, v1, v1, v1 done (target 12, done=1, en=0xF)
                0xF800_08CF,
                0x0101_0101,
                S_ENDPGM,
            ];
            let native = NativeProgram {
                stage: HwStage::Ms,
                wave64: false,
                vgprs: 4,
                layout: vec![RootParam {
                    root: RootType::Constants,
                    table_offset_dwords: 0,
                    sgprs: 2,
                    base_register: 0,
                    user_data: 0,
                    slot: 0,
                }],
                used: Vec::new(),
                io: StageIo::Ms(crate::native::MeshIo {
                    outputs: Vec::new(),
                    clip_cntl: 0,
                    threads: 128,
                    max_vertices: 128,
                    max_primitives: 128,
                    topology: 2,
                    lds_bytes: 0,
                }),
                code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
            };
            let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
            let st = structure::structure(&p).expect("structure");
            let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource");
            let stage_io = io::raise(&p, &native).expect("io");
            let pos = super::super::container::SigElement {
                name: "SV_Position".into(),
                index: 0,
                kind: 3,
                comp: 9,
                interp: 0,
                row: Some(0),
                col: 0,
                cols: 4,
                usage: 15,
                half: false,
            };
            super::super::shader::recording(|| {
                lower::lower(&lower::Parts {
                    native: &native,
                    p: &p,
                    st: &st,
                    io: &stage_io,
                    res: &res,
                    inputs: Vec::new(),
                    outputs: vec![pos],
                    prims: Vec::new(),
                    mesh_stride: 0,
                })
                .expect("lower mesh")
            })
        };

        // 1. Uniform user-data counts (s8, s9): M1 activates -> deferred dynamic SetMeshOutputCounts!
        let (dyn_mesh, dyn_ops) = lower_mesh(8, 9);
        validate_dxil(&dyn_mesh.dxil, "M1 dynamic deferred mesh shader must pass DXIL validator");
        let cbuf_pos = dyn_ops
            .iter()
            .position(|o| o == "cbufferLoadLegacy.i32")
            .expect("user-data cbuffer load");
        let counts_pos = dyn_ops
            .iter()
            .position(|o| o == "setMeshOutputCounts")
            .expect("setMeshOutputCounts");
        let emit_pos = dyn_ops
            .iter()
            .position(|o| o == "emitIndices")
            .expect("emitIndices");
        assert!(
            counts_pos > cbuf_pos,
            "M1 must defer setMeshOutputCounts until after user-data counts are loaded: {dyn_ops:?}"
        );
        assert!(
            emit_pos > counts_pos,
            "emitIndices must follow dynamic setMeshOutputCounts: {dyn_ops:?}"
        );
        // Dynamic counts emit two UMin clamps (`binary.i32`) before `setMeshOutputCounts`.
        let umins_before = dyn_ops[..counts_pos]
            .iter()
            .filter(|o| *o == "binary.i32")
            .count();
        assert_eq!(
            umins_before, 2,
            "M1 must clamp dynamic out_v and out_p against declared maxima before setMeshOutputCounts: {dyn_ops:?}"
        );

        // 2. Non-uniform count (`s3` MergedWaveInfo): M1 MUST reject and fall back to static prologue!
        let (fb_mesh, fb_ops) = lower_mesh(3, 9);
        validate_dxil(&fb_mesh.dxil, "M1 fallback mesh shader must pass DXIL validator");
        let fb_counts = fb_ops
            .iter()
            .position(|o| o == "setMeshOutputCounts")
            .expect("fallback setMeshOutputCounts");
        let fb_umins_before = fb_ops[..fb_counts]
            .iter()
            .filter(|o| *o == "binary.i32")
            .count();
        assert_eq!(
            fb_umins_before, 0,
            "non-uniform MergedWaveInfo count must fall back to static mesh_prologue: {fb_ops:?}"
        );
    }

    #[test]
    fn m1_mesh_alloc_oob_phase_b_and_lds_broadcast() {
        let sop1 = |op: u32, sdst: u8, src0: u8| -> u32 {
            0xBE80_0000 | (u32::from(sdst) << 16) | (op << 8) | u32::from(src0)
        };
        let sop2 = |op: u32, sdst: u8, src0: u8, src1: u8| -> u32 {
            (2u32 << 30)
                | (op << 23)
                | (u32::from(sdst) << 16)
                | (u32::from(src1) << 8)
                | u32::from(src0)
        };
        let sopk = |op: u32, sdst: u8, imm: u16| -> u32 {
            (0xBu32 << 28) | (op << 23) | (u32::from(sdst) << 16) | u32::from(imm)
        };
        let sopc = |op: u32, src0: u8, src1: u8| -> u32 {
            0xBF00_0000 | (op << 16) | (u32::from(src1) << 8) | u32::from(src0)
        };
        let sopp = |op: u32, imm: u16| -> u32 { 0xBF80_0000 | (op << 16) | u32::from(imm) };
        let vopc = |op: u32, vsrc1: u8, src0: u16| -> u32 {
            0x7C00_0000 | (op << 17) | (u32::from(vsrc1) << 9) | (u32::from(src0) & 0x1FF)
        };
        let vop3 = |op: u32, vdst: u8, src0: u16, src1: u16, src2: u16| -> [u32; 2] {
            [
                0xD400_0000 | (op << 16) | u32::from(vdst),
                (u32::from(src2) << 18) | (u32::from(src1) << 9) | u32::from(src0),
            ]
        };

        let lower_title_mesh = |non_uniform_counts: bool| -> (lower::Lowered, Vec<String>) {
            let mut w: Vec<u32> = Vec::new();
            // Compute flat thread ID in v0 (the title's wave64 pattern):
            //   s_bfe_u32 s10, s3 (MergedWaveInfo), (4 << 16) | 24
            //   v_mbcnt_lo_u32_b32 v0, -1, 0
            //   v_mbcnt_hi_u32_b32 v0, -1, v0
            //   v_lshl_add_u32 v0, s10, 6, v0
            w.push(sop2(0x27, 10, 3, 0xFF));
            w.push((4u32 << 16) | 24);
            w.extend(vop3(0x365, 0, 193, 128, 0));
            w.extend(vop3(0x366, 0, 193, 256, 0));
            w.extend(vop3(0x346, 0, 10, 128 + 6, 256));
            // v1 = 1.0 (vertex pos), v3 = 0 (prim indices)
            w.push(vop1(0x001, 1, 242));
            w.push(vop1(0x001, 3, 128));
            // Read MeshGroup (v5) via v_readfirstlane_b32 s12, v5 (the title's pattern).
            w.push(vop1(0x002, 12, 256 + 5));
            if non_uniform_counts {
                // Multi-instance style: count cone touches v0 (flat) via v_readfirstlane_b32.
                w.extend(vop3(0x125, 2, 256, 8, 0)); // v_add_nc_u32 v2, v0, s8
                w.push(vop1(0x002, 22, 256 + 2)); // v_readfirstlane_b32 s22, v2
                w.push(s_mov_b32(28, 9));
            } else {
                // As the title has it: counts derived from MeshGroup (v5) + user data (s8, s9).
                w.push(sop2(0x10, 22, 8, 12)); // s_or_b32 s22, s8, s12
                w.push(s_mov_b32(28, 9));
            }
            // The title's BB_idom `oob` check + (1, 1) workaround + `tid == 0` guard:
            //   s_cmp_eq_u32 s22, 0; s_movk_i32 s14, 128; s_cselect_b64 s[0:1], EXEC, 0
            //   s_cmp_eq_u32 s28, 0; s_cselect_b64 s[2:3], EXEC, 0
            //   s_cmp_lt_u32 s14, s22; s_cselect_b64 s[4:5], EXEC, 0
            //   s_cmp_lt_u32 s14, s28; s_cselect_b64 s[6:7], EXEC, 0
            w.push(sopc(0x06, 22, 128));
            w.push(sopk(0x00, 14, 128));
            w.push(sop2(0x0B, 0, 126, 128));
            w.push(sopc(0x06, 28, 128));
            w.push(sop2(0x0B, 2, 126, 128));
            w.push(sopc(0x0A, 14, 22));
            w.push(sop2(0x0B, 4, 126, 128));
            w.push(sopc(0x0A, 14, 28));
            w.push(sop2(0x0B, 6, 126, 128));
            // Combine masks -> v_cndmask_b32 -> v_readfirstlane_b32 -> s[2:3] = oob ? EXEC : 0
            w.push(sop2(0x11, 0, 0, 2)); // s_or_b64 s[0:1], s[0:1], s[2:3]
            w.push(sop2(0x11, 2, 4, 6)); // s_or_b64 s[2:3], s[4:5], s[6:7]
            w.push(sop2(0x11, 0, 2, 0)); // s_or_b64 s[0:1], s[2:3], s[0:1]
            w.extend(vop3(0x101, 6, 128, 129, 0)); // v_cndmask_b32 v6, 0, 1, s[0:1]
            w.push(vop1(0x002, 0, 256 + 6)); // v_readfirstlane_b32 s0, v6
            w.push(sop2(0x0E, 0, 129, 0)); // s_and_b32 s0, 1, s0
            w.push(sopc(0x06, 0, 129)); // s_cmp_eq_u32 s0, 1
            w.push(sop1(0x04, 0, 126)); // s_mov_b64 s[0:1], EXEC
            w.push(sop2(0x0B, 2, 126, 128)); // s_cselect_b64 s[2:3], EXEC, 0
            w.extend(vop3(0x101, 6, 22, 129, 2)); // v_cndmask_b32 v6, s22, 1, s[2:3]
            w.extend(vop3(0x101, 7, 28, 129, 2)); // v_cndmask_b32 v7, s28, 1, s[2:3]
            w.push(sop2(0x13, 4, 2, 193)); // s_xor_b64 s[4:5], s[2:3], -1
            w.push(vop1(0x002, 6, 256 + 6)); // v_readfirstlane_b32 s6, v6
            w.push(vop1(0x002, 7, 256 + 7)); // v_readfirstlane_b32 s7, v7
            w.push(vopc(0xD2, 0, 128)); // v_cmpx_eq_u32 0, v0
            let br_skip_alloc = w.len();
            w.push(sopp(0x08, 0)); // s_cbranch_execz BB_join (patched below)

            // The title's BB_alloc 6-inst template:
            w.push(sop2(0x1E, 7, 7, 128 + 12)); // s_lshl_b32 s7, s7, 12
            w.push(sop2(0x15, 106, 126, 2)); // s_andn2_b64 vcc, EXEC, s[2:3]
            w.push(sop2(0x10, 6, 7, 6)); // s_or_b32 s6, s7, s6
            w.push(s_mov_b32(124, 6)); // s_mov_b32 m0, s6
            w.push(sopp(0x10, 9)); // s_sendmsg GS_ALLOC_REQ (9)
            let br_skip_oob = w.len();
            w.push(sopp(0x07, 0)); // s_cbranch_vccnz BB_join (patched below)

            // The title's BB_oob (tid == 0 && oob):
            w.push(sopp(0x0A, 0)); // s_barrier
            w.push(vop1(0x038, 6, 129)); // v_bfrev_b32 v6, 1 -> 0x80000000
            w.extend([0xF800_08C0, 0x0000_0000]); // exp pos0 off, done
            w.extend([0xF800_0941, 0x0000_0006]); // exp prim v6, done

            // The title's BB_join (BB_real prim guard):
            let bb_join = w.len();
            w.push(sop1(0x04, 126, 0)); // s_mov_b64 EXEC, s[0:1]
            w.push(sopp(0x0A, 0)); // s_barrier
            w.push(vopc(0xC4, 0, 28)); // v_cmp_gt_u32 vcc, s28, v0
            w.push(sop2(0x0F, 0, 106, 4)); // s_and_b64 s[0:1], vcc, s[4:5]
            w.push(sop1(0x24, 6, 0)); // s_and_saveexec_b64 s[6:7], s[0:1]
            let br_skip_prim = w.len();
            w.push(sopp(0x08, 0)); // s_cbranch_execz BB_vert_chk (patched below)

            // BB_real prim export:
            w.extend([0xF800_0941, 0x0000_0003]); // exp prim v3, done

            // BB_vert_chk (BB_real vert guard):
            let bb_vert_chk = w.len();
            w.push(sop1(0x04, 126, 6)); // s_mov_b64 EXEC, s[6:7]
            w.push(vopc(0xC4, 0, 22)); // v_cmp_gt_u32 vcc, s22, v0
            w.push(sop2(0x0F, 0, 106, 4)); // s_and_b64 s[0:1], vcc, s[4:5]
            w.push(sop1(0x24, 0, 0)); // s_and_saveexec_b64 s[0:1], s[0:1]
            let br_skip_vert = w.len();
            w.push(sopp(0x08, 0)); // s_cbranch_execz BB_end (patched below)

            // BB_real vert export:
            w.extend([0xF800_08CF, 0x0101_0101]); // exp pos0 v1, v1, v1, v1, done

            // BB_end:
            let bb_end = w.len();
            w.push(S_ENDPGM);

            // Patch relative dword branch targets.
            let patch = |words: &mut [u32], at: usize, target: usize| {
                let rel = (target as isize - (at as isize + 1)) as i16 as u16;
                words[at] = (words[at] & 0xFFFF_0000) | u32::from(rel);
            };
            patch(&mut w, br_skip_alloc, bb_join);
            patch(&mut w, br_skip_oob, bb_join);
            patch(&mut w, br_skip_prim, bb_vert_chk);
            patch(&mut w, br_skip_vert, bb_end);

            let native = NativeProgram {
                stage: HwStage::Ms,
                wave64: true,
                vgprs: 8,
                layout: vec![RootParam {
                    root: RootType::Constants,
                    table_offset_dwords: 0,
                    sgprs: 2,
                    base_register: 0,
                    user_data: 0,
                    slot: 0,
                }],
                used: Vec::new(),
                io: StageIo::Ms(crate::native::MeshIo {
                    outputs: Vec::new(),
                    clip_cntl: 0,
                    threads: 128,
                    max_vertices: 128,
                    max_primitives: 128,
                    topology: 2,
                    lds_bytes: 0,
                }),
                code: w.iter().flat_map(|x| x.to_le_bytes()).collect(),
            };
            let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
            let st = structure::structure(&p).expect("structure");
            let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource");
            let stage_io = io::raise(&p, &native).expect("io");
            let pos = super::super::container::SigElement {
                name: "SV_Position".into(),
                index: 0,
                kind: 3,
                comp: 9,
                interp: 0,
                row: Some(0),
                col: 0,
                cols: 4,
                usage: 15,
                half: false,
            };
            super::super::shader::recording(|| {
                lower::lower(&lower::Parts {
                    native: &native,
                    p: &p,
                    st: &st,
                    io: &stage_io,
                    res: &res,
                    inputs: Vec::new(),
                    outputs: vec![pos],
                    prims: Vec::new(),
                    mesh_stride: 128,
                })
                .expect("lower the title's mesh")
            })
        };

        // 1. The title's mesh shader: pure group-uniform counts via MeshGroup (v5) +
        //    user data + v_cndmask_b32/v_readfirstlane_b32 `oob` (1,1)->(0,0) + Phase B!
        let (std_mesh, std_ops) = lower_title_mesh(false);
        validate_dxil(&std_mesh.dxil, "M1 standard mesh shader must pass DXIL validator");
        let std_cbuf = std_ops
            .iter()
            .position(|o| o == "cbufferLoadLegacy.i32")
            .expect("user-data cbuffer load");
        let std_counts = std_ops
            .iter()
            .position(|o| o == "setMeshOutputCounts")
            .expect("setMeshOutputCounts");
        assert!(
            std_counts > std_cbuf,
            "M1 must defer setMeshOutputCounts after user-data & compute: {std_ops:?}"
        );
        let std_umins_before = std_ops[..std_counts]
            .iter()
            .filter(|o| *o == "binary.i32")
            .count();
        assert!(
            std_umins_before >= 2,
            "M1 must clamp dynamic out_v/out_p before setMeshOutputCounts: {std_ops:?}"
        );
        assert!(
            !std_ops.iter().any(|o| o == "barrier"),
            "Pure uniform M1 must not emit an LDS broadcast barrier: {std_ops:?}"
        );
        let std_emits = std_ops.iter().filter(|o| *o == "emitIndices").count();
        assert_eq!(
            std_emits, 2,
            "Phase B must omit Phase-A pre-init emitIndices (leaving only BB_oob + BB_real): {std_ops:?}"
        );

        // 2. Multi-instance mesh shader: non-uniform `flat`-derived count cone
        //    with `tid == 0` guard -> M1 activates via Thread-0 LDS Broadcast + Phase A!
        let (inst_mesh, inst_ops) = lower_title_mesh(true);
        validate_dxil(&inst_mesh.dxil, "M1 LDS-broadcast mesh shader must pass DXIL validator");
        let inst_barrier = inst_ops
            .iter()
            .position(|o| o == "barrier")
            .expect("LDS broadcast barrier before setMeshOutputCounts");
        let inst_counts = inst_ops
            .iter()
            .position(|o| o == "setMeshOutputCounts")
            .expect("setMeshOutputCounts");
        assert!(
            inst_barrier < inst_counts,
            "Thread-0 LDS broadcast barrier must precede setMeshOutputCounts: {inst_ops:?}"
        );
        let inst_emits = inst_ops.iter().filter(|o| *o == "emitIndices").count();
        assert_eq!(
            inst_emits, 3,
            "LDS-broadcast M1 must keep Phase-A emitIndices pre-init (Phase A + BB_oob + BB_real): {inst_ops:?}"
        );
    }

    #[test]
    fn global_float_atomic_batch_preserves_bits_and_shrinks_cfg() {
        // v[1:2] = page zero, v3 = initial bits, v4 = operand. Alternate
        // min/max with one repeated address to exercise source ordering.
        let build = |separate: bool, wave64: bool| {
            let mut body = Vec::new();
            for off in [4, 8, 12, 16] {
                body.extend(buffer_store_dword(3, 8, off));
            }
            body.push(sopp(10, 0)); // s_barrier
            for (op, off, src) in [(63, 4, 4), (64, 8, 4), (63, 12, 4), (64, 16, 4), (64, 12, 3)] {
                if separate {
                    body.push(vop1(0x001, 4, sgpr(3))); // reload v4 between operations
                }
                body.extend([(0x37 << 26) | (op << 18) | (2 << 14) | off, (125 << 16) | (src << 8) | 1]);
            }
            let mut counts = (0, 0);
            let (shader, ops) = super::super::shader::recording(|| {
                build_cs_full(
                    &body,
                    false,
                    test_cs_io([1, 1, 1]),
                    wave64,
                    false,
                    None,
                    0,
                    (|_| {}, |l| counts = l.blocks_and_phis),
                )
            });
            let sites = ops.iter().filter(|op| *op == "atomicCompareExchange.i32").count();
            assert_eq!(sites, if separate { 5 } else { 1 });
            (shader, counts)
        };
        // Compare raw output words to the scalar DXIL operations on the
        // same backend, including both NaN payloads and signed-zero ties.
        let values = [0, 0x80000000, 0x40400000, 0xc0000000, 0x7f800000,
                      0xff800000, 1, 0x80000001, 0x7fc01234, 0xff801234];
        let cases: Vec<_> = values.into_iter()
            .flat_map(|a| values.into_iter().map(move |b| [0, 0, a, b]))
            .collect();
        let _one = super::super::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        for wave64 in [false, true] {
            let (single, before) = build(true, wave64);
            let (batch, after) = build(false, wave64);
            assert!(after.0 < before.0 && after.1 < before.1, "{before:?} -> {after:?}");

            run_on_capable_backends(device, |label, host| {
                let expected = run_and_read(host, &single, &cases, None, 5)?;
                let actual = run_and_read(host, &batch, &cases, None, 5)?;
                for ((case, a), b) in cases.iter().zip(expected.chunks_exact(5)).zip(actual.chunks_exact(5)) {
                    assert_eq!(&a[1..], &b[1..], "{label} {case:x?}");
                    if case[2..] == [0x40400000, 0xc0000000] {
                        assert_eq!(&b[1..], &[case[3], case[2], case[2], case[2]]);
                    }
                }
                Ok(())
            }).unwrap();
        }
    }

    #[test]
    fn s1a_memory_urem_sunk_and_raw_load_i32() {
        // Compute shader with `global_load_dword v0, v[1:2], off` (routes through `Lower::memory()`).
        let words: &[u32] = &[
            // v_mov_b32 v1, s0; v_mov_b32 v2, s1
            vop1(0x001, 1, 0),
            vop1(0x001, 2, 1),
            // global_load_dword v0, v[1:2], off (Encoding::Global, op 0x0C, saddr=NULL=125)
            (0x37u32 << 26) | (0x0C << 18) | (2 << 14),
            (125u32 << 16) | 1,
            // Store result to UAV in table at s[2:3]
            s_mov_b32(3, 0x80),
            s_load_dwordx4(4, 2)[0],
            s_load_dwordx4(4, 2)[1],
            buffer_store_dword(0, 4, 0)[0],
            buffer_store_dword(0, 4, 0)[1],
            S_ENDPGM,
        ];
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 4,
            layout: vec![
                RootParam {
                    root: RootType::Constants,
                    table_offset_dwords: 0,
                    sgprs: 2,
                    base_register: 0,
                    user_data: 0,
                    slot: 0,
                },
                RootParam {
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    sgprs: 1,
                    base_register: 0,
                    user_data: 2,
                    slot: 1,
                },
            ],
            used: vec![UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 2,
                slot: 1,
            }],
            io: StageIo::Cs(ComputeIo { rsrc2: 4 << 1, threads: [1, 1, 1] }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource");
        let stage_io = io::raise(&p, &native).expect("io");
        let (lowered, ops) = super::super::shader::recording(|| {
            lower::lower(&lower::Parts {
                native: &native,
                p: &p,
                st: &st,
                io: &stage_io,
                res: &res,
                inputs: Vec::new(),
                outputs: Vec::new(),
                prims: Vec::new(),
                mesh_stride: 0,
            })
            .expect("lower memory shader")
        });
        if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
            let mut copy = lowered.dxil.clone();
            v.validate(&mut copy)
                .expect("S1a sunk-URem memory() shader must pass DXIL validator");
        }
        assert!(
            !ops.iter().any(|o| o == "rawBufferLoad.f32"),
            "memory() directory and data loads must use rawBufferLoad.i32: {ops:?}"
        );
        assert!(
            ops.iter().any(|o| o == "rawBufferLoad.i32")
                && ops.iter().any(|o| o == "rawBufferStore.i32"),
            "expected rawBufferLoad.i32 and fault rawBufferStore.i32: {ops:?}"
        );
    }

    #[test]
    fn s3_shifted_and_umin_elision_small_vs_dynamic_offsets() {
        let lower_with_soffset = |soffset: u8| -> (lower::Lowered, Vec<String>) {
            // s_buffer_load_dword s16, s[8:11], soffset + 16 (SMEM op 0x08)
            let smem_load = [
                (0x3Du32 << 26) | (0x08 << 18) | (16u32 << 6) | (8u32 >> 1),
                (u32::from(soffset) << 25) | 16,
            ];
            let mut words: Vec<u32> = vec![s_mov_b32(1, 0x80), s_mov_b32(3, 0x80)];
            words.extend_from_slice(&s_load_dwordx4(8, 0));
            words.extend_from_slice(&s_load_dwordx4(12, 2));
            words.extend_from_slice(&smem_load);
            words.push(vop1(0x001, 0, 16));
            words.extend_from_slice(&buffer_store_dword(0, 12, 0));
            words.push(S_ENDPGM);
            let native = NativeProgram {
                stage: HwStage::Cs,
                wave64: false,
                vgprs: 2,
                layout: vec![
                    RootParam {
                        root: RootType::Table,
                        table_offset_dwords: 0,
                        sgprs: 1,
                        base_register: 0,
                        user_data: 0,
                        slot: 0,
                    },
                    RootParam {
                        root: RootType::Table,
                        table_offset_dwords: 0,
                        sgprs: 1,
                        base_register: 0,
                        user_data: 2,
                        slot: 1,
                    },
                    RootParam {
                        root: RootType::Constants,
                        table_offset_dwords: 0,
                        sgprs: 1,
                        base_register: 0,
                        user_data: 4,
                        slot: 2,
                    },
                ],
                used: vec![
                    UsedResource {
                        kind: ResourceType::Srv,
                        root: RootType::Table,
                        table_offset_dwords: 0,
                        lower_bound: 0,
                        stride: 0,
                        dwords: 4,
                        user_data: 0,
                        slot: 0,
                    },
                    UsedResource {
                        kind: ResourceType::Uav,
                        root: RootType::Table,
                        table_offset_dwords: 0,
                        lower_bound: 0,
                        stride: 0,
                        dwords: 4,
                        user_data: 2,
                        slot: 1,
                    },
                ],
                io: StageIo::Cs(ComputeIo { rsrc2: 5 << 1, threads: [1, 1, 1] }),
                code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
            };
            let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
            let st = structure::structure(&p).expect("structure");
            let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource");
            let stage_io = io::raise(&p, &native).expect("io");
            super::super::shader::recording(|| {
                lower::lower(&lower::Parts {
                    native: &native,
                    p: &p,
                    st: &st,
                    io: &stage_io,
                    res: &res,
                    inputs: Vec::new(),
                    outputs: Vec::new(),
                    prims: Vec::new(),
                    mesh_stride: 0,
                })
                .expect("lower")
            })
        };

        let _limit = VIEW_LIMIT_LOCK.read().unwrap_or_else(|e| e.into_inner());
        // Constant small offset (16 <= 0xffc0, soffset = NULL = 125):
        // omits BOTH `shifted()` wrap check AND `UMin(0x7fff_ffc0)` on the SRV load!
        let (small, small_ops) = lower_with_soffset(125);
        // Dynamic unproven offset (soffset = s4 user constant):
        // preserves BOTH `shifted()` wrap check AND `UMin(0x7fff_ffc0)` Blackwell hang guard!
        let (dyn_s, dyn_ops) = lower_with_soffset(4);
        if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
            let mut c1 = small.dxil.clone();
            v.validate(&mut c1).expect("S3 small-offset shader must validate");
            let mut c2 = dyn_s.dxil.clone();
            v.validate(&mut c2).expect("S3 dynamic-offset shader must validate");
        }
        let small_umins = small_ops.iter().filter(|o| *o == "binary.i32").count();
        let dyn_umins = dyn_ops.iter().filter(|o| *o == "binary.i32").count();
        assert_eq!(
            dyn_umins,
            small_umins + 1,
            "small constant offset must omit UMin(0x7fffffc0) while dynamic offset keeps it (small={small_umins}, dyn={dyn_umins})"
        );
    }

    /// `v_mul_legacy_f32` gives +0 whenever a factor is ±0, whatever the sign of the
    /// other, with every `LARP_HOST_FLOAT` bit: a plain product would give -0 for a
    /// negative factor times +0, or a positive one times -0, which a later reciprocal,
    /// `sign` or `< 0` tells apart.
    #[test]
    fn legacy_mul_of_zero_is_plus_zero_whatever_the_signs() {
        let (p0, n0) = (0.0f32.to_bits(), (-0.0f32).to_bits());
        let neg3 = (-3i32) as u32;
        // Both factors finite: `v_cvt_f32_i32` of `v1` and of `v2`.
        let finite_both = [
            vop1(0x005, 3, 256 + 1),
            vop1(0x005, 4, 256 + 2),
            host_float_tests::vop2(0x07, 0, 4, 256 + 3), // v_mul_legacy_f32 v0, v3, v4
        ];
        let finite_both_cases = [[neg3, 0, 0, 0], [3, 0, 0, 0], [0, neg3, 0, 0], [neg3, 2, 0, 0]];
        let finite_both_want = [p0, p0, p0, (-6.0f32).to_bits()];
        // One factor finite (`v_cvt_f32_i32 v1`), the other the raw bits of `v2`.
        let finite_one = [
            vop1(0x005, 3, 256 + 1),
            host_float_tests::vop2(0x07, 0, 2, 256 + 3), // v_mul_legacy_f32 v0, v3, v2
        ];
        let finite_one_cases = [
            [neg3, p0, 0, 0],
            [5, n0, 0, 0],
            [neg3, n0, 0, 0],
            [0, f32::NEG_INFINITY.to_bits(), 0, 0],
            [5, 3.0f32.to_bits(), 0, 0],
        ];
        let finite_one_want = [p0, p0, p0, p0, 15.0f32.to_bits()];
        // A nonzero constant factor (inline -2.0) times the raw bits of `v2`.
        let constant = [host_float_tests::vop2(0x07, 0, 2, 245)]; // v_mul_legacy_f32 v0, -2.0, v2
        let constant_cases = [[0, p0, 0, 0], [0, n0, 0, 0], [0, 3.0f32.to_bits(), 0, 0]];
        let constant_want = [p0, p0, (-6.0f32).to_bits()];
        for bits in [0, 2, 7] {
            for (what, body, cases, want) in [
                ("finite * finite", &finite_both[..], &finite_both_cases[..], &finite_both_want[..]),
                ("finite * any", &finite_one[..], &finite_one_cases[..], &finite_one_want[..]),
                ("-2.0 * any", &constant[..], &constant_cases[..], &constant_want[..]),
            ] {
                for (backend, got) in host_float_tests::eval_shader(bits, body, cases) {
                    for ((case, &g), &w) in cases.iter().zip(&got).zip(want) {
                        assert_eq!(
                            g, w,
                            "{backend} LARP_HOST_FLOAT={bits} {what} {case:x?}: got {g:#010x}, want {w:#010x}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn s5_raw_buffer_load_i32_and_finite_legacy_mul() {
        // 1. legacy_mul of `v_cvt_f32_i32 v3, v1` (provably finite) and `v2` (unproven
        // dynamic, may be Inf/NaN/0). A finite factor alone drops neither compare (the
        // other's zero sets the sign of a plain product), so bit 1 of `LARP_HOST_FLOAT`
        // leaves the DXIL as it is.
        let body = [
            vop1(0x005, 3, 256 + 1), // v_cvt_f32_i32 v3, v1
            host_float_tests::vop2(0x07, 0, 2, 256 + 3), // v_mul_legacy_f32 v0, v3, v2
        ];
        let d0 = host_float_tests::with_float_bits(0, || build_valu_cs(&body).dxil);
        let d2 = host_float_tests::with_float_bits(2, || build_valu_cs(&body).dxil);
        assert_eq!(d0, d2, "a finite factor alone must not change legacy_mul under bit 1");
        // Hardware/WARP bit-exactness on edge cases (0 * Inf == +0.0, 0 * NaN == +0.0, 5 * 0 == +0.0, 5 * 3 == 15):
        let cases = [
            [0u32, f32::INFINITY.to_bits(), 0, 0],
            [0u32, f32::NEG_INFINITY.to_bits(), 0, 0],
            [0u32, 0x7FC0_0000, 0, 0],
            [5u32, 0.0f32.to_bits(), 0, 0],
            [5u32, 3.0f32.to_bits(), 0, 0],
            [5u32, f32::INFINITY.to_bits(), 0, 0],
        ];
        let expected = [
            0.0f32.to_bits(),
            0.0f32.to_bits(),
            0.0f32.to_bits(),
            0.0f32.to_bits(),
            15.0f32.to_bits(),
            f32::INFINITY.to_bits(),
        ];
        for (backend, got) in host_float_tests::eval_shader(2, &body, &cases) {
            for (idx, (&g, &want)) in got.iter().zip(&expected).enumerate() {
                assert_eq!(
                    g, want,
                    "{backend} finite legacy_mul case {idx} mismatch: got {g:#010x}, want {want:#010x}"
                );
            }
        }

        // 2. `rawBufferLoad.i32` (`ResRet.i32`) DXIL validation + live GPU execution:
        let (shader, ops) = super::super::shader::recording(|| build_valu_cs(&[vop1(0x001, 0, 256 + 1)]));
        if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
            let mut copy = shader.dxil.clone();
            v.validate(&mut copy)
                .expect("rawBufferLoad.i32 shader must pass DXIL validator");
        }
        assert!(
            ops.iter().any(|o| o == "rawBufferLoad.i32")
                && !ops.iter().any(|o| o == "rawBufferLoad.f32"),
            "buffer_load_dwordx4 must lower to rawBufferLoad.i32: {ops:?}"
        );
        let _one = super::super::host::GPU_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Ok(host) = device(false) {
            let pattern = [0xDEADBEEFu32, 0x7FC0_0001, 0x8000_0000, 0x1234_5678];
            let got = run(&host, &shader, &[pattern], None).expect("hardware rawBufferLoad.i32");
            assert_eq!(
                got[0], pattern[0],
                "hardware rawBufferLoad.i32 must preserve exact raw integer bits"
            );
        }
    }

    #[test]
    fn p3c1_table_raw_views_take_the_t253_shift_not_the_packed_bits() {
        struct ResetLimits(u32, u32);
        impl Drop for ResetLimits {
            fn drop(&mut self) {
                super::super::set_view_heap_limit(self.0);
                super::super::set_view_title_limit(self.1);
            }
        }

        let _gpu_lock = super::super::host::GPU_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let _limit_write = VIEW_LIMIT_LOCK.write().unwrap_or_else(|e| e.into_inner());
        let _reset = ResetLimits(
            super::super::view_heap_limit(),
            super::super::view_title_limit(),
        );

        let lower_program = |native: &NativeProgram| -> (HostShader, Vec<String>) {
            let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
            let st = structure::structure(&p).expect("structure");
            let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource");
            let stage_io = io::raise(&p, native).expect("io");
            let (l, ops) = super::super::shader::recording(|| {
                lower::lower(&lower::Parts {
                    native,
                    p: &p,
                    st: &st,
                    io: &stage_io,
                    res: &res,
                    inputs: Vec::new(),
                    outputs: Vec::new(),
                    prims: Vec::new(),
                    mesh_stride: 0,
                })
                .expect("lower")
            });
            let shader = HostShader {
                stage: HwStage::Cs,
                dxil: l.dxil,
                user_data: l.user_data,
                static_samplers: Vec::new(),
                samplers: l.samplers,
                root_cbvs: l.root_cbvs,
                root_srvs: l.root_srvs,
                root_uavs: l.root_uavs,
                root_indexed_views: res.root_indexed_views.clone(),
                half_views: l.half_views,
                half_accesses: l.half_accesses,
                lds_meetings: l.lds_meetings,
                constant_reads: l.constant_reads,
                slot_views: l.slot_views,
            };
            if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
                let mut copy = shader.dxil.clone();
                v.validate(&mut copy).expect("P3C-1 shader must pass DXIL validator");
            }
            (shader, ops)
        };

        let smem_buf = |op: u32, sdata: u8, sbase: u8, offset: u32| -> [u32; 2] {
            [
                (0x3Du32 << 26) | (op << 18) | (u32::from(sdata) << 6) | u32::from(sbase >> 1),
                (125u32 << 25) | (offset & 0x1F_FFFF),
            ]
        };

        // 1. Pure-table raw SRV (s[4:7], Table slot 0) + raw UAV (s[8:11], Table slot 1).
        let mut pure_words: Vec<u32> = vec![s_mov_b32(1, 0x80), s_mov_b32(3, 0x80)];
        pure_words.extend_from_slice(&s_load_dwordx4(4, 0));
        pure_words.extend_from_slice(&s_load_dwordx4(8, 2));
        pure_words.extend_from_slice(&smem_buf(0x08, 12, 4, 0)); // s_buffer_load_dword s12, s[4:7], 0
        pure_words.push(vop1(0x001, 0, sgpr(12)));
        pure_words.extend_from_slice(&buffer_store_dword(0, 8, 0));
        pure_words.push(S_ENDPGM);
        let pure_native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 4,
            layout: vec![
                RootParam {
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    sgprs: 1,
                    base_register: 0,
                    user_data: 0,
                    slot: 0,
                },
                RootParam {
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    sgprs: 1,
                    base_register: 0,
                    user_data: 2,
                    slot: 1,
                },
            ],
            used: vec![
                UsedResource {
                    kind: ResourceType::Srv,
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    lower_bound: 0,
                    stride: 0,
                    dwords: 4,
                    user_data: 0,
                    slot: 0,
                },
                UsedResource {
                    kind: ResourceType::Uav,
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    lower_bound: 0,
                    stride: 0,
                    dwords: 4,
                    user_data: 2,
                    slot: 1,
                },
            ],
            io: StageIo::Cs(ComputeIo { rsrc2: 4 << 1, threads: [1, 1, 1] }),
            code: pure_words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };

        // At VIEW_LIMIT = 0: no heap-index UMin. A table word's shift is its
        // slot's t253 dword (the bits packed into the word can be stale).
        super::super::set_view_heap_limit(0);
        super::super::set_view_title_limit(0);
        let (pure_nolim, nolim_ops) = lower_program(&pure_native);
        assert!(
            pure_nolim.root_srvs.contains(&super::super::SLOT_SHIFTS),
            "pure-table raw shader must read its shifts from SLOT_SHIFTS (t253): {:?}",
            pure_nolim.root_srvs
        );
        let nolim_umins = nolim_ops.iter().filter(|o| *o == "binary.i32").count();

        // At VIEW_LIMIT = 15, TITLE_LIMIT = 13 (heap_view_slot() = 14, NULL_SLOT = 15),
        // both list words clamp to the null slot, UMin(15): the raw SRV's
        // (`props == (11, 0)`, pure table) as well as the raw UAV's. A list word is read
        // at an offset the title computes, so neither is known to be in the heap.
        super::super::set_view_heap_limit(15);
        super::super::set_view_title_limit(13);
        let (pure_shader, lim_ops) = lower_program(&pure_native);
        assert!(
            pure_shader.root_srvs.contains(&super::super::SLOT_SHIFTS),
            "pure-table raw shader with VIEW_LIMIT must read its shifts from SLOT_SHIFTS (t253): {:?}",
            pure_shader.root_srvs
        );
        let lim_umins = lim_ops.iter().filter(|o| *o == "binary.i32").count();
        assert_eq!(
            lim_umins,
            nolim_umins + 2,
            "pure-table raw SRV and raw UAV must both keep the VIEW_LIMIT UMin (nolim={nolim_umins}, lim={lim_umins})"
        );

        // Reads of the pure-table raw SRV wider or narrower than one dword, each
        // stored to the UAV from byte 0: `s_buffer_load_dwordx4`, `buffer_load_dwordx4`,
        // and `buffer_load_ubyte` at byte 0 with `buffer_load_ushort` at byte 2.
        let pure_reading = |load: &[u32], dwords: u8| {
            let mut code: Vec<u32> = vec![s_mov_b32(1, 0x80), s_mov_b32(3, 0x80)];
            code.extend_from_slice(&s_load_dwordx4(4, 0));
            code.extend_from_slice(&s_load_dwordx4(8, 2));
            code.extend_from_slice(load);
            code.extend((0..dwords).flat_map(|k| buffer_store_dword(k, 8, 4 * u16::from(k))));
            code.push(S_ENDPGM);
            let code = code.iter().flat_map(|w| w.to_le_bytes()).collect();
            lower_program(&NativeProgram { code, ..pure_native.clone() }).0
        };
        let scalar_x4 = {
            let mut load = smem_buf(0x0A, 12, 4, 0).to_vec();
            load.extend((0..4u8).map(|k| vop1(0x001, k, sgpr(12 + k))));
            pure_reading(&load, 4)
        };
        let vector_x4 = pure_reading(&mubuf(0x0E, 0, 0, 4, false, 0), 4);
        let narrow = pure_reading(&[mubuf(0x08, 0, 0, 4, false, 0), mubuf(0x0A, 1, 0, 4, false, 2)].concat(), 2);

        // 2. Mixed Table + ResourceHeap `Source::Phi` (`!through_tables(src, true)`):
        //    MUST fall back cleanly to `t253` (`SLOT_SHIFTS`) with `index & 0xCFFF_FFFF`.
        let mut mixed_words: Vec<u32> = vec![s_mov_b32(3, 0x80), s_mov_b32(5, 0x80), s_mov_b32(7, 0x80)];
        mixed_words.extend_from_slice(&s_load_dwordx4(8, 2)); // Table SRV
        mixed_words.extend_from_slice(&s_load_dwordx4(12, 6)); // Table UAV
        mixed_words.push(0xBF00_0000 | (0x06 << 16) | (128 << 8)); // s_cmp_eq_u32 s0, 0
        mixed_words.push(0xBF80_0000 | (4 << 16) | 2); // s_cbranch_scc0 +2 (skip ResourceHeap load when s0 != 0)
        mixed_words.extend_from_slice(&[
            (0x3D << 26) | (0x02 << 18) | (8 << 6) | (4 >> 1),
            (125 << 25) | (3 * 32),
        ]); // ResourceHeap SRV at slot 3 (byte offset 96)
        mixed_words.extend_from_slice(&mubuf(0x0C, 0, 0, 8, false, 0)); // buffer_load_dword v0, off, s[8:11], 0
        mixed_words.extend_from_slice(&buffer_store_dword(0, 12, 0));
        mixed_words.push(S_ENDPGM);
        let mixed_native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 4,
            layout: vec![
                RootParam {
                    root: RootType::Constants,
                    table_offset_dwords: 0,
                    sgprs: 1,
                    base_register: 0,
                    user_data: 0,
                    slot: 0,
                },
                RootParam {
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    sgprs: 1,
                    base_register: 0,
                    user_data: 2,
                    slot: 0,
                },
                RootParam {
                    root: RootType::ResourceHeap,
                    table_offset_dwords: 0,
                    sgprs: 1,
                    base_register: 0,
                    user_data: 4,
                    slot: 2,
                },
                RootParam {
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    sgprs: 1,
                    base_register: 0,
                    user_data: 6,
                    slot: 1,
                },
            ],
            used: vec![
                UsedResource {
                    kind: ResourceType::Srv,
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    lower_bound: 0,
                    stride: 0,
                    dwords: 4,
                    user_data: 2,
                    slot: 0,
                },
                UsedResource {
                    kind: ResourceType::Uav,
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    lower_bound: 0,
                    stride: 0,
                    dwords: 4,
                    user_data: 6,
                    slot: 1,
                },
            ],
            io: StageIo::Cs(ComputeIo { rsrc2: 8 << 1, threads: [1, 1, 1] }),
            code: mixed_words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let (mixed_shader, _) = lower_program(&mixed_native);
        assert!(
            mixed_shader.root_srvs.contains(&super::super::SLOT_SHIFTS),
            "mixed Table + ResourceHeap Phi must fall back to SLOT_SHIFTS (t253): {:?}",
            mixed_shader.root_srvs
        );

        // 3. End-to-end GPU execution (hardware & WARP):
        //    - t253 shifts 0, 4, 8, 12 under a stale packed shift + BYTES_IN_HEAP on pure-table raw SRV
        //    - t253 shift 8 under a stale packed shift on pure-table raw UAV
        //    - Guardrail B: CONSTANTS_IN_HEAP | 2 on raw UAV clamps via UMin(15) to NULL_SLOT (slot 2 untouched!)
        //    - Mixed Table + ResourceHeap Phi fallback through t253
        //    - A raw SRV list word past the heap reads the null view (slot 15 a null SRV
        //      while `null_srv_at_limit` is set, else a null UAV)
        let null_srv_at_limit = std::cell::Cell::new(false);
        // Dword `b / 4` of the SRVs' buffer holds `b` in its low half; the rest is zero.
        const SRC_DATA: [u32; 8] = [
            0x1111_0000,
            0x2222_0004,
            0x3333_0008,
            0x4444_000C,
            0x5555_0010,
            0x6666_0014,
            0x7777_0018,
            0x8888_001C,
        ];
        let src_dword = |byte: u32| SRC_DATA.get(byte as usize / 4).copied().unwrap_or(0);
        let run_p3c1 = |host: &Host,
                        shader: &HostShader,
                        t252_words: &[u32],
                        t253_words: &[u32],
                        const0: u32,
                        heap_byte_off: u32|
         -> Result<(Vec<u32>, u32), String> {
            let (root, pso) = host.compute_pipeline(shader)?;
            let device = &host.device;
            // SAFETY: D3D12 objects and buffers remain alive through fence completion.
            unsafe {
                let queue: ID3D12CommandQueue = device
                    .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                        Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                        ..Default::default()
                    })
                    .map_err(|e| e.to_string())?;
                let alloc: ID3D12CommandAllocator = device
                    .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                    .map_err(|e| e.to_string())?;
                let list: ID3D12GraphicsCommandList = device
                    .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)
                    .map_err(|e| e.to_string())?;

                let src_buf = buffer(device, 256, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
                let mut p = std::ptr::null_mut();
                src_buf.Map(0, None, Some(&mut p)).map_err(|e| e.to_string())?;
                let src_data = SRC_DATA;
                std::ptr::write_bytes(p.cast::<u8>(), 0, 256);
                std::ptr::copy_nonoverlapping(src_data.as_ptr(), p.cast::<u32>(), src_data.len());
                src_buf.Unmap(0, None);

                let zeros = buffer(device, 256, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
                zeros.Map(0, None, Some(&mut p)).map_err(|e| e.to_string())?;
                std::ptr::write_bytes(p.cast::<u8>(), 0, 256);
                zeros.Unmap(0, None);

                let sentinel_init = buffer(device, 64, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
                sentinel_init.Map(0, None, Some(&mut p)).map_err(|e| e.to_string())?;
                for i in 0..16 {
                    p.cast::<u32>().add(i).write(0xDEAD_BEEF);
                }
                sentinel_init.Unmap(0, None);

                let out_buf = buffer(device, 64, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_DEST);
                let sentinel_buf = buffer(device, 64, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_DEST);
                let back_out = buffer(device, 64, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
                let back_sentinel = buffer(device, 64, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);

                let lists = buffer(device, 256, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
                lists.Map(0, None, Some(&mut p)).map_err(|e| e.to_string())?;
                std::ptr::write_bytes(p.cast::<u8>(), 0, 256);
                std::ptr::copy_nonoverlapping(t252_words.as_ptr(), p.cast::<u32>(), t252_words.len());
                lists.Unmap(0, None);

                let shifts_bytes = (t253_words.len() * 4).max(256);
                let shifts =
                    buffer(device, shifts_bytes as u64, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
                shifts.Map(0, None, Some(&mut p)).map_err(|e| e.to_string())?;
                std::ptr::write_bytes(p.cast::<u8>(), 0, shifts_bytes);
                std::ptr::copy_nonoverlapping(t253_words.as_ptr(), p.cast::<u32>(), t253_words.len());
                shifts.Unmap(0, None);

                let heap: ID3D12DescriptorHeap = device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                        NumDescriptors: 16,
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        NodeMask: 0,
                    })
                    .map_err(|e| e.to_string())?;
                let samplers: ID3D12DescriptorHeap = device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
                        NumDescriptors: 1,
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        NodeMask: 0,
                    })
                    .map_err(|e| e.to_string())?;

                let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
                let cpu = heap.GetCPUDescriptorHandleForHeapStart();
                let at = |slot: usize| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu.ptr + slot * step };

                let raw_srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
                    Format: DXGI_FORMAT_R32_TYPELESS,
                    ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                    Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                        Buffer: D3D12_BUFFER_SRV {
                            FirstElement: 0,
                            NumElements: 64,
                            Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                            ..Default::default()
                        },
                    },
                };
                let null_srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
                    Format: DXGI_FORMAT_R32_TYPELESS,
                    ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                    Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                        Buffer: D3D12_BUFFER_SRV {
                            FirstElement: 0,
                            NumElements: 0,
                            Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                            ..Default::default()
                        },
                    },
                };
                let raw_uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                    Format: DXGI_FORMAT_R32_TYPELESS,
                    ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                    Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                        Buffer: D3D12_BUFFER_UAV {
                            FirstElement: 0,
                            NumElements: 16,
                            Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                            ..Default::default()
                        },
                    },
                };
                let null_uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                    Format: DXGI_FORMAT_R32_TYPELESS,
                    ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                    Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                        Buffer: D3D12_BUFFER_UAV {
                            FirstElement: 0,
                            NumElements: 0,
                            Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                            ..Default::default()
                        },
                    },
                };

                for s in 0..16 {
                    device.CreateShaderResourceView(None::<&ID3D12Resource>, Some(&null_srv), at(s));
                }
                // Slot 0 & Slot 3 & Slot 14 (`heap_view_slot() == 14`): raw SRV of `src_buf`.
                device.CreateShaderResourceView(&src_buf, Some(&raw_srv), at(0));
                device.CreateShaderResourceView(&src_buf, Some(&raw_srv), at(3));
                device.CreateShaderResourceView(&src_buf, Some(&raw_srv), at(14));
                // Slot 1: raw UAV of `out_buf`; Slot 2: raw UAV of `sentinel_buf`.
                device.CreateUnorderedAccessView(&out_buf, None::<&ID3D12Resource>, Some(&raw_uav), at(1));
                device.CreateUnorderedAccessView(&sentinel_buf, None::<&ID3D12Resource>, Some(&raw_uav), at(2));
                // Slot 15 (`VIEW_LIMIT`): null raw UAV, or the null raw SRV from above.
                if !null_srv_at_limit.get() {
                    device.CreateUnorderedAccessView(None::<&ID3D12Resource>, None::<&ID3D12Resource>, Some(&null_uav), at(15));
                }

                list.CopyBufferRegion(&out_buf, 0, &zeros, 0, 64);
                list.CopyBufferRegion(&sentinel_buf, 0, &sentinel_init, 0, 64);
                list.ResourceBarrier(&[
                    transition(&out_buf, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                    transition(&sentinel_buf, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                ]);

                list.SetDescriptorHeaps(&[Some(heap.clone()), Some(samplers.clone())]);
                list.SetComputeRootSignature(&root);
                list.SetPipelineState(&pso);

                let mut views: Vec<(u8, u8)> = shader
                    .root_cbvs
                    .iter()
                    .map(|&r| (r, 0))
                    .chain(shader.root_srvs.iter().map(|&r| (r, 1)))
                    .chain(shader.root_uavs.iter().map(|&r| (r, 2)))
                    .collect();
                views.sort_unstable();
                views.dedup();
                let zero_va = zeros.GetGPUVirtualAddress();
                let mut scratch = Vec::new();
                for (k, &(slot, kind)) in views.iter().enumerate() {
                    let param = 1 + k as u32;
                    match kind {
                        0 => list.SetComputeRootConstantBufferView(param, zero_va),
                        1 if slot == super::super::SLOT_TABLES => {
                            list.SetComputeRootShaderResourceView(param, lists.GetGPUVirtualAddress());
                        }
                        1 if slot == super::super::SLOT_SHIFTS => {
                            list.SetComputeRootShaderResourceView(param, shifts.GetGPUVirtualAddress());
                        }
                        1 => list.SetComputeRootShaderResourceView(param, zero_va),
                        _ => {
                            let b = buffer(device, 1 << 16, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
                            list.SetComputeRootUnorderedAccessView(param, b.GetGPUVirtualAddress());
                            scratch.push(b);
                        }
                    }
                }

                let dwords = shader.user_data_dwords().max(1) as usize;
                let mut ud = vec![0u32; dwords];
                for u in &shader.user_data {
                    ud[u.index as usize] = match (u.root, u.slot) {
                        (RootType::Constants, 0) => const0,
                        (RootType::Table, 0) => 0,
                        (RootType::Table, 1) => 32,
                        (RootType::ResourceHeap, 2) => heap_byte_off,
                        (RootType::Other(crate::emit::USER_ZERO), 0) => 0,
                        other => return Err(format!("unexpected user data {other:?}")),
                    };
                }
                list.SetComputeRoot32BitConstants(0, ud.len() as u32, ud.as_ptr().cast(), 0);
                list.Dispatch(1, 1, 1);

                list.ResourceBarrier(&[
                    transition(&out_buf, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE),
                    transition(&sentinel_buf, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE),
                ]);
                list.CopyBufferRegion(&back_out, 0, &out_buf, 0, 64);
                list.CopyBufferRegion(&back_sentinel, 0, &sentinel_buf, 0, 64);
                list.Close().map_err(|e| e.to_string())?;
                queue.ExecuteCommandLists(&[Some(list.cast().map_err(|e| e.to_string())?)]);
                let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).map_err(|e| e.to_string())?;
                queue.Signal(&fence, 1).map_err(|e| e.to_string())?;
                let start = std::time::Instant::now();
                while fence.GetCompletedValue() < 1 {
                    if let Err(e) = device.GetDeviceRemovedReason() {
                        return Err(format!("device removed: {e}"));
                    }
                    if start.elapsed().as_secs() > 60 {
                        return Err("P3C-1 dispatch did not complete".to_owned());
                    }
                    std::thread::yield_now();
                }

                back_out.Map(0, None, Some(&mut p)).map_err(|e| e.to_string())?;
                let out = std::slice::from_raw_parts(p.cast::<u32>(), 16).to_vec();
                back_out.Unmap(0, None);
                back_sentinel.Map(0, None, Some(&mut p)).map_err(|e| e.to_string())?;
                let sentinel = p.cast::<u32>().read();
                back_sentinel.Unmap(0, None);
                Ok((out, sentinel))
            }
        };

        for (label, warp) in [("hardware", false), ("warp", true)] {
            let host = match device(warp) {
                Ok(h) => h,
                Err(_) => continue,
            };
            // Pure-table shifts 0, 4, 8, 12 from t253 (slot 0), each under a table word whose
            // packed bits hold another shift: the slot's view was remade after the word was
            // built, so only t253 matches the view the dispatch reads. The UAV (slot 1) has 0.
            let poison_t253 = [12u32, 0, 12, 12];
            for (shift, want) in [
                (0u32, 0x1111_0000u32),
                (4, 0x2222_0004),
                (8, 0x3333_0008),
                (12, 0x4444_000C),
            ] {
                let stale = (shift + 4) % 16;
                let word = ((stale >> 2) << 28) | 0;
                let t253 = [shift, 0, 12, 12];
                let (out, sentinel) = run_p3c1(&host, &pure_shader, &[word, 1], &t253, 0, 0)
                    .unwrap_or_else(|e| panic!("{label} pure shift {shift}: {e}"));
                assert_eq!(out[0], want, "{label}: pure-table shift={shift} under packed {stale} mismatch");
                assert_eq!(sentinel, 0xDEAD_BEEF, "{label}: sentinel corrupted on shift={shift}");
            }
            // Pure-table BYTES_IN_HEAP at offset 16 bytes (units = 1 -> slot 14 byte 16).
            let (out, sentinel) = run_p3c1(
                &host,
                &pure_shader,
                &[super::super::BYTES_IN_HEAP | 1, 1],
                &poison_t253,
                0,
                0,
            )
            .unwrap_or_else(|e| panic!("{label} BYTES_IN_HEAP: {e}"));
            assert_eq!(out[0], 0x5555_0010, "{label}: BYTES_IN_HEAP offset 16 mismatch");
            assert_eq!(sentinel, 0xDEAD_BEEF);

            // Bits 28..29 (`BYTES_PLACE`) start the bytes 4, 8 or 12 bytes into their unit,
            // for every width of read.
            for (units, place) in [(0u32, 1u32), (0, 2), (0, 3), (1, 1), (1, 3)] {
                let word = super::super::BYTES_IN_HEAP | place << 28 | units;
                let byte = 16 * units + 4 * place;
                let case = format!("{label} BYTES_IN_HEAP units {units} place {place}");
                let run = |shader: &HostShader| {
                    let (out, sentinel) = run_p3c1(&host, shader, &[word, 1], &poison_t253, 0, 0)
                        .unwrap_or_else(|e| panic!("{case}: {e}"));
                    assert_eq!(sentinel, 0xDEAD_BEEF, "{case}: sentinel corrupted");
                    out
                };
                assert_eq!(run(&pure_shader)[0], src_dword(byte), "{case}: scalar dword");
                let want4: Vec<u32> = (0..4).map(|k| src_dword(byte + 4 * k)).collect();
                assert_eq!(run(&scalar_x4)[..4], want4[..], "{case}: scalar dwordx4");
                assert_eq!(run(&vector_x4)[..4], want4[..], "{case}: vector dwordx4");
                let out = run(&narrow);
                assert_eq!(out[0], src_dword(byte) & 0xFF, "{case}: ubyte at byte 0");
                assert_eq!(out[1], src_dword(byte) >> 16, "{case}: ushort at byte 2");
            }

            // Pure-table raw UAV t253 shift = 8 under a stale packed 4 (writes byte 8 -> out[2],
            // leaves out[0] and out[1] == 0).
            let (out, sentinel) = run_p3c1(&host, &pure_shader, &[0, (1 << 28) | 1], &[0, 8, 12, 12], 0, 0)
                .unwrap_or_else(|e| panic!("{label} raw UAV shift=8: {e}"));
            assert_eq!(out[1], 0, "{label}: raw UAV t253 shift=8 must not take the packed 4");
            assert_eq!(out[0], 0, "{label}: raw UAV shift=8 must not write byte 0");
            assert_eq!(out[2], 0x1111_0000, "{label}: raw UAV shift=8 must write byte 8 (out[2])");
            assert_eq!(sentinel, 0xDEAD_BEEF);

            // Guardrail B: CONSTANTS_IN_HEAP | 2 (`0x8000_0002`) on raw UAV (`props != (11, 0)`)
            // MUST preserve bit 31 (`& 0xCFFF_FFFF`) and clamp via UMin(15) to NULL_SLOT (slot 15),
            // NEVER indexing live sentinel slot 2!
            let (out, sentinel) = run_p3c1(
                &host,
                &pure_shader,
                &[0, super::super::CONSTANTS_IN_HEAP | 2],
                &poison_t253,
                0,
                0,
            )
            .unwrap_or_else(|e| panic!("{label} CONSTANTS_OTHER_KIND UAV: {e}"));
            assert_eq!(out[0], 0, "{label}: CONSTANTS_OTHER_KIND UAV must not write out_buf");
            assert_eq!(
                sentinel, 0xDEAD_BEEF,
                "{label}: CONSTANTS_OTHER_KIND UAV must clamp to NULL_SLOT and NEVER overwrite slot 2!"
            );

            // Mixed Table + ResourceHeap Phi fallback through t253 (slot 0 -> shift 4, slot 3 -> shift 8).
            let mixed_t253 = [4u32, 0, 0, 8];
            let (out_tbl, _) = run_p3c1(
                &host,
                &mixed_shader,
                &[(1 << 28) | 0, 1],
                &mixed_t253,
                1,      // s0 != 0 -> Table arm (slot 0 with packed shift 4 stripped by 0xCFFF_FFFF -> t253[0] = 4)
                3 * 32, // ResourceHeap slot 3
            )
            .unwrap_or_else(|e| panic!("{label} mixed Table arm: {e}"));
            assert_eq!(out_tbl[0], 0x2222_0004, "{label}: mixed Phi Table arm mismatch");

            let (out_heap, _) = run_p3c1(
                &host,
                &mixed_shader,
                &[(1 << 28) | 0, 1],
                &mixed_t253,
                0,      // s0 == 0 -> ResourceHeap arm (slot 3 -> t253[3] = 8)
                3 * 32, // ResourceHeap slot 3
            )
            .unwrap_or_else(|e| panic!("{label} mixed ResourceHeap arm: {e}"));
            assert_eq!(out_heap[0], 0x3333_0008, "{label}: mixed Phi ResourceHeap arm mismatch");

            let (out_inheap, _) = run_p3c1(
                &host,
                &mixed_shader,
                &[super::super::BYTES_IN_HEAP | 1, 1],
                &mixed_t253,
                1,      // s0 != 0 -> Table arm with BYTES_IN_HEAP | 1 -> slot 14 byte 16
                3 * 32,
            )
            .unwrap_or_else(|e| panic!("{label} mixed BYTES_IN_HEAP arm: {e}"));
            assert_eq!(out_inheap[0], 0x5555_0010, "{label}: mixed Phi BYTES_IN_HEAP arm mismatch");
            let (out_placed, _) = run_p3c1(
                &host,
                &mixed_shader,
                &[super::super::BYTES_IN_HEAP | 2 << 28 | 1, 1],
                &mixed_t253,
                1,      // s0 != 0 -> Table arm, units 1 place 2 -> slot 14 byte 24
                3 * 32,
            )
            .unwrap_or_else(|e| panic!("{label} mixed placed BYTES_IN_HEAP arm: {e}"));
            assert_eq!(out_placed[0], src_dword(24), "{label}: mixed Phi BYTES_IN_HEAP place 2 mismatch");

            // A raw SRV list word whose slot lies past the heap (a read one entry past a
            // list finds whatever the title keeps there) reads the null view at
            // VIEW_LIMIT, not slot `0x0FFF_FFF0` of a 16-slot heap. Slots 0, 3 and 14 hold
            // `src_buf`, so a read of a live slot would not give 0. Its shift is read at the
            // slot clamped into t253, which is as long as the layer's (`SLOT_STRIDES_COUNT`).
            let full_t253 = vec![0u32; super::super::SLOT_STRIDES_COUNT as usize];
            null_srv_at_limit.set(true);
            for word in [16u32, 0x0FFF_FFF0, (3 << 28) | 0x0FFF_FFF0] {
                let (out, sentinel) = run_p3c1(&host, &pure_shader, &[word, 1], &full_t253, 0, 0)
                    .unwrap_or_else(|e| panic!("{label} raw SRV word {word:#010x} past the heap: {e}"));
                assert_eq!(out[0], 0, "{label}: raw SRV word {word:#010x} past the heap must read the null view");
                assert_eq!(sentinel, 0xDEAD_BEEF, "{label}: sentinel corrupted on word {word:#010x}");
            }
            null_srv_at_limit.set(false);
        }
    }

    #[test]
    fn p4_1_hoisted_mesh_alloc_pure_cone_and_empty_early_return() {
        let sop2 = |op: u32, sdst: u8, src0: u8, src1: u8| -> u32 {
            (2u32 << 30)
                | (op << 23)
                | (u32::from(sdst) << 16)
                | (u32::from(src1) << 8)
                | u32::from(src0)
        };
        let sopc = |op: u32, src0: u8, src1: u8| -> u32 {
            0xBF00_0000 | (op << 16) | (u32::from(src1) << 8) | u32::from(src0)
        };

        let lower_hoisted_mesh = |with_global_store: bool| -> (lower::Lowered, Vec<String>) {
            let mut words: Vec<u32> = vec![
                // Early compute BEFORE late-scheduled `prims = s9 + 1` and `GS_ALLOC_REQ`:
                vop1(0x001, 1, 242),     // v_mov_b32 v1, 1.0
                vop1(0x036, 1, vgpr(1)), // v_cos_f32 v1, v1 (`unary.f32`)
                vop1(0x001, 0, 128),     // v_mov_b32 v0, 0
            ];
            if with_global_store {
                // `Fields::Buffer` `buffer_store_dword` via Table UAV at s10 (external side effect!)
                words.push(s_mov_b32(11, 0x80));
                words.extend_from_slice(&s_load_dwordx4(16, 10));
                words.extend_from_slice(&buffer_store_dword(1, 16, 0));
            }
            // Late-scheduled `prims = prims_minus_1 + 1` (`s_add_u32 s12, s9, 1`)
            // right before the wave-0 `GS_ALLOC_REQ` branch:
            words.extend_from_slice(&[
                sop2(0x00, 12, 9, 129),       // s_add_u32 s12, s9, 1
                sop2(0x20, 10, 3, 128 + 24),  // s_lshr_b32 s10, s3 (MergedWaveInfo), 24
                sopc(0x06, 10, 128),          // s_cmp_eq_u32 s10, 0
                0xBF84_0004,                  // s_cbranch_scc0 +4
                // BB_alloc (wave 0 only):
                sop2(0x1E, 11, 12, 128 + 12), // s_lshl_b32 s11, s12, 12
                sop2(0x10, 11, 11, 8),        // s_or_b32 s11, s11, s8
                s_mov_b32(124, 11),           // s_mov_b32 m0, s11
                0xBF90_0009,                  // s_sendmsg GS_ALLOC_REQ (9)
                // BB_export:
                0xF800_0141,
                0x0000_0000, // exp prim v0
                0xF800_08CF,
                0x0101_0101, // exp pos0 v1, v1, v1, v1, done
                S_ENDPGM,
            ]);
            let native = NativeProgram {
                stage: HwStage::Ms,
                wave64: false,
                vgprs: 4,
                layout: vec![
                    RootParam {
                        root: RootType::Constants,
                        table_offset_dwords: 0,
                        sgprs: 2,
                        base_register: 0,
                        user_data: 0,
                        slot: 0,
                    },
                    RootParam {
                        root: RootType::Table,
                        table_offset_dwords: 0,
                        sgprs: 1,
                        base_register: 0,
                        user_data: 2,
                        slot: 1,
                    },
                ],
                used: vec![UsedResource {
                    kind: ResourceType::Uav,
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    lower_bound: 0,
                    stride: 0,
                    dwords: 4,
                    user_data: 2,
                    slot: 1,
                }],
                io: StageIo::Ms(crate::native::MeshIo {
                    outputs: Vec::new(),
                    clip_cntl: 0,
                    threads: 128,
                    max_vertices: 128,
                    max_primitives: 128,
                    topology: 2,
                    lds_bytes: 0,
                }),
                code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
            };
            let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
            let st = structure::structure(&p).expect("structure");
            let res =
                resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource");
            let stage_io = io::raise(&p, &native).expect("io");
            let pos = super::super::container::SigElement {
                name: "SV_Position".into(),
                index: 0,
                kind: 3,
                comp: 9,
                interp: 0,
                row: Some(0),
                col: 0,
                cols: 4,
                usage: 15,
                half: false,
            };
            super::super::shader::recording(|| {
                lower::lower(&lower::Parts {
                    native: &native,
                    p: &p,
                    st: &st,
                    io: &stage_io,
                    res: &res,
                    inputs: Vec::new(),
                    outputs: vec![pos],
                    prims: Vec::new(),
                    mesh_stride: 0,
                })
                .expect("lower P4-1 mesh")
            })
        };

        // 1. Pure mesh shader: `add(prims_minus_1, 1)` hoists ABOVE `v_cos_f32` (`unary.f32`)
        //    AND emits `if (out_v == 0) ret void` early return (`dxil_ret_count >= 2`).
        let (pure_mesh, pure_ops) = lower_hoisted_mesh(false);
        validate_dxil(&pure_mesh.dxil, "P4-1 hoisted pure mesh shader must pass DXIL validator");
        let counts_pos = pure_ops
            .iter()
            .position(|o| o == "setMeshOutputCounts")
            .expect("setMeshOutputCounts");
        let cos_pos = pure_ops
            .iter()
            .position(|o| o == "unary.f32")
            .expect("v_cos_f32 unary.f32");
        assert!(
            counts_pos < cos_pos,
            "P4-1 pure-cone hoist must emit setMeshOutputCounts before vertex compute (counts={counts_pos}, cos={cos_pos}): {pure_ops:?}"
        );
        let pure_rets = lower::dxil_ret_count(&pure_mesh.dxil);
        assert!(
            pure_rets >= 2,
            "P4-1 pure mesh shader must emit early-return `ret void` for empty meshlets (rets={pure_rets})"
        );

        // 2. Mesh shader with `Fields::Flat` `global_store_dword`:
        //    still hoists `setMeshOutputCounts`, but MUST disable early return (`rets == 1`)!
        let (store_mesh, store_ops) = lower_hoisted_mesh(true);
        validate_dxil(&store_mesh.dxil, "P4-1 global_store mesh shader must pass DXIL validator");
        let store_counts = store_ops
            .iter()
            .position(|o| o == "setMeshOutputCounts")
            .expect("setMeshOutputCounts");
        let store_cos = store_ops
            .iter()
            .position(|o| o == "unary.f32")
            .expect("v_cos_f32 unary.f32");
        assert!(
            store_counts < store_cos,
            "P4-1 global_store mesh shader should still hoist setMeshOutputCounts before compute: {store_ops:?}"
        );
        let store_rets = lower::dxil_ret_count(&store_mesh.dxil);
        assert_eq!(
            store_rets, 1,
            "P4-1 mesh shader with Fields::Flat global_store MUST disable early return (rets={store_rets})"
        );
    }

    #[test]
    fn p4_3_bdd_picker_avoids_reordered_blowup() {
        use crate::ir::Value;
        use crate::structure::{Atom, Bools, Reordered};

        let mut b = Bools::test_new();
        // Selectors born FIRST (0..4), 16 data inputs born AFTER (4..20).
        // Forward order: 16-way MUX has 31 nodes. Reversed order: ~65,535 nodes!
        let sels: Vec<_> = (0..4u32)
            .map(|k| b.test_atom(Atom::Lane(Value(k)), k as usize))
            .collect();
        let data: Vec<_> = (0..16u32)
            .map(|k| b.test_atom(Atom::Lane(Value(100 + k)), (4 + k) as usize))
            .collect();

        // Build 4-way MUX (`s0, s1` over `d0..d3`): 7 forward nodes, > 7 reversed nodes.
        let m4_lo = b.test_ite(sels[1], data[1], data[0]);
        let m4_hi = b.test_ite(sels[1], data[3], data[2]);
        let mux4 = b.test_ite(sels[0], m4_hi, m4_lo);

        // Build 16-way MUX (`s0..s3` over `d0..d15`): 31 forward nodes, ~65,535 reversed nodes.
        let mut level = data.clone();
        for &sel in sels.iter().rev() {
            let mut next = Vec::with_capacity(level.len() / 2);
            for pair in level.chunks_exact(2) {
                next.push(b.test_ite(sel, pair[1], pair[0]));
            }
            level = next;
        }
        let mux16 = level[0];
        let orig16 = b.uncached_ops(mux16, 512, |_| false);
        assert_eq!(orig16, 31, "16-way MUX in forward order must have 31 nodes");

        let small = b.and(sels[0], sels[1]);
        let not_s0 = b.not(sels[0]);
        assert_eq!(b.lookup_not(sels[0]), Some(not_s0));
        assert_eq!(b.lookup_not(not_s0), Some(sels[0]));

        let mut reordered = Reordered::new(&b);
        // 1. Exponential blowup on `mux16` MUST abort via per-call budget -> `None`.
        assert_eq!(
            reordered.import(&b, mux16),
            None,
            "Reordered::import must abort exponential MUX blowup within per-call budget"
        );
        // 2. Repeated import of the same blown-up node also returns `None` immediately.
        assert_eq!(reordered.import(&b, mux16), None);
        // 3. Budget abort MUST NOT poison `reordered`: importing `small` afterwards succeeds!
        let r_small = reordered
            .import(&b, small)
            .expect("per-call budget abort must NOT poison Reordered for subsequent small nodes");
        assert_eq!(reordered.uncached_ops(r_small, 64, |_| false), 2);

        // 4. For `mux4` (fits in budget 64), `reordered` has strictly MORE uncached ops than
        //    `st.bools`, so `lower.rs::boolean`'s `reordered_ops <= orig_ops` picker chooses `st.bools`.
        let orig4 = b.uncached_ops(mux4, 64, |_| false);
        assert_eq!(orig4, 7);
        let r_mux4 = reordered
            .import(&b, mux4)
            .expect("small 4-way MUX fits in per-call budget");
        let reord4 = reordered.uncached_ops(r_mux4, orig4 + 1, |_| false);
        assert!(
            reord4 > orig4,
            "reversed 4-way MUX should have more ops than original ({reord4} vs {orig4})"
        );
    }

    #[test]
    fn p4_4_wave64_emulation_readfirstlane_pair_and_ballot_dedup() {
        let _gpu_lock = super::super::host::GPU_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let sop1 = |op: u32, sdst: u8, src0: u8| -> u32 {
            0xBE80_0000 | (u32::from(sdst) << 16) | (op << 8) | u32::from(src0)
        };
        let sop2 = |op: u32, sdst: u8, src0: u8, src1: u8| -> u32 {
            (2u32 << 30)
                | (op << 23)
                | (u32::from(sdst) << 16)
                | (u32::from(src1) << 8)
                | u32::from(src0)
        };
        let sopc = |op: u32, src0: u8, src1: u8| -> u32 {
            0xBF00_0000 | (op << 16) | (u32::from(src1) << 8) | u32::from(src0)
        };
        let vopc = |op: u32, vsrc1: u8, src0: u16| -> u32 {
            0x7C00_0000 | (op << 17) | (u32::from(vsrc1) << 9) | (u32::from(src0) & 0x1FF)
        };

        // 1. Wave64-emulated compute shader (`threads = [64, 1, 1]`, `TEST_HOST_WAVE32 = true`)
        //    combining guarded `v_readfirstlane_b32` (4.1: 4 -> 2 barriers + caches ballot)
        //    with `s_bcnt1_i32_b64` (`mask_dword` on `vcc`) and `s_cmp_lg_u64` on a distinct
        //    mask SSA value `s[24:25] = vcc & exec` with the SAME `Bool` `m` (`v0 >= s0`)
        //    in BB0 (4.4: 0 extra barriers each!).
        let body: Vec<u32> = vec![
            vopc(0xC3, 0, 0),             // v_cmp_le_u32 vcc, s0, v0  (m: v0 >= s0)
            s_and_saveexec_vcc64(20),     // s_and_saveexec_b64 s[20:21], vcc
            vop1(0x002, 22, vgpr(0)),     // v_readfirstlane_b32 s22, v0 (guarded by m -> 2 bars + cache)
            sop1(0x04, 126, 20),          // s_mov_b64 exec, s[20:21]
            sop1(0x10, 23, 106),          // s_bcnt1_i32_b64 s23, vcc (`wave64_ballots` hit -> 0 bars)
            sop2(0x0F, 24, 106, 126),     // s_and_b64 s[24:25], vcc, exec (distinct Value, same Bool m)
            sopc(0x13, 24, 128),          // s_cmp_lg_u64 s[24:25], 0 (`wave64_ballots` hit -> 0 bars)
            sop2(0x0A, 24, 129, 128),     // s_cselect_b32 s24, 1, 0
            sop2(0x1E, 23, 23, 128 + 8),  // s_lshl_b32 s23, s23, 8
            sop2(0x1E, 24, 24, 128 + 16), // s_lshl_b32 s24, s24, 16
            sop2(0x10, 22, 22, 23),       // s_or_b32 s22, s22, s23
            sop2(0x10, 22, 22, 24),       // s_or_b32 s22, s22, s24
            vop1(0x001, 0, sgpr(22)),     // v_mov_b32 v0, s22
        ];
        struct ResetWave32(Option<bool>);
        impl Drop for ResetWave32 {
            fn drop(&mut self) {
                lower::TEST_HOST_WAVE32.set(self.0);
            }
        }
        let _wave_reset = ResetWave32(lower::TEST_HOST_WAVE32.replace(Some(true)));
        let (shader, ops) = super::super::shader::recording(|| {
            build_cs_with(&body, false, [64, 1, 1], true, false)
        });
        let barriers = ops.iter().filter(|o| *o == "barrier").count();
        assert!(
            barriers <= 3,
            "P4-4 must reduce 9 barriers (1 wave_base + 4 readfirstlane + 2 mask_dword + 2 scc_some) to <= 3, got {barriers}: {ops:?}"
        );

        // 2. Partial-wave (`threads = [48, 1, 1]`, `group % 64 != 0`) `wave_wide(any = false)`
        //    via `structure_wide` on `s_cbranch_execz`:
        //    must test `(lo_not | hi_not) == 0`, NEVER `(lo & hi) == u32::MAX`!
        let mut partial_words = vec![s_mov_b32(5, 0x80)];
        partial_words.extend_from_slice(&s_load_dwordx4(8, 4));
        for i in 0..4u8 {
            partial_words.push(vop1(0x001, i + 1, sgpr(i)));
        }
        partial_words.extend_from_slice(&[
            s_mov_b32(22, 128),           // s_mov_b32 s22, 0
            vopc(0xC3, 0, 0),             // v_cmp_le_u32 vcc, s0, v0 (v0 >= s0)
            s_and_saveexec_vcc64(20),     // s_and_saveexec_b64 s[20:21], vcc
            s_cbranch_execz(1),           // skip s_mov_b32 s22, 7 when exec == 0 across wave
            s_mov_b32(22, 128 + 7),       // s_mov_b32 s22, 7
            s_or_exec64(20),              // s_or_b64 exec, exec, s[20:21]
            vop1(0x001, 0, sgpr(22)),     // v_mov_b32 v0, s22
        ]);
        partial_words.extend_from_slice(&buffer_store_dword(0, 8, 0));
        partial_words.push(S_ENDPGM);
        let partial_native = NativeProgram {
            stage: HwStage::Cs,
            wave64: true,
            vgprs: 8,
            layout: vec![
                RootParam {
                    root: RootType::Constants,
                    table_offset_dwords: 0,
                    sgprs: 4,
                    base_register: 0,
                    user_data: 0,
                    slot: 0,
                },
                RootParam {
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    sgprs: 1,
                    base_register: 0,
                    user_data: 4,
                    slot: 1,
                },
            ],
            used: vec![UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 4,
                slot: 1,
            }],
            io: StageIo::Cs(ComputeIo { rsrc2: 5 << 1, threads: [48, 1, 1] }),
            code: partial_words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let pp = ir::build(&partial_native.code, true, partial_native.vgprs).expect("ir::build");
        let wide: std::collections::HashSet<usize> = [0].into_iter().collect();
        let pst = structure::structure_wide(&pp, &wide).expect("structure_wide");
        assert_eq!(
            pst.wave_any.first().copied().flatten(),
            Some(false),
            "block 0 s_cbranch_execz must have wave_any == Some(false)"
        );
        let pres =
            resource::track(&pp, &partial_native.layout, HwStage::Cs, Some(&pst)).expect("res");
        let pio = io::raise(&pp, &partial_native).expect("io");
        let pl = lower::lower(&lower::Parts {
            native: &partial_native,
            p: &pp,
            st: &pst,
            io: &pio,
            res: &pres,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh_stride: 0,
        })
        .expect("lower partial-wave wave_wide(any=false)");
        let partial_shader = HostShader {
            stage: HwStage::Cs,
            dxil: pl.dxil,
            user_data: pl.user_data,
            static_samplers: Vec::new(),
            samplers: pl.samplers,
            root_cbvs: pl.root_cbvs,
            root_srvs: pl.root_srvs,
            root_uavs: pl.root_uavs,
            root_indexed_views: pres.root_indexed_views,
            half_views: pl.half_views,
            half_accesses: pl.half_accesses,
            lds_meetings: pl.lds_meetings,
            constant_reads: pl.constant_reads,
            slot_views: pl.slot_views,
        };
        if let Ok(mut v) =
            validator::Validator::load(validator::Validator::default_path().as_deref())
        {
            let mut copy = partial_shader.dxil.clone();
            v.validate(&mut copy).expect("partial_shader DXIL validation failed");
        }

        // 3. Execute BOTH shaders bit-exact on hardware GPU and WARP.
        let cases = [
            [10u32, 0, 0, 0], // both halves active: first=10, count=54, some=1
            [40u32, 0, 0, 0], // upper half only: first=40, count=24, some=1
            [64u32, 0, 0, 0], // neither half active: first=0 (lane 0), count=0, some=0
        ];
        let expected = [
            10u32 | (54 << 8) | (1 << 16),
            40u32 | (24 << 8) | (1 << 16),
            0u32,
        ];
        let partial_cases = [
            [0u32, 0, 0, 0],  // all 48 lanes active -> branch not taken -> 7
            [40u32, 0, 0, 0], // lanes 40..47 active -> branch not taken -> 7
            [48u32, 0, 0, 0], // 0 of 48 lanes active (partial wave!) -> branch taken -> 0
        ];
        let partial_expected = [7u32, 7, 0];
        for (label, warp) in [("hardware", false), ("warp", true)] {
            let host = match device(warp) {
                Ok(h) => h,
                Err(_) => continue,
            };
            // These shaders are compiled for wave32 hosts (`WaveSize(32)`); skip adapters
            // (such as WARP, whose wave size is 4..16) that cannot run WaveSize(32) PSOs.
            let mut opts1 = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
            let supports_wave32 = unsafe {
                host.device
                    .CheckFeatureSupport(
                        D3D12_FEATURE_D3D12_OPTIONS1,
                        std::ptr::from_mut(&mut opts1).cast(),
                        std::mem::size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS1>() as u32,
                    )
                    .is_ok()
            } && opts1.WaveLaneCountMin <= 32
                && opts1.WaveLaneCountMax >= 32;
            if !supports_wave32 {
                continue;
            }
            let got = run(&host, &shader, &cases, None)
                .unwrap_or_else(|e| panic!("{label} P4-4 readfirstlane/ballot: {e}"));
            assert_eq!(
                got, expected,
                "{label}: P4-4 readfirstlane_pair + ballot_dedup mismatch"
            );
            let got_partial = run(&host, &partial_shader, &partial_cases, None)
                .unwrap_or_else(|e| panic!("{label} P4-4 partial-wave wave_wide: {e}"));
            assert_eq!(
                got_partial, partial_expected,
                "{label}: P4-4 partial-wave wave_wide(any=false) mismatch"
            );
        }
    }

    /// `v_readfirstlane_b32` after the guard's ballot is already cached (`s_bcnt1_i32_b64 vcc`
    /// first, so the lowering takes the `wave64_ballots` hit, not the paired exchange): the
    /// console lane of the first lane in EXEC, lane 0's value when EXEC is empty in both
    /// 32-lane halves, in the other half's lane only when the lower half has none.
    #[test]
    fn p4_4_wave64_readfirstlane_cached_ballot_exec_halves() {
        let _gpu_lock = super::super::host::GPU_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let sop1 = |op: u32, sdst: u8, src0: u8| -> u32 {
            0xBE80_0000 | (u32::from(sdst) << 16) | (op << 8) | u32::from(src0)
        };
        let sop2 = |op: u32, sdst: u8, src0: u8, src1: u8| -> u32 {
            (2u32 << 30)
                | (op << 23)
                | (u32::from(sdst) << 16)
                | (u32::from(src1) << 8)
                | u32::from(src0)
        };
        let vopc = |op: u32, vsrc1: u8, src0: u16| -> u32 {
            0x7C00_0000 | (op << 17) | (u32::from(vsrc1) << 9) | (u32::from(src0) & 0x1FF)
        };
        // `vcc` = `cmp` of s0 and v0; the count of vcc first (caches the ballot), then the
        // first lane's v0 under that EXEC; result = first | count << 8.
        let body = |cmp: u32| -> Vec<u32> {
            vec![
                vopc(cmp, 0, 0),              // v_cmp_?_u32 vcc, s0, v0
                s_and_saveexec_vcc64(20),     // s_and_saveexec_b64 s[20:21], vcc
                sop1(0x10, 23, 106),          // s_bcnt1_i32_b64 s23, vcc (fills the ballot cache)
                vop1(0x002, 22, vgpr(0)),     // v_readfirstlane_b32 s22, v0 (cache hit)
                sop1(0x04, 126, 20),          // s_mov_b64 exec, s[20:21]
                sop2(0x1E, 23, 23, 128 + 8),  // s_lshl_b32 s23, s23, 8
                sop2(0x10, 22, 22, 23),       // s_or_b32 s22, s22, s23
                vop1(0x001, 0, sgpr(22)),     // v_mov_b32 v0, s22
            ]
        };
        struct ResetWave32(Option<bool>);
        impl Drop for ResetWave32 {
            fn drop(&mut self) {
                lower::TEST_HOST_WAVE32.set(self.0);
            }
        }
        let _wave_reset = ResetWave32(lower::TEST_HOST_WAVE32.replace(Some(true)));
        // s0 <= v0 (0xC3): lanes s0..63; s0 > v0 (0xC4): lanes 0..s0-1.
        let ge = super::super::shader::recording(|| {
            build_cs_with(&body(0xC3), false, [64, 1, 1], true, false)
        })
        .0;
        let lt = super::super::shader::recording(|| {
            build_cs_with(&body(0xC4), false, [64, 1, 1], true, false)
        })
        .0;
        let ge_cases = [[10u32, 0, 0, 0], [40, 0, 0, 0], [64, 0, 0, 0]];
        // both halves: lane 10, 54 lanes; upper half only: lane 40, 24 lanes; none: lane 0
        let ge_expected = [10u32 | (54 << 8), 40 | (24 << 8), 0];
        let lt_cases = [[20u32, 0, 0, 0], [0, 0, 0, 0], [64, 0, 0, 0]];
        // lower half only: lane 0, 20 lanes; none: lane 0, 0 lanes; all: lane 0, 64 lanes
        let lt_expected = [20u32 << 8, 0, 64 << 8];
        let host = match device(false) {
            Ok(h) => h,
            Err(_) => return,
        };
        let mut opts1 = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
        let supports_wave32 = unsafe {
            host.device
                .CheckFeatureSupport(
                    D3D12_FEATURE_D3D12_OPTIONS1,
                    std::ptr::from_mut(&mut opts1).cast(),
                    std::mem::size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS1>() as u32,
                )
                .is_ok()
        } && opts1.WaveLaneCountMin <= 32
            && opts1.WaveLaneCountMax >= 32;
        if !supports_wave32 {
            return;
        }
        let got = run(&host, &ge, &ge_cases, None).expect("cached readfirstlane, s0 <= v0");
        assert_eq!(got, ge_expected, "cached-ballot readfirstlane, lanes s0..63");
        let got = run(&host, &lt, &lt_cases, None).expect("cached readfirstlane, s0 > v0");
        assert_eq!(got, lt_expected, "cached-ballot readfirstlane, lanes 0..s0");
    }

    /// Builds a scalar `Source::Select` body: `s_cmp_lg_u32 s3, 0` chooses
    /// heap offset `s3` when `s3 != 0` (arm 1) and heap offset `s2` when
    /// `s3 == 0` (arm 0), then runs `access` and `out`.
    fn scalar_select_body(elem: u32, access: &[u32], out: &[u32]) -> Vec<u32> {
        let mut body = vec![s_mov_b32(7, 0x80), vop1(0x001, 5, 128 + elem as u16)];
        body.extend(s_load_dwordx4_at(12, 6, 3)); // arm 1 (SCC=1): heap offset s3
        body.extend(s_load_dwordx4_at(16, 6, 2)); // arm 0 (SCC=0): heap offset s2
        // s_cmp_lg_u32 s3, 0 -> SCC = 1 when s3 != 0, SCC = 0 when s3 == 0.
        body.push(sopc(0x07, 3, 0x80));
        for k in 0..4u8 {
            body.push(sop2(0x0A, 20 + k, 12 + k, 16 + k));
        }
        body.extend_from_slice(access);
        body.extend_from_slice(out);
        body
    }

    /// Builds a scalar diamond CFG `Source::Phi` body: `s_cmp_lg_u32 s3, 0`
    /// branches to the `then` arm (heap offset `s3`) when `s3 != 0` and the
    /// `else` arm (heap offset `s2`) when `s3 == 0`, then runs `access` and
    /// `out`.
    fn scalar_phi_body(elem: u32, access: &[u32], out: &[u32]) -> Vec<u32> {
        let then_load = s_load_dwordx4_at(20, 6, 3);
        let else_load = s_load_dwordx4_at(20, 6, 2);
        let then_words = (then_load.len() + 1) as i16; // +1 for s_branch
        let else_words = else_load.len() as i16;
        let mut body = vec![s_mov_b32(7, 0x80), vop1(0x001, 5, 128 + elem as u16)];
        // s_cmp_lg_u32 s3, 0 -> SCC = 1 when s3 != 0, SCC = 0 when s3 == 0.
        body.push(sopc(0x07, 3, 0x80));
        body.push(sopp(0x04, then_words)); // s_cbranch_scc0 -> else
        body.extend(then_load);
        body.push(sopp(0x02, else_words)); // s_branch -> merge
        body.extend(else_load);
        body.extend_from_slice(access);
        body.extend_from_slice(out);
        body
    }

    /// Runs scalar `Select` or `Phi` shaders over both arms (`s3 == 0` -> arm 0
    /// from `s2`, and `s3 != 0` -> arm 1 from `s3`), verifying distinct
    /// `SLOT_STRIDES` strides and `VIEW_INTEGER` bit patterns on both arms on
    /// hardware D3D12 and WARP.
    fn assert_scalar_composite_both_arms(use_phi: bool) {
        if larp_core::agility::tests_lack_shader_model_6_6() {
            return;
        }
        use super::super::{VIEW_INTEGER, VIEW_SIGNED};
        let label = if use_phi { "Phi" } else { "Select" };
        let build = |elem: u32, access: [u32; 2], out: [u32; 2]| {
            let body = if use_phi {
                scalar_phi_body(elem, &access, &out)
            } else {
                scalar_select_body(elem, &access, &out)
            };
            build_cs_checked(
                &body,
                true,
                |res| {
                    assert!(
                        res.descriptors.iter().any(|d| if use_phi {
                            matches!(d.source, resource::Source::Phi { .. })
                        } else {
                            matches!(d.source, resource::Source::Select { .. })
                        }),
                        "expected Source::{label} descriptor, got {:?}",
                        res.descriptors
                    );
                },
                |_| {},
            )
        };
        let store = mubuf(0x87, 1, 5, 20, true, 0);
        let stores = [mubuf(0x0C, 0, 0, 8, false, 64), mubuf(0x0C, 0, 0, 8, false, 68)];
        let load = mubuf(0x83, 6, 5, 20, true, 0);
        let loads = [6, 7].map(|r| [vop1(0x001, 0, vgpr(r)), vop1(0x001, 0, vgpr(r))]);
        let views = [
            (DXGI_FORMAT_R16G16B16A16_UINT, 8 | VIEW_INTEGER, [0xBEEF_1234u32, 0x8001_7FFF]),
            (DXGI_FORMAT_R16G16B16A16_SINT, 8 | VIEW_INTEGER | VIEW_SIGNED, [0xBEEF_1234, 0x8001_7FFF]),
            (DXGI_FORMAT_R16G16B16A16_FLOAT, 8, [0x4000_3C00, 0x3555_C200]),
        ];
        let mut wrong = Vec::new();
        for (format, stride, data) in views {
            for k in 0..2 {
                for (what, slot, access, out, view) in [
                    ("stored", 1u32, store, stores[k], TestView::Store),
                    ("loaded", 2, load, loads[k], TestView::Read(data)),
                ] {
                    let typed = Typed { slot, format, stride, view };
                    // Execute BOTH arm 1 (s3 != 0, taking s3) and arm 0 (s3 == 0, taking s2).
                    let cases = [
                        [data[0], data[1], 0, 32 * slot], // arm 1: s3 != 0
                        [data[0], data[1], 32 * slot, 0], // arm 0: s3 == 0
                    ];
                    run_cases_with(&build(0, access, out), &cases, Some(typed), |backend, case, got| {
                        let arm = if case[3] != 0 { "arm1(s3!=0)" } else { "arm0(s3==0)" };
                        let want = data[k];
                        if got != want {
                            wrong.push(format!(
                                "{backend} ({label}, {arm}): {format:?} ({stride:#x}), dword {k} {what}: {got:#010x}, want {want:#010x}"
                            ));
                        }
                    });
                }
            }
        }

        // Also execute both arms against distinct live views in the same heap:
        // typed d16 formats (4B UINT / 4B SINT vs 8B FLOAT) and untyped indexed
        // raw views with distinct strides (4B|VIEW_INTEGER vs 12B).
        let typed_d16 = build(1, mubuf(0x81, 6, 5, 20, true, 0), [vop1(0x001, 0, vgpr(6)), vop1(0x001, 0, vgpr(6))]);
        let indexed_dword = build(1, mubuf(0x0C, 0, 5, 20, true, 0), [vop1(0x001, 0, vgpr(0)), vop1(0x001, 0, vgpr(0))]);
        let typed_pairs: &[([u32; 2], u32, &str)] = &[
            ([1, 0], 0xBEEF_1234, "arm0(s3==0) R16G16_UINT"),
            ([2, 0], 0x4000_3C00, "arm0(s3==0) R16G16B16A16_FLOAT"),
            ([3, 0], 0x8001_7FFF, "arm0(s3==0) R16G16_SINT"),
            ([2, 1], 0xBEEF_1234, "arm1(s3!=0) R16G16_UINT over FLOAT arm0"),
            ([1, 2], 0x4000_3C00, "arm1(s3!=0) FLOAT over UINT arm0"),
            ([2, 3], 0x8001_7FFF, "arm1(s3!=0) SINT over FLOAT arm0"),
        ];
        let stride_pairs: &[([u32; 2], u32, &str)] = &[
            ([4, 0], 0xBEEF_1234, "arm0(s3==0) stride 4|VIEW_INTEGER"),
            ([5, 0], 0x3555_C200, "arm0(s3==0) stride 12"),
            ([5, 4], 0xBEEF_1234, "arm1(s3!=0) stride 4 over stride-12 arm0"),
            ([4, 5], 0x3555_C200, "arm1(s3!=0) stride 12 over stride-4 arm0"),
        ];
        let _one = super::super::host::GPU_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut ran = 0;
        for (backend, warp) in [("hardware", false), ("warp", true)] {
            let host = match device(warp) {
                Ok(host) => host,
                Err(e) => {
                    eprintln!("no SM 6.6 {backend} device ({e}); skipped");
                    continue;
                }
            };
            for (mode, shader, cases) in [
                ("typed_d16", &typed_d16, typed_pairs),
                ("indexed_dword", &indexed_dword, stride_pairs),
            ] {
                let pairs: Vec<[u32; 2]> = cases.iter().map(|c| c.0).collect();
                let got = run_multi_slot_cases(&host, shader, &pairs)
                    .unwrap_or_else(|e| panic!("{backend} ({label}, {mode}): {e}"));
                for ((slots, want, desc), words) in cases.iter().zip(got) {
                    let actual = words[0];
                    if actual != *want {
                        wrong.push(format!(
                            "{backend} ({label}, {mode}, {desc}, slots={slots:?}): got {actual:#010x}, want {want:#010x}"
                        ));
                    }
                }
            }
            ran += 1;
        }
        assert!(ran > 0, "no SM 6.6 device");
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }

    /// Typed `d16` and indexed accesses on a `ResourceHeap` descriptor selected
    /// via `s_cselect_b32` (`Source::Select`) read `SLOT_STRIDES` on BOTH arms
    /// (`s3 == 0` and `s3 != 0`), preserving exact integer bits and distinct
    /// strides on hardware D3D12 and WARP.
    #[test]
    fn d16_integer_view_through_select_keeps_its_bits() {
        assert_scalar_composite_both_arms(false);
    }

    /// Typed `d16` and indexed accesses on a `ResourceHeap` descriptor merged
    /// via a scalar diamond CFG (`Source::Phi`) read `SLOT_STRIDES` on BOTH
    /// arms (`s3 == 0` and `s3 != 0`), preserving exact integer bits and
    /// distinct strides on hardware D3D12 and WARP.
    #[test]
    fn d16_integer_view_through_phi_keeps_its_bits() {
        assert_scalar_composite_both_arms(true);
    }

    /// Calling both `slot_stride` and `integer_view` on the same composite
    /// descriptor (`Select`, `Phi`, `LanePhi`) within a block — including
    /// across multiple accesses to the same composite descriptor — reuses ONE
    /// lowered `select`/`phi` and emits only one `SLOT_STRIDES` load per leaf.
    #[test]
    fn composite_slot_word_reuses_single_phi_or_select_across_stride_and_integer_view() {
        let single_d16 = mubuf(0x83, 6, 5, 20, true, 0);
        let double_d16 = [
            mubuf(0x83, 6, 5, 20, true, 0)[0],
            mubuf(0x83, 6, 5, 20, true, 0)[1],
            mubuf(0x83, 6, 5, 20, true, 0)[0],
            mubuf(0x83, 6, 5, 20, true, 0)[1],
        ];
        let out = [vop1(0x001, 0, vgpr(6))];

        for (label, use_phi) in [("Select", false), ("Phi", true)] {
            for (count_label, access) in [("single d16", &single_d16[..]), ("two d16 loads", &double_d16[..])] {
                let body = if use_phi {
                    scalar_phi_body(0, access, &out)
                } else {
                    scalar_select_body(0, access, &out)
                };
                build_cs_checked(
                    &body,
                    true,
                    |res| {
                        assert!(
                            res.descriptors.iter().any(|d| if use_phi {
                                matches!(d.source, resource::Source::Phi { .. })
                            } else {
                                matches!(d.source, resource::Source::Select { .. })
                            }),
                            "{label} ({count_label}): unexpected descriptors {:?}",
                            res.descriptors
                        );
                    },
                    |lowered| {
                        assert_eq!(
                            lowered.slot_word_composites_emitted, 1,
                            "{label} ({count_label}): expected 1 cached composite slot_word select/phi, got {}",
                            lowered.slot_word_composites_emitted
                        );
                        assert_eq!(
                            lowered.slot_word_loads_emitted, 2,
                            "{label} ({count_label}): expected 2 SLOT_STRIDES loads (1 per arm), got {}",
                            lowered.slot_word_loads_emitted
                        );
                    },
                );
            }
        }

        // Also check `Source::LanePhi` with `buffer_load_format_d16_xy` (which
        // queries both `slot_stride` and `integer_view` in the same block).
        // The if/else exec-mask sequence produces a nested `LanePhi` (one join
        // after `then`, one after `else`), so emitting exactly one phi per
        // composite node (instead of 2x) confirms reuse across both queries.
        fn count_composites(src: &resource::Source) -> u32 {
            match src {
                resource::Source::Select { args, .. }
                | resource::Source::Lanes { args, .. }
                | resource::Source::Phi { args, .. } => {
                    1 + args.iter().map(count_composites).sum::<u32>()
                }
                resource::Source::LanePhi { args, .. } => {
                    1 + args.iter().flatten().map(count_composites).sum::<u32>()
                }
                _ => 0,
            }
        }
        let _limit = VIEW_LIMIT_LOCK.read().unwrap_or_else(|e| e.into_inner());
        let (native, p, st, io, res) = build_lane_phi_ir(0x81, false);
        let expected_lane_phis = res
            .descriptors
            .iter()
            .find(|d| matches!(d.source, resource::Source::LanePhi { .. }))
            .map(|d| count_composites(&d.source))
            .expect("LanePhi descriptor");
        assert!(expected_lane_phis >= 1, "expected at least one LanePhi node");
        let lowered = lower::lower(&lower::Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh_stride: 0,
        })
        .expect("lower LanePhi");
        assert_eq!(
            lowered.slot_word_composites_emitted, expected_lane_phis,
            "LanePhi: expected {expected_lane_phis} cached composite slot_word phi(s) (1 per composite node across slot_stride + integer_view), got {}",
            lowered.slot_word_composites_emitted
        );
        assert_eq!(
            lowered.slot_word_loads_emitted, 2,
            "LanePhi: expected 2 SLOT_STRIDES loads (1 per arm), got {}",
            lowered.slot_word_loads_emitted
        );
    }

    /// Builds a 2-iteration loop shader whose loop header merges a
    /// `ResourceHeap` descriptor `Source::Phi` carried across a loop back-edge:
    /// iteration 0 loads through heap byte offset `s2` (entry edge) into output
    /// dword 0, and iteration 1 loads through heap byte offset `s3` (latch
    /// back-edge) into output dword 1.
    fn build_loop_header_phi_cs(load_op: u8) -> HostShader {
        let _limit = VIEW_LIMIT_LOCK.read().unwrap_or_else(|e| e.into_inner());
        let mut words = vec![
            s_mov_b32(5, 0x80),
            s_mov_b32(7, 0x80),
        ];
        words.extend_from_slice(&s_load_dwordx4(8, 4));
        words.push(vop1(0x001, 5, 128 + 1)); // v5 = 1 (element index)
        words.extend_from_slice(&s_load_dwordx4_at(20, 6, 2)); // entry arm: s[20:23] from s2
        words.push(s_mov_b32(16, 0x80)); // s16 = 0 (iteration counter)

        let header_start = words.len();
        // buffer_load_* v6, v5, s[20:23], 0 idxen
        words.extend_from_slice(&mubuf(load_op, 6, 5, 20, true, 0));
        // v2 = s16 << 2; buffer_store_dword v6, v2, s[8:11], 0 offen
        words.push(vop1(0x001, 2, sgpr(16)));
        words.push(0x1A << 25 | 2 << 17 | 2 << 9 | (128 + 2));
        words.extend_from_slice(&[
            0x38 << 26 | 0x1C << 18 | 1 << 12,
            0x80 << 24 | (8 >> 2) << 16 | 6 << 8 | 2,
        ]);
        // s_cmp_eq_u32 s16, 0; s_cbranch_scc0 exit (skip latch when s16 != 0)
        let latch_load = s_load_dwordx4_at(20, 6, 3);
        let latch_words = (latch_load.len() + 2) as i16; // load + s_mov_b32 + s_branch
        words.push(sopc(0x06, 16, 0x80));
        words.push(sopp(0x04, latch_words));

        // Latch block: reload s[20:23] from s3, set s16 = 1, branch back to header.
        words.extend_from_slice(&latch_load);
        words.push(s_mov_b32(16, 0x81)); // s16 = 1
        let back_offset = -((words.len() - header_start + 1) as i16);
        words.push(sopp(0x02, back_offset)); // s_branch header
        words.push(S_ENDPGM);

        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 8,
            layout: vec![
                RootParam { root: RootType::Constants, table_offset_dwords: 0, sgprs: 4, base_register: 0, user_data: 0, slot: 0 },
                RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 4, slot: 1 },
                RootParam { root: RootType::ResourceHeap, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 6, slot: 2 },
            ],
            used: vec![UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 4,
                slot: 1,
            }],
            io: StageIo::Cs(ComputeIo { rsrc2: 8 << 1, threads: [1, 1, 1] }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
        let order = ir::reverse_postorder(&p.blocks);
        let mut rpo = vec![usize::MAX; p.blocks.len()];
        for (n, &b) in order.iter().enumerate() {
            rpo[b] = n;
        }
        let loop_phi = res
            .descriptors
            .iter()
            .find_map(|d| match &d.source {
                resource::Source::Phi { block, args } => Some((*block, args.len())),
                _ => None,
            })
            .unwrap_or_else(|| panic!("expected loop-header Source::Phi, got {:?}", res.descriptors));
        assert_eq!(loop_phi.1, 2, "expected 2 predecessors on loop header phi");
        assert!(
            p.blocks[loop_phi.0].preds.iter().any(|&q| rpo[q] >= rpo[loop_phi.0]),
            "expected loop-header phi at block {} to have a back-edge predecessor (preds={:?}, rpo={rpo:?})",
            loop_phi.0,
            p.blocks[loop_phi.0].preds
        );

        let io = io::raise(&p, &native).expect("io::raise");
        let lowered = lower::lower(&lower::Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh_stride: 0,
        })
        .expect("lower loop-header phi");
        assert_eq!(
            lowered.slot_word_composites_emitted, 1,
            "loop-header phi: expected 1 cached composite slot_word phi, got {}",
            lowered.slot_word_composites_emitted
        );
        assert_eq!(
            lowered.slot_word_loads_emitted, 2,
            "loop-header phi: expected 2 SLOT_STRIDES loads (entry + back-edge), got {}",
            lowered.slot_word_loads_emitted
        );
        let shader = HostShader {
            stage: HwStage::Cs,
            dxil: lowered.dxil,
            user_data: lowered.user_data,
            static_samplers: Vec::new(),
            samplers: lowered.samplers,
            root_cbvs: lowered.root_cbvs,
            root_srvs: lowered.root_srvs,
            root_uavs: lowered.root_uavs,
            root_indexed_views: res.root_indexed_views,
            half_views: lowered.half_views,
            half_accesses: lowered.half_accesses,
            lds_meetings: lowered.lds_meetings,
            constant_reads: lowered.constant_reads,
            slot_views: lowered.slot_views,
        };
        if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
            let mut copy = shader.dxil.clone();
            v.validate(&mut copy).expect("DXIL validation failed");
        }
        shader
    }

    /// A `ResourceHeap` descriptor carried across a loop back-edge (`Source::Phi`
    /// at a loop header whose latch is not yet lowered when the header is
    /// lowered) patches its back-edge `SLOT_STRIDES` incoming operand in
    /// `fill_phis` and uses each iteration's distinct format/stride on hardware
    /// D3D12 and WARP.
    #[test]
    fn resource_heap_view_through_loop_header_phi_patches_back_edge() {
        if larp_core::agility::tests_lack_shader_model_6_6() {
            return;
        }
        let typed_shader = build_loop_header_phi_cs(0x81);
        let indexed_shader = build_loop_header_phi_cs(0x0C);
        let typed_cases: &[([u32; 2], u32, u32)] = &[
            ([1, 2], 0xBEEF_1234, 0x4000_3C00), // iter0: R16G16_UINT, iter1: R16G16B16A16_FLOAT
            ([2, 1], 0x4000_3C00, 0xBEEF_1234),
            ([3, 2], 0x8001_7FFF, 0x4000_3C00), // iter0: R16G16_SINT, iter1: R16G16B16A16_FLOAT
        ];
        let indexed_cases: &[([u32; 2], u32, u32)] = &[
            ([4, 5], 0xBEEF_1234, 0x3555_C200), // iter0: stride 4|VIEW_INTEGER, iter1: stride 12
            ([5, 4], 0x3555_C200, 0xBEEF_1234),
        ];

        let _one = super::super::host::GPU_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut ran = 0;
        let mut wrong = Vec::new();
        for (backend, warp) in [("hardware", false), ("warp", true)] {
            let host = match device(warp) {
                Ok(host) => host,
                Err(e) => {
                    eprintln!("no SM 6.6 {backend} device ({e}); skipped");
                    continue;
                }
            };
            for (mode, shader, cases) in [
                ("typed_d16", &typed_shader, typed_cases),
                ("indexed_dword", &indexed_shader, indexed_cases),
            ] {
                let pairs: Vec<[u32; 2]> = cases.iter().map(|c| c.0).collect();
                let got = run_multi_slot_cases(&host, shader, &pairs)
                    .unwrap_or_else(|e| panic!("{backend} (loop_phi, {mode}): {e}"));
                for ((slots, want0, want1), out) in cases.iter().zip(got) {
                    if out[0] != *want0 || out[1] != *want1 {
                        wrong.push(format!(
                            "{backend} (loop_phi, {mode}, slots={slots:?}): got [{:#010x}, {:#010x}], want [{want0:#010x}, {want1:#010x}]",
                            out[0], out[1]
                        ));
                    }
                }
            }
            ran += 1;
        }
        assert!(ran > 0, "no SM 6.6 device");
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }

    /// Builds the IR + tracked resources for an 8-thread compute shader where
    /// even and odd lanes take different arms of a per-lane branch, load
    /// different `ResourceHeap` descriptors (at byte offsets `s2` and `s3`)
    /// into per-lane VGPRs `v[8:11]`, and read element 1 through the joined
    /// `Source::LanePhi` descriptor via a waterfall loop.
    fn build_lane_phi_ir(
        load_op: u8,
        wave64: bool,
    ) -> (NativeProgram, ir::Program, structure::Structured, io::Io, resource::Resources) {
        let s_mov_mask = |dst: u8, src: u8| -> u32 {
            let op = if wave64 { 0x04 } else { 0x03 };
            0xBE80_0000 | u32::from(dst) << 16 | op << 8 | u32::from(src)
        };
        let save_then = if wave64 {
            s_and_saveexec_vcc64(20)
        } else {
            s_and_saveexec_vcc(20)
        };
        let flip_else = 0xBE80_0000 | 20 << 16 | (if wave64 { 0x27 } else { 0x3F }) << 8 | 20;
        let restore_if = if wave64 { s_or_exec64(20) } else { s_or_exec(20) };
        let retry_exec = sop2(if wave64 { 0x15 } else { 0x14 }, EXEC_LO as u8, 28, EXEC_LO as u8);

        let arm = |srsrc: u8, soffset: u8| -> Vec<u32> {
            let mut v = s_load_dwordx4_at(srsrc, 6, soffset).to_vec();
            for k in 0..4u8 {
                v.push(vop1(0x001, 8 + k, sgpr(srsrc + k)));
            }
            v
        };
        let then_arm = arm(12, 2);
        let else_arm = arm(16, 3);

        let mut words = vec![
            s_mov_b32(5, 0x80),
            s_mov_b32(7, 0x80),
        ];
        words.extend_from_slice(&s_load_dwordx4(8, 4));
        // Element index v5 = 1; initialize v6 and v[8:11] before control flow.
        words.push(vop1(0x001, 5, 128 + 1));
        words.push(vop1(0x001, 6, 128));
        for k in 0..4u8 {
            words.push(vop1(0x001, 8 + k, 128));
        }
        // v_and_b32 v1, 1, v0; v_cmp_eq_u32 vcc, 0, v1 -> true on even lanes.
        words.push(0x1B << 25 | 1 << 17 | (128 + 1));
        words.push(0x7C00_0000 | 0xC2 << 17 | 1 << 9 | 128);
        words.push(save_then);
        words.push(s_cbranch_execz(then_arm.len() as u32));
        words.extend_from_slice(&then_arm);
        words.push(flip_else);
        words.push(s_cbranch_execz(else_arm.len() as u32));
        words.extend_from_slice(&else_arm);
        words.push(restore_if);
        words.push(s_mov_mask(22, EXEC_LO as u8));

        let mut waterfall = vec![s_mov_mask(28, EXEC_LO as u8)];
        for k in 0..4u8 {
            waterfall.push(vop1(0x002, 24 + k, vgpr(8 + k)));
        }
        for k in 0..4u8 {
            waterfall.push(0x7C00_0000 | 0xD2 << 17 | u32::from(8 + k) << 9 | u32::from(24 + k));
        }
        waterfall.extend_from_slice(&mubuf(load_op, 6, 5, 24, true, 0));
        waterfall.push(retry_exec);
        let loop_back = -((waterfall.len() + 1) as i16);
        waterfall.push(sopp(0x09, loop_back));
        words.extend_from_slice(&waterfall);

        words.push(s_mov_mask(EXEC_LO as u8, 22));
        // v_lshlrev_b32 v2, 2, v0; buffer_store_dword v6, v2, s[8:11], 0 offen
        words.push(0x1A << 25 | 2 << 17 | (128 + 2));
        words.extend_from_slice(&[
            0x38 << 26 | 0x1C << 18 | 1 << 12,
            0x80 << 24 | (8 >> 2) << 16 | 6 << 8 | 2,
        ]);
        words.push(S_ENDPGM);

        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64,
            vgprs: 16,
            layout: vec![
                RootParam { root: RootType::Constants, table_offset_dwords: 0, sgprs: 4, base_register: 0, user_data: 0, slot: 0 },
                RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 4, slot: 1 },
                RootParam { root: RootType::ResourceHeap, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 6, slot: 2 },
            ],
            used: vec![UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 4,
                slot: 1,
            }],
            io: StageIo::Cs(ComputeIo { rsrc2: 8 << 1, threads: [8, 1, 1] }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
        assert!(
            !res.descriptors.iter().any(|d| matches!(
                d.source,
                resource::Source::Phi { .. } | resource::Source::Select { .. } | resource::Source::Lanes { .. }
            )),
            "expected per-lane Source::LanePhi (not Phi/Select/Lanes), got {:?}",
            res.descriptors
        );
        let lane_phis: Vec<_> = res
            .descriptors
            .iter()
            .filter(|d| matches!(d.source, resource::Source::LanePhi { .. }))
            .collect();
        assert_eq!(
            lane_phis.len(),
            1,
            "expected load descriptor to be tracked as Source::LanePhi, got {:?}",
            res.descriptors
        );
        let load_inst = &p.blocks[lane_phis[0].site.0].insts[lane_phis[0].site.1];
        assert!(
            load_inst.name().starts_with("buffer_load_"),
            "expected Source::LanePhi on buffer_load_*, got {}",
            load_inst.name()
        );
        assert_eq!(lane_phis[0].source.leaves().len(), 2, "expected two joined heap leaves: {lane_phis:?}");
        let io = io::raise(&p, &native).expect("io::raise");
        (native, p, st, io, res)
    }

    fn build_lane_phi_cs(load_op: u8, wave64: bool) -> HostShader {
        let _limit = VIEW_LIMIT_LOCK.read().unwrap_or_else(|e| e.into_inner());
        let (native, p, st, io, res) = build_lane_phi_ir(load_op, wave64);
        let c = crate::dxbc::Container { digest: [0; 16], version: (0, 0), size: 0, parts: Vec::new(), raw: &[] };
        let shader = super::super::emit(&c, &native, &p, &st, &io, &res).expect("emit");
        if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
            let mut copy = shader.dxil.clone();
            v.validate(&mut copy).expect("DXIL validation failed");
        }
        shader
    }

    fn run_multi_slot_cases(host: &Host, shader: &HostShader, pairs: &[[u32; 2]]) -> Result<Vec<[u32; 8]>, String> {
        use super::super::{VIEW_INTEGER, VIEW_SIGNED};
        let (root, pso) = host.compute_pipeline(shader)?;
        let device = &host.device;
        let n = pairs.len() as u64;
        // SAFETY: D3D12 calls on live objects with valid descriptions; resources
        // outlive command-list execution (waited on the fence below).
        unsafe {
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
                .map_err(|e| e.to_string())?;
            let alloc: ID3D12CommandAllocator =
                device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).map_err(|e| e.to_string())?;
            let list: ID3D12GraphicsCommandList =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).map_err(|e| e.to_string())?;
            let target = buffer(device, 256, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            let zeros = buffer(device, 1 << 16, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
            let back = buffer(device, 32 * n.max(1), D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);

            let src_words: [u32; 6] = [
                0xDEAD_0000, // dword 0 (element 0 sentinel)
                0xBEEF_1234, // dword 1 (byte 4): u16 pair (0x1234, 0xBEEF)
                0x4000_3C00, // dword 2 (byte 8): f16 pair (1.0h, 2.0h)
                0x3555_C200, // dword 3 (byte 12): f16 pair (-3.0h, ~1/3h)
                0xCAFE_0000, // dword 4 (byte 16): element 0 sentinel for slot 3
                0x8001_7FFF, // dword 5 (byte 20): i16 pair (+32767, -32767)
            ];
            let source_buf = buffer(device, 256, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
            let mut q = std::ptr::null_mut();
            source_buf.Map(0, None, Some(&mut q)).map_err(|e| e.to_string())?;
            std::ptr::write_bytes(q.cast::<u8>(), 0, 256);
            std::ptr::copy_nonoverlapping(src_words.as_ptr(), q.cast::<u32>(), src_words.len());
            source_buf.Unmap(0, None);

            let heap: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 16,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .map_err(|e| e.to_string())?;
            let raw_uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_UAV {
                        FirstElement: 0,
                        NumElements: 64,
                        Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                        ..Default::default()
                    },
                },
            };
            let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
            let cpu = heap.GetCPUDescriptorHandleForHeapStart();
            let handle_at = |slot: usize| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu.ptr + slot * step };
            for slot in 0..16 {
                device.CreateUnorderedAccessView(&target, None, Some(&raw_uav), handle_at(slot));
            }
            let typed_srv = |format: DXGI_FORMAT, first: u64, count: u32| D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: format,
                ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_SRV {
                        FirstElement: first,
                        NumElements: count,
                        ..Default::default()
                    },
                },
            };
            let raw_srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_SRV {
                        FirstElement: 0,
                        NumElements: 16,
                        Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                        ..Default::default()
                    },
                },
            };
            // Slots 1..=3: typed views differing in both byte stride and integer/float kind.
            device.CreateShaderResourceView(&source_buf, Some(&typed_srv(DXGI_FORMAT_R16G16_UINT, 0, 4)), handle_at(1));
            device.CreateShaderResourceView(&source_buf, Some(&typed_srv(DXGI_FORMAT_R16G16B16A16_FLOAT, 0, 3)), handle_at(2));
            device.CreateShaderResourceView(&source_buf, Some(&typed_srv(DXGI_FORMAT_R16G16_SINT, 4, 2)), handle_at(3));
            // Slots 4..=5: raw views over the same bytes, differing solely in SLOT_STRIDES.
            device.CreateShaderResourceView(&source_buf, Some(&raw_srv), handle_at(4));
            device.CreateShaderResourceView(&source_buf, Some(&raw_srv), handle_at(5));

            let strides = buffer(device, 1 << 16, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
            let mut p = std::ptr::null_mut();
            strides.Map(0, None, Some(&mut p)).map_err(|e| e.to_string())?;
            std::ptr::write_bytes(p.cast::<u8>(), 0, 1 << 16);
            let words = p.cast::<u32>();
            words.add(1).write(4 | VIEW_INTEGER);
            words.add(2).write(8);
            words.add(3).write(4 | VIEW_INTEGER | VIEW_SIGNED);
            words.add(4).write(4 | VIEW_INTEGER);
            words.add(5).write(12);
            strides.Unmap(0, None);

            list.SetDescriptorHeaps(&[Some(heap.clone())]);
            list.SetComputeRootSignature(&root);
            list.SetPipelineState(&pso);
            let mut views: Vec<(u8, u8)> = shader
                .root_cbvs
                .iter()
                .map(|&r| (r, 0))
                .chain(shader.root_srvs.iter().map(|&r| (r, 1)))
                .chain(shader.root_uavs.iter().map(|&r| (r, 2)))
                .collect();
            views.sort_unstable();
            views.dedup();
            let zero_va = zeros.GetGPUVirtualAddress();
            let mut scratch = Vec::new();
            for (k, &(slot, kind)) in views.iter().enumerate() {
                let param = 1 + k as u32;
                match kind {
                    0 => list.SetComputeRootConstantBufferView(param, zero_va),
                    1 if slot == super::super::SLOT_STRIDES => {
                        list.SetComputeRootShaderResourceView(param, strides.GetGPUVirtualAddress())
                    }
                    1 => list.SetComputeRootShaderResourceView(param, zero_va),
                    _ => {
                        let b = buffer(device, 1 << 16, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                        list.SetComputeRootUnorderedAccessView(param, b.GetGPUVirtualAddress());
                        scratch.push(b);
                    }
                }
            }
            let dwords = shader.user_data_dwords().max(1) as usize;
            for (i, &[slot_a, slot_b]) in pairs.iter().enumerate() {
                let case = [0, 0, 32 * slot_a, 32 * slot_b];
                let mut ud = vec![0u32; dwords];
                for u in &shader.user_data {
                    ud[u.index as usize] = match (u.root, u.slot) {
                        (RootType::Constants, 0) => case[u.dword as usize],
                        (RootType::Table, 1) | (RootType::ResourceHeap, 2) => 0,
                        other => return Err(format!("unexpected user data {other:?}")),
                    };
                }
                list.SetComputeRoot32BitConstants(0, ud.len() as u32, ud.as_ptr().cast(), 0);
                list.Dispatch(1, 1, 1);
                list.ResourceBarrier(&[transition(
                    &target,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
                list.CopyBufferRegion(&back, 32 * i as u64, &target, 0, 32);
                list.ResourceBarrier(&[transition(
                    &target,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                )]);
            }
            list.Close().map_err(|e| e.to_string())?;
            queue.ExecuteCommandLists(&[Some(list.cast().map_err(|e| e.to_string())?)]);
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).map_err(|e| e.to_string())?;
            queue.Signal(&fence, 1).map_err(|e| e.to_string())?;
            let start = std::time::Instant::now();
            while fence.GetCompletedValue() < 1 {
                if let Err(e) = device.GetDeviceRemovedReason() {
                    return Err(format!("device removed: {e}"));
                }
                if start.elapsed().as_secs() > 60 {
                    return Err("the dispatches did not complete".to_owned());
                }
                std::thread::yield_now();
            }
            let mut p = std::ptr::null_mut();
            back.Map(0, None, Some(&mut p)).map_err(|e| e.to_string())?;
            let raw = std::slice::from_raw_parts(p.cast::<[u32; 8]>(), pairs.len()).to_vec();
            back.Unmap(0, None);
            Ok(raw)
        }
    }

    /// Reads through a `ResourceHeap` descriptor joined per lane across a
    /// divergent per-lane branch (`Source::LanePhi`) evaluate `SLOT_STRIDES` per
    /// lane: both integer-vs-float `d16` extraction (`integer_view`) across
    /// views of distinct format/stride and untyped indexed element addressing
    /// (`slot_stride`, masking `VIEW_STRIDE_BITS`) preserve each lane's chosen
    /// descriptor stride and kind on hardware and WARP.
    #[test]
    fn resource_heap_view_through_lane_phi_uses_each_lanes_stride_and_kind() {
        if larp_core::agility::tests_lack_shader_model_6_6() {
            return;
        }
        let typed_cases: &[([u32; 2], u32, u32)] = &[
            ([1, 2], 0xBEEF_1234, 0x4000_3C00), // 4B R16G16_UINT vs 8B R16G16B16A16_FLOAT
            ([2, 1], 0x4000_3C00, 0xBEEF_1234),
            ([3, 2], 0x8001_7FFF, 0x4000_3C00), // 4B R16G16_SINT vs 8B R16G16B16A16_FLOAT
        ];
        let indexed_cases: &[([u32; 2], u32, u32)] = &[
            ([4, 5], 0xBEEF_1234, 0x3555_C200), // 4B|VIEW_INTEGER stride vs 12B stride
            ([5, 4], 0x3555_C200, 0xBEEF_1234),
        ];

        let mut shaders = Vec::new();
        for wave64 in [false, true] {
            shaders.push(("typed_d16", wave64, build_lane_phi_cs(0x81, wave64), typed_cases));
            shaders.push(("indexed_dword", wave64, build_lane_phi_cs(0x0C, wave64), indexed_cases));
        }

        let _one = super::super::host::GPU_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut ran = 0;
        let mut wrong = Vec::new();
        for (backend, warp) in [("hardware", false), ("warp", true)] {
            let host = match device(warp) {
                Ok(host) => host,
                Err(e) => {
                    eprintln!("no SM 6.6 {backend} device ({e}); skipped");
                    continue;
                }
            };
            for &(mode, wave64, ref shader, cases) in &shaders {
                let pairs: Vec<[u32; 2]> = cases.iter().map(|c| c.0).collect();
                let got = run_multi_slot_cases(&host, shader, &pairs)
                    .unwrap_or_else(|e| panic!("{backend} ({mode}, wave64={wave64}): {e}"));
                for ((slots, want_even, want_odd), lanes) in cases.iter().zip(got) {
                    for (lane, actual) in lanes.into_iter().enumerate() {
                        let want = if lane & 1 == 0 { *want_even } else { *want_odd };
                        if actual != want {
                            wrong.push(format!(
                                "{backend} ({mode}, wave64={wave64}, slots={slots:?}, lane={lane}): got {actual:#010x}, want {want:#010x}"
                            ));
                        }
                    }
                }
            }
            ran += 1;
        }
        assert!(ran > 0, "no SM 6.6 device");
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }

    fn build_mixed_heap_table_scalar_cs(load_op: u8, use_phi: bool, table_first: bool) -> HostShader {
        let _limit = VIEW_LIMIT_LOCK.read().unwrap_or_else(|e| e.into_inner());
        let table_load = |dst: u8| -> [u32; 2] {
            let mut w = s_load_dwordx4(dst, 4);
            w[1] |= 32;
            w
        };
        let mut words = vec![
            s_mov_b32(5, 0x80),
            s_mov_b32(7, 0x80),
        ];
        words.extend_from_slice(&s_load_dwordx4(8, 4));
        words.push(vop1(0x001, 5, 128 + 1));
        words.push(vop1(0x001, 0, 128));
        if use_phi {
            let (then_load, else_load) = if table_first {
                (table_load(20), s_load_dwordx4_at(20, 6, 3))
            } else {
                (s_load_dwordx4_at(20, 6, 3), table_load(20))
            };
            words.push(sopc(0x07, 3, 0x80));
            words.push(sopp(0x04, (then_load.len() + 1) as i16));
            words.extend_from_slice(&then_load);
            words.push(sopp(0x02, else_load.len() as i16));
            words.extend_from_slice(&else_load);
        } else {
            if table_first {
                words.extend_from_slice(&table_load(12));
                words.extend_from_slice(&s_load_dwordx4_at(16, 6, 3));
            } else {
                words.extend_from_slice(&s_load_dwordx4_at(12, 6, 3));
                words.extend_from_slice(&table_load(16));
            }
            words.push(sopc(0x07, 3, 0x80));
            for k in 0..4u8 {
                words.push(sop2(0x0A, 20 + k, 12 + k, 16 + k));
            }
        }
        words.extend_from_slice(&mubuf(load_op, 0, 5, 20, true, 0));
        words.extend_from_slice(&buffer_store_dword(0, 8, 0));
        words.push(S_ENDPGM);

        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 8,
            layout: vec![
                RootParam { root: RootType::Constants, table_offset_dwords: 0, sgprs: 4, base_register: 0, user_data: 0, slot: 0 },
                RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 4, slot: 1 },
                RootParam { root: RootType::ResourceHeap, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 6, slot: 2 },
            ],
            used: vec![
                UsedResource {
                    kind: ResourceType::Uav,
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    lower_bound: 0,
                    stride: 0,
                    dwords: 4,
                    user_data: 4,
                    slot: 1,
                },
                UsedResource {
                    kind: ResourceType::Srv,
                    root: RootType::Table,
                    table_offset_dwords: 8,
                    lower_bound: 1,
                    stride: 12,
                    dwords: 4,
                    user_data: 4,
                    slot: 1,
                },
            ],
            io: StageIo::Cs(ComputeIo { rsrc2: 8 << 1, threads: [1, 1, 1] }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
        let joined = res
            .descriptors
            .iter()
            .find(|d| {
                if use_phi {
                    matches!(d.source, resource::Source::Phi { .. })
                } else {
                    matches!(d.source, resource::Source::Select { .. })
                }
            })
            .unwrap_or_else(|| panic!("expected mixed Phi/Select descriptor, got {:?}", res.descriptors));
        assert_eq!(joined.source.leaves().len(), 2, "expected two leaves: {joined:?}");

        let io = io::raise(&p, &native).expect("io::raise");
        let c = crate::dxbc::Container { digest: [0; 16], version: (0, 0), size: 0, parts: Vec::new(), raw: &[] };
        let shader = super::super::emit(&c, &native, &p, &st, &io, &res).expect("emit");
        if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
            let mut copy = shader.dxil.clone();
            v.validate(&mut copy).expect("DXIL validation failed");
        }
        shader
    }

    fn build_mixed_lane_phi_cs(load_op: u8, wave64: bool, heap_on_even: bool) -> HostShader {
        let _limit = VIEW_LIMIT_LOCK.read().unwrap_or_else(|e| e.into_inner());
        let s_mov_mask = |dst: u8, src: u8| -> u32 {
            let op = if wave64 { 0x04 } else { 0x03 };
            0xBE80_0000 | u32::from(dst) << 16 | op << 8 | u32::from(src)
        };
        let save_then = if wave64 {
            s_and_saveexec_vcc64(20)
        } else {
            s_and_saveexec_vcc(20)
        };
        let flip_else = 0xBE80_0000 | 20 << 16 | (if wave64 { 0x27 } else { 0x3F }) << 8 | 20;
        let restore_if = if wave64 { s_or_exec64(20) } else { s_or_exec(20) };
        let retry_exec = sop2(if wave64 { 0x15 } else { 0x14 }, EXEC_LO as u8, 28, EXEC_LO as u8);

        let heap_arm = |srsrc: u8, soffset: u8| -> Vec<u32> {
            let mut v = s_load_dwordx4_at(srsrc, 6, soffset).to_vec();
            for k in 0..4u8 {
                v.push(vop1(0x001, 8 + k, sgpr(srsrc + k)));
            }
            v
        };
        let table_arm = |srsrc: u8| -> Vec<u32> {
            let mut load = s_load_dwordx4(srsrc, 4);
            load[1] |= 32;
            let mut v = load.to_vec();
            for k in 0..4u8 {
                v.push(vop1(0x001, 8 + k, sgpr(srsrc + k)));
            }
            v
        };
        let (then_arm, else_arm) = if heap_on_even {
            (heap_arm(12, 2), table_arm(16))
        } else {
            (table_arm(12), heap_arm(16, 3))
        };

        let mut words = vec![
            s_mov_b32(5, 0x80),
            s_mov_b32(7, 0x80),
        ];
        words.extend_from_slice(&s_load_dwordx4(8, 4));
        words.push(vop1(0x001, 5, 128 + 1));
        words.push(vop1(0x001, 6, 128));
        for k in 0..4u8 {
            words.push(vop1(0x001, 8 + k, 128));
        }
        words.push(0x1B << 25 | 1 << 17 | (128 + 1));
        words.push(0x7C00_0000 | 0xC2 << 17 | 1 << 9 | 128);
        words.push(save_then);
        words.push(s_cbranch_execz(then_arm.len() as u32));
        words.extend_from_slice(&then_arm);
        words.push(flip_else);
        words.push(s_cbranch_execz(else_arm.len() as u32));
        words.extend_from_slice(&else_arm);
        words.push(restore_if);
        words.push(s_mov_mask(22, EXEC_LO as u8));

        let mut waterfall = vec![s_mov_mask(28, EXEC_LO as u8)];
        for k in 0..4u8 {
            waterfall.push(vop1(0x002, 24 + k, vgpr(8 + k)));
        }
        for k in 0..4u8 {
            waterfall.push(0x7C00_0000 | 0xD2 << 17 | u32::from(8 + k) << 9 | u32::from(24 + k));
        }
        waterfall.extend_from_slice(&mubuf(load_op, 6, 5, 24, true, 0));
        waterfall.push(retry_exec);
        let loop_back = -((waterfall.len() + 1) as i16);
        waterfall.push(sopp(0x09, loop_back));
        words.extend_from_slice(&waterfall);

        words.push(s_mov_mask(EXEC_LO as u8, 22));
        words.push(0x1A << 25 | 2 << 17 | (128 + 2));
        words.extend_from_slice(&[
            0x38 << 26 | 0x1C << 18 | 1 << 12,
            0x80 << 24 | (8 >> 2) << 16 | 6 << 8 | 2,
        ]);
        words.push(S_ENDPGM);

        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64,
            vgprs: 16,
            layout: vec![
                RootParam { root: RootType::Constants, table_offset_dwords: 0, sgprs: 4, base_register: 0, user_data: 0, slot: 0 },
                RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 4, slot: 1 },
                RootParam { root: RootType::ResourceHeap, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 6, slot: 2 },
            ],
            used: vec![
                UsedResource {
                    kind: ResourceType::Uav,
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    lower_bound: 0,
                    stride: 0,
                    dwords: 4,
                    user_data: 4,
                    slot: 1,
                },
                UsedResource {
                    kind: ResourceType::Srv,
                    root: RootType::Table,
                    table_offset_dwords: 8,
                    lower_bound: 1,
                    stride: 12,
                    dwords: 4,
                    user_data: 4,
                    slot: 1,
                },
            ],
            io: StageIo::Cs(ComputeIo { rsrc2: 8 << 1, threads: [8, 1, 1] }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
        let lane_phis: Vec<_> = res
            .descriptors
            .iter()
            .filter(|d| matches!(d.source, resource::Source::LanePhi { .. }))
            .collect();
        assert_eq!(lane_phis.len(), 1, "expected one Source::LanePhi, got {:?}", res.descriptors);
        assert_eq!(lane_phis[0].source.leaves().len(), 2, "expected heap and table leaves: {lane_phis:?}");

        let io = io::raise(&p, &native).expect("io::raise");
        let c = crate::dxbc::Container { digest: [0; 16], version: (0, 0), size: 0, parts: Vec::new(), raw: &[] };
        let shader = super::super::emit(&c, &native, &p, &st, &io, &res).expect("emit");
        if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
            let mut copy = shader.dxil.clone();
            v.validate(&mut copy).expect("DXIL validation failed");
        }
        shader
    }

    fn run_mixed_lane_phi_case(
        host: &Host,
        shader: &HostShader,
        heap_slot: u32,
        table_slot: u32,
    ) -> Result<[u32; 8], String> {
        let (root, pso) = host.compute_pipeline(shader)?;
        let device = &host.device;
        // SAFETY: D3D12 calls on live objects with valid descriptions; resources
        // outlive command-list execution (waited on the fence below).
        unsafe {
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
                .map_err(|e| e.to_string())?;
            let alloc: ID3D12CommandAllocator =
                device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).map_err(|e| e.to_string())?;
            let list: ID3D12GraphicsCommandList =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).map_err(|e| e.to_string())?;
            let target = buffer(device, 256, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            let zeros = buffer(device, 1 << 16, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
            let back = buffer(device, 32, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);

            let src_words: [u32; 8] = [
                0xDEAD_0000, // dword 0 (byte 0): table view byte-0 sentinel (wrong if stride=0)
                0xBEEF_1234, // dword 1 (byte 4)
                0x4000_3C00, // dword 2 (byte 8)
                0x3555_C200, // dword 3 (byte 12): table view element 1 at static stride 12
                0xCAFE_0000, // dword 4 (byte 16): heap view (FirstElement=4) byte-0
                0x8001_7FFF, // dword 5 (byte 20)
                0x1111_2222, // dword 6 (byte 24)
                0x7777_8888, // dword 7 (byte 28)
            ];
            let source_buf = buffer(device, 256, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
            let mut q = std::ptr::null_mut();
            source_buf.Map(0, None, Some(&mut q)).map_err(|e| e.to_string())?;
            std::ptr::write_bytes(q.cast::<u8>(), 0, 256);
            std::ptr::copy_nonoverlapping(src_words.as_ptr(), q.cast::<u32>(), src_words.len());
            source_buf.Unmap(0, None);

            let heap: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 16,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .map_err(|e| e.to_string())?;
            let raw_uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_UAV {
                        FirstElement: 0,
                        NumElements: 64,
                        Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                        ..Default::default()
                    },
                },
            };
            let raw_srv = |first: u64, count: u32| D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_SRV {
                        FirstElement: first,
                        NumElements: count,
                        Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                        ..Default::default()
                    },
                },
            };
            let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
            let cpu = heap.GetCPUDescriptorHandleForHeapStart();
            let handle_at = |slot: usize| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu.ptr + slot * step };
            for slot in 0..16 {
                device.CreateUnorderedAccessView(&target, None, Some(&raw_uav), handle_at(slot));
            }
            device.CreateShaderResourceView(&source_buf, Some(&raw_srv(4, 12)), handle_at(heap_slot as usize));
            device.CreateShaderResourceView(&source_buf, Some(&raw_srv(0, 16)), handle_at(table_slot as usize));

            let lists = buffer(device, 1 << 16, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
            let mut p = std::ptr::null_mut();
            lists.Map(0, None, Some(&mut p)).map_err(|e| e.to_string())?;
            std::ptr::write_bytes(p.cast::<u8>(), 0, 1 << 16);
            p.cast::<u32>().add(1).write(table_slot);
            lists.Unmap(0, None);

            list.SetDescriptorHeaps(&[Some(heap.clone())]);
            list.SetComputeRootSignature(&root);
            list.SetPipelineState(&pso);
            let mut views: Vec<(u8, u8)> = shader
                .root_cbvs
                .iter()
                .map(|&r| (r, 0))
                .chain(shader.root_srvs.iter().map(|&r| (r, 1)))
                .chain(shader.root_uavs.iter().map(|&r| (r, 2)))
                .collect();
            views.sort_unstable();
            views.dedup();
            let zero_va = zeros.GetGPUVirtualAddress();
            let mut scratch = Vec::new();
            for (k, &(slot, kind)) in views.iter().enumerate() {
                let param = 1 + k as u32;
                match kind {
                    0 => list.SetComputeRootConstantBufferView(param, zero_va),
                    1 if slot == super::super::SLOT_TABLES => {
                        list.SetComputeRootShaderResourceView(param, lists.GetGPUVirtualAddress())
                    }
                    1 => list.SetComputeRootShaderResourceView(param, zero_va),
                    _ => {
                        let b = buffer(device, 1 << 16, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                        list.SetComputeRootUnorderedAccessView(param, b.GetGPUVirtualAddress());
                        scratch.push(b);
                    }
                }
            }
            let dwords = shader.user_data_dwords().max(1) as usize;
            let case = [0, 0, 32 * heap_slot, 32 * heap_slot];
            let mut ud = vec![0u32; dwords];
            for u in &shader.user_data {
                ud[u.index as usize] = match (u.root, u.slot) {
                    (RootType::Constants, 0) => case[u.dword as usize],
                    (RootType::Table, 1) | (RootType::ResourceHeap, 2) => 0,
                    other => return Err(format!("unexpected user data {other:?}")),
                };
            }
            list.SetComputeRoot32BitConstants(0, ud.len() as u32, ud.as_ptr().cast(), 0);
            list.Dispatch(1, 1, 1);
            list.ResourceBarrier(&[transition(
                &target,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            list.CopyBufferRegion(&back, 0, &target, 0, 32);
            list.Close().map_err(|e| e.to_string())?;
            queue.ExecuteCommandLists(&[Some(list.cast().map_err(|e| e.to_string())?)]);
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).map_err(|e| e.to_string())?;
            queue.Signal(&fence, 1).map_err(|e| e.to_string())?;
            let start = std::time::Instant::now();
            while fence.GetCompletedValue() < 1 {
                if let Err(e) = device.GetDeviceRemovedReason() {
                    return Err(format!("device removed: {e}"));
                }
                if start.elapsed().as_secs() > 60 {
                    return Err("the dispatch did not complete".to_owned());
                }
                std::thread::yield_now();
            }
            let mut out_ptr = std::ptr::null_mut();
            back.Map(0, None, Some(&mut out_ptr)).map_err(|e| e.to_string())?;
            let out = *out_ptr.cast::<[u32; 8]>();
            back.Unmap(0, None);
            Ok(out)
        }
    }

    /// Composite descriptors (`Source::Select`, `Source::Phi`, `Source::LanePhi`)
    /// mixing a `ResourceHeap` arm with a `RootType::Table` arm deliberately
    /// decline `SLOT_STRIDES` (`slot_word` returns `None`) rather than
    /// fabricating a `0` stride/kind word for the table arm: `SLOT_STRIDES` is
    /// omitted, `SLOT_TABLES` is retained, and table lanes preserve their
    /// static `UsedResource` stride (`12`) on GPU and WARP. (Per-arm blending of
    /// dynamic `SLOT_STRIDES` with static table strides is out of scope of
    /// `slot_word`, so heap lanes are not asserted against a conflicting stride.)
    #[test]
    fn mixed_heap_and_table_views_omit_slot_strides_and_keep_table_stride() {
        if larp_core::agility::tests_lack_shader_model_6_6() {
            return;
        }
        for use_phi in [false, true] {
            let kind = if use_phi { "Phi" } else { "Select" };
            let indexed = build_mixed_heap_table_scalar_cs(0x0C, use_phi, true);
            assert!(
                !indexed.root_srvs.contains(&super::super::SLOT_STRIDES),
                "mixed {kind} indexed load must not read SLOT_STRIDES: {:?}",
                indexed.root_srvs
            );
            assert!(
                indexed.root_srvs.contains(&super::super::SLOT_TABLES),
                "mixed {kind} indexed load must read SLOT_TABLES: {:?}",
                indexed.root_srvs
            );
            for table_first in [true, false] {
                let typed = build_mixed_heap_table_scalar_cs(0x81, use_phi, table_first);
                assert!(
                    !typed.root_srvs.contains(&super::super::SLOT_STRIDES),
                    "mixed {kind} (table_first={table_first}) d16 load must not read SLOT_STRIDES: {:?}",
                    typed.root_srvs
                );
                assert!(
                    typed.root_srvs.contains(&super::super::SLOT_TABLES),
                    "mixed {kind} (table_first={table_first}) d16 load must read SLOT_TABLES: {:?}",
                    typed.root_srvs
                );
            }
        }

        let mut indexed_lane_phis = Vec::new();
        for wave64 in [false, true] {
            for heap_on_even in [true, false] {
                let typed = build_mixed_lane_phi_cs(0x81, wave64, heap_on_even);
                assert!(
                    !typed.root_srvs.contains(&super::super::SLOT_STRIDES),
                    "mixed LanePhi d16 (wave64={wave64}, heap_on_even={heap_on_even}) must not read SLOT_STRIDES: {:?}",
                    typed.root_srvs
                );
                assert!(
                    typed.root_srvs.contains(&super::super::SLOT_TABLES),
                    "mixed LanePhi d16 (wave64={wave64}, heap_on_even={heap_on_even}) must read SLOT_TABLES: {:?}",
                    typed.root_srvs
                );

                let indexed = build_mixed_lane_phi_cs(0x0C, wave64, heap_on_even);
                assert!(
                    !indexed.root_srvs.contains(&super::super::SLOT_STRIDES),
                    "mixed LanePhi indexed (wave64={wave64}, heap_on_even={heap_on_even}) must not read SLOT_STRIDES: {:?}",
                    indexed.root_srvs
                );
                assert!(
                    indexed.root_srvs.contains(&super::super::SLOT_TABLES),
                    "mixed LanePhi indexed (wave64={wave64}, heap_on_even={heap_on_even}) must read SLOT_TABLES: {:?}",
                    indexed.root_srvs
                );
                indexed_lane_phis.push((wave64, heap_on_even, indexed));
            }
        }

        let _one = super::super::host::GPU_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut ran = 0;
        let mut wrong = Vec::new();
        for (backend, warp) in [("hardware", false), ("warp", true)] {
            let host = match device(warp) {
                Ok(host) => host,
                Err(e) => {
                    eprintln!("no SM 6.6 {backend} device ({e}); skipped");
                    continue;
                }
            };
            for &(wave64, heap_on_even, ref shader) in &indexed_lane_phis {
                let lanes = run_mixed_lane_phi_case(&host, shader, 4, 5).unwrap_or_else(|e| {
                    panic!("{backend} (wave64={wave64}, heap_on_even={heap_on_even}): {e}")
                });
                for (lane, actual) in lanes.into_iter().enumerate() {
                    let is_even = lane & 1 == 0;
                    let is_heap = if heap_on_even { is_even } else { !is_even };
                    if is_heap {
                        continue;
                    }
                    let want = 0x3555_C200;
                    if actual != want {
                        wrong.push(format!(
                            "{backend} (wave64={wave64}, heap_on_even={heap_on_even}, table lane={lane}): got {actual:#010x}, want {want:#010x}"
                        ));
                    }
                }
            }
            ran += 1;
        }
        assert!(ran > 0, "no SM 6.6 device");
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }

    #[test]
    fn composite_slot_word_resolves_full_max_joins_depth_and_rejects_excess() {
        let make_phi_chain = |levels: u8| {
            let mut body = vec![s_mov_b32(7, 0x80), vop1(0x001, 5, 128 + 1)];
            body.extend(s_load_dwordx4_at(20, 6, 2)); // initial heap leaf
            for step in 0..levels {
                let then_load = s_load_dwordx4_at(20, 6, 3);
                body.push(sopc(0x07, 3, 0x80 + step)); // s_cmp_lg_u32 s3, step
                body.push(sopp(0x04, then_load.len() as i16)); // s_cbranch_scc0 -> merge
                body.extend(then_load);
            }
            let load = mubuf(0x83, 6, 5, 20, true, 0);
            let out = [vop1(0x001, 0, vgpr(6)), vop1(0x001, 0, vgpr(6))];
            body.extend_from_slice(&load);
            body.extend_from_slice(&out);
            body
        };
        // Full MAX_JOINS (8) nested Phi joins resolve all 8 composite slot_words with no depth cap in lower.rs.
        let body8 = make_phi_chain(8);
        build_cs_checked(
            &body8,
            true,
            |res| {
                assert!(
                    res.descriptors.iter().any(|d| matches!(d.source, resource::Source::Phi { .. })),
                    "expected nested Source::Phi descriptor"
                );
            },
            |lowered| {
                assert_eq!(
                    lowered.slot_word_composites_emitted, 8,
                    "all 8 nested Phi levels must emit composite slot_word phis, got {}",
                    lowered.slot_word_composites_emitted
                );
            },
        );
        // A 9th nested Phi is explicitly rejected by resource::track (MAX_JOINS) rather than silently omitted.
        let body9 = make_phi_chain(9);
        let err = std::panic::catch_unwind(|| {
            build_cs_checked(&body9, true, |_| {}, |_| {});
        })
        .expect_err("expected explicit MAX_JOINS rejection");
        let msg = err
            .downcast_ref::<String>()
            .map(String::as_str)
            .or_else(|| err.downcast_ref::<&str>().copied())
            .unwrap_or("");
        assert!(
            msg.contains("a descriptor joined too often"),
            "expected explicit MAX_JOINS rejection, got {msg:?}"
        );
    }
}

/// Regression, DXIL op-budget, and hardware/WARP execution tests for
/// [`crate::emit::lower::perm`] (`indexed_read` bit-mask select tree and bounded `M0` elision).
///
/// Kept in this auxiliary test module (`aux_sources`) rather than inside `emit/lower/perm.rs`
/// (`SCOPED_PERM`) so editing or expanding test coverage does not change the per-program
/// translator digest or trigger avoidable shader-cache misses.
mod perm_indexed_read_tests {
    const S_ENDPGM: u32 = 0xBF81_0000;

    const fn s_mov_b32(sdst: u8, src0: u8) -> u32 {
        0xBE80_0000 | (sdst as u32) << 16 | 0x03 << 8 | src0 as u32
    }

    const fn s_load_dwordx4(dst: u8, base: u8) -> [u32; 2] {
        [
            0x3D << 26 | 0x02 << 18 | (dst as u32) << 6 | (base as u32 >> 1),
            125 << 25,
        ]
    }

    const fn sop2(op: u8, sdst: u8, src0: u8, src1: u16) -> u32 {
        0x8000_0000
            | (op as u32) << 23
            | (sdst as u32) << 16
            | (src1 as u32 & 0xFF) << 8
            | src0 as u32
    }

    const fn vop1(op: u16, vdst: u8, src0: u16) -> u32 {
        0x7E00_0000 | (vdst as u32) << 17 | (op as u32) << 9 | (src0 as u32 & 0x1FF)
    }

    const fn vop2(op: u8, vdst: u8, src0: u16, vsrc1: u8) -> u32 {
        (op as u32 & 0x3F) << 25 | (vdst as u32) << 17 | (vsrc1 as u32) << 9 | (src0 as u32 & 0x1FF)
    }

    const fn vgpr(n: u8) -> u16 {
        256 + n as u16
    }

    #[derive(Clone, Copy)]
    enum RegPattern {
        Distinct,
        TailRepeated(u8),
        AllZero,
    }

    fn indexed_read_cs_program(
        pattern: RegPattern,
        m0_setup: &[u32],
        per_lane_store: bool,
    ) -> crate::native::NativeProgram {
        use crate::native::{
            ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo,
            UsedResource,
        };
        let vgprs = 20u32;
        let last = vgprs - 1;
        let mut words = vec![s_mov_b32(5, 0x80)];
        words.extend_from_slice(&s_load_dwordx4(8, 4));
        for r in 1..last as u8 {
            match pattern {
                RegPattern::Distinct => words.push(vop2(0x25, r, 128 + r as u16, 0)),
                RegPattern::TailRepeated(k) if r >= 9 => words.push(vop1(0x01, r, 128 + k as u16)),
                RegPattern::TailRepeated(_) => words.push(vop2(0x25, r, 128 + r as u16, 0)),
                RegPattern::AllZero => words.push(vop1(0x01, r, 128)),
            }
        }
        words.extend_from_slice(m0_setup);
        words.push(vop1(0x43, last as u8, vgpr(1))); // v_movrels_b32 v19, v1
        if per_lane_store {
            words.push(vop2(0x1A, 1, 130, 0));
            words.extend_from_slice(&[0xE070_1000, 0x8002_0000 | last << 8 | 1]);
        } else {
            words.extend_from_slice(&[
                0x38 << 26 | 0x1C << 18,
                0x80 << 24 | ((8u32 >> 2) & 0x1F) << 16 | last << 8,
            ]);
        }
        words.push(S_ENDPGM);
        NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: vgprs as u16,
            layout: vec![
                RootParam {
                    root: RootType::Constants,
                    table_offset_dwords: 0,
                    sgprs: 4,
                    base_register: 0,
                    user_data: 0,
                    slot: 0,
                },
                RootParam {
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    sgprs: 1,
                    base_register: 0,
                    user_data: 4,
                    slot: 0,
                },
            ],
            used: vec![UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 4,
                slot: 0,
            }],
            io: StageIo::Cs(ComputeIo {
                rsrc2: 5 << 1,
                threads: [64, 1, 1],
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        }
    }

    fn lower_native_dxil(native: &crate::native::NativeProgram) -> Vec<u8> {
        use crate::{io, ir, resource, structure};
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res =
            resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
        let io = io::raise(&p, native).expect("io::raise");
        crate::emit::lower::lower(&crate::emit::lower::Parts {
            native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh_stride: 0,
        })
        .expect("lower")
        .dxil
    }

    #[derive(Debug, Default, PartialEq, Eq)]
    struct DxilOpCounts {
        insts: usize,
        lshrs: usize,
        ands: usize,
        cmp_ne: usize,
        cmp_iult: usize,
        selects: usize,
        bytes: usize,
    }

    fn count_dxil_ops(dxil: &[u8]) -> DxilOpCounts {
        use crate::emit::lower::int_image_load_tests::dxil_records;
        let mut c = DxilOpCounts {
            bytes: dxil.len(),
            ..Default::default()
        };
        dxil_records(dxil, |blk, code, ops| {
            if blk == Some(12) {
                if code != 1 {
                    c.insts += 1;
                }
                if code == 2 && ops.get(2) == Some(&8) {
                    c.lshrs += 1;
                } else if code == 2 && ops.get(2) == Some(&10) {
                    c.ands += 1;
                } else if code == 28 && ops.get(2) == Some(&33) {
                    c.cmp_ne += 1;
                } else if code == 28 && ops.get(2) == Some(&36) {
                    c.cmp_iult += 1;
                } else if code == 29 {
                    c.selects += 1;
                }
            }
        });
        c
    }

    #[test]
    fn indexed_read_uses_bit_masks_without_shifts_and_elides_bounded_checks() {
        let emit = |m0_setup: &[u32]| {
            let native = indexed_read_cs_program(RegPattern::Distinct, m0_setup, false);
            lower_native_dxil(&native)
        };

        // Constant M0 (3): direct register pick, 0 tree selects and 0 bitops beyond setup.
        let const_dxil = emit(&[s_mov_b32(124, 128 + 3)]);
        let const_ops = count_dxil_ops(&const_dxil);

        // Unbounded M0 (`m0 = s1`): 18 registers -> 5 levels (1..=16), 0 extra `LShr` ops, 5 `And` bit tests.
        let unbounded_dxil = emit(&[s_mov_b32(124, 1)]);
        let unb_ops = count_dxil_ops(&unbounded_dxil);
        assert_eq!(
            unb_ops.lshrs, const_ops.lshrs,
            "indexed_read must test M0 bits with `& (1 << bit)` instead of `lshr`: {} vs {}",
            unb_ops.lshrs, const_ops.lshrs
        );
        assert_eq!(
            unb_ops.ands,
            const_ops.ands + 5,
            "18 regs -> 5 bit-mask `and`s: {} vs {}",
            unb_ops.ands,
            const_ops.ands
        );
        assert!(unb_ops.selects > const_ops.selects);

        // Bounded M0 (`m0 = s1 & 7`): truncated to 8 active regs -> 3 levels + no bounds check select.
        // `s_and_b32 m0, s1, 7` adds 1 `And` for the instruction itself plus 3 tree bit-mask `And`s.
        let masked_dxil = emit(&[sop2(0x0E, 124, 1, 128 + 7)]);
        let msk_ops = count_dxil_ops(&masked_dxil);
        assert_eq!(
            msk_ops.lshrs, const_ops.lshrs,
            "masked M0 must emit no extra `lshr`"
        );
        assert_eq!(
            msk_ops.ands,
            const_ops.ands + 4,
            "m0 = s1 & 7 must emit 1 mask + 3 bit tests: {} vs {}",
            msk_ops.ands,
            const_ops.ands
        );
        assert_eq!(
            msk_ops.selects,
            const_ops.selects + 7,
            "8 active regs with bounded M0 <= 7 must emit exactly 7 tree selects and no bounds check: {} vs {}",
            msk_ops.selects,
            const_ops.selects
        );
        assert_eq!(
            msk_ops.cmp_iult, const_ops.cmp_iult,
            "bounded m0 = s1 & 7 must omit `m0 < span` IULT bounds check"
        );

        // Bounded non-power-of-two M0 (`m0 = s1 & 5`): truncated to 6 active regs -> 3 levels,
        // 6 tree selects (`(0,1),(2,3),(4,5)` -> `(01,23),(45,0)` -> `(0123,450)`), no bounds check.
        let non_pow2_dxil = emit(&[sop2(0x0E, 124, 1, 128 + 5)]);
        let np2_ops = count_dxil_ops(&non_pow2_dxil);
        assert_eq!(np2_ops.lshrs, const_ops.lshrs);
        assert_eq!(np2_ops.ands, const_ops.ands + 4);
        assert_eq!(np2_ops.selects, const_ops.selects + 6);
        assert_eq!(np2_ops.cmp_iult, const_ops.cmp_iult);

        // Bounded M0 exceeding `regs.len()` yet < `span` (`m0 = s1 & 21`, 18 regs, span 32):
        // keeps all 18 regs in 5-level tree and still omits the `m0 < 32` bounds check.
        let padded_dxil = emit(&[sop2(0x0E, 124, 1, 128 + 21)]);
        let pad_ops = count_dxil_ops(&padded_dxil);
        assert_eq!(pad_ops.lshrs, const_ops.lshrs);
        assert_eq!(pad_ops.cmp_iult, const_ops.cmp_iult);
        assert_eq!(pad_ops.selects, unb_ops.selects - 1);
    }

    #[test]
    fn indexed_read_emitted_dxil_op_budgets() {
        #[derive(Clone, Copy)]
        struct Budget {
            insts: usize,
            lshrs: usize,
            ands: usize,
            cmp_ne: usize,
            cmp_iult: usize,
            selects: usize,
        }

        let cases: [(&str, RegPattern, [u32; 1], Budget, Option<Budget>); 10] = [
            (
                "const_in_m0_3",
                RegPattern::Distinct,
                [s_mov_b32(124, 128 + 3)],
                Budget { insts: 30, lshrs: 1, ands: 1, cmp_ne: 0, cmp_iult: 1, selects: 2 },
                Some(Budget { insts: 56, lshrs: 2, ands: 3, cmp_ne: 0, cmp_iult: 1, selects: 2 }),
            ),
            (
                "const_oob_m0_25",
                RegPattern::Distinct,
                [s_mov_b32(124, 128 + 25)],
                Budget { insts: 29, lshrs: 1, ands: 1, cmp_ne: 0, cmp_iult: 1, selects: 2 },
                Some(Budget { insts: 56, lshrs: 2, ands: 3, cmp_ne: 0, cmp_iult: 1, selects: 2 }),
            ),
            (
                "bounded_and_3",
                RegPattern::Distinct,
                [sop2(0x0E, 124, 1, 128 + 3)],
                Budget { insts: 43, lshrs: 1, ands: 4, cmp_ne: 2, cmp_iult: 1, selects: 5 },
                None,
            ),
            (
                "bounded_and_5",
                RegPattern::Distinct,
                [sop2(0x0E, 124, 1, 128 + 5)],
                Budget { insts: 50, lshrs: 1, ands: 5, cmp_ne: 3, cmp_iult: 1, selects: 8 },
                None,
            ),
            (
                "bounded_and_7",
                RegPattern::Distinct,
                [sop2(0x0E, 124, 1, 128 + 7)],
                Budget { insts: 53, lshrs: 1, ands: 5, cmp_ne: 3, cmp_iult: 1, selects: 9 },
                None,
            ),
            (
                "bounded_and_15",
                RegPattern::Distinct,
                [sop2(0x0E, 124, 1, 128 + 15)],
                Budget { insts: 71, lshrs: 1, ands: 6, cmp_ne: 4, cmp_iult: 1, selects: 17 },
                None,
            ),
            (
                "bounded_and_21_padded",
                RegPattern::Distinct,
                [sop2(0x0E, 124, 1, 128 + 21)],
                Budget { insts: 80, lshrs: 1, ands: 7, cmp_ne: 5, cmp_iult: 1, selects: 22 },
                None,
            ),
            (
                "unbounded_distinct_18",
                RegPattern::Distinct,
                [s_mov_b32(124, 1)],
                Budget { insts: 81, lshrs: 1, ands: 6, cmp_ne: 5, cmp_iult: 2, selects: 23 },
                None,
            ),
            (
                "unbounded_repeated_tail",
                RegPattern::TailRepeated(42),
                [s_mov_b32(124, 1)],
                Budget { insts: 63, lshrs: 1, ands: 6, cmp_ne: 5, cmp_iult: 2, selects: 15 },
                Some(Budget { insts: 72, lshrs: 2, ands: 8, cmp_ne: 5, cmp_iult: 2, selects: 15 }),
            ),
            (
                "unbounded_all_zero",
                RegPattern::AllZero,
                [s_mov_b32(124, 1)],
                Budget { insts: 29, lshrs: 1, ands: 1, cmp_ne: 0, cmp_iult: 1, selects: 2 },
                Some(Budget { insts: 40, lshrs: 2, ands: 3, cmp_ne: 0, cmp_iult: 1, selects: 2 }),
            ),
        ];

        for (name, pattern, m0_setup, opt_want, unopt_want) in cases {
            let native = indexed_read_cs_program(pattern, &m0_setup, true);
            let got = count_dxil_ops(&lower_native_dxil(&native));
            eprintln!(
                "indexed_read dxil [{name}]: insts={}, lshr={}, and={}, ne={}, iult={}, select={}, bytes={}",
                got.insts, got.lshrs, got.ands, got.cmp_ne, got.cmp_iult, got.selects, got.bytes,
            );
            assert_eq!(got.insts, opt_want.insts, "{name} insts");
            assert_eq!(got.lshrs, opt_want.lshrs, "{name} lshrs");
            assert_eq!(got.ands, opt_want.ands, "{name} ands");
            assert_eq!(got.cmp_ne, opt_want.cmp_ne, "{name} cmp_ne");
            assert_eq!(got.cmp_iult, opt_want.cmp_iult, "{name} cmp_iult");
            assert_eq!(got.selects, opt_want.selects, "{name} selects");

            if let Some(u_want) = unopt_want {
                let u_got = crate::emit::with_shader_opt(0, || {
                    count_dxil_ops(&lower_native_dxil(&native))
                });
                eprintln!(
                    "  unoptimized IR [{name}]: insts={}, lshr={}, and={}, ne={}, iult={}, select={}",
                    u_got.insts, u_got.lshrs, u_got.ands, u_got.cmp_ne, u_got.cmp_iult, u_got.selects,
                );
                assert_eq!(u_got.insts, u_want.insts, "{name} unopt insts");
                assert_eq!(u_got.lshrs, u_want.lshrs, "{name} unopt lshrs");
                assert_eq!(u_got.ands, u_want.ands, "{name} unopt ands");
                assert_eq!(u_got.cmp_ne, u_want.cmp_ne, "{name} unopt cmp_ne");
                assert_eq!(u_got.cmp_iult, u_want.cmp_iult, "{name} unopt cmp_iult");
                assert_eq!(u_got.selects, u_want.selects, "{name} unopt selects");
            }
        }
    }

    #[cfg(windows)]
    mod gpu {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::*;
        use windows::Win32::Graphics::Dxgi::*;
        use windows::core::Interface;

        use super::{RegPattern, indexed_read_cs_program, s_mov_b32, sop2};
        use crate::emit::HostShader;
        use crate::emit::host::Host;
        use crate::emit::validator;
        use crate::native::{HwStage, NativeProgram, RootType};
        use crate::{io, ir, resource, structure};

        fn lower_validated(native: NativeProgram) -> HostShader {
            let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
            let st = structure::structure(&p).expect("structure");
            let res =
                resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
            let io = io::raise(&p, &native).expect("io::raise");
            let l = crate::emit::lower::lower(&crate::emit::lower::Parts {
                native: &native,
                p: &p,
                st: &st,
                io: &io,
                res: &res,
                inputs: Vec::new(),
                outputs: Vec::new(),
                prims: Vec::new(),
                mesh_stride: 0,
            })
            .expect("lower");
            let mut dxil = l.dxil;
            if let Ok(mut v) =
                validator::Validator::load(validator::Validator::default_path().as_deref())
            {
                v.validate(&mut dxil).expect("DXIL validation failed");
            }
            HostShader {
                stage: HwStage::Cs,
                dxil,
                user_data: l.user_data,
                static_samplers: Vec::new(),
                samplers: l.samplers,
                root_cbvs: l.root_cbvs,
                root_srvs: l.root_srvs,
                root_uavs: l.root_uavs,
                root_indexed_views: res.root_indexed_views.clone(),
                half_views: l.half_views,
                half_accesses: l.half_accesses,
                lds_meetings: l.lds_meetings,
                constant_reads: l.constant_reads,
                slot_views: l.slot_views,
            }
        }

        fn buffer(
            device: &ID3D12Device,
            bytes: u64,
            heap: D3D12_HEAP_TYPE,
            state: D3D12_RESOURCE_STATES,
        ) -> ID3D12Resource {
            let props = D3D12_HEAP_PROPERTIES {
                Type: heap,
                ..Default::default()
            };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: bytes,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: if heap == D3D12_HEAP_TYPE_DEFAULT {
                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
                } else {
                    D3D12_RESOURCE_FLAG_NONE
                },
                ..Default::default()
            };
            let mut r: Option<ID3D12Resource> = None;
            // SAFETY: valid descriptions and out pointer.
            unsafe {
                device.CreateCommittedResource(
                    &props,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    state,
                    None,
                    &mut r,
                )
            }
            .expect("CreateCommittedResource");
            r.expect("a buffer")
        }

        fn transition(
            r: &ID3D12Resource,
            from: D3D12_RESOURCE_STATES,
            to: D3D12_RESOURCE_STATES,
        ) -> D3D12_RESOURCE_BARRIER {
            D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                        // SAFETY: a borrowed pointer the barrier never releases.
                        pResource: unsafe { std::mem::transmute_copy(r) },
                        Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        StateBefore: from,
                        StateAfter: to,
                    }),
                },
            }
        }

        fn run_dwords(
            host: &Host,
            shader: &HostShader,
            cases: &[[u32; 4]],
            dwords_per_case: usize,
        ) -> Result<Vec<Vec<u32>>, String> {
            let (root, pso) = host.compute_pipeline(shader)?;
            let device = &host.device;
            let case_bytes = (4 * dwords_per_case) as u64;
            let out_bytes = case_bytes * cases.len() as u64;
            let target_bytes = case_bytes.max(256);
            // SAFETY: valid D3D12 calls; buffers live until the fence completes.
            unsafe {
                let queue: ID3D12CommandQueue = device
                    .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                        Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                        ..Default::default()
                    })
                    .map_err(|e| e.to_string())?;
                let alloc: ID3D12CommandAllocator = device
                    .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                    .map_err(|e| e.to_string())?;
                let list: ID3D12GraphicsCommandList = device
                    .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)
                    .map_err(|e| e.to_string())?;
                let target = buffer(
                    device,
                    target_bytes,
                    D3D12_HEAP_TYPE_DEFAULT,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                );
                let back = buffer(
                    device,
                    out_bytes.max(256),
                    D3D12_HEAP_TYPE_READBACK,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                );
                let zeros = buffer(
                    device,
                    256,
                    D3D12_HEAP_TYPE_DEFAULT,
                    D3D12_RESOURCE_STATE_COMMON,
                );
                let heap: ID3D12DescriptorHeap = device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                        NumDescriptors: 16,
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        NodeMask: 0,
                    })
                    .map_err(|e| e.to_string())?;
                let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                    Format: DXGI_FORMAT_R32_TYPELESS,
                    ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                    Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                        Buffer: D3D12_BUFFER_UAV {
                            FirstElement: 0,
                            NumElements: (target_bytes / 4) as u32,
                            Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                            ..Default::default()
                        },
                    },
                };
                device.CreateUnorderedAccessView(
                    &target,
                    None,
                    Some(&uav),
                    heap.GetCPUDescriptorHandleForHeapStart(),
                );
                let tables = buffer(
                    device,
                    256,
                    D3D12_HEAP_TYPE_UPLOAD,
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                );
                let mut p = std::ptr::null_mut();
                tables.Map(0, None, Some(&mut p)).map_err(|e| e.to_string())?;
                std::ptr::write_bytes(p.cast::<u8>(), 0, 256);
                tables.Unmap(0, None);
                list.SetDescriptorHeaps(&[Some(heap.clone())]);
                list.SetComputeRootSignature(&root);
                list.SetPipelineState(&pso);
                let mut views: Vec<(u8, u8)> = shader
                    .root_cbvs
                    .iter()
                    .map(|&r| (r, 0))
                    .chain(shader.root_srvs.iter().map(|&r| (r, 1)))
                    .chain(shader.root_uavs.iter().map(|&r| (r, 2)))
                    .collect();
                views.sort_unstable();
                views.dedup();
                let zero_va = zeros.GetGPUVirtualAddress();
                for (k, &(slot, kind)) in views.iter().enumerate() {
                    let param = 1 + k as u32;
                    match kind {
                        0 => list.SetComputeRootConstantBufferView(param, zero_va),
                        1 if slot == crate::emit::SLOT_STRIDES => {
                            list.SetComputeRootShaderResourceView(param, tables.GetGPUVirtualAddress())
                        }
                        1 => list.SetComputeRootShaderResourceView(param, zero_va),
                        _ => list.SetComputeRootUnorderedAccessView(param, zero_va),
                    }
                }
                let dwords = shader.user_data_dwords().max(1) as usize;
                for (i, case) in cases.iter().enumerate() {
                    let mut ud = vec![0u32; dwords];
                    for u in &shader.user_data {
                        ud[u.index as usize] = match (u.root, u.slot) {
                            (RootType::Constants, 0) => case[u.dword as usize],
                            (RootType::Table, _) => 0,
                            (RootType::Other(crate::emit::USER_ZERO), 0) => 0,
                            other => return Err(format!("unexpected user data {other:?}")),
                        };
                    }
                    list.SetComputeRoot32BitConstants(0, ud.len() as u32, ud.as_ptr().cast(), 0);
                    list.Dispatch(1, 1, 1);
                    list.ResourceBarrier(&[transition(
                        &target,
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        D3D12_RESOURCE_STATE_COPY_SOURCE,
                    )]);
                    list.CopyBufferRegion(&back, case_bytes * i as u64, &target, 0, case_bytes);
                    list.ResourceBarrier(&[transition(
                        &target,
                        D3D12_RESOURCE_STATE_COPY_SOURCE,
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    )]);
                }
                list.Close().map_err(|e| e.to_string())?;
                queue.ExecuteCommandLists(&[Some(list.cast().map_err(|e| e.to_string())?)]);
                let fence: ID3D12Fence = device
                    .CreateFence(0, D3D12_FENCE_FLAG_NONE)
                    .map_err(|e| e.to_string())?;
                queue.Signal(&fence, 1).map_err(|e| e.to_string())?;
                let start = std::time::Instant::now();
                while fence.GetCompletedValue() < 1 {
                    if let Err(e) = device.GetDeviceRemovedReason() {
                        return Err(format!("device removed: {e}"));
                    }
                    if start.elapsed().as_secs() > 60 {
                        return Err("the dispatches did not complete".to_owned());
                    }
                    std::thread::yield_now();
                }
                let mut out_ptr = std::ptr::null_mut();
                back.Map(0, None, Some(&mut out_ptr))
                    .map_err(|e| e.to_string())?;
                let flat = std::slice::from_raw_parts(
                    out_ptr.cast::<u32>(),
                    cases.len() * dwords_per_case,
                );
                let out = flat.chunks(dwords_per_case).map(|c| c.to_vec()).collect();
                back.Unmap(0, None);
                Ok(out)
            }
        }

        fn adapter_label(host: &Host) -> String {
            // SAFETY: plain DXGI lookup for the device's own adapter LUID.
            unsafe {
                let Ok(factory) = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
                else {
                    return "unknown".to_owned();
                };
                let Ok(adapter) =
                    factory.EnumAdapterByLuid::<IDXGIAdapter1>(host.device.GetAdapterLuid())
                else {
                    return "unknown".to_owned();
                };
                let Ok(desc) = adapter.GetDesc1() else {
                    return "unknown".to_owned();
                };
                let end = desc
                    .Description
                    .iter()
                    .position(|&unit| unit == 0)
                    .unwrap_or(desc.Description.len());
                format!(
                    "{} ({:04x}:{:04x})",
                    String::from_utf16_lossy(&desc.Description[..end]),
                    desc.VendorId,
                    desc.DeviceId
                )
            }
        }

        /// Verifies masked, bounded, and constant `M0` lowering against the translator's `v_movrels`
        /// model (`regs[m0]` or `0` out of range) on both hardware GPU and WARP.
        #[test]
        fn indexed_read_masked_and_constant_m0_match_translator_model() {
            let build_indexed = |pattern: RegPattern, m0_setup: &[u32]| {
                lower_validated(indexed_read_cs_program(pattern, m0_setup, true))
            };

            let masked_7 = [sop2(0x0E, 124, 1, 128 + 7)];
            let masked_5 = [sop2(0x0E, 124, 1, 128 + 5)];
            let masked_21 = [sop2(0x0E, 124, 1, 128 + 21)];
            let const_in_3 = [s_mov_b32(124, 128 + 3)];
            let const_oob_25 = [s_mov_b32(124, 128 + 25)];
            let unb_tail = [s_mov_b32(124, 1)];

            let masked_7_shader = build_indexed(RegPattern::Distinct, &masked_7);
            let masked_5_shader = build_indexed(RegPattern::Distinct, &masked_5);
            let masked_21_shader = build_indexed(RegPattern::Distinct, &masked_21);
            let const_in_shader = build_indexed(RegPattern::Distinct, &const_in_3);
            let const_oob_shader = build_indexed(RegPattern::Distinct, &const_oob_25);
            let tail_rep_shader = build_indexed(RegPattern::TailRepeated(42), &unb_tail);

            let m0_inputs = [
                0u32,
                1,
                5,
                7,
                8,
                15,
                0x0001_0002,
                0xDEAD_0005,
                0xFFFF_0006,
                0x8000_0000,
                u32::MAX,
            ];
            let m0_cases: Vec<[u32; 4]> = m0_inputs.iter().map(|&m| [0, m, 0, 0]).collect();

            let padded_inputs = [0u32, 5, 17, 21, 0xDEAD_0015, 0xFFFF_0005, u32::MAX];
            let padded_cases: Vec<[u32; 4]> = padded_inputs.iter().map(|&m| [0, m, 0, 0]).collect();

            let tail_inputs = [0u32, 7, 8, 17, 18, 0x0001_0002, u32::MAX];
            let tail_cases: Vec<[u32; 4]> = tail_inputs.iter().map(|&m| [0, m, 0, 0]).collect();

            let _one = crate::emit::host::GPU_TEST_LOCK
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            super::super::run_on_capable_backends(super::super::gpu::device, |label, host| {
                let adapter = adapter_label(host);

                // 1) Masked M0 (`s_and_b32 m0, s1, 7`) with dirty upper-half bits.
                let got_7 = run_dwords(host, &masked_7_shader, &m0_cases, 64)?;
                for (i, row) in got_7.iter().enumerate() {
                    let eff = m0_inputs[i] & 7;
                    let want: Vec<u32> = (0..64).map(|t| t + 1 + eff).collect();
                    assert_eq!(row, &want, "{label} masked &7 m0={:#x}", m0_inputs[i]);
                }

                // 2) Masked non-power-of-two M0 (`s_and_b32 m0, s1, 5`).
                let got_5 = run_dwords(host, &masked_5_shader, &m0_cases, 64)?;
                for (i, row) in got_5.iter().enumerate() {
                    let eff = m0_inputs[i] & 5;
                    let want: Vec<u32> = (0..64).map(|t| t + 1 + eff).collect();
                    assert_eq!(row, &want, "{label} masked &5 m0={:#x}", m0_inputs[i]);
                }

                // 3) Bounded M0 > regs.len() yet < span (`s_and_b32 m0, s1, 21`): 18..=21 return 0.
                let got_21 = run_dwords(host, &masked_21_shader, &padded_cases, 64)?;
                for (i, row) in got_21.iter().enumerate() {
                    let eff = padded_inputs[i] & 21;
                    let want: Vec<u32> = (0..64)
                        .map(|t| if eff < 18 { t + 1 + eff } else { 0 })
                        .collect();
                    assert_eq!(row, &want, "{label} masked &21 m0={:#x}", padded_inputs[i]);
                }

                // 4) Constant in-bounds M0 (`s_mov_b32 m0, 3`) and constant OOB M0 (`s_mov_b32 m0, 25`).
                let got_in = run_dwords(host, &const_in_shader, &[[0; 4]], 64)?;
                let want_3: Vec<u32> = (0..64).map(|t| t + 1 + 3).collect();
                assert_eq!(got_in[0], want_3, "{label} const m0=3");

                let got_oob = run_dwords(host, &const_oob_shader, &[[0; 4]], 64)?;
                let zeros = [0u32; 64];
                assert_eq!(got_oob[0].as_slice(), &zeros, "{label} const m0=25 OOB");

                // 5) Unbounded M0 with repeated tail registers and dirty upper-half OOB inputs.
                let got_tail = run_dwords(host, &tail_rep_shader, &tail_cases, 64)?;
                for (i, row) in got_tail.iter().enumerate() {
                    let m = tail_inputs[i];
                    let want: Vec<u32> = (0..64)
                        .map(|t| match m {
                            0..=7 => t + 1 + m,
                            8..=17 => 42,
                            _ => 0,
                        })
                        .collect();
                    assert_eq!(row, &want, "{label} tail repeated m0={m:#x}");
                }

                eprintln!(
                    "indexed_read translator-model readbacks passed: {label} ({adapter}), {} masked/&21/const/tail cases",
                    m0_cases.len() * 2 + padded_cases.len() + 2 + tail_cases.len()
                );
                Ok(())
            })
            .unwrap_or_else(|e| panic!("{e}"));
        }
    }
}
