//! The console's audio DSP (`chad.dll`): streams that convolve blocks of
//! float samples with an impulse response (reverb), or run other block
//! transforms, on a coprocessor.
//!
//! A title connects once with a memory block for the DSP, activates
//! streams, and submits one command per block (gains, an input and an
//! output buffer). Activation hands back a status block whose second word is
//! the ticket of the last completed command and whose fourth is its result;
//! the title checks it one block later and treats a late command as an
//! overrun. Commands complete when submitted here.
//!
//! Mono 1024-sample convolution streams are computed on the CPU using
//! partitioned frequency-domain convolution with a 1024-point real-to-complex
//! and complex-to-real FFT (runtime AVX2+FMA with a portable scalar fallback).
//! Unsupported stream kinds, channel counts, or block sizes output silence.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::c_void;
use std::sync::atomic::{Ordering, fence};
use std::sync::{Mutex, OnceLock};

use super::xasync::E_INVALIDARG;
use super::xgameruntime::{HRESULT, S_OK};
use crate::{HleModule, hle_export};

const E_POINTER: HRESULT = 0x8000_4003_u32 as i32;
const E_OUTOFMEMORY: HRESULT = 0x8007_000E_u32 as i32;

const CONVOLUTION: u32 = 1;
/// Option bits that need a stereo stream, and one convolution refuses.
const STEREO_OPTIONS: u32 = 2 | 8;
const NOT_FOR_CONVOLUTION: u32 = 4;

const BLOCK_SIZE: usize = 1024;
const FFT_SIZE: usize = 2048;
const HALF_BINS: usize = 1024;
const CFFT_SIZE: usize = 1024;
const CFFT_HALF: usize = 512;
const CFFT_LOG2: u32 = 10;
const SWAP_PAIR_COUNT: usize = 496;
const STAGE_TWIDDLE_LEN: usize = 1016; // 8 + 16 + 32 + 64 + 128 + 256 + 512
const IR_SENTINEL: u32 = 0xFFFF_ACE1;
const IFFT_SCALE: f32 = 2.0 / (FFT_SIZE as f32);

/// 32-byte aligned SoA spectrum of `HALF_BINS = 1024` complex bins.
/// Both `re` and `im` are 4096 bytes, so every partition's real and imaginary
/// slices are 32-byte aligned for AVX2 loads and stores.
#[repr(C, align(32))]
#[derive(Clone)]
struct Spectrum {
    re: [f32; HALF_BINS],
    im: [f32; HALF_BINS],
}

impl Spectrum {
    const ZERO: Self = Self {
        re: [0.0; HALF_BINS],
        im: [0.0; HALF_BINS],
    };
}

#[repr(C, align(32))]
struct Aligned8([f32; 8]);

#[repr(C, align(32))]
struct AlignedHalf([f32; CFFT_HALF]);

#[repr(C, align(32))]
struct StageTwiddles([f32; STAGE_TWIDDLE_LEN]);

struct FftPlan {
    bit_rev_9: [u16; CFFT_HALF],
    swap_pairs: [(u16, u16); SWAP_PAIR_COUNT],
    stage2_fwd_re: Aligned8,
    stage2_fwd_im: Aligned8,
    stage2_inv_re: Aligned8,
    stage2_inv_im: Aligned8,
    fwd_re: StageTwiddles,
    fwd_im: StageTwiddles,
    inv_re: StageTwiddles,
    inv_im: StageTwiddles,
    r2c_re: AlignedHalf,
    r2c_im: AlignedHalf,
}

static FFT_PLAN: OnceLock<FftPlan> = OnceLock::new();

fn fft_plan() -> &'static FftPlan {
    FFT_PLAN.get_or_init(|| {
        let mut bit_rev_9 = [0u16; CFFT_HALF];
        for (q, slot) in bit_rev_9.iter_mut().enumerate() {
            *slot = (q as u16).reverse_bits() >> (u16::BITS - (CFFT_LOG2 - 1));
        }

        let mut swap_pairs = [(0u16, 0u16); SWAP_PAIR_COUNT];
        let mut pair_idx = 0usize;
        let shift10 = u16::BITS - CFFT_LOG2;
        for i in 0..CFFT_SIZE {
            let j = ((i as u16).reverse_bits() >> shift10) as usize;
            if i < j {
                swap_pairs[pair_idx] = (i as u16, j as u16);
                pair_idx += 1;
            }
        }
        debug_assert_eq!(pair_idx, SWAP_PAIR_COUNT);

        let mut stage2_fwd_re = [0.0f32; 8];
        let mut stage2_fwd_im = [0.0f32; 8];
        let mut stage2_inv_re = [0.0f32; 8];
        let mut stage2_inv_im = [0.0f32; 8];
        for k in 0..4 {
            let angle = 2.0 * std::f64::consts::PI * (k as f64) / 8.0;
            let (sin, cos) = angle.sin_cos();
            let (c, s) = (cos as f32, sin as f32);
            stage2_fwd_re[k] = c;
            stage2_fwd_im[k] = -s;
            stage2_fwd_re[k + 4] = -c;
            stage2_fwd_im[k + 4] = s;
            stage2_inv_re[k] = c;
            stage2_inv_im[k] = s;
            stage2_inv_re[k + 4] = -c;
            stage2_inv_im[k + 4] = -s;
        }

        let mut fwd_re = [0.0f32; STAGE_TWIDDLE_LEN];
        let mut fwd_im = [0.0f32; STAGE_TWIDDLE_LEN];
        let mut inv_re = [0.0f32; STAGE_TWIDDLE_LEN];
        let mut inv_im = [0.0f32; STAGE_TWIDDLE_LEN];
        for stage in 3..CFFT_LOG2 {
            let half = 1usize << stage;
            let offset = half - 8;
            let len = (half << 1) as f64;
            for k in 0..half {
                let angle = 2.0 * std::f64::consts::PI * (k as f64) / len;
                let (sin, cos) = angle.sin_cos();
                let (c, s) = (cos as f32, sin as f32);
                fwd_re[offset + k] = c;
                fwd_im[offset + k] = -s;
                inv_re[offset + k] = c;
                inv_im[offset + k] = s;
            }
        }

        // Unpack/pack twiddle T_k = -i * W_{2048}^k = -sin(pi*k/1024) - i*cos(pi*k/1024).
        let mut r2c_re = [0.0f32; CFFT_HALF];
        let mut r2c_im = [0.0f32; CFFT_HALF];
        for k in 0..CFFT_HALF {
            let angle = std::f64::consts::PI * (k as f64) / (CFFT_SIZE as f64);
            let (sin, cos) = angle.sin_cos();
            r2c_re[k] = (-sin) as f32;
            r2c_im[k] = (-cos) as f32;
        }

        FftPlan {
            bit_rev_9,
            swap_pairs,
            stage2_fwd_re: Aligned8(stage2_fwd_re),
            stage2_fwd_im: Aligned8(stage2_fwd_im),
            stage2_inv_re: Aligned8(stage2_inv_re),
            stage2_inv_im: Aligned8(stage2_inv_im),
            fwd_re: StageTwiddles(fwd_re),
            fwd_im: StageTwiddles(fwd_im),
            inv_re: StageTwiddles(inv_re),
            inv_im: StageTwiddles(inv_im),
            r2c_re: AlignedHalf(r2c_re),
            r2c_im: AlignedHalf(r2c_im),
        }
    })
}

/// In-place 1024-point radix-2 DIT FFT on SoA buffers.
/// When `SKIP_STAGE0` is true, caller already duplicated each even element into
/// the following odd slot (zero-padded forward R2C input).
fn fft1024_scalar<const INVERSE: bool, const SKIP_STAGE0: bool>(
    buf: &mut Spectrum,
    plan: &FftPlan,
) {
    if !SKIP_STAGE0 {
        for i in (0..CFFT_SIZE).step_by(2) {
            let (ur, ui) = (buf.re[i], buf.im[i]);
            let (tr, ti) = (buf.re[i + 1], buf.im[i + 1]);
            buf.re[i] = ur + tr;
            buf.im[i] = ui + ti;
            buf.re[i + 1] = ur - tr;
            buf.im[i + 1] = ui - ti;
        }
    }

    // Stage 1: half = 2, twiddles = [1, ∓i].
    for i in (0..CFFT_SIZE).step_by(4) {
        let (u0r, u0i) = (buf.re[i], buf.im[i]);
        let (t0r, t0i) = (buf.re[i + 2], buf.im[i + 2]);
        buf.re[i] = u0r + t0r;
        buf.im[i] = u0i + t0i;
        buf.re[i + 2] = u0r - t0r;
        buf.im[i + 2] = u0i - t0i;

        let (u1r, u1i) = (buf.re[i + 1], buf.im[i + 1]);
        let (v1r, v1i) = (buf.re[i + 3], buf.im[i + 3]);
        let (t1r, t1i) = if INVERSE { (-v1i, v1r) } else { (v1i, -v1r) };
        buf.re[i + 1] = u1r + t1r;
        buf.im[i + 1] = u1i + t1i;
        buf.re[i + 3] = u1r - t1r;
        buf.im[i + 3] = u1i - t1i;
    }

    // Stage 2: half = 4.
    let (w2_re, w2_im) = if INVERSE {
        (&plan.stage2_inv_re.0[..4], &plan.stage2_inv_im.0[..4])
    } else {
        (&plan.stage2_fwd_re.0[..4], &plan.stage2_fwd_im.0[..4])
    };
    for block in (0..CFFT_SIZE).step_by(8) {
        for k in 0..4 {
            let i0 = block + k;
            let i1 = i0 + 4;
            let (ur, ui) = (buf.re[i0], buf.im[i0]);
            let (vr, vi) = (buf.re[i1], buf.im[i1]);
            let (wr, wi) = (w2_re[k], w2_im[k]);
            let tr = vr * wr - vi * wi;
            let ti = vr * wi + vi * wr;
            buf.re[i0] = ur + tr;
            buf.im[i0] = ui + ti;
            buf.re[i1] = ur - tr;
            buf.im[i1] = ui - ti;
        }
    }

    // Stages 3..10: half = 8..=512.
    let (tw_re_all, tw_im_all) = if INVERSE {
        (&plan.inv_re.0, &plan.inv_im.0)
    } else {
        (&plan.fwd_re.0, &plan.fwd_im.0)
    };
    for stage in 3..CFFT_LOG2 {
        let half = 1usize << stage;
        let step = half << 1;
        let offset = half - 8;
        let tw_re = &tw_re_all[offset..offset + half];
        let tw_im = &tw_im_all[offset..offset + half];
        for block in (0..CFFT_SIZE).step_by(step) {
            for k in 0..half {
                let i0 = block + k;
                let i1 = i0 + half;
                let (ur, ui) = (buf.re[i0], buf.im[i0]);
                let (vr, vi) = (buf.re[i1], buf.im[i1]);
                let (wr, wi) = (tw_re[k], tw_im[k]);
                let tr = vr * wr - vi * wi;
                let ti = vr * wi + vi * wr;
                buf.re[i0] = ur + tr;
                buf.im[i0] = ui + ti;
                buf.re[i1] = ur - tr;
                buf.im[i1] = ui - ti;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn fft1024_stage012_avx2<const INVERSE: bool, const SKIP_STAGE0: bool>(
    buf: &mut Spectrum,
    plan: &FftPlan,
) {
    use std::arch::x86_64::*;

    let sign_alt = _mm256_setr_ps(1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0);
    let (s1_re_sign, s1_im_sign) = if INVERSE {
        (
            _mm256_setr_ps(1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0),
            _mm256_setr_ps(1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0),
        )
    } else {
        (
            _mm256_setr_ps(1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0),
            _mm256_setr_ps(1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0),
        )
    };
    let (w2_re, w2_im) = if INVERSE {
        // SAFETY: `Aligned8` is 32-byte aligned and holds 8 f32s.
        unsafe {
            (
                _mm256_load_ps(plan.stage2_inv_re.0.as_ptr()),
                _mm256_load_ps(plan.stage2_inv_im.0.as_ptr()),
            )
        }
    } else {
        // SAFETY: `Aligned8` is 32-byte aligned and holds 8 f32s.
        unsafe {
            (
                _mm256_load_ps(plan.stage2_fwd_re.0.as_ptr()),
                _mm256_load_ps(plan.stage2_fwd_im.0.as_ptr()),
            )
        }
    };

    let re_ptr = buf.re.as_mut_ptr();
    let im_ptr = buf.im.as_mut_ptr();
    for base in (0..CFFT_SIZE).step_by(8) {
        // SAFETY: `buf.re` and `buf.im` are 32-byte aligned arrays of 1024 f32s,
        // and `base` is a multiple of 8 with `base + 8 <= 1024`.
        let (mut re, mut im) = unsafe {
            (
                _mm256_load_ps(re_ptr.add(base)),
                _mm256_load_ps(im_ptr.add(base)),
            )
        };

        if !SKIP_STAGE0 {
            let even_r = _mm256_moveldup_ps(re);
            let odd_r = _mm256_movehdup_ps(re);
            re = _mm256_fmadd_ps(odd_r, sign_alt, even_r);

            let even_i = _mm256_moveldup_ps(im);
            let odd_i = _mm256_movehdup_ps(im);
            im = _mm256_fmadd_ps(odd_i, sign_alt, even_i);
        }

        // Stage 1 (half = 2).
        let lo_r = _mm256_permute_ps::<0x44>(re);
        let lo_i = _mm256_permute_ps::<0x44>(im);
        let hi_r_cand = _mm256_permute_ps::<0xEE>(re);
        let hi_i_cand = _mm256_permute_ps::<0xEE>(im);
        let t_r_raw = _mm256_blend_ps::<0xAA>(hi_r_cand, hi_i_cand);
        let t_i_raw = _mm256_blend_ps::<0xAA>(hi_i_cand, hi_r_cand);
        re = _mm256_fmadd_ps(t_r_raw, s1_re_sign, lo_r);
        im = _mm256_fmadd_ps(t_i_raw, s1_im_sign, lo_i);

        // Stage 2 (half = 4).
        let lo_r2 = _mm256_permute2f128_ps::<0x00>(re, re);
        let lo_i2 = _mm256_permute2f128_ps::<0x00>(im, im);
        let hi_r2 = _mm256_permute2f128_ps::<0x11>(re, re);
        let hi_i2 = _mm256_permute2f128_ps::<0x11>(im, im);
        let t2_r = _mm256_fmsub_ps(hi_r2, w2_re, _mm256_mul_ps(hi_i2, w2_im));
        let t2_i = _mm256_fmadd_ps(hi_r2, w2_im, _mm256_mul_ps(hi_i2, w2_re));
        re = _mm256_add_ps(lo_r2, t2_r);
        im = _mm256_add_ps(lo_i2, t2_i);

        // SAFETY: aligned write within `buf.re` / `buf.im` bounds.
        unsafe {
            _mm256_store_ps(re_ptr.add(base), re);
            _mm256_store_ps(im_ptr.add(base), im);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn fft1024_stage_pair_avx2<const INVERSE: bool>(
    buf: &mut Spectrum,
    stride: usize,
    tw_re: &[f32],
    tw_im: &[f32],
) {
    use std::arch::x86_64::*;

    let off_a = stride - 8;
    let off_b = 2 * stride - 8;
    let wa_re_ptr = tw_re[off_a..].as_ptr();
    let wa_im_ptr = tw_im[off_a..].as_ptr();
    let wb_re_ptr = tw_re[off_b..].as_ptr();
    let wb_im_ptr = tw_im[off_b..].as_ptr();
    let re_ptr = buf.re.as_mut_ptr();
    let im_ptr = buf.im.as_mut_ptr();
    let step = stride * 4;

    for block in (0..CFFT_SIZE).step_by(step) {
        let mut k = 0usize;
        while k < stride {
            let i0 = block + k;
            let i1 = i0 + stride;
            let i2 = i0 + 2 * stride;
            let i3 = i0 + 3 * stride;
            // SAFETY: `stride` is 8, 32, or 128 (multiple of 8), `off_a` and `off_b`
            // are multiples of 8, `buf.re`/`buf.im` and `tw_re`/`tw_im` are 32-byte
            // aligned, and `i3 + 8 <= 1024`.
            unsafe {
                let wa_r = _mm256_load_ps(wa_re_ptr.add(k));
                let wa_i = _mm256_load_ps(wa_im_ptr.add(k));
                let wb_r = _mm256_load_ps(wb_re_ptr.add(k));
                let wb_i = _mm256_load_ps(wb_im_ptr.add(k));

                let a0_r = _mm256_load_ps(re_ptr.add(i0));
                let a0_i = _mm256_load_ps(im_ptr.add(i0));
                let a1_r = _mm256_load_ps(re_ptr.add(i1));
                let a1_i = _mm256_load_ps(im_ptr.add(i1));
                let a2_r = _mm256_load_ps(re_ptr.add(i2));
                let a2_i = _mm256_load_ps(im_ptr.add(i2));
                let a3_r = _mm256_load_ps(re_ptr.add(i3));
                let a3_i = _mm256_load_ps(im_ptr.add(i3));

                let t1_r = _mm256_fmsub_ps(a1_r, wa_r, _mm256_mul_ps(a1_i, wa_i));
                let t1_i = _mm256_fmadd_ps(a1_r, wa_i, _mm256_mul_ps(a1_i, wa_r));
                let b0_r = _mm256_add_ps(a0_r, t1_r);
                let b0_i = _mm256_add_ps(a0_i, t1_i);
                let b1_r = _mm256_sub_ps(a0_r, t1_r);
                let b1_i = _mm256_sub_ps(a0_i, t1_i);

                let t3_r = _mm256_fmsub_ps(a3_r, wa_r, _mm256_mul_ps(a3_i, wa_i));
                let t3_i = _mm256_fmadd_ps(a3_r, wa_i, _mm256_mul_ps(a3_i, wa_r));
                let b2_r = _mm256_add_ps(a2_r, t3_r);
                let b2_i = _mm256_add_ps(a2_i, t3_i);
                let b3_r = _mm256_sub_ps(a2_r, t3_r);
                let b3_i = _mm256_sub_ps(a2_i, t3_i);

                let u2_r = _mm256_fmsub_ps(b2_r, wb_r, _mm256_mul_ps(b2_i, wb_i));
                let u2_i = _mm256_fmadd_ps(b2_r, wb_i, _mm256_mul_ps(b2_i, wb_r));
                let out0_r = _mm256_add_ps(b0_r, u2_r);
                let out0_i = _mm256_add_ps(b0_i, u2_i);
                let out2_r = _mm256_sub_ps(b0_r, u2_r);
                let out2_i = _mm256_sub_ps(b0_i, u2_i);

                let v3_r = _mm256_fmsub_ps(b3_r, wb_r, _mm256_mul_ps(b3_i, wb_i));
                let v3_i = _mm256_fmadd_ps(b3_r, wb_i, _mm256_mul_ps(b3_i, wb_r));
                let (out1_r, out1_i, out3_r, out3_i) = if INVERSE {
                    (
                        _mm256_sub_ps(b1_r, v3_i),
                        _mm256_add_ps(b1_i, v3_r),
                        _mm256_add_ps(b1_r, v3_i),
                        _mm256_sub_ps(b1_i, v3_r),
                    )
                } else {
                    (
                        _mm256_add_ps(b1_r, v3_i),
                        _mm256_sub_ps(b1_i, v3_r),
                        _mm256_sub_ps(b1_r, v3_i),
                        _mm256_add_ps(b1_i, v3_r),
                    )
                };

                _mm256_store_ps(re_ptr.add(i0), out0_r);
                _mm256_store_ps(im_ptr.add(i0), out0_i);
                _mm256_store_ps(re_ptr.add(i1), out1_r);
                _mm256_store_ps(im_ptr.add(i1), out1_i);
                _mm256_store_ps(re_ptr.add(i2), out2_r);
                _mm256_store_ps(im_ptr.add(i2), out2_i);
                _mm256_store_ps(re_ptr.add(i3), out3_r);
                _mm256_store_ps(im_ptr.add(i3), out3_i);
            }
            k += 8;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn fft1024_avx2<const INVERSE: bool, const SKIP_STAGE0: bool>(
    buf: &mut Spectrum,
    plan: &FftPlan,
) {
    use std::arch::x86_64::*;

    // SAFETY: AVX2 and FMA are enabled on the caller.
    unsafe {
        fft1024_stage012_avx2::<INVERSE, SKIP_STAGE0>(buf, plan);
    }

    let (tw_re, tw_im) = if INVERSE {
        (&plan.inv_re.0[..], &plan.inv_im.0[..])
    } else {
        (&plan.fwd_re.0[..], &plan.fwd_im.0[..])
    };

    // SAFETY: AVX2 and FMA are enabled; stages (3,4), (5,6), (7,8) have strides 8, 32, 128.
    unsafe {
        fft1024_stage_pair_avx2::<INVERSE>(buf, 8, tw_re, tw_im);
        fft1024_stage_pair_avx2::<INVERSE>(buf, 32, tw_re, tw_im);
        fft1024_stage_pair_avx2::<INVERSE>(buf, 128, tw_re, tw_im);
    }

    // Stage 9: half = 512.
    let w9_re_ptr = tw_re[512 - 8..].as_ptr();
    let w9_im_ptr = tw_im[512 - 8..].as_ptr();
    let re_ptr = buf.re.as_mut_ptr();
    let im_ptr = buf.im.as_mut_ptr();
    for k in (0..512).step_by(8) {
        // SAFETY: 32-byte aligned pointers within `buf` (1024) and stage 9 twiddles (512).
        unsafe {
            let wr = _mm256_load_ps(w9_re_ptr.add(k));
            let wi = _mm256_load_ps(w9_im_ptr.add(k));
            let ur = _mm256_load_ps(re_ptr.add(k));
            let ui = _mm256_load_ps(im_ptr.add(k));
            let vr = _mm256_load_ps(re_ptr.add(512 + k));
            let vi = _mm256_load_ps(im_ptr.add(512 + k));

            let tr = _mm256_fmsub_ps(vr, wr, _mm256_mul_ps(vi, wi));
            let ti = _mm256_fmadd_ps(vr, wi, _mm256_mul_ps(vi, wr));

            _mm256_store_ps(re_ptr.add(k), _mm256_add_ps(ur, tr));
            _mm256_store_ps(im_ptr.add(k), _mm256_add_ps(ui, ti));
            _mm256_store_ps(re_ptr.add(512 + k), _mm256_sub_ps(ur, tr));
            _mm256_store_ps(im_ptr.add(512 + k), _mm256_sub_ps(ui, ti));
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn reverse8_ps(v: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let swapped = _mm256_permute2f128_ps::<0x01>(v, v);
    _mm256_permute_ps::<0x1B>(swapped)
}

#[inline(always)]
fn r2c_unpack_bin(src: &Spectrum, dst: &mut Spectrum, plan: &FftPlan, k: usize) {
    let nk = CFFT_SIZE - k;
    let (ar, ai) = (src.re[k], src.im[k]);
    let (br, bi) = (src.re[nk], src.im[nk]);
    let er = 0.5 * (ar + br);
    let ei = 0.5 * (ai - bi);
    let dr = 0.5 * (ar - br);
    let di = 0.5 * (ai + bi);
    let (tr, ti) = (plan.r2c_re.0[k], plan.r2c_im.0[k]);
    let pr = tr * dr - ti * di;
    let pi = tr * di + ti * dr;
    dst.re[k] = er + pr;
    dst.im[k] = ei + pi;
    dst.re[nk] = er - pr;
    dst.im[nk] = pi - ei;
}

#[inline(always)]
fn c2r_pack_bin(buf: &mut Spectrum, plan: &FftPlan, k: usize) {
    let nk = CFFT_SIZE - k;
    let (ar, ai) = (buf.re[k], buf.im[k]);
    let (br, bi) = (buf.re[nk], buf.im[nk]);
    let er = ar + br;
    let ei = ai - bi;
    let dr = ar - br;
    let di = ai + bi;
    let (tr, ti) = (plan.r2c_re.0[k], plan.r2c_im.0[k]);
    let pr = tr * dr + ti * di;
    let pi = tr * di - ti * dr;
    buf.re[k] = er + pr;
    buf.im[k] = ei + pi;
    buf.re[nk] = er - pr;
    buf.im[nk] = pi - ei;
}

fn r2c_unpack_scalar(src: &Spectrum, dst: &mut Spectrum, plan: &FftPlan) {
    dst.re[0] = src.re[0] + src.im[0];
    dst.im[0] = 0.0;
    dst.re[CFFT_HALF] = src.re[CFFT_HALF];
    dst.im[CFFT_HALF] = -src.im[CFFT_HALF];
    for k in 1..CFFT_HALF {
        r2c_unpack_bin(src, dst, plan, k);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn r2c_unpack_avx2(src: &Spectrum, dst: &mut Spectrum, plan: &FftPlan) {
    use std::arch::x86_64::*;

    dst.re[0] = src.re[0] + src.im[0];
    dst.im[0] = 0.0;
    dst.re[CFFT_HALF] = src.re[CFFT_HALF];
    dst.im[CFFT_HALF] = -src.im[CFFT_HALF];
    for k in 1..8 {
        r2c_unpack_bin(src, dst, plan, k);
    }

    let half = _mm256_set1_ps(0.5);
    let sr = src.re.as_ptr();
    let si = src.im.as_ptr();
    let dr_ptr = dst.re.as_mut_ptr();
    let di_ptr = dst.im.as_mut_ptr();
    let tr_ptr = plan.r2c_re.0.as_ptr();
    let ti_ptr = plan.r2c_im.0.as_ptr();

    for k in (8..CFFT_HALF).step_by(8) {
        let rev_base = 1017 - k;
        // SAFETY: `k` is a multiple of 8 in `8..=504`, so `k` pointers are 32-byte
        // aligned, and `rev_base..rev_base+8` lies within `513..=1016` (< 1024).
        unsafe {
            let ar = _mm256_load_ps(sr.add(k));
            let ai = _mm256_load_ps(si.add(k));
            let br = reverse8_ps(_mm256_loadu_ps(sr.add(rev_base)));
            let bi = reverse8_ps(_mm256_loadu_ps(si.add(rev_base)));

            let er = _mm256_mul_ps(half, _mm256_add_ps(ar, br));
            let ei = _mm256_mul_ps(half, _mm256_sub_ps(ai, bi));
            let dr = _mm256_mul_ps(half, _mm256_sub_ps(ar, br));
            let di = _mm256_mul_ps(half, _mm256_add_ps(ai, bi));

            let tr = _mm256_load_ps(tr_ptr.add(k));
            let ti = _mm256_load_ps(ti_ptr.add(k));

            let pr = _mm256_fmsub_ps(tr, dr, _mm256_mul_ps(ti, di));
            let pi = _mm256_fmadd_ps(tr, di, _mm256_mul_ps(ti, dr));

            _mm256_store_ps(dr_ptr.add(k), _mm256_add_ps(er, pr));
            _mm256_store_ps(di_ptr.add(k), _mm256_add_ps(ei, pi));
            _mm256_storeu_ps(dr_ptr.add(rev_base), reverse8_ps(_mm256_sub_ps(er, pr)));
            _mm256_storeu_ps(di_ptr.add(rev_base), reverse8_ps(_mm256_sub_ps(pi, ei)));
        }
    }
}

fn c2r_pack_scalar(buf: &mut Spectrum, plan: &FftPlan) {
    buf.im[0] = buf.re[0];
    buf.re[CFFT_HALF] *= 2.0;
    buf.im[CFFT_HALF] *= -2.0;
    for k in 1..CFFT_HALF {
        c2r_pack_bin(buf, plan, k);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn c2r_pack_avx2(buf: &mut Spectrum, plan: &FftPlan) {
    use std::arch::x86_64::*;

    buf.im[0] = buf.re[0];
    buf.re[CFFT_HALF] *= 2.0;
    buf.im[CFFT_HALF] *= -2.0;
    for k in 1..8 {
        c2r_pack_bin(buf, plan, k);
    }

    let br_ptr = buf.re.as_mut_ptr();
    let bi_ptr = buf.im.as_mut_ptr();
    let tr_ptr = plan.r2c_re.0.as_ptr();
    let ti_ptr = plan.r2c_im.0.as_ptr();

    for k in (8..CFFT_HALF).step_by(8) {
        let rev_base = 1017 - k;
        // SAFETY: `k` is a multiple of 8 in `8..=504`, so `k` pointers are 32-byte
        // aligned, and `rev_base..rev_base+8` lies within `513..=1016` (< 1024),
        // completely disjoint from `k..k+8`.
        unsafe {
            let ar = _mm256_load_ps(br_ptr.add(k));
            let ai = _mm256_load_ps(bi_ptr.add(k));
            let br = reverse8_ps(_mm256_loadu_ps(br_ptr.add(rev_base)));
            let bi = reverse8_ps(_mm256_loadu_ps(bi_ptr.add(rev_base)));

            let er = _mm256_add_ps(ar, br);
            let ei = _mm256_sub_ps(ai, bi);
            let dr = _mm256_sub_ps(ar, br);
            let di = _mm256_add_ps(ai, bi);

            let tr = _mm256_load_ps(tr_ptr.add(k));
            let ti = _mm256_load_ps(ti_ptr.add(k));

            let pr = _mm256_fmadd_ps(tr, dr, _mm256_mul_ps(ti, di));
            let pi = _mm256_fmsub_ps(tr, di, _mm256_mul_ps(ti, dr));

            _mm256_store_ps(br_ptr.add(k), _mm256_add_ps(er, pr));
            _mm256_store_ps(bi_ptr.add(k), _mm256_add_ps(ei, pi));
            _mm256_storeu_ps(br_ptr.add(rev_base), reverse8_ps(_mm256_sub_ps(er, pr)));
            _mm256_storeu_ps(bi_ptr.add(rev_base), reverse8_ps(_mm256_sub_ps(pi, ei)));
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn mac_set1_avx2(x: &Spectrum, h: &Spectrum, out: &mut Spectrum) {
    use std::arch::x86_64::*;
    let (xr_p, xi_p) = (x.re.as_ptr(), x.im.as_ptr());
    let (hr_p, hi_p) = (h.re.as_ptr(), h.im.as_ptr());
    let (or_p, oi_p) = (out.re.as_mut_ptr(), out.im.as_mut_ptr());
    for b in (0..HALF_BINS).step_by(8) {
        // SAFETY: all `Spectrum` slices are 32-byte aligned and 1024 floats long.
        unsafe {
            let xr = _mm256_load_ps(xr_p.add(b));
            let xi = _mm256_load_ps(xi_p.add(b));
            let hr = _mm256_load_ps(hr_p.add(b));
            let hi = _mm256_load_ps(hi_p.add(b));
            let ar = _mm256_fmsub_ps(xr, hr, _mm256_mul_ps(xi, hi));
            let ai = _mm256_fmadd_ps(xr, hi, _mm256_mul_ps(xi, hr));
            _mm256_store_ps(or_p.add(b), ar);
            _mm256_store_ps(oi_p.add(b), ai);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn mac_set2_avx2(
    x0: &Spectrum,
    h0: &Spectrum,
    x1: &Spectrum,
    h1: &Spectrum,
    out: &mut Spectrum,
) {
    use std::arch::x86_64::*;
    let (x0r, x0i) = (x0.re.as_ptr(), x0.im.as_ptr());
    let (h0r, h0i) = (h0.re.as_ptr(), h0.im.as_ptr());
    let (x1r, x1i) = (x1.re.as_ptr(), x1.im.as_ptr());
    let (h1r, h1i) = (h1.re.as_ptr(), h1.im.as_ptr());
    let (or_p, oi_p) = (out.re.as_mut_ptr(), out.im.as_mut_ptr());
    for b in (0..HALF_BINS).step_by(8) {
        // SAFETY: all `Spectrum` slices are 32-byte aligned and 1024 floats long.
        unsafe {
            let xr0 = _mm256_load_ps(x0r.add(b));
            let xi0 = _mm256_load_ps(x0i.add(b));
            let hr0 = _mm256_load_ps(h0r.add(b));
            let hi0 = _mm256_load_ps(h0i.add(b));
            let mut ar = _mm256_fmsub_ps(xr0, hr0, _mm256_mul_ps(xi0, hi0));
            let mut ai = _mm256_fmadd_ps(xr0, hi0, _mm256_mul_ps(xi0, hr0));

            let xr1 = _mm256_load_ps(x1r.add(b));
            let xi1 = _mm256_load_ps(x1i.add(b));
            let hr1 = _mm256_load_ps(h1r.add(b));
            let hi1 = _mm256_load_ps(h1i.add(b));
            ar = _mm256_fmadd_ps(xr1, hr1, ar);
            ai = _mm256_fmadd_ps(xr1, hi1, ai);
            ar = _mm256_fnmadd_ps(xi1, hi1, ar);
            ai = _mm256_fmadd_ps(xi1, hr1, ai);

            _mm256_store_ps(or_p.add(b), ar);
            _mm256_store_ps(oi_p.add(b), ai);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn mac_add4_avx2(
    x0: &Spectrum,
    h0: &Spectrum,
    x1: &Spectrum,
    h1: &Spectrum,
    x2: &Spectrum,
    h2: &Spectrum,
    x3: &Spectrum,
    h3: &Spectrum,
    out: &mut Spectrum,
) {
    use std::arch::x86_64::*;
    let (x0r, x0i, h0r, h0i) = (
        x0.re.as_ptr(),
        x0.im.as_ptr(),
        h0.re.as_ptr(),
        h0.im.as_ptr(),
    );
    let (x1r, x1i, h1r, h1i) = (
        x1.re.as_ptr(),
        x1.im.as_ptr(),
        h1.re.as_ptr(),
        h1.im.as_ptr(),
    );
    let (x2r, x2i, h2r, h2i) = (
        x2.re.as_ptr(),
        x2.im.as_ptr(),
        h2.re.as_ptr(),
        h2.im.as_ptr(),
    );
    let (x3r, x3i, h3r, h3i) = (
        x3.re.as_ptr(),
        x3.im.as_ptr(),
        h3.re.as_ptr(),
        h3.im.as_ptr(),
    );
    let (or_p, oi_p) = (out.re.as_mut_ptr(), out.im.as_mut_ptr());
    for b in (0..HALF_BINS).step_by(8) {
        // SAFETY: all `Spectrum` slices are 32-byte aligned and 1024 floats long.
        unsafe {
            let mut ar0 = _mm256_load_ps(or_p.add(b));
            let mut ai0 = _mm256_load_ps(oi_p.add(b));

            let xr0 = _mm256_load_ps(x0r.add(b));
            let xi0 = _mm256_load_ps(x0i.add(b));
            let hr0 = _mm256_load_ps(h0r.add(b));
            let hi0 = _mm256_load_ps(h0i.add(b));
            ar0 = _mm256_fmadd_ps(xr0, hr0, ar0);
            ai0 = _mm256_fmadd_ps(xr0, hi0, ai0);
            ar0 = _mm256_fnmadd_ps(xi0, hi0, ar0);
            ai0 = _mm256_fmadd_ps(xi0, hr0, ai0);

            let xr1 = _mm256_load_ps(x1r.add(b));
            let xi1 = _mm256_load_ps(x1i.add(b));
            let hr1 = _mm256_load_ps(h1r.add(b));
            let hi1 = _mm256_load_ps(h1i.add(b));
            let mut ar1 = _mm256_fmsub_ps(xr1, hr1, _mm256_mul_ps(xi1, hi1));
            let mut ai1 = _mm256_fmadd_ps(xr1, hi1, _mm256_mul_ps(xi1, hr1));

            let xr2 = _mm256_load_ps(x2r.add(b));
            let xi2 = _mm256_load_ps(x2i.add(b));
            let hr2 = _mm256_load_ps(h2r.add(b));
            let hi2 = _mm256_load_ps(h2i.add(b));
            ar0 = _mm256_fmadd_ps(xr2, hr2, ar0);
            ai0 = _mm256_fmadd_ps(xr2, hi2, ai0);
            ar0 = _mm256_fnmadd_ps(xi2, hi2, ar0);
            ai0 = _mm256_fmadd_ps(xi2, hr2, ai0);

            let xr3 = _mm256_load_ps(x3r.add(b));
            let xi3 = _mm256_load_ps(x3i.add(b));
            let hr3 = _mm256_load_ps(h3r.add(b));
            let hi3 = _mm256_load_ps(h3i.add(b));
            ar1 = _mm256_fmadd_ps(xr3, hr3, ar1);
            ai1 = _mm256_fmadd_ps(xr3, hi3, ai1);
            ar1 = _mm256_fnmadd_ps(xi3, hi3, ar1);
            ai1 = _mm256_fmadd_ps(xi3, hr3, ai1);

            _mm256_store_ps(or_p.add(b), _mm256_add_ps(ar0, ar1));
            _mm256_store_ps(oi_p.add(b), _mm256_add_ps(ai0, ai1));
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn mac_add1_avx2(x: &Spectrum, h: &Spectrum, out: &mut Spectrum) {
    use std::arch::x86_64::*;
    let (xr_p, xi_p) = (x.re.as_ptr(), x.im.as_ptr());
    let (hr_p, hi_p) = (h.re.as_ptr(), h.im.as_ptr());
    let (or_p, oi_p) = (out.re.as_mut_ptr(), out.im.as_mut_ptr());
    for b in (0..HALF_BINS).step_by(8) {
        // SAFETY: all `Spectrum` slices are 32-byte aligned and 1024 floats long.
        unsafe {
            let mut ar = _mm256_load_ps(or_p.add(b));
            let mut ai = _mm256_load_ps(oi_p.add(b));
            let xr = _mm256_load_ps(xr_p.add(b));
            let xi = _mm256_load_ps(xi_p.add(b));
            let hr = _mm256_load_ps(hr_p.add(b));
            let hi = _mm256_load_ps(hi_p.add(b));
            ar = _mm256_fmadd_ps(xr, hr, ar);
            ai = _mm256_fmadd_ps(xr, hi, ai);
            ar = _mm256_fnmadd_ps(xi, hi, ar);
            ai = _mm256_fmadd_ps(xi, hr, ai);
            _mm256_store_ps(or_p.add(b), ar);
            _mm256_store_ps(oi_p.add(b), ai);
        }
    }
}

struct ConvolutionState {
    ir_partitions: Vec<Spectrum>,
    num_partitions: usize,
    ring: Vec<Spectrum>,
    ring_head: usize,
    fft_buf: Box<Spectrum>,
}

impl ConvolutionState {
    /// Parses a partitioned frequency-domain IR for mono 1024-sample convolution.
    fn from_desc(desc: &StreamDesc) -> Option<Self> {
        let (kind, frames, channels, ir_floats, ir) = (
            desc.kind,
            desc.frames,
            desc.channels,
            desc.ir_floats,
            desc.ir,
        );
        if kind != CONVOLUTION || channels != 1 || frames != BLOCK_SIZE as u32 || ir.is_null() {
            return None;
        }
        let mut num_partitions = (ir_floats as usize) / FFT_SIZE;
        if num_partitions == 0 {
            return None;
        }
        let ir_partitions = if ir.is_aligned() {
            // SAFETY: `ir` is non-null, 4-byte aligned, and the title provides
            // at least `ir_floats` f32 values.
            let ir_slice = unsafe { std::slice::from_raw_parts(ir, num_partitions * FFT_SIZE) };
            if ir_slice[(num_partitions - 1) * FFT_SIZE].to_bits() == IR_SENTINEL {
                num_partitions -= 1;
            }
            if num_partitions == 0 {
                return None;
            }
            let mut parts = Vec::with_capacity(num_partitions);
            for p in 0..num_partitions {
                let part = &ir_slice[p * FFT_SIZE..(p + 1) * FFT_SIZE];
                let mut spec = Spectrum::ZERO;
                for b in 0..HALF_BINS {
                    spec.re[b] = part[2 * b];
                    spec.im[b] = part[2 * b + 1];
                }
                parts.push(spec);
            }
            parts
        } else {
            // SAFETY: `ir` is non-null and the title provides at least `ir_floats`
            // f32 values; `read_unaligned` handles arbitrary byte alignment.
            let sentinel = unsafe { ir.add((num_partitions - 1) * FFT_SIZE).read_unaligned() };
            if sentinel.to_bits() == IR_SENTINEL {
                num_partitions -= 1;
            }
            if num_partitions == 0 {
                return None;
            }
            let mut parts = Vec::with_capacity(num_partitions);
            for p in 0..num_partitions {
                let base = p * FFT_SIZE;
                let mut spec = Spectrum::ZERO;
                for b in 0..HALF_BINS {
                    // SAFETY: `base + 2 * b + 1 < num_partitions * FFT_SIZE <= ir_floats`.
                    unsafe {
                        spec.re[b] = ir.add(base + 2 * b).read_unaligned();
                        spec.im[b] = ir.add(base + 2 * b + 1).read_unaligned();
                    }
                }
                parts.push(spec);
            }
            parts
        };
        Some(Self {
            ir_partitions,
            num_partitions,
            ring: vec![Spectrum::ZERO; num_partitions],
            ring_head: 0,
            fft_buf: Box::new(Spectrum::ZERO),
        })
    }

    #[inline(always)]
    fn pack_zero_padded_input(&mut self, input: &[f32; BLOCK_SIZE], plan: &FftPlan) {
        for q in 0..CFFT_HALF {
            let j = plan.bit_rev_9[q] as usize;
            let even = input[2 * j];
            let odd = input[2 * j + 1];
            self.fft_buf.re[2 * q] = even;
            self.fft_buf.re[2 * q + 1] = even;
            self.fft_buf.im[2 * q] = odd;
            self.fft_buf.im[2 * q + 1] = odd;
        }
    }

    fn process(&mut self, input: &[f32], output: &mut [f32], gains: [f32; 2]) {
        assert!(input.len() >= BLOCK_SIZE && output.len() >= BLOCK_SIZE);
        let input: &[f32; BLOCK_SIZE] = input[..BLOCK_SIZE].try_into().unwrap();
        let output: &mut [f32; BLOCK_SIZE] = (&mut output[..BLOCK_SIZE]).try_into().unwrap();
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: runtime AVX2 and FMA feature checks succeeded above.
            unsafe { self.process_avx2_fma(input, output, gains) };
            return;
        }
        self.process_scalar(input, output, gains);
    }

    fn process_scalar(
        &mut self,
        input: &[f32; BLOCK_SIZE],
        output: &mut [f32; BLOCK_SIZE],
        gains: [f32; 2],
    ) {
        let plan = fft_plan();
        self.pack_zero_padded_input(input, plan);
        fft1024_scalar::<false, true>(&mut self.fft_buf, plan);
        r2c_unpack_scalar(&self.fft_buf, &mut self.ring[self.ring_head], plan);

        let n = self.num_partitions;
        {
            let x0 = &self.ring[self.ring_head];
            let h0 = &self.ir_partitions[0];
            for b in 0..HALF_BINS {
                self.fft_buf.re[b] = x0.re[b] * h0.re[b] - x0.im[b] * h0.im[b];
                self.fft_buf.im[b] = x0.re[b] * h0.im[b] + x0.im[b] * h0.re[b];
            }
        }
        for k in 1..n {
            let slot = (self.ring_head + n - k) % n;
            let x_part = &self.ring[slot];
            let ir_part = &self.ir_partitions[k];
            for b in 0..HALF_BINS {
                self.fft_buf.re[b] += x_part.re[b] * ir_part.re[b] - x_part.im[b] * ir_part.im[b];
                self.fft_buf.im[b] += x_part.re[b] * ir_part.im[b] + x_part.im[b] * ir_part.re[b];
            }
        }
        self.ring_head = (self.ring_head + 1) % n;

        c2r_pack_scalar(&mut self.fft_buf, plan);
        for &(i, j) in &plan.swap_pairs {
            self.fft_buf.re.swap(i as usize, j as usize);
            self.fft_buf.im.swap(i as usize, j as usize);
        }
        fft1024_scalar::<true, false>(&mut self.fft_buf, plan);

        let gain_start = gains[0];
        let gain_step = (gains[1] - gains[0]) / (BLOCK_SIZE as f32);
        for j in 0..CFFT_HALF {
            let i0 = 2 * j;
            let i1 = i0 + 1;
            let g0 = gain_start + gain_step * (i0 as f32);
            let g1 = gain_start + gain_step * (i1 as f32);
            output[i0] = self.fft_buf.re[CFFT_HALF + j] * IFFT_SCALE * g0;
            output[i1] = self.fft_buf.im[CFFT_HALF + j] * IFFT_SCALE * g1;
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn process_avx2_fma(
        &mut self,
        input: &[f32; BLOCK_SIZE],
        output: &mut [f32; BLOCK_SIZE],
        gains: [f32; 2],
    ) {
        use std::arch::x86_64::*;

        let plan = fft_plan();
        self.pack_zero_padded_input(input, plan);
        // SAFETY: AVX2 and FMA are enabled by target_feature.
        unsafe {
            fft1024_avx2::<false, true>(&mut self.fft_buf, plan);
            r2c_unpack_avx2(&self.fft_buf, &mut self.ring[self.ring_head], plan);
        }

        let n = self.num_partitions;
        let head = self.ring_head;
        if n == 1 {
            // SAFETY: AVX2 and FMA are enabled by target_feature.
            unsafe { mac_set1_avx2(&self.ring[head], &self.ir_partitions[0], &mut self.fft_buf) };
        } else {
            let s1 = (head + n - 1) % n;
            // SAFETY: AVX2 and FMA are enabled by target_feature.
            unsafe {
                mac_set2_avx2(
                    &self.ring[head],
                    &self.ir_partitions[0],
                    &self.ring[s1],
                    &self.ir_partitions[1],
                    &mut self.fft_buf,
                );
            }
            let mut k = 2;
            while k + 3 < n {
                let s0 = (head + n - k) % n;
                let s1 = (head + n - (k + 1)) % n;
                let s2 = (head + n - (k + 2)) % n;
                let s3 = (head + n - (k + 3)) % n;
                // SAFETY: AVX2 and FMA are enabled by target_feature.
                unsafe {
                    mac_add4_avx2(
                        &self.ring[s0],
                        &self.ir_partitions[k],
                        &self.ring[s1],
                        &self.ir_partitions[k + 1],
                        &self.ring[s2],
                        &self.ir_partitions[k + 2],
                        &self.ring[s3],
                        &self.ir_partitions[k + 3],
                        &mut self.fft_buf,
                    );
                }
                k += 4;
            }
            while k < n {
                let s = (head + n - k) % n;
                // SAFETY: AVX2 and FMA are enabled by target_feature.
                unsafe {
                    mac_add1_avx2(&self.ring[s], &self.ir_partitions[k], &mut self.fft_buf);
                }
                k += 1;
            }
        }
        self.ring_head = (head + 1) % n;

        // SAFETY: AVX2 and FMA are enabled by target_feature.
        unsafe { c2r_pack_avx2(&mut self.fft_buf, plan) };
        for &(i, j) in &plan.swap_pairs {
            self.fft_buf.re.swap(i as usize, j as usize);
            self.fft_buf.im.swap(i as usize, j as usize);
        }
        // SAFETY: AVX2 and FMA are enabled by target_feature.
        unsafe { fft1024_avx2::<true, false>(&mut self.fft_buf, plan) };

        let gain_start = gains[0];
        let gain_step = (gains[1] - gains[0]) / (BLOCK_SIZE as f32);
        let start_s = _mm256_set1_ps(gain_start * IFFT_SCALE);
        let step_s = _mm256_set1_ps(gain_step * IFFT_SCALE);
        let mut idx0 = _mm256_setr_ps(0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0);
        let mut idx1 = _mm256_setr_ps(8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0);
        let inc16 = _mm256_set1_ps(16.0);
        let re_ptr = self.fft_buf.re.as_ptr();
        let im_ptr = self.fft_buf.im.as_ptr();
        let out_ptr = output.as_mut_ptr();
        for j in (0..CFFT_HALF).step_by(8) {
            // SAFETY: `re_ptr`/`im_ptr` are 32-byte aligned with `512 + j + 8 <= 1024`,
            // and `out_ptr` has `2 * j + 16 <= 1024` f32s.
            unsafe {
                let re = _mm256_load_ps(re_ptr.add(CFFT_HALF + j));
                let im = _mm256_load_ps(im_ptr.add(CFFT_HALF + j));
                let ulo = _mm256_unpacklo_ps(re, im);
                let uhi = _mm256_unpackhi_ps(re, im);
                let out0 = _mm256_permute2f128_ps::<0x20>(ulo, uhi);
                let out1 = _mm256_permute2f128_ps::<0x31>(ulo, uhi);
                let g0 = _mm256_fmadd_ps(idx0, step_s, start_s);
                let g1 = _mm256_fmadd_ps(idx1, step_s, start_s);
                _mm256_storeu_ps(out_ptr.add(2 * j), _mm256_mul_ps(out0, g0));
                _mm256_storeu_ps(out_ptr.add(2 * j + 8), _mm256_mul_ps(out1, g1));
            }
            idx0 = _mm256_add_ps(idx0, inc16);
            idx1 = _mm256_add_ps(idx1, inc16);
        }
    }
}

pub struct Dsp {
    max_streams: u32,
    active: Mutex<u32>,
}

/// What activation describes.
#[repr(C, packed)]
pub struct StreamDesc {
    kind: u32,
    options: u32,
    frames: u32,
    channels: u32,
    ir_floats: u32,
    ir: *const f32,
}

/// The status block a stream's owner polls.
#[repr(C)]
pub struct Status {
    submitted: u32,
    completed: u32,
    reserved: u32,
    result: HRESULT,
}

pub struct Stream {
    dsp: *mut Dsp,
    frames: u32,
    channels: u32,
    status: Box<Status>,
    convolution: Option<ConvolutionState>,
}

/// One block of work.
#[repr(C)]
pub struct Command {
    gains: [f32; 2],
    input: *const f32,
    output: *mut f32,
    reserved: u64,
}

pub extern "system" fn XDspConnectWithMaximumStreamLimit(
    base: *mut c_void,
    base_length: u32,
    ir_seconds: u32,
    max_streams: u32,
    max_channels: u32,
    out: *mut *mut Dsp,
) -> HRESULT {
    if base.is_null()
        || !(0x1_0000..=0x1F40_0000).contains(&base_length)
        || ir_seconds > 0x80
        || max_streams > 0x100
        || max_channels > 2
    {
        return E_INVALIDARG;
    }
    if out.is_null() {
        return E_POINTER;
    }
    tracing::debug!(
        base_length,
        ir_seconds,
        max_streams,
        max_channels,
        "audio DSP: connected"
    );
    let dsp = Box::new(Dsp {
        max_streams,
        active: Mutex::new(0),
    });
    // SAFETY: checked non-null.
    unsafe { out.write(Box::into_raw(dsp)) };
    S_OK
}

pub extern "system" fn XDspDisconnect(dsp: *mut Dsp) -> HRESULT {
    if dsp.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: made by `XDspConnectWithMaximumStreamLimit`; disconnected
    // once, after its streams.
    drop(unsafe { Box::from_raw(dsp) });
    S_OK
}

fn valid(desc: &StreamDesc) -> bool {
    let (kind, options, frames, channels) = (desc.kind, desc.options, desc.frames, desc.channels);
    let shape = if kind == CONVOLUTION {
        (1..=2).contains(&channels)
            && matches!(frames, 0x200 | 0x400)
            && options & NOT_FOR_CONVOLUTION == 0
    } else {
        channels == 1 && matches!(frames, 0x200 | 0x400 | 0x800)
    };
    shape && (options & STEREO_OPTIONS == 0 || channels == 2)
}

pub extern "system" fn XDspActivate(
    dsp: *mut Dsp,
    desc: *const StreamDesc,
    status: *mut *const Status,
    stream: *mut *mut Stream,
) -> HRESULT {
    if status.is_null() || stream.is_null() {
        return E_POINTER;
    }
    if dsp.is_null() || desc.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null; the title passes its description.
    let desc = unsafe { &*desc };
    if !valid(desc) {
        return E_INVALIDARG;
    }
    let (kind, options, frames, channels) = (desc.kind, desc.options, desc.frames, desc.channels);
    tracing::trace!(
        kind,
        options,
        frames,
        channels,
        "audio DSP stream: activated"
    );
    {
        // SAFETY: a connection from `XDspConnectWithMaximumStreamLimit`.
        let dsp = unsafe { &*dsp };
        let mut active = dsp.active.lock().unwrap_or_else(|e| e.into_inner());
        if *active >= dsp.max_streams {
            return E_OUTOFMEMORY;
        }
        *active += 1;
    }
    let new = Box::new(Stream {
        dsp,
        frames: desc.frames,
        channels: desc.channels,
        status: Box::new(Status {
            submitted: 0,
            completed: 0,
            reserved: 0,
            result: S_OK,
        }),
        convolution: ConvolutionState::from_desc(desc),
    });
    // SAFETY: checked non-null.
    unsafe {
        status.write(&*new.status);
        stream.write(Box::into_raw(new));
    }
    S_OK
}

pub extern "system" fn XDspDeactivate(stream: *mut Stream) -> HRESULT {
    if stream.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: made by `XDspActivate`; deactivated once.
    let stream = unsafe { Box::from_raw(stream) };
    // SAFETY: the connection outlives its streams.
    let dsp = unsafe { &*stream.dsp };
    *dsp.active.lock().unwrap_or_else(|e| e.into_inner()) -= 1;
    S_OK
}

/// Processes one block and publishes completion: mono 1024-sample convolution
/// runs on the CPU; unsupported modes write silence.
pub extern "system" fn XDspSubmitCommand(
    stream: *mut Stream,
    command: *const Command,
    ticket: *mut u32,
) -> HRESULT {
    if stream.is_null() || command.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: a stream from `XDspActivate`, the title's command.
    let (stream, command) = unsafe { (&mut *stream, &*command) };
    if !command.output.is_null() {
        if let Some(conv) = stream.convolution.as_mut()
            && !command.input.is_null()
        {
            // SAFETY: mono 1024-sample convolution stream; title provides one
            // `BLOCK_SIZE` input block and one `BLOCK_SIZE` output block.
            let (input, output) = unsafe {
                (
                    std::slice::from_raw_parts(command.input, BLOCK_SIZE),
                    std::slice::from_raw_parts_mut(command.output, BLOCK_SIZE),
                )
            };
            conv.process(input, output, command.gains);
        } else {
            let samples = (stream.frames * stream.channels) as usize;
            // SAFETY: the title's output buffer holds one block of the stream.
            unsafe { std::ptr::write_bytes(command.output, 0, samples) };
        }
    }
    let status = &mut *stream.status;
    let next = status.submitted.wrapping_add(1);
    // SAFETY: the status block is read by title code on other threads; the
    // release fence ensures output samples are visible before `completed`.
    unsafe {
        std::ptr::write_volatile(&mut status.submitted, next);
        std::ptr::write_volatile(&mut status.result, S_OK);
        fence(Ordering::Release);
        std::ptr::write_volatile(&mut status.completed, next);
    }
    if !ticket.is_null() {
        // SAFETY: optional out parameter.
        unsafe { ticket.write(next) };
    }
    S_OK
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "dsp",
        dlls: &["chad.dll"],
        exports: vec![
            hle_export!(XDspConnectWithMaximumStreamLimit),
            hle_export!(XDspDisconnect),
            hle_export!(XDspActivate),
            hle_export!(XDspDeactivate),
            hle_export!(XDspSubmitCommand),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_desc(kind: u32, frames: u32, channels: u32, ir: &[f32]) -> StreamDesc {
        StreamDesc {
            kind,
            options: 0,
            frames,
            channels,
            ir_floats: ir.len() as u32,
            ir: if ir.is_empty() {
                std::ptr::null()
            } else {
                ir.as_ptr()
            },
        }
    }

    #[test]
    fn convolution_bin_scale_and_gain_ramp() {
        let mut ir = vec![0.0f32; FFT_SIZE];
        ir[2 * 4] = 1.0;

        let desc = make_desc(CONVOLUTION, BLOCK_SIZE as u32, 1, &ir);
        let mut conv = ConvolutionState::from_desc(&desc).expect("mono 1024 convolution");

        let mut input = vec![0.0f32; BLOCK_SIZE];
        input[0] = 1.0;
        let mut output = vec![0.0f32; BLOCK_SIZE];

        conv.process(&input, &mut output, [0.25, 0.75]);

        for (i, &sample) in output.iter().enumerate() {
            let n = (BLOCK_SIZE + i) as f32;
            let gain = 0.25 + 0.5 * (i as f32 / BLOCK_SIZE as f32);
            let expected = 2.0
                * (2.0 * std::f32::consts::PI * 4.0 * n / FFT_SIZE as f32).cos()
                * IFFT_SCALE
                * gain;
            assert!(
                (sample - expected).abs() < 1e-5,
                "sample {i}: got {sample}, expected {expected}"
            );
        }
    }

    #[test]
    fn ir_sentinel_skips_final_partition() {
        let mut ir = vec![0.0f32; 2 * FFT_SIZE];
        ir[FFT_SIZE] = f32::from_bits(IR_SENTINEL);
        ir[FFT_SIZE + 2 * 4] = 1.0;

        let desc = make_desc(CONVOLUTION, BLOCK_SIZE as u32, 1, &ir);
        let mut conv = ConvolutionState::from_desc(&desc).expect("1 valid partition remains");
        assert_eq!(conv.num_partitions, 1);

        let mut impulse = vec![0.0f32; BLOCK_SIZE];
        impulse[0] = 1.0;
        let zeros = vec![0.0f32; BLOCK_SIZE];
        let mut output = vec![1.0f32; BLOCK_SIZE];

        conv.process(&impulse, &mut output, [1.0, 1.0]);
        assert!(output.iter().all(|&s| s.abs() < 1e-6));

        conv.process(&zeros, &mut output, [1.0, 1.0]);
        assert!(output.iter().all(|&s| s.abs() < 1e-6));

        let mut only_sentinel = vec![0.0f32; FFT_SIZE];
        only_sentinel[0] = f32::from_bits(IR_SENTINEL);
        let empty_desc = make_desc(CONVOLUTION, BLOCK_SIZE as u32, 1, &only_sentinel);
        assert!(ConvolutionState::from_desc(&empty_desc).is_none());
    }

    #[test]
    fn spectrum_ring_delays_by_partition() {
        let mut ir = vec![0.0f32; 2 * FFT_SIZE];
        ir[FFT_SIZE + 2 * 4] = 1.0;

        let desc = make_desc(CONVOLUTION, BLOCK_SIZE as u32, 1, &ir);
        let mut conv = ConvolutionState::from_desc(&desc).expect("2-partition convolution");

        let mut impulse = vec![0.0f32; BLOCK_SIZE];
        impulse[0] = 1.0;
        let zeros = vec![0.0f32; BLOCK_SIZE];
        let mut output = vec![0.0f32; BLOCK_SIZE];

        conv.process(&impulse, &mut output, [1.0, 1.0]);
        assert!(output.iter().all(|&s| s.abs() < 1e-6));

        conv.process(&zeros, &mut output, [1.0, 1.0]);
        for (i, &sample) in output.iter().enumerate() {
            let n = (BLOCK_SIZE + i) as f32;
            let expected =
                2.0 * (2.0 * std::f32::consts::PI * 4.0 * n / FFT_SIZE as f32).cos() * IFFT_SCALE;
            assert!(
                (sample - expected).abs() < 1e-5,
                "delayed sample {i}: got {sample}, expected {expected}"
            );
        }

        conv.process(&zeros, &mut output, [1.0, 1.0]);
        assert!(output.iter().all(|&s| s.abs() < 1e-6));
    }

    #[test]
    fn unsupported_modes_output_silence_and_publish_completion() {
        let mut dsp_mem = vec![0u8; 0x1_0000];
        let mut dsp = std::ptr::null_mut();
        let hr = XDspConnectWithMaximumStreamLimit(
            dsp_mem.as_mut_ptr().cast(),
            dsp_mem.len() as u32,
            1,
            4,
            2,
            &mut dsp,
        );
        assert_eq!(hr, S_OK);
        assert!(!dsp.is_null());

        let dummy_ir = vec![1.0f32; FFT_SIZE];
        for (kind, frames, channels, ir) in [
            (CONVOLUTION, BLOCK_SIZE as u32, 2, &[][..]),
            (CONVOLUTION, 0x200, 1, dummy_ir.as_slice()),
            (2, BLOCK_SIZE as u32, 1, &[][..]),
        ] {
            let desc = make_desc(kind, frames, channels, ir);
            let mut status_ptr = std::ptr::null();
            let mut stream = std::ptr::null_mut();
            assert_eq!(XDspActivate(dsp, &desc, &mut status_ptr, &mut stream), S_OK);
            assert!(!status_ptr.is_null());
            assert!(!stream.is_null());

            let samples = (frames * channels) as usize;
            let input = vec![1.0f32; samples];
            let mut output = vec![1.0f32; samples + 16];
            let cmd = Command {
                gains: [1.0, 1.0],
                input: input.as_ptr(),
                output: output.as_mut_ptr(),
                reserved: 0,
            };
            let mut ticket = 0u32;
            assert_eq!(XDspSubmitCommand(stream, &cmd, &mut ticket), S_OK);
            assert_eq!(ticket, 1);
            assert!(output[..samples].iter().all(|&s| s == 0.0));
            assert!(output[samples..].iter().all(|&s| s == 1.0));

            // SAFETY: `status_ptr` points to the stream's live status block until deactivation.
            let status = unsafe { &*status_ptr };
            assert_eq!(status.submitted, 1);
            assert_eq!(status.completed, 1);
            assert_eq!(status.result, S_OK);

            assert_eq!(XDspDeactivate(stream), S_OK);
        }

        assert_eq!(XDspDisconnect(dsp), S_OK);
    }

    #[test]
    fn active_mono_convolution_runs_through_submit_command() {
        let mut dsp_mem = vec![0u8; 0x1_0000];
        let mut dsp = std::ptr::null_mut();
        assert_eq!(
            XDspConnectWithMaximumStreamLimit(
                dsp_mem.as_mut_ptr().cast(),
                dsp_mem.len() as u32,
                1,
                4,
                2,
                &mut dsp,
            ),
            S_OK
        );

        let mut ir = vec![0.0f32; FFT_SIZE];
        ir[2 * 4] = 1.0;
        let desc = make_desc(CONVOLUTION, BLOCK_SIZE as u32, 1, &ir);
        let mut status_ptr = std::ptr::null();
        let mut stream = std::ptr::null_mut();
        assert_eq!(XDspActivate(dsp, &desc, &mut status_ptr, &mut stream), S_OK);

        let mut input = vec![0.0f32; BLOCK_SIZE];
        input[0] = 1.0;
        let mut output = vec![0.0f32; BLOCK_SIZE];
        let cmd = Command {
            gains: [0.25, 0.75],
            input: input.as_ptr(),
            output: output.as_mut_ptr(),
            reserved: 0,
        };
        let mut ticket = 0u32;
        assert_eq!(XDspSubmitCommand(stream, &cmd, &mut ticket), S_OK);
        assert_eq!(ticket, 1);

        // SAFETY: `status_ptr` points to the stream's live status block until deactivation.
        let status = unsafe { &*status_ptr };
        assert_eq!(
            (status.submitted, status.completed, status.result),
            (1, 1, S_OK)
        );

        for (i, &sample) in output.iter().enumerate() {
            let n = (BLOCK_SIZE + i) as f32;
            let gain = 0.25 + 0.5 * (i as f32 / BLOCK_SIZE as f32);
            let expected = 2.0
                * (2.0 * std::f32::consts::PI * 4.0 * n / FFT_SIZE as f32).cos()
                * IFFT_SCALE
                * gain;
            assert!(
                (sample - expected).abs() < 1e-5,
                "sample {i}: {sample} vs {expected}"
            );
        }

        assert_eq!(XDspDeactivate(stream), S_OK);
        assert_eq!(XDspDisconnect(dsp), S_OK);
    }

    #[test]
    fn buffers_and_twiddles_are_32_byte_aligned() {
        let plan = fft_plan();
        assert_eq!(plan.stage2_fwd_re.0.as_ptr() as usize % 32, 0);
        assert_eq!(plan.stage2_fwd_im.0.as_ptr() as usize % 32, 0);
        assert_eq!(plan.stage2_inv_re.0.as_ptr() as usize % 32, 0);
        assert_eq!(plan.stage2_inv_im.0.as_ptr() as usize % 32, 0);
        assert_eq!(plan.fwd_re.0.as_ptr() as usize % 32, 0);
        assert_eq!(plan.fwd_im.0.as_ptr() as usize % 32, 0);
        assert_eq!(plan.inv_re.0.as_ptr() as usize % 32, 0);
        assert_eq!(plan.inv_im.0.as_ptr() as usize % 32, 0);
        assert_eq!(plan.r2c_re.0.as_ptr() as usize % 32, 0);
        assert_eq!(plan.r2c_im.0.as_ptr() as usize % 32, 0);

        let ir = vec![0.0f32; 3 * FFT_SIZE];
        let desc = make_desc(CONVOLUTION, BLOCK_SIZE as u32, 1, &ir);
        let conv = ConvolutionState::from_desc(&desc).expect("3-partition convolution");
        assert_eq!(conv.fft_buf.re.as_ptr() as usize % 32, 0);
        assert_eq!(conv.fft_buf.im.as_ptr() as usize % 32, 0);
        for spec in conv.ir_partitions.iter().chain(conv.ring.iter()) {
            assert_eq!(spec.re.as_ptr() as usize % 32, 0);
            assert_eq!(spec.im.as_ptr() as usize % 32, 0);
        }
    }

    /// Upstream `origin/main` (`#1585`) split-SoA 2048-point radix-2 FFT and
    /// partitioned convolution, kept as both numerical oracle and release
    /// benchmark baseline.
    struct RefFftPlan {
        bit_rev: [u16; FFT_SIZE],
        fwd_re: Vec<f32>,
        fwd_im: Vec<f32>,
        inv_re: Vec<f32>,
        inv_im: Vec<f32>,
    }

    fn ref_fft_plan() -> &'static RefFftPlan {
        static PLAN: OnceLock<RefFftPlan> = OnceLock::new();
        PLAN.get_or_init(|| {
            const REF_LOG2: u32 = 11;
            let mut bit_rev = [0u16; FFT_SIZE];
            let shift = u16::BITS - REF_LOG2;
            for (i, slot) in bit_rev.iter_mut().enumerate() {
                *slot = (i as u16).reverse_bits() >> shift;
            }
            let mut fwd_re = Vec::with_capacity(FFT_SIZE - 1);
            let mut fwd_im = Vec::with_capacity(FFT_SIZE - 1);
            let mut inv_re = Vec::with_capacity(FFT_SIZE - 1);
            let mut inv_im = Vec::with_capacity(FFT_SIZE - 1);
            for stage in 0..REF_LOG2 {
                let half = 1usize << stage;
                let len = (half << 1) as f64;
                for k in 0..half {
                    let angle = 2.0 * std::f64::consts::PI * (k as f64) / len;
                    let (sin, cos) = angle.sin_cos();
                    let (c, s) = (cos as f32, sin as f32);
                    fwd_re.push(c);
                    fwd_im.push(-s);
                    inv_re.push(c);
                    inv_im.push(s);
                }
            }
            RefFftPlan {
                bit_rev,
                fwd_re,
                fwd_im,
                inv_re,
                inv_im,
            }
        })
    }

    #[inline(always)]
    fn ref_fft_butterfly_block(
        are: &mut [f32],
        aim: &mut [f32],
        bre: &mut [f32],
        bim: &mut [f32],
        wr: &[f32],
        wi: &[f32],
    ) {
        let len = are
            .len()
            .min(aim.len())
            .min(bre.len())
            .min(bim.len())
            .min(wr.len())
            .min(wi.len());
        let are = &mut are[..len];
        let aim = &mut aim[..len];
        let bre = &mut bre[..len];
        let bim = &mut bim[..len];
        let wr = &wr[..len];
        let wi = &wi[..len];
        for k in 0..len {
            let (ar, ai) = (are[k], aim[k]);
            let (br, bi) = (bre[k], bim[k]);
            let (cr, ci) = (wr[k], wi[k]);
            let tr = br * cr - bi * ci;
            let ti = br * ci + bi * cr;
            are[k] = ar + tr;
            aim[k] = ai + ti;
            bre[k] = ar - tr;
            bim[k] = ai - ti;
        }
    }

    fn ref_fft(re: &mut [f32; FFT_SIZE], im: &mut [f32; FFT_SIZE], inverse: bool) {
        const REF_LOG2: u32 = 11;
        let plan = ref_fft_plan();
        for i in 0..FFT_SIZE {
            let j = plan.bit_rev[i] as usize;
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }
        let (tw_re, tw_im) = if inverse {
            (plan.inv_re.as_slice(), plan.inv_im.as_slice())
        } else {
            (plan.fwd_re.as_slice(), plan.fwd_im.as_slice())
        };
        for (rc, ic) in re.chunks_exact_mut(2).zip(im.chunks_exact_mut(2)) {
            let (ar, br) = (rc[0], rc[1]);
            let (ai, bi) = (ic[0], ic[1]);
            rc[0] = ar + br;
            rc[1] = ar - br;
            ic[0] = ai + bi;
            ic[1] = ai - bi;
        }
        let (c0r, c0i, c1r, c1i) = (tw_re[1], tw_im[1], tw_re[2], tw_im[2]);
        for (rc, ic) in re.chunks_exact_mut(4).zip(im.chunks_exact_mut(4)) {
            let (t0r, t0i) = (rc[2] * c0r - ic[2] * c0i, rc[2] * c0i + ic[2] * c0r);
            let (t1r, t1i) = (rc[3] * c1r - ic[3] * c1i, rc[3] * c1i + ic[3] * c1r);
            let (a0r, a0i, a1r, a1i) = (rc[0], ic[0], rc[1], ic[1]);
            rc[0] = a0r + t0r;
            ic[0] = a0i + t0i;
            rc[2] = a0r - t0r;
            ic[2] = a0i - t0i;
            rc[1] = a1r + t1r;
            ic[1] = a1i + t1i;
            rc[3] = a1r - t1r;
            ic[3] = a1i - t1i;
        }
        for stage in 2..REF_LOG2 {
            let half = 1usize << stage;
            let step = half << 1;
            let wr = &tw_re[(half - 1)..(half - 1 + half)];
            let wi = &tw_im[(half - 1)..(half - 1 + half)];
            for (rc, ic) in re.chunks_exact_mut(step).zip(im.chunks_exact_mut(step)) {
                let (are, bre) = rc.split_at_mut(half);
                let (aim, bim) = ic.split_at_mut(half);
                ref_fft_butterfly_block(are, aim, bre, bim, wr, wi);
            }
        }
    }

    struct ReferenceConvolution {
        ir_re: Vec<f32>,
        ir_im: Vec<f32>,
        num_partitions: usize,
        ring_re: Vec<f32>,
        ring_im: Vec<f32>,
        ring_head: usize,
        fft_re: Box<[f32; FFT_SIZE]>,
        fft_im: Box<[f32; FFT_SIZE]>,
    }

    impl ReferenceConvolution {
        fn new(ir_slice: &[f32]) -> Self {
            let num_partitions = ir_slice.len() / FFT_SIZE;
            let mut ir_re = Vec::with_capacity(num_partitions * HALF_BINS);
            let mut ir_im = Vec::with_capacity(num_partitions * HALF_BINS);
            for p in 0..num_partitions {
                let part = &ir_slice[p * FFT_SIZE..(p + 1) * FFT_SIZE];
                for b in 0..HALF_BINS {
                    ir_re.push(part[2 * b]);
                    ir_im.push(part[2 * b + 1]);
                }
            }
            Self {
                ir_re,
                ir_im,
                num_partitions,
                ring_re: vec![0.0; num_partitions * HALF_BINS],
                ring_im: vec![0.0; num_partitions * HALF_BINS],
                ring_head: 0,
                fft_re: Box::new([0.0; FFT_SIZE]),
                fft_im: Box::new([0.0; FFT_SIZE]),
            }
        }

        fn process(&mut self, input: &[f32], output: &mut [f32], gains: [f32; 2]) {
            self.fft_re[..BLOCK_SIZE].copy_from_slice(&input[..BLOCK_SIZE]);
            self.fft_re[BLOCK_SIZE..].fill(0.0);
            self.fft_im.fill(0.0);

            ref_fft(&mut self.fft_re, &mut self.fft_im, false);

            let head = self.ring_head;
            let head_offset = head * HALF_BINS;
            self.ring_re[head_offset..head_offset + HALF_BINS]
                .copy_from_slice(&self.fft_re[..HALF_BINS]);
            self.ring_im[head_offset..head_offset + HALF_BINS]
                .copy_from_slice(&self.fft_im[..HALF_BINS]);

            let split = head_offset + HALF_BINS;
            let (ring_re_first, ring_re_second) = self.ring_re.split_at(split);
            let (ring_im_first, ring_im_second) = self.ring_im.split_at(split);
            let (ir_re_first, ir_re_second) = self.ir_re.split_at(split);
            let (ir_im_first, ir_im_second) = self.ir_im.split_at(split);

            let acc_re = &mut self.fft_re[..HALF_BINS];
            let acc_im = &mut self.fft_im[..HALF_BINS];
            acc_re.fill(0.0);
            acc_im.fill(0.0);
            for (rr, ri, ir, ii) in [
                (ring_re_first, ring_im_first, ir_re_first, ir_im_first),
                (ring_re_second, ring_im_second, ir_re_second, ir_im_second),
            ] {
                for (((xr, xi), ir_p), ii_p) in rr
                    .chunks_exact(HALF_BINS)
                    .rev()
                    .zip(ri.chunks_exact(HALF_BINS).rev())
                    .zip(ir.chunks_exact(HALF_BINS))
                    .zip(ii.chunks_exact(HALF_BINS))
                {
                    for b in 0..HALF_BINS {
                        let (xr, xi, ir_v, ii_v) = (xr[b], xi[b], ir_p[b], ii_p[b]);
                        acc_re[b] += xr * ir_v - xi * ii_v;
                        acc_im[b] += xr * ii_v + xi * ir_v;
                    }
                }
            }

            self.ring_head = if head + 1 == self.num_partitions {
                0
            } else {
                head + 1
            };

            self.fft_re[HALF_BINS] = 0.0;
            self.fft_im[HALF_BINS] = 0.0;
            for b in 1..HALF_BINS {
                self.fft_re[FFT_SIZE - b] = self.fft_re[b];
                self.fft_im[FFT_SIZE - b] = -self.fft_im[b];
            }

            ref_fft(&mut self.fft_re, &mut self.fft_im, true);

            let gain_start = gains[0];
            let gain_step = (gains[1] - gains[0]) / (BLOCK_SIZE as f32);
            for (i, (dst, &re)) in output[..BLOCK_SIZE]
                .iter_mut()
                .zip(&self.fft_re[BLOCK_SIZE..FFT_SIZE])
                .enumerate()
            {
                let gain = gain_start + gain_step * (i as f32);
                *dst = re * IFFT_SCALE * gain;
            }
        }
    }

    fn next_rand_f32(state: &mut u64) -> f32 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        ((*state >> 40) as f32) * (2.0 / 16_777_216.0) - 1.0
    }

    fn make_random_ir(num_partitions: usize, seed: u64) -> Vec<f32> {
        let mut rng = seed;
        let mut ir = vec![0.0f32; num_partitions * FFT_SIZE];
        let scale = 1.0 / (num_partitions as f32).sqrt();
        for x in &mut ir {
            *x = next_rand_f32(&mut rng) * scale;
        }
        // Keep the sentinel slot distinct from IR_SENTINEL.
        if ir[(num_partitions - 1) * FFT_SIZE].to_bits() == IR_SENTINEL {
            ir[(num_partitions - 1) * FFT_SIZE] = 0.0;
        }
        ir
    }

    #[test]
    fn real_fft_matches_reference_across_signals_and_partitions() {
        const MAX_ABS_ERR: f32 = 5e-5;
        let gain_schedule = [
            [1.0f32, 1.0],
            [0.25, 0.75],
            [1.0, 0.0],
            [0.0, 1.0],
            [-0.5, 1.25],
        ];
        let mut rng = 0x1234_5678_9ABC_DEF0_u64;

        for &num_partitions in &[1usize, 2, 3, 5, 8, 13] {
            let ir = make_random_ir(num_partitions, 0xA5A5_0000 + num_partitions as u64);
            let desc = make_desc(CONVOLUTION, BLOCK_SIZE as u32, 1, &ir);

            let mut ref_conv = ReferenceConvolution::new(&ir);
            let mut scalar_conv =
                ConvolutionState::from_desc(&desc).expect("scalar convolution state");
            let mut avx_conv = ConvolutionState::from_desc(&desc).expect("avx convolution state");

            let blocks = num_partitions * 3 + 3;
            let mut input_pad = vec![0.0f32; BLOCK_SIZE + 1];
            let mut ref_out = vec![0.0f32; BLOCK_SIZE];
            let mut scalar_out = [0.0f32; BLOCK_SIZE];
            let mut avx_out_pad = vec![0.0f32; BLOCK_SIZE + 1];

            for block in 0..blocks {
                let input = &mut input_pad[1..1 + BLOCK_SIZE];
                match block {
                    0 => {
                        input.fill(0.0);
                        input[0] = 1.0;
                    }
                    1 => input.fill(1.0), // DC
                    2 => {
                        for (i, s) in input.iter_mut().enumerate() {
                            *s = if i.is_multiple_of(2) { 1.0 } else { -1.0 }; // Nyquist
                        }
                    }
                    3 => {
                        for (i, s) in input.iter_mut().enumerate() {
                            let theta =
                                2.0 * std::f32::consts::PI * 512.0 * (i as f32) / (FFT_SIZE as f32);
                            *s = theta.cos();
                        }
                    }
                    4 => {
                        for (i, s) in input.iter_mut().enumerate() {
                            let theta = 2.0 * std::f32::consts::PI * 1023.0 * (i as f32)
                                / (FFT_SIZE as f32);
                            *s = theta.cos();
                        }
                    }
                    _ => {
                        for s in input.iter_mut() {
                            *s = next_rand_f32(&mut rng);
                        }
                    }
                }

                let gains = gain_schedule[block % gain_schedule.len()];
                ref_conv.process(input, &mut ref_out, gains);

                let input_arr: &[f32; BLOCK_SIZE] = input[..BLOCK_SIZE].try_into().unwrap();
                scalar_conv.process_scalar(input_arr, &mut scalar_out, gains);
                let max_scalar_err = ref_out
                    .iter()
                    .zip(scalar_out.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_scalar_err < MAX_ABS_ERR,
                    "scalar mismatch (partitions={num_partitions}, block={block}): max_abs_err={max_scalar_err}"
                );

                #[cfg(target_arch = "x86_64")]
                if std::arch::is_x86_feature_detected!("avx2")
                    && std::arch::is_x86_feature_detected!("fma")
                {
                    let avx_out_arr: &mut [f32; BLOCK_SIZE] =
                        (&mut avx_out_pad[1..1 + BLOCK_SIZE]).try_into().unwrap();
                    // SAFETY: runtime AVX2 and FMA feature checks succeeded above.
                    unsafe { avx_conv.process_avx2_fma(input_arr, avx_out_arr, gains) };
                    let max_avx_err = ref_out
                        .iter()
                        .zip(avx_out_arr.iter())
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    assert!(
                        max_avx_err < MAX_ABS_ERR,
                        "avx2+fma mismatch (partitions={num_partitions}, block={block}): max_abs_err={max_avx_err}"
                    );
                }
            }
        }
    }

    #[test]
    fn fft_roundtrip_and_multi_partition_wrap_match_reference() {
        let plan = fft_plan();
        let orig_re1024: [f32; CFFT_SIZE] =
            std::array::from_fn(|i| ((i * 17) as f32 * 0.031).sin());
        let orig_im1024: [f32; CFFT_SIZE] =
            std::array::from_fn(|i| ((i * 11) as f32 * 0.019).cos() * 0.5);
        let inv_cfft = 1.0 / (CFFT_SIZE as f32);

        let mut scalar_buf = Box::new(Spectrum {
            re: orig_re1024,
            im: orig_im1024,
        });
        for &(i, j) in &plan.swap_pairs {
            scalar_buf.re.swap(i as usize, j as usize);
            scalar_buf.im.swap(i as usize, j as usize);
        }
        fft1024_scalar::<false, false>(&mut scalar_buf, plan);
        for &(i, j) in &plan.swap_pairs {
            scalar_buf.re.swap(i as usize, j as usize);
            scalar_buf.im.swap(i as usize, j as usize);
        }
        fft1024_scalar::<true, false>(&mut scalar_buf, plan);
        for i in 0..CFFT_SIZE {
            let err_re = (scalar_buf.re[i] * inv_cfft - orig_re1024[i]).abs();
            let err_im = (scalar_buf.im[i] * inv_cfft - orig_im1024[i]).abs();
            assert!(
                err_re < 1e-4 && err_im < 1e-4,
                "fft1024_scalar roundtrip mismatch at {i}: {err_re}, {err_im}"
            );
        }

        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            let mut avx_buf = Box::new(Spectrum {
                re: orig_re1024,
                im: orig_im1024,
            });
            for &(i, j) in &plan.swap_pairs {
                avx_buf.re.swap(i as usize, j as usize);
                avx_buf.im.swap(i as usize, j as usize);
            }
            // SAFETY: runtime AVX2 and FMA feature checks succeeded above.
            unsafe { fft1024_avx2::<false, false>(&mut avx_buf, plan) };
            for &(i, j) in &plan.swap_pairs {
                avx_buf.re.swap(i as usize, j as usize);
                avx_buf.im.swap(i as usize, j as usize);
            }
            // SAFETY: runtime AVX2 and FMA feature checks succeeded above.
            unsafe { fft1024_avx2::<true, false>(&mut avx_buf, plan) };
            for i in 0..CFFT_SIZE {
                let err_re = (avx_buf.re[i] * inv_cfft - orig_re1024[i]).abs();
                let err_im = (avx_buf.im[i] * inv_cfft - orig_im1024[i]).abs();
                assert!(
                    err_re < 1e-4 && err_im < 1e-4,
                    "fft1024_avx2 roundtrip mismatch at {i}: {err_re}, {err_im}"
                );
            }
        }

        let mut re = [0.0f32; FFT_SIZE];
        let mut im = [0.0f32; FFT_SIZE];
        let orig_re: [f32; FFT_SIZE] = std::array::from_fn(|i| ((i * 17) as f32 * 0.031).sin());
        let orig_im: [f32; FFT_SIZE] =
            std::array::from_fn(|i| ((i * 11) as f32 * 0.019).cos() * 0.5);
        re.copy_from_slice(&orig_re);
        im.copy_from_slice(&orig_im);
        ref_fft(&mut re, &mut im, false);
        ref_fft(&mut re, &mut im, true);
        let inv_n = 1.0 / (FFT_SIZE as f32);
        for i in 0..FFT_SIZE {
            let err_re = (re[i] * inv_n - orig_re[i]).abs();
            let err_im = (im[i] * inv_n - orig_im[i]).abs();
            assert!(
                err_re < 1e-4 && err_im < 1e-4,
                "ref_fft roundtrip mismatch at {i}: {err_re}, {err_im}"
            );
        }

        // 3 partitions: process 5 blocks so ring_head wraps completely twice.
        let partitions = 3usize;
        let ir: Vec<f32> = (0..partitions * FFT_SIZE)
            .map(|i| ((i % 97) as f32 - 48.0) * 0.002)
            .collect();
        let desc = make_desc(CONVOLUTION, BLOCK_SIZE as u32, 1, &ir);
        let mut conv = ConvolutionState::from_desc(&desc).expect("3-partition convolution");

        let mut ref_ring_re = vec![0.0f32; partitions * HALF_BINS];
        let mut ref_ring_im = vec![0.0f32; partitions * HALF_BINS];
        for step in 0..5usize {
            let input: Vec<f32> = (0..BLOCK_SIZE)
                .map(|i| (((step * BLOCK_SIZE + i) as f32) * 0.07).sin() * 0.5)
                .collect();
            let mut got = vec![0.0f32; BLOCK_SIZE];
            conv.process(&input, &mut got, [0.5, 1.0]);

            let mut x_re = [0.0f32; FFT_SIZE];
            let mut x_im = [0.0f32; FFT_SIZE];
            x_re[..BLOCK_SIZE].copy_from_slice(&input);
            ref_fft(&mut x_re, &mut x_im, false);
            let head = step % partitions;
            ref_ring_re[head * HALF_BINS..(head + 1) * HALF_BINS]
                .copy_from_slice(&x_re[..HALF_BINS]);
            ref_ring_im[head * HALF_BINS..(head + 1) * HALF_BINS]
                .copy_from_slice(&x_im[..HALF_BINS]);

            x_re.fill(0.0);
            x_im.fill(0.0);
            for k in 0..partitions {
                let slot = (head + partitions - k) % partitions;
                for b in 0..HALF_BINS {
                    let xr = ref_ring_re[slot * HALF_BINS + b];
                    let xi = ref_ring_im[slot * HALF_BINS + b];
                    let ir_re = ir[k * FFT_SIZE + 2 * b];
                    let ir_im = ir[k * FFT_SIZE + 2 * b + 1];
                    x_re[b] += xr * ir_re - xi * ir_im;
                    x_im[b] += xr * ir_im + xi * ir_re;
                }
            }
            for b in 1..HALF_BINS {
                x_re[FFT_SIZE - b] = x_re[b];
                x_im[FFT_SIZE - b] = -x_im[b];
            }
            ref_fft(&mut x_re, &mut x_im, true);
            for (i, &sample) in got.iter().enumerate() {
                let gain = 0.5 + 0.5 * (i as f32 / BLOCK_SIZE as f32);
                let expected = x_re[BLOCK_SIZE + i] * IFFT_SCALE * gain;
                assert!(
                    (sample - expected).abs() < 1e-4,
                    "step {step} sample {i}: got {sample}, expected {expected}"
                );
            }
        }
    }

    #[test]
    fn transient_nan_input_clears_after_num_partitions_blocks() {
        let mut rng = 0x55AA_1234_8765_4321_u64;
        for &num_partitions in &[1usize, 2, 7] {
            let ir = make_random_ir(num_partitions, 0x7777_0000 + num_partitions as u64);
            let desc = make_desc(CONVOLUTION, BLOCK_SIZE as u32, 1, &ir);
            let mut ref_conv = ReferenceConvolution::new(&ir);
            let mut scalar_conv =
                ConvolutionState::from_desc(&desc).expect("scalar convolution state");
            let mut avx_conv = ConvolutionState::from_desc(&desc).expect("avx convolution state");

            let mut clean = [0.0f32; BLOCK_SIZE];
            for s in &mut clean {
                *s = next_rand_f32(&mut rng);
            }
            let zeros = [0.0f32; BLOCK_SIZE];
            let mut ref_out = [0.0f32; BLOCK_SIZE];
            let mut scalar_out = [0.0f32; BLOCK_SIZE];
            let mut avx_out = [0.0f32; BLOCK_SIZE];

            ref_conv.process(&clean, &mut ref_out, [1.0, 1.0]);
            scalar_conv.process_scalar(&clean, &mut scalar_out, [1.0, 1.0]);
            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                // SAFETY: runtime AVX2 and FMA feature checks succeeded above.
                unsafe { avx_conv.process_avx2_fma(&clean, &mut avx_out, [1.0, 1.0]) };
            }

            let mut nan_block = clean;
            nan_block[0] = f32::NAN;
            nan_block[511] = f32::NAN;
            nan_block[1023] = f32::NAN;
            ref_conv.process(&zeros, &mut ref_out, [0.5, 0.75]);
            scalar_conv.process_scalar(&nan_block, &mut scalar_out, [0.5, 0.75]);
            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                // SAFETY: runtime AVX2 and FMA feature checks succeeded above.
                unsafe { avx_conv.process_avx2_fma(&nan_block, &mut avx_out, [0.5, 0.75]) };
            }

            for _ in 0..num_partitions {
                for s in &mut clean {
                    *s = next_rand_f32(&mut rng);
                }
                ref_conv.process(&clean, &mut ref_out, [0.25, 0.9]);
                scalar_conv.process_scalar(&clean, &mut scalar_out, [0.25, 0.9]);
                #[cfg(target_arch = "x86_64")]
                if std::arch::is_x86_feature_detected!("avx2")
                    && std::arch::is_x86_feature_detected!("fma")
                {
                    // SAFETY: runtime AVX2 and FMA feature checks succeeded above.
                    unsafe { avx_conv.process_avx2_fma(&clean, &mut avx_out, [0.25, 0.9]) };
                }
            }

            for spec in &scalar_conv.ring {
                assert!(spec.re.iter().all(|x| x.is_finite()));
                assert!(spec.im.iter().all(|x| x.is_finite()));
            }
            assert!(scalar_out.iter().all(|x| x.is_finite()));
            for (i, (&got, &exp)) in scalar_out.iter().zip(ref_out.iter()).enumerate() {
                assert!(
                    (got - exp).abs() < 5e-5,
                    "scalar NaN recovery mismatch (partitions={num_partitions}, sample={i}): {got} vs {exp}"
                );
            }

            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                for spec in &avx_conv.ring {
                    assert!(spec.re.iter().all(|x| x.is_finite()));
                    assert!(spec.im.iter().all(|x| x.is_finite()));
                }
                assert!(avx_out.iter().all(|x| x.is_finite()));
                for (i, (&got, &exp)) in avx_out.iter().zip(ref_out.iter()).enumerate() {
                    assert!(
                        (got - exp).abs() < 5e-5,
                        "avx2+fma NaN recovery mismatch (partitions={num_partitions}, sample={i}): {got} vs {exp}"
                    );
                }
            }
        }
    }

    #[test]
    fn unaligned_stream_desc_ir_matches_aligned_and_honors_sentinel() {
        let ir = make_random_ir(2, 0xFACE_CAFE_1122_3344);
        let aligned_desc = make_desc(CONVOLUTION, BLOCK_SIZE as u32, 1, &ir);
        let mut aligned_conv =
            ConvolutionState::from_desc(&aligned_desc).expect("aligned 2-partition IR");

        let ir_bytes: Vec<u8> = ir.iter().flat_map(|f| f.to_ne_bytes()).collect();
        let mut raw = vec![0u8; ir_bytes.len() + 16];

        let mut rng = 0x9988_7766_5544_3322_u64;
        let blocks: Vec<[f32; BLOCK_SIZE]> = (0..3)
            .map(|_| std::array::from_fn(|_| next_rand_f32(&mut rng)))
            .collect();
        let mut expected = vec![[0.0f32; BLOCK_SIZE]; blocks.len()];
        for (blk, out) in blocks.iter().zip(expected.iter_mut()) {
            aligned_conv.process(blk, out, [0.4, 0.85]);
        }

        for misalign in [1usize, 2, 3] {
            let base_mod = raw.as_ptr() as usize % 4;
            let offset = (4 + misalign - base_mod) % 4;
            assert_ne!(offset, 0);
            raw[offset..offset + ir_bytes.len()].copy_from_slice(&ir_bytes);
            // SAFETY: `offset + ir_bytes.len() <= raw.len()`.
            let unaligned_ir = unsafe { raw.as_ptr().add(offset) }.cast::<f32>();
            assert!(!unaligned_ir.is_aligned());

            let desc = StreamDesc {
                kind: CONVOLUTION,
                options: 0,
                frames: BLOCK_SIZE as u32,
                channels: 1,
                ir_floats: ir.len() as u32,
                ir: unaligned_ir,
            };
            let mut unaligned_conv =
                ConvolutionState::from_desc(&desc).expect("unaligned 2-partition IR");
            assert_eq!(unaligned_conv.num_partitions, 2);

            let mut got = [0.0f32; BLOCK_SIZE];
            for (step, (blk, exp)) in blocks.iter().zip(expected.iter()).enumerate() {
                unaligned_conv.process(blk, &mut got, [0.4, 0.85]);
                assert_eq!(
                    got, *exp,
                    "unaligned IR output mismatch at misalign={misalign}, step={step}"
                );
            }

            // Sentinel in trailing partition of unaligned IR trims to 1 partition.
            let sentinel_bytes = IR_SENTINEL.to_ne_bytes();
            let second_part_off = offset + FFT_SIZE * std::mem::size_of::<f32>();
            raw[second_part_off..second_part_off + 4].copy_from_slice(&sentinel_bytes);
            let trimmed =
                ConvolutionState::from_desc(&desc).expect("unaligned IR with trailing sentinel");
            assert_eq!(trimmed.num_partitions, 1);

            // Single partition starting with sentinel returns None.
            raw[offset..offset + 4].copy_from_slice(&sentinel_bytes);
            let empty_desc = StreamDesc {
                ir_floats: FFT_SIZE as u32,
                ..desc
            };
            assert!(ConvolutionState::from_desc(&empty_desc).is_none());
        }
    }

    #[test]
    #[ignore = "microbenchmark: run in --release with -- --ignored --nocapture"]
    fn bench_convolution_us_per_block() {
        let mut rng = 0xCAFE_BABE_1234_5678_u64;
        let mut input = [0.0f32; BLOCK_SIZE];
        for s in &mut input {
            *s = next_rand_f32(&mut rng);
        }
        let mut output = [0.0f32; BLOCK_SIZE];
        let gains = [0.5f32, 0.95];

        #[cfg(target_arch = "x86_64")]
        let has_avx2_fma = std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma");
        #[cfg(not(target_arch = "x86_64"))]
        let has_avx2_fma = false;

        for &num_partitions in &[1usize, 8, 32, 64] {
            let ir = make_random_ir(num_partitions, 0xBEEF_0000 + num_partitions as u64);
            let desc = make_desc(CONVOLUTION, BLOCK_SIZE as u32, 1, &ir);
            let mut ref_conv = ReferenceConvolution::new(&ir);
            let mut scalar_conv = ConvolutionState::from_desc(&desc).unwrap();
            let mut avx_conv = ConvolutionState::from_desc(&desc).unwrap();

            let iters = match num_partitions {
                1 => 20_000,
                8 => 10_000,
                _ => 4_000,
            };

            for _ in 0..200 {
                ref_conv.process(&input, &mut output, gains);
                scalar_conv.process_scalar(&input, &mut output, gains);
            }

            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                ref_conv.process(std::hint::black_box(&input), &mut output, gains);
                std::hint::black_box(output[0]);
            }
            let ref_us = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);

            let t1 = std::time::Instant::now();
            for _ in 0..iters {
                scalar_conv.process_scalar(std::hint::black_box(&input), &mut output, gains);
                std::hint::black_box(output[0]);
            }
            let scalar_us = t1.elapsed().as_secs_f64() * 1e6 / (iters as f64);

            if has_avx2_fma {
                #[cfg(target_arch = "x86_64")]
                {
                    for _ in 0..200 {
                        // SAFETY: guarded by `has_avx2_fma`.
                        unsafe { avx_conv.process_avx2_fma(&input, &mut output, gains) };
                    }
                    let t2 = std::time::Instant::now();
                    for _ in 0..iters {
                        // SAFETY: guarded by `has_avx2_fma`.
                        unsafe {
                            avx_conv.process_avx2_fma(
                                std::hint::black_box(&input),
                                &mut output,
                                gains,
                            );
                        }
                        std::hint::black_box(output[0]);
                    }
                    let avx_us = t2.elapsed().as_secs_f64() * 1e6 / (iters as f64);
                    eprintln!(
                        "partitions={num_partitions:2}: main_1585={ref_us:6.2} us/blk, real_scalar={scalar_us:6.2} us/blk ({:.2}x), real_avx2_fma={avx_us:6.2} us/blk ({:.2}x vs main_1585, {:.2}x vs scalar)",
                        ref_us / scalar_us,
                        ref_us / avx_us,
                        scalar_us / avx_us
                    );
                }
            } else {
                eprintln!(
                    "partitions={num_partitions:2}: main_1585={ref_us:6.2} us/blk, real_scalar={scalar_us:6.2} us/blk ({:.2}x), avx2+fma=unsupported",
                    ref_us / scalar_us
                );
            }
        }
    }
}

/// Sizes and offsets matching GDK `xdspaudio.h`.
#[cfg(test)]
mod abi {
    use super::*;

    #[test]
    fn layouts_match_the_console() {
        assert_layout!(StreamDesc, 28, {
            kind: 0,
            options: 4,
            frames: 8,
            channels: 12,
            ir_floats: 16,
            ir: 20,
        });
        assert_layout!(Status, 16, {
            submitted: 0,
            completed: 4,
            reserved: 8,
            result: 12,
        });
        assert_layout!(Command, 32, {
            gains: 0,
            input: 8,
            output: 16,
            reserved: 24,
        });
    }
}
