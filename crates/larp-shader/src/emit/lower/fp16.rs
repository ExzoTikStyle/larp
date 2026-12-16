//! Native SM 6.2 16-bit floats (`half`): the lowering helpers, for a host whose 16-bit
//! operations round as the console's do ([`super::set_host_native16`]), and their tests.
//!
//! A VGPR stays a dword: a `half` result is packed into its half of the register as the
//! console does, and a later 16-bit read finds the `half` in the packing again
//! ([`super::super::bitcode::Module::packed_half`]), so a chain of 16-bit operations passes
//! `half` values on and its packing is dead code.

use super::super::bitcode::opt::f16_to_f32;
use super::super::bitcode::{Attr, Bin, Cast, V, pred};
use super::{Lower, Why, host_float_bits};
use crate::gfx10::{Fields, Operand};
use crate::ir::{Inst, Reg};

impl Lower<'_> {
    /// Whether this lowering emits native SM 6.2 16-bit float operations.
    pub(super) fn native_f16(&self) -> bool {
        super::super::native_f16()
    }

    /// [`Self::native_f16`] where MODE is known to round 16-bit results to nearest even, the
    /// only rounding `half` operations have. Toward zero stays on integer code.
    fn native_rne(&self) -> bool {
        self.native_f16() && self.float_mode.round16 == Some(0)
    }

    /// The f16 in the low bits of the dword `x` as an f32, which holds every f16 exactly.
    pub(super) fn f16_to_f32(&mut self, x: V) -> V {
        let (c, f32t) = (self.cur, self.s.t.f32);
        if self.native_f16() {
            let known = |l: &Self, v| match l.s.m.int_value(v) {
                Some(k) => Some(k as u16),
                None if matches!(v, V::Const(_)) => l.s.m.half_k(v),
                None => None,
            };
            let half = match known(self, x) {
                None => self.s.m.packed_half(c, x, false, true, &mut self.half_phis),
                Some(_) => Some(x),
            };
            if let Some(h) = half {
                // A constant is its f32 at once, and no reason for 16-bit types.
                return match known(self, h) {
                    Some(k) if k & 0x7FFF <= 0x7C00 => self.s.m.f32(f16_to_f32(k).to_bits()),
                    Some(k) => {
                        let k = self.s.m.i32(k.into());
                        self.s.op(c, "legacyF16ToF32", Attr::ReadNone, f32t, 131, &[k])
                    }
                    None => self.s.m.cast(c, Cast::FpExt, h, f32t),
                };
            }
        }
        self.s.op(c, "legacyF16ToF32", Attr::ReadNone, f32t, 131, &[x])
    }

    /// The f32 `f` rounded to nearest even to an f16 in the low bits of a dword (the rest 0)
    /// by `fptrunc`, or `None` where [`Self::f16_bits`] has to work it out on the bits. DXIL
    /// leaves `fptrunc`'s rounding to the host; the check at start asks for this one. It leaves
    /// which NaN comes out open too, and hosts differ: where `f` may hold one the program
    /// loaded or put together, its bits are kept as the console keeps them.
    pub(super) fn f16_bits_native(&mut self, f: V) -> Option<V> {
        // A constant stays on the integer code: a compiler that folds its `fptrunc` need not
        // round as the GPU does, and the check at start sees the GPU only.
        if !self.native_f16() || self.s.m.float_k(f).is_some() {
            return None;
        }
        let c = self.cur;
        let half = self.s.m.half();
        let h = self.s.m.cast(c, Cast::FpTrunc, f, half);
        let word = self.half_dword(h);
        if self.s.m.is_computed(f) {
            return Some(word);
        }
        let x = self.as_int(f);
        let k = |l: &mut Self, v: u32| l.s.m.i32(v);
        let (k13, k16) = (k(self, 13), k(self, 16));
        let (payload, quiet, sign) = (k(self, 0x3FF), k(self, 0x7E00), k(self, 0x8000));
        let t = self.s.m.bin(c, Bin::LShr, x, k13);
        let t = self.s.m.bin(c, Bin::And, t, payload);
        let t = self.s.m.bin(c, Bin::Or, t, quiet);
        let s = self.s.m.bin(c, Bin::LShr, x, k16);
        let s = self.s.m.bin(c, Bin::And, s, sign);
        let nan = self.s.m.bin(c, Bin::Or, t, s);
        let is_nan = self.s.m.cmp(c, pred::UNO, f, f);
        Some(self.s.m.select(c, is_nan, nan, word))
    }

    /// A `half` in the low 16 bits of a dword, the rest 0.
    pub(super) fn half_dword(&mut self, h: V) -> V {
        if let V::Const(_) = h
            && let Some(bits) = self.s.m.half_k(h)
        {
            return self.s.m.i32(u32::from(bits));
        }
        let c = self.cur;
        let i16t = self.s.m.int(16);
        let bits = self.s.m.cast(c, Cast::Bitcast, h, i16t);
        self.s.m.cast(c, Cast::ZExt, bits, self.s.t.i32)
    }

    /// The low or high half of the dword `x` as a `half`, its sign cleared (`abs`) and then
    /// flipped (`neg`) on the bits: a float negation of a zero is one a host may fold.
    fn half_of_dword(&mut self, x: V, high: bool, abs: bool, neg: bool) -> V {
        let c = self.cur;
        let (i16t, f16t) = (self.s.m.int(16), self.s.m.half());
        let packed = self.s.m.packed_half(c, x, high, false, &mut self.half_phis);
        let mut bits = match packed {
            Some(h) if !abs && !neg => return h,
            Some(h) => match self.s.m.half_k(h) {
                Some(k) if matches!(h, V::Const(_)) => {
                    let k = if abs { k & 0x7FFF } else { k };
                    return self.s.m.f16(if neg { k ^ 0x8000 } else { k });
                }
                _ => self.s.m.cast(c, Cast::Bitcast, h, i16t),
            },
            None => {
                let x = if high {
                    let k16 = self.s.m.i32(16);
                    self.s.m.bin(c, Bin::LShr, x, k16)
                } else {
                    x
                };
                self.s.m.cast(c, Cast::Trunc, x, i16t)
            }
        };
        if abs {
            let magnitude = self.s.m.i16(0x7FFF);
            bits = self.s.m.bin(c, Bin::And, bits, magnitude);
        }
        if neg {
            let sign = self.s.m.i16(0x8000);
            bits = self.s.m.bin(c, Bin::Xor, bits, sign);
        }
        self.s.m.cast(c, Cast::Bitcast, bits, f16t)
    }

    /// Source `k` of a 16-bit float operation as a `half`, as [`Self::half_fsrc`] reads it.
    pub(super) fn half_f16_src(&mut self, inst: &Inst, k: usize) -> Result<V, Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let op = *v.src.get(k).ok_or("a missing operand")?;
        let mut high = v.opsel >> k & 1 != 0;
        if let Some(sd) = v.sdwa {
            match sd.src_sel.get(k).copied().unwrap_or(6) {
                4 | 6 => {}
                5 => high = true,
                _ => return Err("a byte select on a 16-bit operation"),
            }
        }
        let x = match self.src0 {
            Some(x) if k == 0 => x,
            _ => self.f16_operand(inst, &op)?,
        };
        Ok(self.half_of_dword(x, high, v.abs >> k & 1 != 0, v.neg >> k & 1 != 0))
    }

    /// `dx.op.unary.f16`.
    fn unary_f16(&mut self, op: u32, h: V) -> V {
        let f16t = self.s.m.half();
        self.s.op(self.cur, "unary.f16", Attr::ReadNone, f16t, op, &[h])
    }

    /// `dx.op.binary.f16`.
    fn binary_f16(&mut self, op: u32, a: V, b: V) -> V {
        let f16t = self.s.m.half();
        self.s.op(self.cur, "binary.f16", Attr::ReadNone, f16t, op, &[a, b])
    }

    /// `a * b + c` rounded once (`dx.op.tertiary.f16` FMad, which the check at start found
    /// fused), or `None` with a literal zero among the operands: a compiler may fold such a
    /// FMad to an operation that loses the sign of a zero or a NaN. [`Self::fmad`] in f32
    /// rounds these once too, since the product or the sum is exact there.
    fn half_fma(&mut self, a: V, b: V, c: V) -> Option<V> {
        let zero = |x: V| self.s.m.half_k(x).is_some_and(|k| k & 0x7FFF == 0);
        if zero(a) || zero(b) || zero(c) {
            return None;
        }
        let f16t = self.s.m.half();
        Some(self.s.op(self.cur, "tertiary.f16", Attr::ReadNone, f16t, 46, &[a, b, c]))
    }

    /// The result of the 16-bit float operation `name` computed in `half`, clamp applied, or
    /// `None` where it is to be computed in f32: an operation whose `half` form's precision
    /// D3D leaves open (reciprocals, roots, logarithms, powers), an output multiplier (it
    /// applies before the one rounding), or a MODE that does not round to nearest even.
    pub(super) fn half_result(&mut self, inst: &Inst, name: &str) -> Result<Option<V>, Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        if !self.native_rne() || v.omod != 0 {
            return Ok(None);
        }
        let src = |l: &mut Self, k| l.half_f16_src(inst, k);
        let r = match name {
            "v_add_f16" | "v_sub_f16" | "v_subrev_f16" | "v_mul_f16" | "v_max_f16" | "v_min_f16" => {
                let (a, b) = (src(self, 0)?, src(self, 1)?);
                match name {
                    "v_add_f16" => self.half_add(a, b),
                    "v_sub_f16" => self.half_sub(a, b),
                    "v_subrev_f16" => self.half_sub(b, a),
                    "v_mul_f16" => self.half_mul(a, b),
                    _ => self.half_max_min(name == "v_max_f16", a, b),
                }
            }
            "v_max3_f16" | "v_min3_f16" => {
                let (a, b, third) = (src(self, 0)?, src(self, 1)?, src(self, 2)?);
                let max = name == "v_max3_f16";
                let t = self.half_max_min(max, a, b);
                self.half_max_min(max, t, third)
            }
            "v_trunc_f16" | "v_floor_f16" | "v_ceil_f16" | "v_rndne_f16" => {
                let op = match name {
                    "v_rndne_f16" => 26,
                    "v_floor_f16" => 27,
                    "v_ceil_f16" => 28,
                    _ => 29,
                };
                let a = src(self, 0)?;
                self.unary_f16(op, a)
            }
            "v_fma_f16" | "v_fmac_f16" if v.sdwa.is_none() => {
                let (a, b) = (src(self, 0)?, src(self, 1)?);
                let acc = if name == "v_fma_f16" {
                    src(self, 2)?
                } else {
                    // The accumulator is the destination's half that is written.
                    let Some(Operand::Vector { reg, .. }) = v.dst else {
                        return Err("an accumulator");
                    };
                    let x = self.i32_of(inst.read(Reg::V(reg)).ok_or("an accumulator")?)?;
                    self.half_of_dword(x, v.opsel >> 3 & 1 != 0, false, false)
                };
                match self.half_fma(a, b, acc) {
                    Some(r) => r,
                    None => return Ok(None),
                }
            }
            _ => return Ok(None),
        };
        Ok(Some(if v.clamp { self.unary_f16(7, r) } else { r }))
    }

    /// Half `high` of the packed float operation `op` (`v_pk_<op>`) computed in `half`, clamp
    /// applied, as a dword; `None` as [`Self::half_result`].
    pub(super) fn packed_half_result(&mut self, inst: &Inst, op: &str, high: bool) -> Result<Option<V>, Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        if !self.native_rne() {
            return Ok(None);
        }
        let mut src = |k: usize| -> Result<V, Why> {
            let sop = *v.src.get(k).ok_or("a missing operand")?;
            let (sel, neg) = if high { (v.opsel_hi, v.neg_hi) } else { (v.opsel, v.neg) };
            let x = self.f16_operand(inst, &sop)?;
            Ok(self.half_of_dword(x, sel >> k & 1 != 0, false, neg >> k & 1 != 0))
        };
        let (a, b) = (src(0)?, src(1)?);
        let r = match op {
            "add_f16" => self.half_add(a, b),
            "mul_f16" => self.half_mul(a, b),
            "min_f16" | "max_f16" => self.half_max_min(op == "max_f16", a, b),
            "fma_f16" => {
                let third = src(2)?;
                match self.half_fma(a, b, third) {
                    Some(r) => r,
                    None => return Ok(None),
                }
            }
            _ => return Ok(None),
        };
        let r = if v.clamp { self.unary_f16(7, r) } else { r };
        Ok(Some(self.half_dword(r)))
    }

    /// Native `half` maximum (`max`) or minimum preserving RDNA2 signed-zero ordering.
    fn half_max_min(&mut self, max: bool, a: V, b: V) -> V {
        let c = self.cur;
        let r = self.binary_f16(if max { 35 } else { 36 }, a, b);
        // Skip the 9-op -0/+0 ordering fixup under `LARP_HOST_FLOAT` bit 0 or when
        // (-0.0h, +0.0h) ordering cannot occur: identical operands or either operand
        // a non-zero, non-subnormal constant (exponent bits nonzero).
        let nonzero_const = |x: V| self.s.m.half_k(x).is_some_and(|k| (k & 0x7C00) != 0);
        if host_float_bits() & 1 != 0
            || self.s.m.same_pure_value(a, b)
            || nonzero_const(a)
            || nonzero_const(b)
        {
            return r;
        }
        let i16t = self.s.m.int(16);
        let f16t = self.s.m.half();
        let ia = self.s.m.cast(c, Cast::Bitcast, a, i16t);
        let ib = self.s.m.cast(c, Cast::Bitcast, b, i16t);
        let either = self.s.m.bin(c, Bin::Or, ia, ib);
        let mag = self.s.m.i16(0x7FFF);
        let either = self.s.m.bin(c, Bin::And, either, mag);
        let zero = self.s.m.i16(0);
        let zeros = self.s.m.cmp(c, pred::EQ, either, zero);
        let op = if max { Bin::And } else { Bin::Or };
        let sign = self.s.m.bin(c, op, ia, ib);
        let signed = self.s.m.cast(c, Cast::Bitcast, sign, f16t);
        self.s.m.select(c, zeros, signed, r)
    }

    /// Preserves IEEE-754 signed zero for `a + b` (or `a - b` when `sub`) if
    /// one operand is a compile-time `+-0.0h`.
    fn half_zero_sum(&mut self, a: V, b: V, sub: bool) -> V {
        let c = self.cur;
        let ka = self.s.m.half_k(a).filter(|k| (k & 0x7FFF) == 0);
        let kb = self.s.m.half_k(b).filter(|k| (k & 0x7FFF) == 0);
        let Some((zero_bits, other, expect_neg_other)) = (match (ka, kb) {
            (Some(k), _) => Some((k, b, if sub { 0x0000 } else { 0x8000 })),
            (None, Some(k)) => Some((if sub { k ^ 0x8000 } else { k }, a, 0x8000)),
            (None, None) => None,
        }) else {
            return self.s.m.bin(c, if sub { Bin::Sub } else { Bin::Add }, a, b);
        };
        if let Some(other_bits) = self.s.m.half_k(other)
            && (other_bits & 0x7FFF) == 0
        {
            let res = if zero_bits == 0x8000 && other_bits == expect_neg_other {
                0x8000
            } else {
                0x0000
            };
            return self.s.m.f16(res);
        }
        let raw = self.s.m.bin(c, if sub { Bin::Sub } else { Bin::Add }, a, b);
        if self.s.m.half_k(other).is_some_and(|k| (k & 0x7FFF) != 0) {
            return raw;
        }
        self.s
            .m
            .emit_half_zero_sum_guard(c, zero_bits, other, expect_neg_other, raw)
    }

    /// Native `half` addition preserving signed zero on compile-time `+-0.0h` operands.
    fn half_add(&mut self, a: V, b: V) -> V {
        self.half_zero_sum(a, b, false)
    }

    /// Native `half` subtraction preserving signed zero on compile-time `+-0.0h` operands.
    fn half_sub(&mut self, a: V, b: V) -> V {
        self.half_zero_sum(a, b, true)
    }

    /// Native `half` multiply preserving IEEE-754 signed zero and `0 * Inf` `NaN` when
    /// one operand is a compile-time `+-0.0h`, avoiding driver literal-zero folding.
    fn half_mul(&mut self, a: V, b: V) -> V {
        let c = self.cur;
        let ka = self.s.m.half_k(a).filter(|k| (k & 0x7FFF) == 0);
        let kb = self.s.m.half_k(b).filter(|k| (k & 0x7FFF) == 0);
        let Some((zero_bits, other)) = (match (ka, kb) {
            (Some(k), _) => Some((k, b)),
            (None, Some(k)) => Some((k, a)),
            (None, None) => None,
        }) else {
            return self.s.m.bin(c, Bin::Mul, a, b);
        };
        if let Some(other_bits) = self.s.m.half_k(other) {
            return self
                .s
                .m
                .f16(super::super::bitcode::Module::fold_half_mul_zero(zero_bits, other_bits));
        }
        self.s.m.emit_half_mul_guard(c, zero_bits, other)
    }
}

#[cfg(all(test, windows))]
mod tests {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;
    use windows::Win32::Graphics::Dxgi::*;
    use windows::core::Interface;

    use super::super::super::host::Host;
    use super::super::super::{HostShader, validator};
    use super::super::with_host_native16;
    use crate::dxbc::{Container, FourCC};
    use crate::native::{
        ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
    };
    use crate::{io, ir, resource, structure};

    const S_ENDPGM: u32 = 0xBF81_0000;
    const S_SETREG_IMM32_MODE_R2: u32 = 0xBA80_0881;

    const fn s_mov_b32(sdst: u8, src0: u8) -> u32 {
        0xBE80_0000 | (sdst as u32) << 16 | 0x03 << 8 | src0 as u32
    }

    const fn s_load_dwordx4(dst: u8, base: u8) -> [u32; 2] {
        [
            0x3D << 26 | 0x02 << 18 | (dst as u32) << 6 | (base as u32 >> 1),
            125 << 25,
        ]
    }

    const fn vop1(op: u16, vdst: u8, src0: u16) -> u32 {
        0x7E00_0000 | (vdst as u32) << 17 | (op as u32) << 9 | (src0 as u32 & 0x1FF)
    }

    const fn vop2(op: u8, vdst: u8, src0: u16, vsrc1: u8) -> u32 {
        (op as u32 & 0x3F) << 25
            | (vdst as u32) << 17
            | (vsrc1 as u32) << 9
            | (src0 as u32 & 0x1FF)
    }

    #[allow(clippy::too_many_arguments)]
    const fn vop3_mod(
        op: u16,
        vdst: u8,
        src0: u16,
        src1: u16,
        src2: u16,
        abs: u8,
        neg: u8,
        omod: u8,
        clamp: bool,
    ) -> [u32; 2] {
        [
            0x35 << 26
                | (op as u32 & 0x3FF) << 16
                | (clamp as u32) << 15
                | (abs as u32 & 7) << 8
                | vdst as u32,
            (neg as u32 & 7) << 29
                | (omod as u32 & 3) << 27
                | (src0 as u32 & 0x1FF)
                | (src1 as u32 & 0x1FF) << 9
                | (src2 as u32 & 0x1FF) << 18,
        ]
    }

    const fn vop3(op: u16, vdst: u8, src0: u16, src1: u16, src2: u16) -> [u32; 2] {
        vop3_mod(op, vdst, src0, src1, src2, 0, 0, 0, false)
    }

    const fn vop3p(
        op: u16,
        vdst: u8,
        src0: u16,
        src1: u16,
        src2: u16,
        opsel: u8,
        opsel_hi: u8,
    ) -> [u32; 2] {
        [
            0x33 << 26
                | (op as u32 & 0x7F) << 16
                | ((opsel_hi >> 2 & 1) as u32) << 14
                | ((opsel & 7) as u32) << 11
                | vdst as u32,
            ((opsel_hi & 3) as u32) << 27
                | (src0 as u32 & 0x1FF)
                | (src1 as u32 & 0x1FF) << 9
                | (src2 as u32 & 0x1FF) << 18,
        ]
    }

    const fn buffer_store_dword(vdata: u8, srsrc: u8, byte_off: u16) -> [u32; 2] {
        [
            0x38 << 26 | 0x1C << 18 | (byte_off as u32 & 0xFFF),
            0x80 << 24 | ((srsrc as u32 >> 2) & 0x1F) << 16 | (vdata as u32) << 8,
        ]
    }

    const fn sgpr(n: u8) -> u16 {
        n as u16
    }

    const fn vgpr(n: u8) -> u16 {
        256 + n as u16
    }

    fn build_cs(body: &[u32]) -> HostShader {
        let mut words = vec![s_mov_b32(5, 0x80)];
        words.extend_from_slice(&s_load_dwordx4(8, 4));
        for i in 0..4u8 {
            words.push(vop1(0x001, i + 1, sgpr(i)));
        }
        words.extend_from_slice(body);
        words.extend_from_slice(&buffer_store_dword(0, 8, 0));
        words.push(S_ENDPGM);
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 12,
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
                rsrc2: 5 << 1,
                threads: [1, 1, 1],
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st))
            .expect("resource::track");
        let io = io::raise(&p, &native).expect("io::raise");
        let l = super::super::lower(&super::super::Parts {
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
        match validator::Validator::load(validator::Validator::default_path().as_deref()) {
            Ok(mut validator) => validator.validate(&mut dxil).expect("DXIL validation failed"),
            Err(error) if std::env::var_os("LARP_DXIL").is_some() => {
                panic!("LARP_DXIL is set but its validator does not load: {error}");
            }
            Err(_) => {}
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

    fn sfi0_flags(dxil: &[u8]) -> u64 {
        let parsed = Container::parse(dxil).expect("parse DXBC");
        let sfi0 = parsed.part(FourCC::SFI0).expect("SFI0 part");
        u64::from_le_bytes(sfi0.data.try_into().expect("SFI0 len"))
    }

    fn device_sm66(warp: bool) -> Result<Host, String> {
        let err = |e: windows::core::Error| e.message().to_string();
        // SAFETY: plain D3D12/DXGI calls with valid out pointers.
        unsafe {
            let factory: IDXGIFactory4 =
                CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).map_err(err)?;
            let mut device: Option<ID3D12Device> = None;
            if warp {
                let adapter: IDXGIAdapter = factory.EnumWarpAdapter().map_err(err)?;
                D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device).map_err(err)?;
            } else {
                D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device).map_err(err)?;
                if let Some(made) = &device
                    && let Ok(adapter) =
                        factory.EnumAdapterByLuid::<IDXGIAdapter1>(made.GetAdapterLuid())
                    && let Ok(desc) = adapter.GetDesc1()
                    && (desc.Flags & 2 != 0 || (desc.VendorId == 0x1414 && desc.DeviceId == 0x8c))
                {
                    return Err("the default device is the software adapter".to_owned());
                }
            }
            let device = device.ok_or("no device")?;
            let mut sm = D3D12_FEATURE_DATA_SHADER_MODEL {
                HighestShaderModel: D3D_SHADER_MODEL_6_6,
            };
            device
                .CheckFeatureSupport(
                    D3D12_FEATURE_SHADER_MODEL,
                    (&raw mut sm).cast(),
                    size_of_val(&sm) as u32,
                )
                .map_err(err)?;
            if sm.HighestShaderModel.0 < D3D_SHADER_MODEL_6_6.0 {
                return Err(format!("SM {:#x} only", sm.HighestShaderModel.0));
            }
            Ok(Host { device })
        }
    }

    fn device(warp: bool) -> Result<Host, String> {
        let host = device_sm66(warp)?;
        let err = |e: windows::core::Error| e.message().to_string();
        // SAFETY: plain D3D12 call with valid out pointer.
        unsafe {
            let mut o4 = D3D12_FEATURE_DATA_D3D12_OPTIONS4::default();
            host.device
                .CheckFeatureSupport(
                    D3D12_FEATURE_D3D12_OPTIONS4,
                    (&raw mut o4).cast(),
                    size_of_val(&o4) as u32,
                )
                .map_err(err)?;
            if !o4.Native16BitShaderOpsSupported.as_bool() {
                return Err("Native16BitShaderOpsSupported is false".to_owned());
            }
        }
        // As at start: native code runs only where the device's rounding is the console's.
        super::super::super::fp16_probe::check(&host.device, None)?;
        Ok(host)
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

    fn run(host: &Host, shader: &HostShader, cases: &[[u32; 4]]) -> Result<Vec<u32>, String> {
        let (root, pso) = host.compute_pipeline(shader)?;
        let device = &host.device;
        let out_bytes = 4 * cases.len() as u64;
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
                256,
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
                        NumElements: 64,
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
                    1 if slot == super::super::super::SLOT_STRIDES => {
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
                        (RootType::Table, 1) => 0,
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
                list.CopyBufferRegion(&back, 4 * i as u64, &target, 0, 4);
                list.ResourceBarrier(&[transition(
                    &target,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                )]);
            }
            list.Close().map_err(|e| e.to_string())?;
            let fence: ID3D12Fence = device
                .CreateFence(0, D3D12_FENCE_FLAG_NONE)
                .map_err(|e| e.to_string())?;
            let cmd: ID3D12CommandList = list.cast().map_err(|e| e.to_string())?;
            queue.ExecuteCommandLists(&[Some(cmd)]);
            let wait_result: Result<(), String> = (|| {
                queue.Signal(&fence, 1).map_err(|e| e.to_string())?;
                let start = std::time::Instant::now();
                loop {
                    let completed = fence.GetCompletedValue();
                    if completed == u64::MAX {
                        return Err(match device.GetDeviceRemovedReason() {
                            Err(e) => format!("device removed: {e}"),
                            Ok(()) => "device removed: fence returned u64::MAX".to_owned(),
                        });
                    }
                    if completed >= 1 {
                        return Ok(());
                    }
                    if let Err(e) = device.GetDeviceRemovedReason() {
                        return Err(format!("device removed: {e}"));
                    }
                    if start.elapsed().as_secs() > 60 {
                        return Err("the dispatches did not complete".to_owned());
                    }
                    std::thread::yield_now();
                }
            })();
            if let Err(e) = wait_result {
                // Leave submitted D3D12 COM objects and the fence leaked rather than dropping in-flight GPU references.
                std::mem::forget((
                    fence, list, alloc, pso, root, target, back, zeros, tables, heap, queue,
                ));
                return Err(e);
            }
            let mut out_ptr = std::ptr::null_mut();
            back.Map(0, None, Some(&mut out_ptr))
                .map_err(|e| e.to_string())?;
            let out = std::slice::from_raw_parts(out_ptr.cast::<u32>(), cases.len()).to_vec();
            back.Unmap(0, None);
            Ok(out)
        }
    }

    fn run_cases(shader: &HostShader, cases: &[[u32; 4]], mut check: impl FnMut(&str, usize, u32)) {
        let _one = super::super::super::host::GPU_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut ran = 0;
        for (label, warp) in [("hardware", false), ("warp", true)] {
            let host = match device(warp) {
                Ok(host) => host,
                Err(e) => {
                    eprintln!("no SM 6.6 + native16 {label} device ({e}); skipped");
                    continue;
                }
            };
            let got = run(&host, shader, cases).unwrap_or_else(|e| panic!("{label}: {e}"));
            for (idx, &val) in got.iter().enumerate() {
                check(label, idx, val);
            }
            ran += 1;
        }
        if ran == 0 {
            eprintln!("skipping native16 GPU test: no SM 6.6 + native16 device on this host");
        }
    }

    fn run_fallback_cases(
        shader: &HostShader,
        cases: &[[u32; 4]],
        mut check: impl FnMut(&str, usize, u32),
    ) {
        let _one = super::super::super::host::GPU_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut ran = 0;
        for (label, warp) in [("hardware", false), ("warp", true)] {
            let host = match device_sm66(warp) {
                Ok(host) => host,
                Err(e) => {
                    eprintln!("no SM 6.6 {label} device ({e}); skipped");
                    continue;
                }
            };
            let got = run(&host, shader, cases).unwrap_or_else(|e| panic!("{label}: {e}"));
            for (idx, &val) in got.iter().enumerate() {
                check(label, idx, val);
            }
            ran += 1;
        }
        if ran == 0 {
            eprintln!("skipping SM 6.6 GPU test: no SM 6.6 device on this host");
        }
    }

    fn vop3_opsel(
        op: u16,
        vdst: u8,
        src0: u16,
        src1: u16,
        src2: u16,
        opsel: u8,
        neg: u8,
    ) -> [u32; 2] {
        [
            0x35 << 26 | (op as u32 & 0x3FF) << 16 | ((opsel as u32 & 15) << 11) | vdst as u32,
            (neg as u32 & 7) << 29
                | (src0 as u32 & 0x1FF)
                | (src1 as u32 & 0x1FF) << 9
                | (src2 as u32 & 0x1FF) << 18,
        ]
    }

    fn scalar_math_words() -> Vec<u32> {
        let mut words = vec![
            vop2(0x32, 5, vgpr(1), 2), // v_add_f16 v5, v1, v2 (0x3c03 + 0x4000 = 0x4202 = 3.00390625)
            vop2(0x35, 6, vgpr(5), 3), // v_mul_f16 v6, v5, v3 (* 0.5h = 1.501953125 = 0x3e01)
        ];
        words.extend_from_slice(&vop3(0x34b, 7, vgpr(6), vgpr(2), vgpr(3))); // v_fma_f16 (* 2.0h + 0.5h = 3.50390625 = 0x4301)
        words.extend_from_slice(&vop3(0x139, 8, vgpr(7), vgpr(1), 0)); // v_max_f16(3.50390625, 1.0029296875) = 0x4301
        words.extend_from_slice(&vop3(0x13a, 9, vgpr(8), vgpr(4), 0)); // v_min_f16(3.50390625, 4.0) = 0x4301
        words.push(vop1(0x054, 10, vgpr(9))); // v_rcp_f16(0x4301)
        words.push(vop1(0x055, 11, vgpr(10))); // v_sqrt_f16
        words.push(vop1(0x00b, 0, vgpr(11))); // v_cvt_f32_f16 v0, v11
        words
    }

    fn cvt_omod_clamp_words() -> Vec<u32> {
        let mut words = vop3_mod(0x18a, 5, vgpr(1), 0, 0, 0, 0, 1, true).to_vec();
        words.push(vop1(0x00b, 0, vgpr(5)));
        words
    }

    fn packed_chain_words() -> Vec<u32> {
        [
            vop3(0x12f, 5, vgpr(1), vgpr(2), 0), // v_cvt_pkrtz_f16_f32 v5, v1, v2
            vop3p(0x00e, 6, vgpr(5), vgpr(3), vgpr(4), 0, 7), // v_pk_fma_f16 v6, v5, v3, v4
            vop3p(0x00f, 7, vgpr(6), vgpr(3), 0, 0, 3), // v_pk_add_f16 v7, v6, v3
            vop3(0x311, 0, vgpr(7), vgpr(5), 0), // v_pack_b32_f16 v0, v7.lo, v5.lo
        ]
        .concat()
    }

    fn fma_mix_cmp_cndmask_words() -> Vec<u32> {
        let mut words = Vec::new();
        // v_fma_mixlo_f16 v5, v1(f16), v2(f16), v3(f32): opsel_hi = 0b011 = 3 -> v1.lo * v2.lo + v3(f32)
        words.extend_from_slice(&vop3p(0x021, 5, vgpr(1), vgpr(2), vgpr(3), 0, 3));
        // v_fma_mixhi_f16 v5, v1(f16.hi), v2(f16.hi), v3(f32): opsel = 0b011 = 3, opsel_hi = 3
        words.extend_from_slice(&vop3p(0x022, 5, vgpr(1), vgpr(2), vgpr(3), 3, 3));
        // v_mov_b32 v6, v5
        words.push(vop1(0x001, 6, vgpr(5)));
        // v_cmp_lt_f16 vcc, v6.lo, v6.hi (opsel = 0b010 = 2 for src1.hi)
        words.extend_from_slice(&vop3p_cmp_lt_f16(0x6A, vgpr(6), vgpr(6), 2));
        // v_cndmask_b32 v7, v5, v1, vcc
        words.extend_from_slice(&vop3(0x101, 7, vgpr(5), vgpr(1), 0x6A));
        // v_cmp_lg_f16 vcc, v7.lo, v7.lo (ordered != -> false)
        words.extend_from_slice(&vop3(0x0cd, 0x6A, vgpr(7), vgpr(7), 0));
        // v_cndmask_b32 v0, v7, v6, vcc (picks v7)
        words.extend_from_slice(&vop3(0x101, 0, vgpr(7), vgpr(6), 0x6A));
        words
    }

    #[test]
    fn scalar_native_f16_ops_and_signed_zero_validate_and_run() {
        // 1) Scalar arithmetic chain: add -> mul -> fma -> max -> min -> rcp -> sqrt -> cvt_f16_f32 (omod=1, clamp) -> cvt_f32_f16.
        let mut words = vec![
            vop2(0x32, 5, vgpr(1), 2), // v_add_f16 v5, v1, v2
            vop2(0x35, 6, vgpr(5), 3), // v_mul_f16 v6, v5, v3
        ];
        words.extend_from_slice(&vop3(0x34b, 7, vgpr(6), vgpr(2), vgpr(3))); // v_fma_f16 v7, v6, v2, v3
        words.extend_from_slice(&vop3(0x139, 8, vgpr(7), vgpr(1), 0)); // v_max_f16 v8, v7, v1
        words.extend_from_slice(&vop3(0x13a, 9, vgpr(8), vgpr(4), 0)); // v_min_f16 v9, v8, v4
        words.push(vop1(0x054, 10, vgpr(9))); // v_rcp_f16 v10, v9
        words.push(vop1(0x055, 11, vgpr(10))); // v_sqrt_f16 v11, v10
        words.extend_from_slice(&vop3_mod(0x18a, 11, vgpr(4), 0, 0, 0, 0, 1, true)); // v_cvt_f16_f32 v11, v4 *2 clamp
        words.push(vop1(0x00b, 0, vgpr(11))); // v_cvt_f32_f16 v0, v11

        let chain = with_host_native16(true, || build_cs(&words));
        assert_ne!(sfi0_flags(&chain.dxil) & 0x4_0000, 0);

        // Exact intermediate arithmetic prefix (add -> mul -> fma -> max -> min == 0x4301).
        let exact_prefix = [
            vop2(0x32, 5, vgpr(1), 2),
            vop2(0x35, 6, vgpr(5), 3),
            vop3(0x34b, 7, vgpr(6), vgpr(2), vgpr(3))[0],
            vop3(0x34b, 7, vgpr(6), vgpr(2), vgpr(3))[1],
            vop3(0x139, 8, vgpr(7), vgpr(1), 0)[0],
            vop3(0x139, 8, vgpr(7), vgpr(1), 0)[1],
            vop3(0x13a, 0, vgpr(8), vgpr(4), 0)[0],
            vop3(0x13a, 0, vgpr(8), vgpr(4), 0)[1],
        ];
        let prefix_native = with_host_native16(true, || build_cs(&exact_prefix));
        assert_ne!(sfi0_flags(&prefix_native.dxil) & 0x4_0000, 0);
        run_cases(
            &prefix_native,
            &[[0x3c03, 0x4000, 0x3800, 0x4400]],
            |label, _, got| {
                assert_eq!(got & 0xFFFF, 0x4302, "{label}: scalar native exact prefix");
            },
        );

        // Compute chain with non-zero inputs: verify rcp -> sqrt -> v_cvt_f32_f16 matches fallback within 1 ULP of f16.
        let math_words = scalar_math_words();
        let math_fallback = with_host_native16(false, || build_cs(&math_words));
        let math = with_host_native16(true, || build_cs(&math_words));
        assert_ne!(sfi0_flags(&math.dxil) & 0x4_0000, 0);
        let mut fallback_bits = Vec::new();
        run_fallback_cases(
            &math_fallback,
            &[[0x3c03, 0x4000, 0x3800, 0x4400]],
            |_, _, got| fallback_bits.push(got),
        );
        run_cases(
            &math,
            &[[0x3c03, 0x4000, 0x3800, 0x4400]],
            |label, _, got| {
                let f = f32::from_bits(got);
                let ref_f = f32::from_bits(fallback_bits[0]);
                assert!(
                    (f - ref_f).abs() <= 1e-3,
                    "{label}: scalar math chain gave {f}, fallback {ref_f}"
                );
            },
        );

        // v_cvt_f16_f32 with omod=*2 (1) and clamp -> v_cvt_f32_f16.
        let cvt_words = cvt_omod_clamp_words();
        let cvt = with_host_native16(true, || build_cs(&cvt_words));
        assert_ne!(sfi0_flags(&cvt.dxil) & 0x4_0000, 0);
        run_cases(
            &cvt,
            &[
                [0.25f32.to_bits(), 0, 0, 0],
                [0.75f32.to_bits(), 0, 0, 0],
                [(-0.5f32).to_bits(), 0, 0, 0],
            ],
            |label, idx, got| {
                let want = [0.5f32, 1.0f32, 0.0f32][idx].to_bits();
                assert_eq!(got, want, "{label}: v_cvt_f16_f32 omod+clamp case {idx}");
            },
        );

        // Signed-zero ordering for v_max_f16 / v_min_f16.
        let max_z = with_host_native16(true, || build_cs(&vop3(0x139, 0, vgpr(1), vgpr(2), 0)));
        let min_z = with_host_native16(true, || build_cs(&vop3(0x13a, 0, vgpr(1), vgpr(2), 0)));
        assert_ne!(sfi0_flags(&max_z.dxil) & 0x4_0000, 0);
        assert_ne!(sfi0_flags(&min_z.dxil) & 0x4_0000, 0);
        run_cases(&max_z, &[[0x8000, 0x0000, 0, 0]], |label, _, got| {
            assert_eq!(got & 0xFFFF, 0x0000, "{label}: max(-0.0h, +0.0h) must be +0.0h");
        });
        run_cases(&min_z, &[[0x8000, 0x0000, 0, 0]], |label, _, got| {
            assert_eq!(got & 0xFFFF, 0x8000, "{label}: min(-0.0h, +0.0h) must be -0.0h");
        });
    }

    #[test]
    fn packed_native_f16_chain_validates_and_runs() {
        let words = packed_chain_words();
        let sh = with_host_native16(true, || build_cs(&words));
        assert_ne!(sfi0_flags(&sh.dxil) & 0x4_0000, 0);
        // v1=1.0, v2=2.0 -> v5=(1.0h, 2.0h)
        // v3=(2.0h, 3.0h)=0x4200_4000, v4=(0.5h, 1.0h)=0x3c00_3800
        // v6 = v5*v3 + v4 = (1*2+0.5, 2*3+1) = (2.5h, 7.0h)
        // v7 = v6 + v3 = (4.5h=0x4480, 10.0h=0x4900)
        // v0 = pack(v7.lo=4.5h, v5.lo=1.0h) = 0x3c00_4480
        run_cases(
            &sh,
            &[[1.0f32.to_bits(), 2.0f32.to_bits(), 0x4200_4000, 0x3c00_3800]],
            |label, _, got| {
                assert_eq!(got, 0x3c00_4480, "{label}: packed native f16 chain");
            },
        );
    }

    #[test]
    fn fma_mix_cmp_mov_and_cndmask_native_f16_validate_and_run() {
        let words = fma_mix_cmp_cndmask_words();
        let sh = with_host_native16(true, || build_cs(&words));
        assert_ne!(sfi0_flags(&sh.dxil) & 0x4_0000, 0);
        // v1 = (1.0h, 2.0h) = 0x4000_3c00, v2 = (2.0h, 3.0h) = 0x4200_4000, v3 = 0.5f32
        // mixlo = 1.0*2.0+0.5 = 2.5h (0x4100); mixhi = 2.0*3.0+0.5 = 6.5h (0x4680) -> v5 = 0x4680_4100
        // cmp_lt(2.5h, 6.5h) = true -> v7 = v1 = 0x4000_3c00; cmp_lg = false -> v0 = 0x4000_3c00
        run_cases(
            &sh,
            &[[0x4000_3c00, 0x4200_4000, 0.5f32.to_bits(), 0]],
            |label, _, got| {
                assert_eq!(got, 0x4000_3c00, "{label}: mix + cmp + mov + cndmask");
            },
        );
    }

    const fn vop3p_cmp_lt_f16(sdst: u8, src0: u16, src1: u16, opsel: u8) -> [u32; 2] {
        // VOP3a v_cmp_lt_f16 (0x0c9) with opsel bits in [13:11] (bits 0..2).
        [
            0x35 << 26 | 0x0c9 << 16 | ((opsel as u32 & 7) << 11) | sdst as u32,
            (src0 as u32 & 0x1FF) | (src1 as u32 & 0x1FF) << 9,
        ]
    }

    #[test]
    fn explicit_round16_rtz_and_rne_modes_fall_back_exact() {
        // Explicit RTZ (MODE 3) on v_cvt_f16_f32 + v_add_f16 + v_pk_add_f16.
        let rtz_words = [
            S_SETREG_IMM32_MODE_R2,
            3,
            vop1(0x00a, 5, vgpr(1)), // v_cvt_f16_f32 v5, v1 -> RTZ of 0x3f7f_ffff = 0x3bff
            vop2(0x32, 6, vgpr(5), 2), // v_add_f16 v6, v5, v2 (0x3bff + 0x2400 -> RTZ 0x3bff)
            vop3p(0x00f, 0, vgpr(6), vgpr(3), 0, 0, 3)[0],
            vop3p(0x00f, 0, vgpr(6), vgpr(3), 0, 0, 3)[1],
        ];
        let rtz_sh = with_host_native16(true, || build_cs(&rtz_words));
        assert_eq!(sfi0_flags(&rtz_sh.dxil) & 0x4_0000, 0);

        // Explicit RNE (MODE 0) on v_cvt_f16_f32 avoids host FpTrunc halfway truncation.
        let rne_words = [
            S_SETREG_IMM32_MODE_R2,
            0,
            vop1(0x00a, 0, vgpr(1)),
        ];
        let rne_sh = with_host_native16(true, || build_cs(&rne_words));
        run_cases(
            &rne_sh,
            &[[0x3f7f_ffff, 0, 0, 0], [0x3c00_3000, 0, 0, 0]],
            |label, idx, got| {
                let want = [0x3c00, 0x2002][idx];
                assert_eq!(got & 0xFFFF, want, "{label}: explicit RNE cvt_f16_f32 case {idx}");
            },
        );
    }

    #[test]
    fn unknown_round16_join_falls_back_non_native() {
        // Two-arm conditional join: taken arm stays `Some(0)` (default RNE), fallthrough arm
        // sets MODE bits 3:2 to RTZ (3), so the join block enters with `None` (Unknown).
        let pk_add = vop3p(0x00f, 0, vgpr(6), vgpr(3), 0, 0, 3);
        let words = [
            0xBF00_0000 | 0x06 << 16 | 128 << 8, // s_cmp_eq_u32 s0, 0
            0xBF80_0000 | 4 << 16 | 2,           // s_cbranch_scc0 +2 (skip RTZ setreg)
            S_SETREG_IMM32_MODE_R2,
            3,
            vop1(0x00a, 5, vgpr(1)),             // v_cvt_f16_f32 v5, v1
            vop2(0x32, 6, vgpr(5), 2),           // v_add_f16 v6, v5, v2
            pk_add[0],                           // v_pk_add_f16 v0, v6, v3
            pk_add[1],
        ];
        let sh = with_host_native16(true, || build_cs(&words));
        assert_eq!(sfi0_flags(&sh.dxil) & 0x4_0000, 0);
    }

    #[test]
    fn disabled_host_native16_emits_no_16bit_flag() {
        let words = [
            vop2(0x32, 5, vgpr(1), 2),
            vop1(0x00b, 0, vgpr(5)),
        ];
        let sh = with_host_native16(false, || build_cs(&words));
        assert_eq!(sfi0_flags(&sh.dxil) & 0x4_0000, 0);
    }

    #[test]
    fn explicit_shader_opt_127_disables_native_f16_even_when_host_native16_is_on() {
        let _one = super::super::super::host::GPU_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mask_127 = crate::emit::parse_shader_opt(Some("127"));
        assert_eq!(mask_127 & crate::emit::bitcode::opt::NATIVE_F16, 0);

        let mask_with_f16 = crate::emit::parse_shader_opt(Some("1151"));
        assert_eq!(
            mask_with_f16 & crate::emit::bitcode::opt::NATIVE_F16,
            crate::emit::bitcode::opt::NATIVE_F16
        );

        let words = [
            vop2(0x32, 5, vgpr(1), 2),
            vop1(0x00b, 0, vgpr(5)),
        ];
        let fallback_via_mask = with_host_native16(true, || {
            crate::emit::with_shader_opt(mask_127, || build_cs(&words))
        });
        let fallback_via_host = with_host_native16(false, || {
            crate::emit::with_shader_opt(mask_127, || build_cs(&words))
        });
        assert_eq!(sfi0_flags(&fallback_via_mask.dxil) & 0x4_0000, 0);
        assert_eq!(fallback_via_mask.dxil, fallback_via_host.dxil);

        let native = with_host_native16(true, || {
            crate::emit::with_shader_opt(mask_with_f16, || build_cs(&words))
        });
        assert_ne!(sfi0_flags(&native.dxil) & 0x4_0000, 0);
    }

    #[test]
    fn disabled_host_native16_fallback_runs_and_matches_expected() {
        let math_words = scalar_math_words();
        let math = with_host_native16(false, || build_cs(&math_words));
        assert_eq!(sfi0_flags(&math.dxil) & 0x4_0000, 0);
        run_fallback_cases(
            &math,
            &[[0x3c03, 0x4000, 0x3800, 0x4400]],
            |label, _, got| {
                let f = f32::from_bits(got);
                let want = (1.0f32 / (3.5f32 + 1.0f32 / 256.0f32)).sqrt();
                assert!(
                    (f - want).abs() < 2e-3,
                    "{label}: fallback scalar math chain gave {f}, want {want}"
                );
            },
        );

        let cvt_words = cvt_omod_clamp_words();
        let cvt = with_host_native16(false, || build_cs(&cvt_words));
        assert_eq!(sfi0_flags(&cvt.dxil) & 0x4_0000, 0);
        run_fallback_cases(
            &cvt,
            &[
                [0.25f32.to_bits(), 0, 0, 0],
                [0.75f32.to_bits(), 0, 0, 0],
                [(-0.5f32).to_bits(), 0, 0, 0],
            ],
            |label, idx, got| {
                let want = [0.5f32, 1.0f32, 0.0f32][idx].to_bits();
                assert_eq!(got, want, "{label}: fallback v_cvt_f16_f32 omod+clamp case {idx}");
            },
        );

        let max_z = with_host_native16(false, || build_cs(&vop3(0x139, 0, vgpr(1), vgpr(2), 0)));
        let min_z = with_host_native16(false, || build_cs(&vop3(0x13a, 0, vgpr(1), vgpr(2), 0)));
        assert_eq!(sfi0_flags(&max_z.dxil) & 0x4_0000, 0);
        assert_eq!(sfi0_flags(&min_z.dxil) & 0x4_0000, 0);
        run_fallback_cases(&max_z, &[[0x8000, 0x0000, 0, 0]], |label, _, got| {
            assert_eq!(got & 0xFFFF, 0x0000, "{label}: fallback max(-0.0h, +0.0h) must be +0.0h");
        });
        run_fallback_cases(&min_z, &[[0x8000, 0x0000, 0, 0]], |label, _, got| {
            assert_eq!(got & 0xFFFF, 0x8000, "{label}: fallback min(-0.0h, +0.0h) must be -0.0h");
        });

        let packed_words = packed_chain_words();
        let packed = with_host_native16(false, || build_cs(&packed_words));
        assert_eq!(sfi0_flags(&packed.dxil) & 0x4_0000, 0);
        run_fallback_cases(
            &packed,
            &[[1.0f32.to_bits(), 2.0f32.to_bits(), 0x4200_4000, 0x3c00_3800]],
            |label, _, got| {
                assert_eq!(got, 0x3c00_4480, "{label}: fallback packed f16 chain");
            },
        );

        let mix_words = fma_mix_cmp_cndmask_words();
        let mix = with_host_native16(false, || build_cs(&mix_words));
        assert_eq!(sfi0_flags(&mix.dxil) & 0x4_0000, 0);
        run_fallback_cases(
            &mix,
            &[[0x4000_3c00, 0x4200_4000, 0.5f32.to_bits(), 0]],
            |label, _, got| {
                assert_eq!(got, 0x4000_3c00, "{label}: fallback mix + cmp + mov + cndmask");
            },
        );
    }

    #[test]
    fn default_mode_narrowing_matches_exact_rne_across_halfways_denorms_overflow_and_nan() {
        let cases: &[(u32, u16)] = &[
            (0x3f7f_ffff, 0x3c00), // 1 - 2^-24 -> 1.0h (RTZ would give 0x3bff)
            (0x3f80_1000, 0x3c00), // 1 + 2^-11 (even tie -> 0x3c00)
            (0x3f80_3000, 0x3c02), // 1 + 3*2^-11 (odd tie -> 0x3c02)
            (0x3c00_3000, 0x2002), // odd tie -> 0x2002
            (0xbc00_3000, 0xa002), // negative odd tie -> 0xa002
            (0x3300_0000, 0x0000), // 2^-25 tie to even -> +0.0h
            (0x3300_0001, 0x0001), // > 2^-25 -> min subnormal
            (0x3380_0000, 0x0001), // 2^-24 -> 0x0001
            (0x33c0_0000, 0x0002), // 1.5*2^-24 odd tie -> 0x0002
            (0x387f_f000, 0x0400), // subnormal/normal boundary tie -> 0x0400
            (0x477f_f000, 0x7c00), // 65520.0 tie to +Inf (RTZ gives 0x7bff)
            (0x7fc0_2000, 0x7e01), // qNaN payload 1
            (0x7f80_2000, 0x7e01), // sNaN payload 1 -> quieted
            (0xffc0_4000, 0xfe02), // -qNaN payload 2
        ];
        let inputs: Vec<[u32; 4]> = cases.iter().map(|&(f, _)| [f, 0, 0, 0]).collect();

        // 1) v_cvt_f16_f32 in Default mode (`Some(0)`), with a downstream native `half` consumer.
        let cvt_words = [
            vop1(0x00a, 5, vgpr(1)),
            vop1(0x001, 0, vgpr(5)),
        ];
        let cvt_native = with_host_native16(true, || build_cs(&cvt_words));
        let cvt_fallback = with_host_native16(false, || build_cs(&cvt_words));
        run_cases(&cvt_native, &inputs, |label, idx, got| {
            assert_eq!(got & 0xFFFF, cases[idx].1 as u32, "{label}: v_cvt_f16_f32 case {idx}");
        });
        run_fallback_cases(&cvt_fallback, &inputs, |label, idx, got| {
            assert_eq!(got & 0xFFFF, cases[idx].1 as u32, "{label}: fallback v_cvt_f16_f32 case {idx}");
        });

        // 2) v_fma_mixlo_f16 + v_fma_mixhi_f16: `0.0h * 0.0h + f32` must narrow RNE in Default mode.
        let mut mix_inputs = Vec::with_capacity(cases.len());
        for &(f, _) in cases {
            mix_inputs.push([0, f, 0, 0]);
        }
        // v2 = f32 via opsel_hi = 0b011 (op0=f16 0.0h, op1=f16 0.0h, op2=f32) -> actually load v1 as op2, so swap v2.
        let mix_words = [
            vop3p(0x021, 5, vgpr(1), vgpr(1), vgpr(2), 0, 3)[0], // v5.lo = mixlo(0*0 + v2)
            vop3p(0x021, 5, vgpr(1), vgpr(1), vgpr(2), 0, 3)[1],
            vop3p(0x022, 5, vgpr(1), vgpr(1), vgpr(2), 0, 3)[0], // v5.hi = mixhi(0*0 + v2)
            vop3p(0x022, 5, vgpr(1), vgpr(1), vgpr(2), 0, 3)[1],
            // Consume v5.lo + 0.0h natively to activate NATIVE_16BIT on v5.
            vop3(0x132, 6, vgpr(5), vgpr(3), 0)[0],
            vop3(0x132, 6, vgpr(5), vgpr(3), 0)[1],
            vop1(0x001, 0, vgpr(5)),
        ];
        let mix_native = with_host_native16(true, || build_cs(&mix_words));
        assert_ne!(sfi0_flags(&mix_native.dxil) & 0x4_0000, 0);
        let mix_fallback = with_host_native16(false, || build_cs(&mix_words));
        let is_nan16 = |h: u32| (h & 0x7FFF) > 0x7C00;
        run_cases(&mix_native, &mix_inputs, |label, idx, got| {
            let want = cases[idx].1 as u32;
            let want_both = want | (want << 16);
            if (cases[idx].1 & 0x7FFF) > 0x7C00 {
                assert!(
                    is_nan16(got) && is_nan16(got >> 16),
                    "{label}: v_fma_mixlo/hi NaN case {idx} got {got:#010x}"
                );
            } else {
                assert_eq!(got, want_both, "{label}: v_fma_mixlo/hi case {idx}");
            }
        });
        run_fallback_cases(&mix_fallback, &mix_inputs, |label, idx, got| {
            let want = cases[idx].1 as u32;
            let want_both = want | (want << 16);
            if (cases[idx].1 & 0x7FFF) > 0x7C00 {
                assert!(
                    is_nan16(got) && is_nan16(got >> 16),
                    "{label}: fallback v_fma_mixlo/hi NaN case {idx} got {got:#010x}"
                );
            } else {
                assert_eq!(got, want_both, "{label}: fallback v_fma_mixlo/hi case {idx}");
            }
        });
    }

    #[test]
    fn omod_and_fma_and_edge_cases_match_fallback_exact() {
        // 1) v_add_f16 / v_mul_f16 with non-zero omod must avoid intermediate f16 overflow/underflow/double-rounding.
        let add_div2 = with_host_native16(true, || {
            let mut w = vop3_mod(0x132, 5, vgpr(1), vgpr(2), 0, 0, 0, 3, false).to_vec();
            w.extend_from_slice(&vop3(0x132, 0, vgpr(5), vgpr(3), 0)); // + 0.0h to exercise native cache path
            build_cs(&w)
        });
        assert_ne!(sfi0_flags(&add_div2.dxil) & 0x4_0000, 0);
        // 40000.0h (0x78e2) + 40000.0h div:2 = 40000.0h (0x78e2), NOT +Inf.
        run_cases(&add_div2, &[[0x78e2, 0x78e2, 0x0000, 0]], |label, _, got| {
            assert_eq!(got & 0xFFFF, 0x78e2, "{label}: v_add_f16 div:2 avoids overflow");
        });

        let mul_div2 = with_host_native16(true, || {
            let mut w = vop3_mod(0x135, 5, vgpr(1), vgpr(2), 0, 0, 0, 3, false).to_vec();
            w.extend_from_slice(&vop3(0x132, 0, vgpr(5), vgpr(3), 0));
            build_cs(&w)
        });
        assert_ne!(sfi0_flags(&mul_div2.dxil) & 0x4_0000, 0);
        run_cases(
            &mul_div2,
            &[
                [0x7bff, 0x4000, 0x0000, 0], // max_f16 * 2.0h / 2 = max_f16
                [0x040b, 0x3400, 0x0000, 0], // subnormal double-rounding guard -> 0x0081 (not 0x0082)
            ],
            |label, idx, got| {
                let want = [0x7bff, 0x0081][idx];
                assert_eq!(got & 0xFFFF, want, "{label}: v_mul_f16 div:2 case {idx}");
            },
        );

        let mul_x4 = with_host_native16(true, || {
            let mut w = vop3_mod(0x135, 5, vgpr(1), vgpr(2), 0, 0, 0, 2, false).to_vec();
            w.extend_from_slice(&vop3(0x132, 0, vgpr(5), vgpr(3), 0));
            build_cs(&w)
        });
        run_cases(&mul_x4, &[[0x0400, 0x1000, 0x0000, 0]], |label, _, got| {
            assert_eq!(got & 0xFFFF, 0x0002, "{label}: 2^-14 * 2^-11 * 4 avoids underflow");
        });

        // 2) v_fma_f16 & v_pk_fma_f16 must preserve exact intermediate product (overflow/cancellation/underflow).
        let fma_words = vop3(0x34b, 5, vgpr(1), vgpr(2), vgpr(3));
        let mut fma_native_w = fma_words.to_vec();
        fma_native_w.extend_from_slice(&vop3(0x132, 0, vgpr(5), vgpr(4), 0));
        let fma_sh = with_host_native16(true, || build_cs(&fma_native_w));
        assert_ne!(sfi0_flags(&fma_sh.dxil) & 0x4_0000, 0);
        run_cases(
            &fma_sh,
            &[
                [0x5c00, 0x5c00, 0xfbff, 0x0000], // 256 * 256 - 65504 = 32.0h (0x5000)
                [0x3c01, 0x3bfe, 0xbc00, 0x0000], // (1+2^-10)*(1-2^-10) - 1 = -2^-20 (0x8010)
                [0x0400, 0x1000, 0x0001, 0x0000], // 2^-25 + 2^-24 = 0x0002
            ],
            |label, idx, got| {
                let want = [0x5000, 0x8010, 0x0002][idx];
                assert_eq!(got & 0xFFFF, want, "{label}: v_fma_f16 exact product case {idx}");
            },
        );

        let pk_fma = [
            vop3p(0x00e, 5, vgpr(1), vgpr(2), vgpr(3), 0, 7)[0],
            vop3p(0x00e, 5, vgpr(1), vgpr(2), vgpr(3), 0, 7)[1],
            vop3p(0x00f, 0, vgpr(5), vgpr(4), 0, 0, 3)[0],
            vop3p(0x00f, 0, vgpr(5), vgpr(4), 0, 0, 3)[1],
        ];
        let pk_sh = with_host_native16(true, || build_cs(&pk_fma));
        assert_ne!(sfi0_flags(&pk_sh.dxil) & 0x4_0000, 0);
        run_cases(
            &pk_sh,
            &[[0x3c01_5c00, 0x3bfe_5c00, 0xbc00_fbff, 0]],
            |label, _, got| {
                assert_eq!(got, 0x8010_5000, "{label}: v_pk_fma_f16 exact product");
            },
        );

        // 3) v_max_f16 / v_min_f16 edge matrix vs fallback (+-0, +-subnormal, +-Inf, qNaN).
        let max_cases: &[[u32; 4]] = &[
            [0x8000, 0x0000, 0, 0],
            [0x0000, 0x8000, 0, 0],
            [0x8000, 0x8000, 0, 0],
            [0x0000, 0x0000, 0, 0],
            [0x0001, 0x8000, 0, 0],
            [0x8001, 0x0000, 0, 0],
            [0x03ff, 0x83ff, 0, 0],
            [0x7c00, 0xfc00, 0, 0],
            [0x7e01, 0x3c00, 0, 0],
            [0x3c00, 0x7e01, 0, 0],
        ];
        for (op, name) in [(0x139u16, "max"), (0x13a, "min")] {
            let nat = with_host_native16(true, || build_cs(&vop3(op, 0, vgpr(1), vgpr(2), 0)));
            let fbk = with_host_native16(false, || build_cs(&vop3(op, 0, vgpr(1), vgpr(2), 0)));
            assert_ne!(sfi0_flags(&nat.dxil) & 0x4_0000, 0);
            let mut want_rows = Vec::new();
            run_fallback_cases(&fbk, max_cases, |_, idx, got| {
                if want_rows.len() <= idx {
                    want_rows.push(got & 0xFFFF);
                }
            });
            run_cases(&nat, max_cases, |label, idx, got| {
                assert_eq!(
                    got & 0xFFFF,
                    want_rows[idx],
                    "{label}: v_{name}_f16 matrix case {idx} ({:#06x}, {:#06x})",
                    max_cases[idx][0],
                    max_cases[idx][1]
                );
            });
        }

        // 4) v_rndne_f16 (exact match) and inline f16 constant high half (always +0.0h on GFX10).
        let rndne = with_host_native16(true, || build_cs(&[vop1(0x05e, 0, vgpr(1))]));
        assert_ne!(sfi0_flags(&rndne.dxil) & 0x4_0000, 0);
        run_cases(
            &rndne,
            &[[0x3e00, 0, 0, 0], [0x4100, 0, 0, 0], [0xbe00, 0, 0, 0], [0xc100, 0, 0, 0]],
            |label, idx, got| {
                let want = [0x4000, 0x4000, 0xc000, 0xc000][idx];
                assert_eq!(got & 0xFFFF, want, "{label}: v_rndne_f16 case {idx}");
            },
        );

        // Inline constant 242 (1.0h): low half = 1.0h, high half (`opsel=1`) = +0.0h, negated high half = -0.0h.
        let inline_lo = with_host_native16(true, || {
            let mut w = vop3_opsel(0x132, 5, 242, vgpr(1), 0, 0, 0).to_vec();
            w.push(vop1(0x001, 0, vgpr(5)));
            build_cs(&w)
        });
        assert_ne!(sfi0_flags(&inline_lo.dxil) & 0x4_0000, 0);
        run_cases(&inline_lo, &[[0x0000, 0, 0, 0]], |label, _, got| {
            assert_eq!(got & 0xFFFF, 0x3c00, "{label}: inline f16 low half is 1.0h");
        });
        // A driver can legally fold non-precise `(+0.0) * y` to `+0.0`, losing the sign on
        // literal zero multiplication. Verify inline high-half `+0.0h` / `-0.0h` selection
        // with signed-zero-exact `v_max_f16` / `v_min_f16` (matching fallback) and inspect
        // the emitted native DXIL half constants (`Half(0)` vs `Half(32768)`).
        let inline_hi_max_w = vop3_opsel(0x139, 0, 242, vgpr(1), 0, 1, 0);
        let inline_hi_max_fb = with_host_native16(false, || build_cs(&inline_hi_max_w));
        let inline_hi_max_nat = with_host_native16(true, || build_cs(&inline_hi_max_w));
        let inline_hi_max_listing = crate::emit::shader::LISTING.with(|l| l.borrow().clone());
        assert_eq!(sfi0_flags(&inline_hi_max_fb.dxil) & 0x4_0000, 0);
        assert_ne!(sfi0_flags(&inline_hi_max_nat.dxil) & 0x4_0000, 0);
        assert!(inline_hi_max_listing.contains("Half(0)"), "{inline_hi_max_listing}");
        run_fallback_cases(&inline_hi_max_fb, &[[0x8000, 0, 0, 0]], |label, _, got| {
            assert_eq!(got & 0xFFFF, 0x0000, "{label}: fallback inline high half max(+0.0h, -0.0h)");
        });
        run_cases(&inline_hi_max_nat, &[[0x8000, 0, 0, 0]], |label, _, got| {
            assert_eq!(got & 0xFFFF, 0x0000, "{label}: native inline high half max(+0.0h, -0.0h)");
        });

        let inline_hi_min_w = vop3_opsel(0x13a, 0, 242, vgpr(1), 0, 1, 1);
        let inline_hi_min_fb = with_host_native16(false, || build_cs(&inline_hi_min_w));
        let inline_hi_min_nat = with_host_native16(true, || build_cs(&inline_hi_min_w));
        let inline_hi_min_listing = crate::emit::shader::LISTING.with(|l| l.borrow().clone());
        assert_eq!(sfi0_flags(&inline_hi_min_fb.dxil) & 0x4_0000, 0);
        assert_ne!(sfi0_flags(&inline_hi_min_nat.dxil) & 0x4_0000, 0);
        assert!(inline_hi_min_listing.contains("Half(32768)"), "{inline_hi_min_listing}");
        assert_ne!(inline_hi_min_nat.dxil, inline_hi_max_nat.dxil);
        run_fallback_cases(&inline_hi_min_fb, &[[0x0000, 0, 0, 0]], |label, _, got| {
            assert_eq!(got & 0xFFFF, 0x8000, "{label}: fallback inline high half min(-0.0h, +0.0h)");
        });
        run_cases(&inline_hi_min_nat, &[[0x0000, 0, 0, 0]], |label, _, got| {
            assert_eq!(got & 0xFFFF, 0x8000, "{label}: native inline high half min(-0.0h, +0.0h)");
        });
    }

    #[test]
    fn signed_zero_mul_uses_two_runtime_operands() {
        let mul = vop3(0x135, 0, vgpr(1), vgpr(2), 0);
        let cases = [
            [0x0000, 0x3c00, 0, 0],
            [0x0000, 0xbc00, 0, 0],
            [0x8000, 0x3c00, 0, 0],
            [0x8000, 0xbc00, 0, 0],
        ];
        let check = |label: &str, i: usize, got: u32| {
            let want = [0x0000, 0x8000, 0x8000, 0x0000][i];
            assert_eq!(got & 0xffff, want, "{label}: signed zero mul {i}");
        };
        let fallback = with_host_native16(false, || build_cs(&mul));
        let native = with_host_native16(true, || build_cs(&mul));
        assert_eq!(sfi0_flags(&fallback.dxil) & 0x4_0000, 0);
        assert_ne!(sfi0_flags(&native.dxil) & 0x4_0000, 0);
        run_fallback_cases(&fallback, &cases, check);
        run_cases(&native, &cases, check);
    }

    #[test]
    fn signed_zero_add_uses_two_runtime_operands() {
        let add = vop3(0x132, 0, vgpr(1), vgpr(2), 0);
        let cases = [[0x8000, 0, 0, 0], [0x8000, 0x8000, 0, 0], [0, 0x8000, 0, 0]];
        let check = |label: &str, i: usize, got: u32| {
            assert_eq!(got & 0xffff, [0, 0x8000, 0][i], "{label}: signed zero add {i}");
        };
        let fallback = with_host_native16(false, || build_cs(&add));
        let native = with_host_native16(true, || build_cs(&add));
        assert_eq!(sfi0_flags(&fallback.dxil) & 0x4_0000, 0);
        assert_ne!(sfi0_flags(&native.dxil) & 0x4_0000, 0);
        run_fallback_cases(&fallback, &cases, check);
        run_cases(&native, &cases, check);
    }

    #[test]
    fn signed_zero_inline_high_half_mul_preserves_ieee_sign() {
        // Non-precise `f32` fallback emits `legacyF16ToF32` into bare `fmul`, where
        // drivers like Mesa `lavapipe` legally fold literal-zero signs (`+0.0 * y -> +0.0`).
        // Native `half_mul` preserves IEEE-754 signed zeros and `0 * Inf` `NaN` explicitly,
        // so compile and check SFI0 flags on fallback and execute the native shaders.
        let cases = [
            [0xBC00, 0, 0, 0],
            [0x3C00, 0, 0, 0],
            [0x8000, 0, 0, 0],
            [0x0000, 0, 0, 0],
            [0xFC00, 0, 0, 0],
            [0x7E00, 0, 0, 0],
        ];

        let pos_mul = vop3_opsel(0x135, 0, 240, vgpr(1), 0, 1, 0);
        let check_pos = |label: &str, i: usize, got: u32| {
            let half = got & 0xFFFF;
            if i < 4 {
                assert_eq!(half, [0x8000, 0x0000, 0x8000, 0x0000][i], "{label}: pos zero mul {i}");
            } else {
                assert!((half & 0x7FFF) > 0x7C00, "{label}: expected NaN for case {i}, got 0x{half:04x}");
            }
        };
        let fallback_pos = with_host_native16(false, || build_cs(&pos_mul));
        let native_pos = with_host_native16(true, || build_cs(&pos_mul));
        assert_eq!(sfi0_flags(&fallback_pos.dxil) & 0x4_0000, 0);
        assert_ne!(sfi0_flags(&native_pos.dxil) & 0x4_0000, 0);
        run_cases(&native_pos, &cases, check_pos);

        let neg_mul = vop3_opsel(0x135, 0, 240, vgpr(1), 0, 1, 1);
        let check_neg = |label: &str, i: usize, got: u32| {
            let half = got & 0xFFFF;
            if i < 4 {
                assert_eq!(half, [0x0000, 0x8000, 0x0000, 0x8000][i], "{label}: neg zero mul {i}");
            } else {
                assert!((half & 0x7FFF) > 0x7C00, "{label}: expected NaN for case {i}, got 0x{half:04x}");
            }
        };
        let fallback_neg = with_host_native16(false, || build_cs(&neg_mul));
        let native_neg = with_host_native16(true, || build_cs(&neg_mul));
        assert_eq!(sfi0_flags(&fallback_neg.dxil) & 0x4_0000, 0);
        assert_ne!(sfi0_flags(&native_neg.dxil) & 0x4_0000, 0);
        run_cases(&native_neg, &cases, check_neg);

        let pk_mul = vop3p(0x010, 0, 240, vgpr(1), 0, 1, 2);
        let pk_cases = [[0x0000_BC00, 0, 0, 0], [0x0000_3C00, 0, 0, 0]];
        let check_pk = |label: &str, i: usize, got: u32| {
            assert_eq!(got, [0x0000_8000, 0x0000_0000][i], "{label}: packed zero mul {i}");
        };
        let fallback_pk = with_host_native16(false, || build_cs(&pk_mul));
        let native_pk = with_host_native16(true, || build_cs(&pk_mul));
        assert_eq!(sfi0_flags(&fallback_pk.dxil) & 0x4_0000, 0);
        assert_ne!(sfi0_flags(&native_pk.dxil) & 0x4_0000, 0);
        run_cases(&native_pk, &pk_cases, check_pk);
    }

    #[test]
    fn signed_zero_inline_high_half_add_preserves_ieee_sign() {
        // Non-precise `f32` fallback emits `legacyF16ToF32` into bare `fadd`, where
        // drivers like Mesa `lavapipe` legally fold literal-zero signs (`+0.0 + x -> x`).
        // Native `half_zero_sum` preserves IEEE-754 signed zeros explicitly, so compile
        // and check SFI0 flags on fallback and execute the native shaders.
        let zero_cases = [[0x8000, 0, 0, 0], [0x0000, 0, 0, 0]];

        let pos_add = vop3_opsel(0x132, 0, 240, vgpr(1), 0, 1, 0);
        let check_pos = |label: &str, i: usize, got: u32| {
            assert_eq!(got & 0xFFFF, 0x0000, "{label}: pos zero add {i}");
        };
        let fallback_pos = with_host_native16(false, || build_cs(&pos_add));
        let native_pos = with_host_native16(true, || build_cs(&pos_add));
        assert_eq!(sfi0_flags(&fallback_pos.dxil) & 0x4_0000, 0);
        assert_ne!(sfi0_flags(&native_pos.dxil) & 0x4_0000, 0);
        run_cases(&native_pos, &zero_cases, check_pos);

        let neg_add = vop3_opsel(0x132, 0, 240, vgpr(1), 0, 1, 1);
        let check_neg = |label: &str, i: usize, got: u32| {
            assert_eq!(got & 0xFFFF, [0x8000, 0x0000][i], "{label}: neg zero add {i}");
        };
        let fallback_neg = with_host_native16(false, || build_cs(&neg_add));
        let native_neg = with_host_native16(true, || build_cs(&neg_add));
        assert_eq!(sfi0_flags(&fallback_neg.dxil) & 0x4_0000, 0);
        assert_ne!(sfi0_flags(&native_neg.dxil) & 0x4_0000, 0);
        run_cases(&native_neg, &zero_cases, check_neg);

        let pk_add = vop3p(0x00f, 0, 240, vgpr(1), 0, 1, 2);
        let pk_cases = [[0x0000_8000, 0, 0, 0], [0x0000_0000, 0, 0, 0]];
        let check_pk = |label: &str, i: usize, got: u32| {
            assert_eq!(got & 0xFFFF, 0x0000, "{label}: packed pos zero add {i}");
        };
        let fallback_pk = with_host_native16(false, || build_cs(&pk_add));
        let native_pk = with_host_native16(true, || build_cs(&pk_add));
        assert_eq!(sfi0_flags(&fallback_pk.dxil) & 0x4_0000, 0);
        assert_ne!(sfi0_flags(&native_pk.dxil) & 0x4_0000, 0);
        run_cases(&native_pk, &pk_cases, check_pk);
    }

    /// Every native operation, over its modifiers, on values near its edges: the halves of
    /// `v1`, `v2` and `v3` and the f32 `v4`. A fused multiply-add must give the sum rounded
    /// once, which the f32 code does not always; anything else the bits of the f32 code.
    #[test]
    fn native_operations_give_exact_results_over_every_modifier() {
        let halves = super::super::super::fp16_probe::tests::records(4, 4096);
        let cases: Vec<[u32; 4]> = halves
            .chunks_exact(2)
            .map(|r| [1, 2, 3, 0].map(|k| if k == 0 { r[0][0] } else { r[0][k] | r[1][k] << 16 }))
            .collect();
        let [a, b, c] = [1, 2, 3].map(vgpr);
        // Source modifiers of a VOP3P operation: the low result's and the high one's signs.
        let signs = |[w0, w1]: [u32; 2], neg: u32, neg_hi: u32| [w0 | neg_hi << 8, w1 | neg << 29];
        let clamped = |[w0, w1]: [u32; 2]| [w0 | 1 << 15, w1];
        // [op_sel, abs, neg] of a VOP3 operation
        let vop3_all = |op, sel, abs, neg, clamp| {
            let [w0, w1] = vop3_mod(op, 0, a, b, c, abs, neg, 0, clamp);
            [w0 | u32::from(sel as u8) << 11, w1].to_vec()
        };
        struct Try {
            what: String,
            words: Vec<u32>,
            /// The result where it is a fused multiply-add: of `v1..v4`.
            exact: Option<Box<dyn Fn(&[u32; 4]) -> u32>>,
            /// The result bits looked at, and whether a zero's sign is left out.
            mask: u32,
            clamp: bool,
        }
        let pick = |x: u32, high: bool, abs: bool, neg: bool| {
            let h = (if high { x >> 16 } else { x }) as u16;
            let h = if abs { h & 0x7FFF } else { h };
            if neg { h ^ 0x8000 } else { h }
        };
        let saturated = |h: u16, clamp: bool| match h {
            h if !clamp => h,
            h if h & 0x8000 != 0 || super::super::super::fp16_probe::is_nan(h) => 0,
            h => h.min(0x3C00),
        };
        let fused = super::super::super::fp16_probe::fused;
        let mut tries = Vec::new();
        for (sel, abs, neg, clamp) in [(0, 0, 0, false), (5, 1, 6, false), (2, 6, 3, true), (7, 4, 5, false)] {
            for (op, name) in [
                (0x132, "add"),
                (0x133, "sub"),
                (0x134, "subrev"),
                (0x135, "mul"),
                (0x139, "max"),
                (0x13a, "min"),
                (0x351, "min3"),
                (0x354, "max3"),
                (0x34b, "fma"),
            ] {
                let three = op >= 0x300;
                let [sel, abs, neg] = [sel, abs, neg].map(|m: u8| if three { m } else { m & 3 });
                let mut words = vop3_all(op, sel, abs, neg, clamp);
                if !three {
                    words[1] &= !(0x1FF << 18);
                }
                let on = move |m: u8, k: u8| m >> k & 1 != 0;
                let exact = (op == 0x34b).then(|| -> Box<dyn Fn(&[u32; 4]) -> u32> {
                    Box::new(move |v| {
                        let [x, y, z] = [0, 1, 2].map(|k| pick(v[k as usize], on(sel, k), on(abs, k), on(neg, k)));
                        saturated(fused(x, y, z), clamp).into()
                    })
                });
                let what = format!("v_{name}_f16 sel {sel} abs {abs} neg {neg} clamp {clamp}");
                tries.push(Try { what, words, exact, mask: 0xFFFF, clamp });
            }
        }
        for (op, name) in [(0x05bu16, "floor"), (0x05c, "ceil"), (0x05d, "trunc"), (0x05e, "rndne")] {
            tries.push(Try {
                what: format!("v_{name}_f16"),
                words: vec![vop1(op, 0, a)],
                exact: None,
                mask: 0xFFFF,
                clamp: false,
            });
        }
        // v0 = v3; v0 = v1 * v2 + v0
        tries.push(Try {
            what: "v_fmac_f16".to_owned(),
            words: vec![vop1(0x001, 0, c), vop2(0x36, 0, a, 2)],
            exact: Some(Box::new(move |v| fused(v[0] as u16, v[1] as u16, v[2] as u16).into())),
            mask: 0xFFFF,
            clamp: false,
        });
        for (sel, sel_hi, neg, neg_hi, clamp) in [(0u8, 7u8, 0, 0, false), (5, 2, 3, 4, false), (7, 1, 6, 1, true)] {
            for (op, name) in [(0x00e, "fma"), (0x00f, "add"), (0x010, "mul"), (0x011, "min"), (0x012, "max")] {
                let three = op == 0x00e;
                let used = if three { 7 } else { 3 };
                let words = vop3p(op, 0, a, b, if three { c } else { 0 }, sel & used, sel_hi & used);
                let words = signs(words, neg & u32::from(used), neg_hi & u32::from(used));
                let words = if clamp { clamped(words) } else { words };
                let exact = three.then(|| -> Box<dyn Fn(&[u32; 4]) -> u32> {
                    Box::new(move |v| {
                        let half = |sel: u8, neg: u32| {
                            let [x, y, z] =
                                [0, 1, 2].map(|k| pick(v[k], sel >> k & 1 != 0, false, neg >> k & 1 != 0));
                            u32::from(saturated(fused(x, y, z), clamp))
                        };
                        half(sel, neg) | half(sel_hi, neg_hi) << 16
                    })
                });
                let what = format!("v_pk_{name}_f16 sel {sel}/{sel_hi} neg {neg}/{neg_hi} clamp {clamp}");
                tries.push(Try { what, words: words.to_vec(), exact, mask: !0, clamp });
            }
        }
        // Conversions of v4, plain and with modifiers; f32 sums of halves narrowed into each half.
        for (abs, neg, omod, clamp) in [(0, 0, 0, false), (1, 1, 0, false), (0, 1, 1, false), (0, 0, 3, true)] {
            tries.push(Try {
                what: format!("v_cvt_f16_f32 abs {abs} neg {neg} omod {omod} clamp {clamp}"),
                words: vop3_mod(0x18a, 0, vgpr(4), 0, 0, abs, neg, omod, clamp).to_vec(),
                exact: None,
                mask: 0xFFFF,
                clamp,
            });
        }
        let mix = [vop3p(0x021, 0, a, b, vgpr(4), 0, 3), vop3p(0x022, 0, b, c, a, 5, 7)].concat();
        tries.push(Try { what: "v_fma_mixlo/hi_f16".to_owned(), words: mix, exact: None, mask: !0, clamp: false });

        for t in tries {
            let native = with_host_native16(true, || build_cs(&t.words));
            assert_ne!(sfi0_flags(&native.dxil) & 0x4_0000, 0, "{} is not native", t.what);
            let wants: Vec<u32> = if let Some(exact) = &t.exact {
                cases.iter().map(exact).collect()
            } else {
                let fallback = with_host_native16(false, || build_cs(&t.words));
                let mut got = Vec::new();
                run_fallback_cases(&fallback, &cases, |label, _, x| {
                    if label == "hardware" {
                        got.push(x);
                    }
                });
                got
            };
            run_cases(&native, &cases, |label, i, got| {
                let Some(want) = wants.get(i).filter(|_| label == "hardware" || t.exact.is_some()) else { return };
                for half in 0..2 {
                    let [got, want] = [got, *want].map(|x| ((x & t.mask) >> (16 * half)) as u16);
                    let nan = super::super::super::fp16_probe::is_nan;
                    let same = got == want
                        || nan(got) && nan(want)
                        // (which zero a clamp gives is left open in 32 bits too)
                        || t.clamp && (got | want) & 0x7FFF == 0;
                    assert!(
                        same,
                        "{label}: {} half {half} gave {got:#06x}, not {want:#06x}, of {:08x?}",
                        t.what, cases[i]
                    );
                }
            });
        }
    }

    #[test]
    fn a_programs_own_value_for_a_nan_is_kept() {
        // v5 = half(v1); v5 = isnan(v1) ? 0 : v5; v0 = v5 + v2. The select has the shape of the
        // one that keeps a NaN's bits.
        let words = [
            vec![vop1(0x00a, 5, vgpr(1)), 0x3E << 25 | 0x08 << 17 | 1 << 9 | u32::from(vgpr(1))],
            vop3(0x101, 5, vgpr(5), 128, 0x6A).to_vec(),
            vec![vop2(0x32, 0, vgpr(5), 2)],
        ]
        .concat();
        let sh = with_host_native16(true, || build_cs(&words));
        assert_ne!(sfi0_flags(&sh.dxil) & 0x4_0000, 0);
        let cases = [[0x7FC0_2000, 0x3C00, 0, 0], [0x3F80_0000, 0x3C00, 0, 0], [0x7F80_0000, 0x3C00, 0, 0]];
        run_cases(&sh, &cases, |label, i, got| {
            assert_eq!(got & 0xFFFF, [0x3C00, 0x4000, 0x7C00][i], "{label}: case {i}");
        });
    }

    #[test]
    fn a_half_is_found_again_past_a_join_and_a_pack() {
        // v5 = v1 * v2, or v1 + v2 where s3 is 0; v6 = v5 in both halves; v0 = v6 * v3.
        let words = [
            vec![
                vop2(0x35, 5, vgpr(1), 2),
                0xBF00_0000 | 0x06 << 16 | 128 << 8 | 3, // s_cmp_eq_u32 s3, 0
                0xBF80_0000 | 4 << 16 | 1,               // s_cbranch_scc0 +1
                vop2(0x32, 5, vgpr(1), 2),
            ],
            vop3(0x311, 6, vgpr(5), vgpr(5), 0).to_vec(), // v_pack_b32_f16
            vop3p(0x010, 0, vgpr(6), vgpr(3), 0, 0, 3).to_vec(),
        ]
        .concat();
        let sh = with_host_native16(true, || build_cs(&words));
        let listing = crate::emit::shader::LISTING.with(|l| l.borrow().clone());
        let muls = listing.lines().filter(|l| l.contains("Bin(Mul,")).count();
        assert!(muls >= 2 && !listing.contains("[Int(131),"), "{listing}");
        // (2 * 3, then 2 + 3, times 0.5 and 2)
        let cases = [[0x4000, 0x4200, 0x4000_3800, 1], [0x4000, 0x4200, 0x4000_3800, 0]];
        run_cases(&sh, &cases, |label, i, got| {
            assert_eq!(got, [0x4A00_4200, 0x4900_4100][i], "{label}: case {i}");
        });
    }

    fn with_host_float_bits<R>(bits: u32, f: impl FnOnce() -> R) -> R {
        struct Reset(Option<u32>);
        impl Drop for Reset {
            fn drop(&mut self) {
                super::super::set_test_host_float_bits(self.0);
            }
        }
        let prev = super::super::set_test_host_float_bits(Some(bits));
        let _guard = Reset(prev);
        f()
    }

    #[test]
    fn const_zero_and_literal_zero_neg_preserve_sign_without_fsub() {
        let cases_neg_zero = [[0u32, 0, 0, 0]];
        let check_neg_f32 = |label: &str, _, got: u32| {
            assert_eq!(got, 0x8000_0000, "{label}: expected -0.0f (0x8000_0000)");
        };

        // 1) Operand::Const(128) (`0`) with `neg=1` in v_cvt_f32_f16 (0x18b).
        let const_zero_neg = vop3_mod(0x18b, 0, 128, 0, 0, 0, 1, 0, false);
        let sh_const = with_host_native16(true, || build_cs(&const_zero_neg));
        let list_const = crate::emit::shader::LISTING.with(|l| l.borrow().clone());
        assert!(
            !list_const.contains("Bin(Sub, Half("),
            "Operand::Const(128) with neg must not emit fsub half:\n{list_const}"
        );
        assert!(list_const.contains("Half(32768)"), "{list_const}");
        run_cases(&sh_const, &cases_neg_zero, check_neg_f32);

        // 2) Operand::Literal(0) with `neg=1` in v_cvt_f32_f16 (0x18b).
        let lit_w = vop3_mod(0x18b, 0, 255, 0, 0, 0, 1, 0, false);
        let lit_zero_neg = [lit_w[0], lit_w[1], 0];
        let sh_lit = with_host_native16(true, || build_cs(&lit_zero_neg));
        let list_lit = crate::emit::shader::LISTING.with(|l| l.borrow().clone());
        assert!(
            !list_lit.contains("Bin(Sub, Half("),
            "Operand::Literal(0) with neg must not emit fsub half:\n{list_lit}"
        );
        assert!(list_lit.contains("Half(32768)"), "{list_lit}");
        run_cases(&sh_lit, &cases_neg_zero, check_neg_f32);

        // 3) Operand::Const(128) with `neg=1` feeding v_add_f16 and v_mul_f16.
        let add_const_neg_zero = vop3_mod(0x132, 0, 128, vgpr(1), 0, 0, 1, 0, false);
        let sh_add_c = with_host_native16(true, || build_cs(&add_const_neg_zero));
        let list_add_c = crate::emit::shader::LISTING.with(|l| l.borrow().clone());
        assert!(
            !list_add_c.contains("Bin(Sub, Half("),
            "v_add_f16 with -Const(128) must not emit fsub half:\n{list_add_c}"
        );
        run_cases(
            &sh_add_c,
            &[[0x0000, 0, 0, 0], [0x8000, 0, 0, 0]],
            |label, i, got| {
                assert_eq!(got & 0xFFFF, [0x0000, 0x8000][i], "{label}: -0 + case {i}");
            },
        );

        let mul_const_neg_zero = vop3_mod(0x135, 0, 128, vgpr(1), 0, 0, 1, 0, false);
        let sh_mul_c = with_host_native16(true, || build_cs(&mul_const_neg_zero));
        let list_mul_c = crate::emit::shader::LISTING.with(|l| l.borrow().clone());
        assert!(
            !list_mul_c.contains("Bin(Sub, Half("),
            "v_mul_f16 with -Const(128) must not emit fsub half:\n{list_mul_c}"
        );
        run_cases(
            &sh_mul_c,
            &[[0x3C00, 0, 0, 0], [0xBC00, 0, 0, 0], [0x7C00, 0, 0, 0]],
            |label, i, got| {
                let h = got & 0xFFFF;
                if i < 2 {
                    assert_eq!(h, [0x8000, 0x0000][i], "{label}: -0 * case {i}");
                } else {
                    assert!((h & 0x7FFF) > 0x7C00, "{label}: -0 * +Inf must be NaN, got {h:#06x}");
                }
            },
        );

        // 4) Folded-to-zero operands (`v_xor_b32 v5, v1, v1` and `v_cvt_f16_f32 v5, 0`)
        //    with `neg=1` across v_cvt_f32_f16, v_add_f16, and v_mul_f16.
        let xor_cvt = [
            vop2(0x01d, 5, vgpr(1), 1),
            vop3_mod(0x18b, 0, vgpr(5), 0, 0, 0, 1, 0, false)[0],
            vop3_mod(0x18b, 0, vgpr(5), 0, 0, 0, 1, 0, false)[1],
        ];
        let sh_xor_cvt = with_host_native16(true, || build_cs(&xor_cvt));
        let list_xor_cvt = crate::emit::shader::LISTING.with(|l| l.borrow().clone());
        assert!(
            !list_xor_cvt.contains("Bin(Sub, Half("),
            "folded xor-zero with neg must not emit fsub half:\n{list_xor_cvt}"
        );
        assert!(list_xor_cvt.contains("Half(32768)"), "{list_xor_cvt}");
        run_cases(&sh_xor_cvt, &[[0x3C00, 0, 0, 0]], check_neg_f32);

        let cvt_cached_zero = [
            vop1(0x00a, 5, 128),
            vop3_mod(0x18b, 0, vgpr(5), 0, 0, 0, 1, 0, false)[0],
            vop3_mod(0x18b, 0, vgpr(5), 0, 0, 0, 1, 0, false)[1],
        ];
        let sh_cached_cvt = with_host_native16(true, || build_cs(&cvt_cached_zero));
        let list_cached_cvt = crate::emit::shader::LISTING.with(|l| l.borrow().clone());
        assert!(
            !list_cached_cvt.contains("Bin(Sub, Half("),
            "cached f16 zero with neg must not emit fsub half:\n{list_cached_cvt}"
        );
        assert!(
            list_cached_cvt.contains("Bin(Xor,") && list_cached_cvt.contains("Int(-32768)"),
            "{list_cached_cvt}"
        );
        run_cases(&sh_cached_cvt, &cases_neg_zero, check_neg_f32);

        let xor_add = [
            vop2(0x01d, 5, vgpr(1), 1),
            vop3_mod(0x132, 0, vgpr(5), vgpr(2), 0, 0, 1, 0, false)[0],
            vop3_mod(0x132, 0, vgpr(5), vgpr(2), 0, 0, 1, 0, false)[1],
        ];
        let sh_xor_add = with_host_native16(true, || build_cs(&xor_add));
        let list_xor_add = crate::emit::shader::LISTING.with(|l| l.borrow().clone());
        assert!(
            !list_xor_add.contains("Bin(Sub, Half("),
            "folded xor-zero add with neg must not emit fsub half:\n{list_xor_add}"
        );
        assert!(
            list_xor_add.contains("Select("),
            "folded xor-zero entering half_add must emit signed-zero select guard:\n{list_xor_add}"
        );
        run_cases(
            &sh_xor_add,
            &[[0x1234, 0x0000, 0, 0], [0x1234, 0x8000, 0, 0]],
            |label, i, got| {
                assert_eq!(got & 0xFFFF, [0x0000, 0x8000][i], "{label}: folded -0 + case {i}");
            },
        );

        let xor_mul = [
            vop2(0x01d, 5, vgpr(1), 1),
            vop3_mod(0x135, 0, vgpr(5), vgpr(2), 0, 0, 1, 0, false)[0],
            vop3_mod(0x135, 0, vgpr(5), vgpr(2), 0, 0, 1, 0, false)[1],
        ];
        let sh_xor_mul = with_host_native16(true, || build_cs(&xor_mul));
        let list_xor_mul = crate::emit::shader::LISTING.with(|l| l.borrow().clone());
        assert!(
            !list_xor_mul.contains("Bin(Sub, Half("),
            "folded xor-zero mul with neg must not emit fsub half:\n{list_xor_mul}"
        );
        assert!(
            !list_xor_mul.contains("Bin(Mul,"),
            "folded xor-zero mul must lower to signed-zero/NaN select guard, not bare fmul:\n{list_xor_mul}"
        );
        run_cases(
            &sh_xor_mul,
            &[[0x1234, 0x3C00, 0, 0], [0x1234, 0xBC00, 0, 0], [0x1234, 0x7C00, 0, 0]],
            |label, i, got| {
                let h = got & 0xFFFF;
                if i < 2 {
                    assert_eq!(h, [0x8000, 0x0000][i], "{label}: folded -0 * case {i}");
                } else {
                    assert!((h & 0x7FFF) > 0x7C00, "{label}: folded -0 * +Inf must be NaN, got {h:#06x}");
                }
            },
        );

        // 5) Runtime cached `Half` with `abs` and `neg` must use bitwise i16 ops, never fabs/fsub.
        let mut runtime_mods = vec![vop2(0x32, 5, vgpr(1), 2)];
        runtime_mods.extend_from_slice(&vop3_mod(0x18b, 0, vgpr(5), 0, 0, 1, 1, 0, false));
        let sh_rt = with_host_native16(true, || build_cs(&runtime_mods));
        let list_rt = crate::emit::shader::LISTING.with(|l| l.borrow().clone());
        assert!(
            !list_rt.contains("Bin(Sub, Half("),
            "runtime cached half neg must not emit fsub half:\n{list_rt}"
        );
        assert!(
            !list_rt.contains("dx.op.unary.f16\", [Int(6)"),
            "runtime cached half abs must use bitwise i16 And, not fabs:\n{list_rt}"
        );
        assert!(list_rt.contains("Bin(And,"), "{list_rt}");
        assert!(list_rt.contains("Bin(Xor,"), "{list_rt}");
        run_cases(
            &sh_rt,
            &[[0x0000, 0x0000, 0, 0], [0x8000, 0x8000, 0, 0], [0xBC00, 0x0000, 0, 0]],
            |label, i, got| {
                let want = [0x8000_0000u32, 0x8000_0000, (-1.0f32).to_bits()][i];
                assert_eq!(got, want, "{label}: runtime -|v1+v2| case {i}");
            },
        );
    }

    #[test]
    fn half_max_min_fast_path_respects_host_float_bit0_and_constants() {
        let dyn_max = vop3(0x139, 0, vgpr(1), vgpr(2), 0);
        let dyn_min = vop3(0x13a, 0, vgpr(1), vgpr(2), 0);
        let same_max = vop3(0x139, 0, vgpr(1), vgpr(1), 0);
        let const_nonzero_max = vop3(0x139, 0, 242, vgpr(1), 0);
        let const_zero_max = vop3_opsel(0x139, 0, 242, vgpr(1), 0, 1, 0);
        let const_neg_zero_min = vop3_opsel(0x13a, 0, 242, vgpr(1), 0, 1, 1);

        let has_signed_zero_fixup = |listing: &str| {
            listing.contains("Int(32767)") && listing.contains("Cmp(32,")
        };

        let mut slow_dyn_max_dxil = Vec::new();
        with_host_float_bits(0, || {
            with_host_native16(true, || {
                let sh_dyn = build_cs(&dyn_max);
                slow_dyn_max_dxil = sh_dyn.dxil.clone();
                let l_dyn = crate::emit::shader::LISTING.with(|l| l.borrow().clone());
                assert!(
                    has_signed_zero_fixup(&l_dyn),
                    "bit0=0 dynamic max must keep signed-zero select:\n{l_dyn}"
                );

                build_cs(&same_max);
                let l_same = crate::emit::shader::LISTING.with(|l| l.borrow().clone());
                assert!(
                    !has_signed_zero_fixup(&l_same),
                    "a == b must skip signed-zero select:\n{l_same}"
                );

                build_cs(&const_nonzero_max);
                let l_nz = crate::emit::shader::LISTING.with(|l| l.borrow().clone());
                assert!(
                    !has_signed_zero_fixup(&l_nz),
                    "nonzero const must skip signed-zero select:\n{l_nz}"
                );

                build_cs(&const_zero_max);
                let l_z = crate::emit::shader::LISTING.with(|l| l.borrow().clone());
                assert!(
                    has_signed_zero_fixup(&l_z),
                    "zero const with bit0=0 must keep signed-zero select:\n{l_z}"
                );

                build_cs(&const_neg_zero_min);
                let l_nz_min = crate::emit::shader::LISTING.with(|l| l.borrow().clone());
                assert!(
                    has_signed_zero_fixup(&l_nz_min),
                    "-0 const with bit0=0 must keep signed-zero select:\n{l_nz_min}"
                );
            });
        });

        with_host_float_bits(1, || {
            with_host_native16(true, || {
                let sh_fast_max = build_cs(&dyn_max);
                let l_fast_max = crate::emit::shader::LISTING.with(|l| l.borrow().clone());
                assert!(
                    !has_signed_zero_fixup(&l_fast_max),
                    "bit0=1 dynamic max must skip signed-zero select:\n{l_fast_max}"
                );
                assert!(l_fast_max.contains("Call(") && l_fast_max.contains("Int(35)"), "{l_fast_max}");
                assert_ne!(sh_fast_max.dxil, slow_dyn_max_dxil);

                build_cs(&dyn_min);
                let l_fast_min = crate::emit::shader::LISTING.with(|l| l.borrow().clone());
                assert!(
                    !has_signed_zero_fixup(&l_fast_min),
                    "bit0=1 dynamic min must skip signed-zero select:\n{l_fast_min}"
                );
                assert!(l_fast_min.contains("Call(") && l_fast_min.contains("Int(36)"), "{l_fast_min}");
            });
        });
    }

    #[test]
    fn folded_xor_zero_fma_uses_f32_fallback_for_every_operand() {
        // v_xor_b32 v5, v1, v1 folds to 0 after lowering, turning one operand of v_fma_f16 (0x34b)
        // into ±0.0h; guard_folded_half_zeros must rewrite it off dx.op.tertiary.f16 to guarded
        // mul+add (for zero a/b) or exact f32 product + fptrunc (for zero c) so 0*Inf stays NaN
        // and signed zeros / tiny negative products + +0 keep their sign.
        let xor_z = vop2(0x01d, 5, vgpr(1), 1);
        // 1) Operand a = -0.0h: (-0.0h) * v2 + v3
        let mut fma_a = vec![xor_z];
        fma_a.extend_from_slice(&vop3_mod(0x34b, 0, vgpr(5), vgpr(2), vgpr(3), 0, 1, 0, false));
        let sh_a = with_host_native16(true, || build_cs(&fma_a));
        let list_a = crate::emit::shader::LISTING.with(|l| l.borrow().clone());
        assert!(
            !list_a.contains("[Int(46),"),
            "folded zero in FMad operand a must not keep tertiary FMad:\n{list_a}"
        );
        run_cases(
            &sh_a,
            &[
                [0x1234, 0x7C00, 0x3C00, 0], // -0 * +Inf + 1 -> NaN
                [0x1234, 0x3C00, 0x8000, 0], // -0 * +1 + -0 -> -0
                [0x1234, 0xBC00, 0x8000, 0], // -0 * -1 + -0 -> +0
            ],
            |label, i, got| {
                let h = (got & 0xFFFF) as u16;
                if i == 0 {
                    assert!(super::super::super::fp16_probe::is_nan(h), "{label}: case 0 must be NaN, got {h:#06x}");
                } else {
                    assert_eq!(h, [0, 0x8000, 0x0000][i], "{label}: FMad folded a case {i}");
                }
            },
        );

        // 2) Operand b = -0.0h: v2 * (-0.0h) + v3
        let mut fma_b = vec![xor_z];
        fma_b.extend_from_slice(&vop3_mod(0x34b, 0, vgpr(2), vgpr(5), vgpr(3), 0, 2, 0, false));
        let sh_b = with_host_native16(true, || build_cs(&fma_b));
        let list_b = crate::emit::shader::LISTING.with(|l| l.borrow().clone());
        assert!(
            !list_b.contains("[Int(46),"),
            "folded zero in FMad operand b must not keep tertiary FMad:\n{list_b}"
        );
        run_cases(
            &sh_b,
            &[
                [0x1234, 0x7C00, 0x3C00, 0], // +Inf * -0 + 1 -> NaN
                [0x1234, 0x3C00, 0x8000, 0], // +1 * -0 + -0 -> -0
            ],
            |label, i, got| {
                let h = (got & 0xFFFF) as u16;
                if i == 0 {
                    assert!(super::super::super::fp16_probe::is_nan(h), "{label}: case 0 must be NaN, got {h:#06x}");
                } else {
                    assert_eq!(h, 0x8000, "{label}: FMad folded b case {i}");
                }
            },
        );

        // 3) Operand c = +0.0h: v2 * v3 + (+0.0h), including tiny negative product -2^-14 * 2^-14 = -2^-28 -> -0.0h.
        let mut fma_c = vec![xor_z];
        fma_c.extend_from_slice(&vop3_mod(0x34b, 0, vgpr(2), vgpr(3), vgpr(5), 0, 0, 0, false));
        let sh_c = with_host_native16(true, || build_cs(&fma_c));
        let list_c = crate::emit::shader::LISTING.with(|l| l.borrow().clone());
        assert!(
            !list_c.contains("[Int(46),"),
            "folded zero in FMad operand c must not keep tertiary FMad:\n{list_c}"
        );
        run_cases(
            &sh_c,
            &[
                [0x1234, 0x8400, 0x0400, 0], // -2^-14 * 2^-14 + +0 -> -0.0h (not +0.0h)
                [0x1234, 0x8000, 0x3C00, 0], // -0 * +1 + +0 -> +0.0h
            ],
            |label, i, got| {
                let h = (got & 0xFFFF) as u16;
                assert_eq!(h, [0x8000, 0x0000][i], "{label}: FMad folded c case {i}");
            },
        );
    }

    #[test]
    fn loaded_nan_keeps_payload_through_neg_abs_and_widen() {
        // v_cvt_f16_f32 with neg / abs on a loaded f32 NaN (0x7FC0_2000) must keep the NaN
        // guard so it matches the integer lowering bit-for-bit, and a following v_cvt_f32_f16
        // must preserve the loaded payload bits through legacyF16ToF32.
        let cvt_neg = vop3_mod(0x18a, 0, vgpr(1), 0, 0, 0, 1, 0, false);
        let sh_neg = with_host_native16(true, || build_cs(&cvt_neg));
        let list_neg = crate::emit::shader::LISTING.with(|l| l.borrow().clone());
        assert!(list_neg.contains("Select("), "neg of loaded NaN must keep NaN guard:\n{list_neg}");
        let sh_neg_ref = with_host_native16(false, || build_cs(&cvt_neg));
        let mut neg_ref = Vec::new();
        run_cases(&sh_neg_ref, &[[0x7FC0_2000, 0, 0, 0]], |_, _, got| neg_ref.push(got & 0xFFFF));
        let mut neg_nat = Vec::new();
        run_cases(&sh_neg, &[[0x7FC0_2000, 0, 0, 0]], |_, _, got| neg_nat.push(got & 0xFFFF));
        assert_eq!(neg_nat, neg_ref, "neg loaded NaN must match integer lowering bit-for-bit");

        let cvt_abs = vop3_mod(0x18a, 0, vgpr(1), 0, 0, 1, 0, 0, false);
        let sh_abs = with_host_native16(true, || build_cs(&cvt_abs));
        let list_abs = crate::emit::shader::LISTING.with(|l| l.borrow().clone());
        assert!(list_abs.contains("Select("), "abs of loaded NaN must keep NaN guard:\n{list_abs}");
        let sh_abs_ref = with_host_native16(false, || build_cs(&cvt_abs));
        let mut abs_ref = Vec::new();
        run_cases(&sh_abs_ref, &[[0xFFC0_2000, 0, 0, 0]], |_, _, got| abs_ref.push(got & 0xFFFF));
        let mut abs_nat = Vec::new();
        run_cases(&sh_abs, &[[0xFFC0_2000, 0, 0, 0]], |_, _, got| abs_nat.push(got & 0xFFFF));
        assert_eq!(abs_nat, abs_ref, "abs loaded NaN must match integer lowering bit-for-bit");

        let cvt_and_widen = [vop1(0x00a, 5, vgpr(1)), vop1(0x00b, 0, vgpr(5))];
        let sh_wide = with_host_native16(true, || build_cs(&cvt_and_widen));
        let list_wide = crate::emit::shader::LISTING.with(|l| l.borrow().clone());
        assert!(
            list_wide.contains("[Int(131),"),
            "widening a guarded narrowing must keep legacyF16ToF32 (op 131) so payload bits survive:\n{list_wide}"
        );
        let sh_wide_ref = with_host_native16(false, || build_cs(&cvt_and_widen));
        let mut wide_ref = Vec::new();
        run_cases(&sh_wide_ref, &[[0x7FC0_2000, 0, 0, 0], [0x3F80_0000, 0, 0, 0]], |_, _, got| {
            wide_ref.push(got);
        });
        let mut wide_nat = Vec::new();
        run_cases(&sh_wide, &[[0x7FC0_2000, 0, 0, 0], [0x3F80_0000, 0, 0, 0]], |label, i, got| {
            if i == 1 {
                assert_eq!(got, 0x3F80_0000, "{label}: narrow+widen of 1.0f");
            }
            wide_nat.push(got);
        });
        assert_eq!(wide_nat, wide_ref, "narrow+widen must match integer lowering bit-for-bit");

        // Join case: both sides narrow a loaded f32, then after the join v_add_f16 reads the
        // joined half (keep_nan_payload = false) BEFORE v_cvt_f32_f16 widens it (keep = true).
        // The half_phis cache must separate the two keys so legacyF16ToF32 (op 131) survives.
        let join_words = [
            vop1(0x00a, 5, vgpr(1)),                 // v5 = f16(v1)
            0xBF00_0000 | 0x06 << 16 | 128 << 8 | 3, // s_cmp_eq_u32 s3, 0
            0xBF80_0000 | 4 << 16 | 1,               // s_cbranch_scc0 +1
            vop1(0x00a, 5, vgpr(2)),                 // v5 = f16(v2)
            vop2(0x32, 6, vgpr(5), 2),               // v6 = v5 + v2 (caches keep=false phi)
            vop1(0x00b, 0, vgpr(5)),                 // v0 = f32(v5) (must keep keep=true -> op 131)
            vop2(0x03, 0, vgpr(0), 6),               // use v6 so v_add_f16 stays live
        ];
        let _sh_join = with_host_native16(true, || build_cs(&join_words));
        let list_join = crate::emit::shader::LISTING.with(|l| l.borrow().clone());
        assert!(
            list_join.contains("[Int(131),"),
            "half_phis must separate keep_nan_payload so widening after half arithmetic keeps op 131:\n{list_join}"
        );
    }

    #[test]
    fn late_constant_fptrunc_folds_with_rne_model() {
        // v_xor_b32 v5, v1, v1 (= 0); v_add_nc_u32 v5, 0x3F80_1000, v5; v_cvt_f16_f32 v0, v5.
        // The input is non-constant at lowering (so native fptrunc runs), then folds to the
        // halfway tie 0x3F80_1000 in opt.rs; FpTrunc must fold via f16_bits_rne_model (0x3C00).
        let words = [
            vop2(0x01d, 5, vgpr(1), 1),
            vop2(0x025, 5, 255, 5),
            0x3F80_1000,
            vop1(0x00a, 0, vgpr(5)),
        ];
        let sh = with_host_native16(true, || build_cs(&words));
        let listing = crate::emit::shader::LISTING.with(|l| l.borrow().clone());
        assert!(
            !listing.contains("Cast(FpTrunc,"),
            "late-constant fptrunc must fold in opt.rs instead of leaving FpTrunc on a constant:\n{listing}"
        );
        run_cases(&sh, &[[0x1234_5678, 0, 0, 0]], |label, _, got| {
            assert_eq!(got & 0xFFFF, 0x3C00, "{label}: tie-to-even 0x3F80_1000 must fold to 0x3C00");
        });
    }
}
