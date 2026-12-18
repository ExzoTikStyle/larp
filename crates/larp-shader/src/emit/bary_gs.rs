//! The geometry shader that gives a pixel program translated without barycentrics
//! (`lower::set_emulate_barycentrics`: a GTX 10 series card) what it reads in their place
//! when the title draws it after a vertex shader of its own: the corner weights
//! (`lower::EMULATED_BARYCENTRICS`, column c 1 at corner c and 0 at the others) and
//! corners 0, 1 and 2 of constant inputs (`lower::EMULATED_CORNER`), each written to all
//! three vertices so it reaches every pixel as it is. Each triangle comes in and goes out
//! as it is, its vertices in their order, as `lower::barycentric` orders the corners.
//!
//! Its outputs are the pixel program's inputs, register for register, each taken from
//! the vertex shader's output of the same semantic; its inputs are the vertex shader's
//! outputs.

use super::bitcode::{Attr, V};
use super::container::SigElement;
use super::shader::{Geometry, Shader};
use crate::ShaderError;
use crate::dxbc::{Container, FourCC, u32_at};

/// The scalars a geometry shader may emit per invocation (vertices times output components).
const MAX_SCALARS: u32 = 1024;

/// Where an output's columns come from.
#[derive(Clone, Copy)]
enum Src {
    /// The vertex shader's output `id` from column `col` on, at each vertex.
    Pass {
        id: usize,
        col: u8,
    },
    /// Corner `k` of the vertex shader's output `id` from column `col` on, at every vertex.
    Corner {
        k: usize,
        id: usize,
        col: u8,
    },
    /// Column c is 1 at vertex c.
    Weights,
    /// The triangle's number.
    Primitive,
    Zero,
}

/// The geometry shader (a DXIL container) between the translated vertex shader `vs` and
/// pixel shader `ps` (both as [`super::HostShader::dxil`]), for a pixel shader that reads
/// emulated barycentrics. An error where the two do not link through it.
pub fn barycentric_gs(vs: &[u8], ps: &[u8]) -> Result<Vec<u8>, ShaderError> {
    let unsupported = |what| ShaderError::Unsupported { offset: 0, what };
    let sig = |dxil: &[u8], fourcc| -> Result<Vec<SigElement>, ShaderError> {
        let c = Container::parse(dxil)?;
        match c.part(fourcc) {
            Some(part) => super::signature(part.data),
            None => Ok(Vec::new()),
        }
    };
    let mut inputs = sig(vs, FourCC::OSG1)?;
    let ps_inputs = sig(ps, FourCC::ISG1)?;
    let interps = Container::parse(ps)?
        .part(FourCC::PSV0)
        .map(|p| psv_input_interps(p.data))
        .unwrap_or_default();
    if inputs.iter().any(|e| e.row.is_none()) {
        return Err(unsupported("a vertex shader output without a register"));
    }
    for e in &mut inputs {
        // Interpolation as `emit_program` declares a vertex shader's outputs; a geometry
        // shader's inputs carry the same modes (as `rect::build`).
        e.interp = match (e.kind, e.comp) {
            (3, _) => 4,
            (0 | 6 | 7, 9) => 2,
            (0, _) => 1,
            _ => 0,
        };
        e.usage = (1 << e.cols) - 1;
    }
    // One mode a row (DXIL's packing rule; a geometry shader's inputs are not interpolated):
    // constant in a row with an integer (whose only valid mode it is), else the row's first.
    for k in 0..inputs.len() {
        let row = inputs[k].row;
        let mode = if inputs
            .iter()
            .any(|o| o.row == row && o.kind == 0 && o.comp != 9)
        {
            1
        } else {
            inputs
                .iter()
                .find(|o| o.row == row)
                .map_or(inputs[k].interp, |o| o.interp)
        };
        if inputs[k].kind == 0 {
            inputs[k].interp = mode;
        }
    }
    let Some(position) = inputs.iter().position(|e| e.kind == 3) else {
        return Err(unsupported("a vertex shader without a position"));
    };

    // The vertex shader's output holding column `col` of semantic `of`.
    let find = |of: &SigElement, col: u8| {
        inputs.iter().enumerate().find_map(|(id, o)| {
            let same = if of.kind == 0 {
                o.kind == 0 && o.name == of.name && o.index == of.index
            } else {
                o.kind == of.kind && o.index == of.index
            };
            (same && col >= o.col && col < o.col + o.cols).then(|| (id, col - o.col))
        })
    };
    let mut outputs: Vec<(SigElement, Src)> = Vec::new();
    let mut described: Vec<bool> = Vec::new();
    for pi in ps_inputs.iter().filter(|e| e.row.is_some()) {
        let mode = interps
            .iter()
            .find(|&&(r, c, k, _)| Some(r) == pi.row && c == pi.col && k == pi.kind)
            .map(|&(_, _, _, m)| m);
        let corner = (pi.kind == 0)
            .then(|| pi.name.strip_prefix(super::lower::EMULATED_CORNER))
            .flatten()
            .and_then(|rest| {
                let (k, name) = rest.split_once('_')?;
                let k: usize = k.parse().ok().filter(|k| (0..=2).contains(k))?;
                Some((
                    k,
                    SigElement {
                        name: name.into(),
                        ..pi.clone()
                    },
                ))
            });
        let (src, interp) = if pi.kind == 0 && pi.name == super::lower::EMULATED_BARYCENTRICS {
            (Src::Weights, mode.unwrap_or(pi.interp.max(2)))
        } else if let Some((k, of)) = corner {
            let src = find(&of, of.col).map_or(Src::Zero, |(id, col)| Src::Corner { k, id, col });
            (src, 1)
        } else if pi.kind == 10 {
            (Src::Primitive, 1)
        } else if matches!(pi.kind, 0 | 3 | 4 | 5 | 6 | 7) {
            let src = find(pi, pi.col).map_or(Src::Zero, |(id, col)| Src::Pass { id, col });
            let fallback = if pi.kind == 3 { 4 } else { pi.interp };
            (src, mode.unwrap_or(fallback))
        } else {
            continue;
        };
        outputs.push((
            SigElement {
                interp,
                usage: (1 << pi.cols) - 1,
                ..pi.clone()
            },
            src,
        ));
        described.push(mode.is_some());
    }
    // Elements packed in one row share its interpolation: one the pixel program's PSV does
    // not describe takes that of one it does.
    for k in 0..outputs.len() {
        if described[k] {
            continue;
        }
        let (row, kind) = (outputs[k].0.row, outputs[k].0.kind);
        if let Some(mode) = (0..outputs.len())
            .find(|&j| described[j] && outputs[j].0.row == row && outputs[j].0.kind == kind)
            .map(|j| outputs[j].0.interp)
        {
            outputs[k].0.interp = mode;
        }
    }
    // The rasterizer needs the position whether or not the pixel program reads it.
    if !outputs.iter().any(|(e, _)| e.kind == 3) {
        let row = outputs
            .iter()
            .filter_map(|(e, _)| e.row)
            .map(|r| r + 1)
            .max()
            .unwrap_or(0);
        let e = SigElement {
            row: Some(row),
            col: 0,
            ..inputs[position].clone()
        };
        outputs.push((
            e,
            Src::Pass {
                id: position,
                col: 0,
            },
        ));
    }
    let scalars: u32 = outputs.iter().map(|(e, _)| u32::from(e.cols)).sum();
    if scalars * 3 > MAX_SCALARS {
        return Err(unsupported(
            "more pixel inputs than a geometry shader emits for a triangle",
        ));
    }

    let mut s = Shader::new(false);
    s.geometry = Some(Geometry { max_vertices: 3 });
    s.inputs = inputs;
    s.outputs = outputs.iter().map(|(e, _)| e.clone()).collect();
    let b = s.entry;
    let primitive = outputs
        .iter()
        .any(|(_, src)| matches!(src, Src::Primitive))
        .then(|| s.op(b, "primitiveID.i32", Attr::ReadNone, s.t.i32, 108, &[]));
    let stream = s.m.i8(0);
    for vertex in 0..3u32 {
        for (out, (e, src)) in outputs.iter().enumerate() {
            let float = e.comp == 9;
            for c in 0..e.cols {
                let value = match *src {
                    Src::Pass { id, col } => column(&mut s, id, col + c, vertex, float),
                    Src::Corner { k, id, col } => column(&mut s, id, col + c, k as u32, float),
                    Src::Weights => s.m.f32(if u32::from(c) == vertex {
                        1f32.to_bits()
                    } else {
                        0
                    }),
                    Src::Primitive => primitive.unwrap_or_else(|| s.m.i32(0)),
                    Src::Zero => {
                        if float {
                            s.m.f32(0)
                        } else {
                            s.m.i32(0)
                        }
                    }
                };
                let name = if float {
                    "storeOutput.f32"
                } else {
                    "storeOutput.i32"
                };
                let args = [s.m.i32(out as u32), s.m.i32(0), s.m.i8(c), value];
                s.op(b, name, Attr::NoUnwind, s.t.void, 5, &args);
            }
        }
        s.op(b, "emitStream", Attr::NoUnwind, s.t.void, 97, &[stream]);
    }
    s.op(b, "cutStream", Attr::NoUnwind, s.t.void, 98, &[stream]);
    s.m.terminate(b, super::bitcode::Term::Ret);
    Ok(s.finish())
}

/// Column `col` of the vertex shader's output `id` at `vertex`, as the output's type
/// (`float`): a column past the element's reads zero.
fn column(s: &mut Shader, id: usize, col: u8, vertex: u32, float: bool) -> V {
    let e = &s.inputs[id];
    if col >= e.cols {
        return if float { s.m.f32(0) } else { s.m.i32(0) };
    }
    let input_float = e.comp == 9;
    let (name, ty) = if input_float {
        ("loadInput.f32", s.t.f32)
    } else {
        ("loadInput.i32", s.t.i32)
    };
    let args = [s.m.i32(id as u32), s.m.i32(0), s.m.i8(col), s.m.i32(vertex)];
    let entry = s.entry;
    let v = s.op(entry, name, Attr::ReadNone, ty, 4, &args);
    match (input_float, float) {
        (true, false) => s.m.cast(entry, super::bitcode::Cast::Bitcast, v, s.t.i32),
        (false, true) => s.m.cast(entry, super::bitcode::Cast::Bitcast, v, s.t.f32),
        _ => v,
    }
}

/// Whether the translated pixel shader `ps` reads emulated barycentrics or corners (inputs
/// of ours a title vertex shader does not write; [`barycentric_gs`] does).
pub fn reads_emulated_barycentrics(ps: &[u8]) -> bool {
    let Ok(c) = Container::parse(ps) else {
        return false;
    };
    let Some(Ok(inputs)) = c.part(FourCC::ISG1).map(|p| super::signature(p.data)) else {
        return false;
    };
    inputs.iter().any(|e| {
        e.kind == 0
            && (e.name == super::lower::EMULATED_BARYCENTRICS
                || e.name.starts_with(super::lower::EMULATED_CORNER))
    })
}

/// Reads `(row, col, kind, interp)` tuples for `PSV0` input signature elements.
fn psv_input_interps(psv: &[u8]) -> Vec<(u32, u8, u8, u8)> {
    let Ok(info_size) = u32_at(psv, 0).map(|n| n as usize) else {
        return Vec::new();
    };
    if info_size < 32 || psv.len() < 4 + info_size {
        return Vec::new();
    }
    let input_count = usize::from(psv[4 + 28]);
    let mut at = 4 + info_size;
    let Ok(binding_count) = u32_at(psv, at).map(|n| n as usize) else {
        return Vec::new();
    };
    at += 4;
    if binding_count > 0 {
        let Ok(entry_size) = u32_at(psv, at).map(|n| n as usize) else {
            return Vec::new();
        };
        at += 4;
        at = match binding_count
            .checked_mul(entry_size)
            .and_then(|n| at.checked_add(n))
        {
            Some(next) if next <= psv.len() => next,
            _ => return Vec::new(),
        };
    }
    let Ok(string_bytes) = u32_at(psv, at).map(|n| n as usize) else {
        return Vec::new();
    };
    at += 4;
    if at + string_bytes > psv.len() {
        return Vec::new();
    }
    at += string_bytes;
    let Ok(indices_count) = u32_at(psv, at).map(|n| n as usize) else {
        return Vec::new();
    };
    at += 4;
    if at + indices_count * 4 > psv.len() {
        return Vec::new();
    }
    at += indices_count * 4;
    if at + 4 > psv.len() {
        return Vec::new();
    }
    let Ok(elem_size) = u32_at(psv, at).map(|n| n as usize) else {
        return Vec::new();
    };
    at += 4;
    if elem_size < 14 {
        return Vec::new();
    }
    let mut out = Vec::new();
    for k in 0..input_count {
        let Some(e) = psv.get(at + k * elem_size..at + (k + 1) * elem_size) else {
            break;
        };
        let alloc = e[10];
        if alloc & 0x40 == 0 {
            continue;
        }
        let row = u32::from(e[9]);
        let col = (alloc >> 4) & 3;
        let kind = e[11];
        let interp = e[13];
        out.push((row, col, kind, interp));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::super::bitcode::{Attr, Bin, Term};
    use super::super::container::SigElement;
    use super::super::shader::Shader;
    use super::{barycentric_gs, reads_emulated_barycentrics};
    use crate::dxbc::{Container, FourCC};

    fn element(name: &str, kind: u8, interp: u8, row: u32, cols: u8) -> SigElement {
        SigElement {
            name: name.into(),
            index: 0,
            kind,
            comp: 9,
            interp,
            row: Some(row),
            col: 0,
            cols,
            usage: (1 << cols) - 1,
            half: false,
        }
    }

    /// A title-like vertex shader: a position and `TEXCOORD0`, no inputs of ours.
    fn vertex() -> Vec<u8> {
        let mut s = Shader::new(false);
        s.outputs = vec![
            element("SV_Position", 3, 4, 0, 4),
            element("TEXCOORD", 0, 2, 1, 4),
        ];
        let b = s.entry;
        for out in 0..2u32 {
            for c in 0..4u8 {
                let args = [
                    s.m.i32(out),
                    s.m.i32(0),
                    s.m.i8(c),
                    s.m.f32(0.5f32.to_bits()),
                ];
                s.op(b, "storeOutput.f32", Attr::NoUnwind, s.t.void, 5, &args);
            }
        }
        s.m.terminate(b, Term::Ret);
        s.finish()
    }

    /// A pixel shader that reads column 0 of each of `inputs` and writes their sum.
    fn pixel(inputs: Vec<SigElement>) -> Vec<u8> {
        let mut s = Shader::new(true);
        s.outputs = vec![SigElement {
            interp: 0,
            ..element("SV_Target", 16, 0, 0, 4)
        }];
        let count = inputs.len();
        s.inputs = inputs;
        let b = s.entry;
        let mut sum = s.m.f32(0);
        for id in 0..count {
            let args = [
                s.m.i32(id as u32),
                s.m.i32(0),
                s.m.i8(0),
                s.m.undef(s.t.i32),
            ];
            let v = s.op(b, "loadInput.f32", Attr::ReadNone, s.t.f32, 4, &args);
            sum = s.m.bin(b, Bin::Add, sum, v);
        }
        for c in 0..4u8 {
            let args = [s.m.i32(0), s.m.i32(0), s.m.i8(c), sum];
            s.op(b, "storeOutput.f32", Attr::NoUnwind, s.t.void, 5, &args);
        }
        s.m.terminate(b, Term::Ret);
        s.finish()
    }

    /// What a pixel shader translated with emulated barycentrics reads: the weights and
    /// corners 0, 1 and 2 of a constant input.
    fn emulated_inputs() -> Vec<SigElement> {
        vec![
            element("SV_Position", 3, 4, 0, 4),
            element("TEXCOORD", 0, 1, 1, 4),
            element(super::super::lower::EMULATED_BARYCENTRICS, 0, 2, 2, 3),
            element(
                &format!("{}0_TEXCOORD", super::super::lower::EMULATED_CORNER),
                0,
                1,
                3,
                4,
            ),
            element(
                &format!("{}1_TEXCOORD", super::super::lower::EMULATED_CORNER),
                0,
                1,
                4,
                4,
            ),
            element(
                &format!("{}2_TEXCOORD", super::super::lower::EMULATED_CORNER),
                0,
                1,
                5,
                4,
            ),
        ]
    }

    fn signature(dxil: &[u8], part: FourCC) -> Vec<SigElement> {
        let c = Container::parse(dxil).expect("container");
        super::super::signature(c.part(part).expect("signature part").data).expect("signature")
    }

    /// Validates with `dxil.dll` where there is one (`LARP_DXIL` names it: then it must load).
    fn validate(dxil: &[u8]) {
        let path = super::super::validator::Validator::default_path();
        let loaded = super::super::validator::Validator::load(path.as_deref());
        if std::env::var_os("LARP_DXIL").is_some() {
            assert!(
                loaded.is_ok(),
                "LARP_DXIL names a validator that does not load"
            );
        }
        if let Ok(mut v) = loaded {
            let mut copy = dxil.to_vec();
            v.validate(&mut copy).expect("DXIL validation failed");
        }
    }

    #[test]
    fn a_pixel_shader_reading_emulated_barycentrics_is_recognised() {
        assert!(reads_emulated_barycentrics(&pixel(emulated_inputs())));
        let plain = vec![
            element("SV_Position", 3, 4, 0, 4),
            element("TEXCOORD", 0, 2, 1, 4),
        ];
        assert!(!reads_emulated_barycentrics(&pixel(plain)));
    }

    #[test]
    fn the_geometry_stage_writes_every_pixel_input_and_reads_the_vertex_outputs() {
        let (vs, ps) = (vertex(), pixel(emulated_inputs()));
        let gs = barycentric_gs(&vs, &ps).expect("geometry stage");
        validate(&gs);
        let outputs = signature(&gs, FourCC::OSG1);
        for wanted in signature(&ps, FourCC::ISG1) {
            assert!(
                outputs.iter().any(|o| o.name == wanted.name
                    && o.kind == wanted.kind
                    && o.row == wanted.row
                    && o.cols == wanted.cols),
                "no output for the pixel input {} (row {:?})",
                wanted.name,
                wanted.row
            );
        }
        let inputs = signature(&gs, FourCC::ISG1);
        assert_eq!(inputs.len(), 2, "the vertex shader's two outputs come in");
        assert!(inputs.iter().any(|e| e.kind == 3));
    }

    #[test]
    fn a_vertex_shader_without_a_position_is_refused() {
        let mut s = Shader::new(false);
        s.outputs = vec![element("TEXCOORD", 0, 2, 0, 4)];
        let b = s.entry;
        for c in 0..4u8 {
            let args = [s.m.i32(0), s.m.i32(0), s.m.i8(c), s.m.f32(0)];
            s.op(b, "storeOutput.f32", Attr::NoUnwind, s.t.void, 5, &args);
        }
        s.m.terminate(b, Term::Ret);
        assert!(barycentric_gs(&s.finish(), &pixel(emulated_inputs())).is_err());
    }

    /// A vertex output packed at a later column than the pixel input of the same semantic
    /// starts at: no column of it matches, and looking does not compute the column's offset
    /// in the output (`u8` subtraction, an overflow panic where overflow is checked).
    #[test]
    fn a_pixel_input_below_the_vertex_outputs_column_is_not_matched() {
        let mut s = Shader::new(false);
        s.outputs = vec![
            element("SV_Position", 3, 4, 0, 4),
            SigElement {
                col: 2,
                ..element("TEXCOORD", 0, 2, 1, 2)
            },
        ];
        let b = s.entry;
        for (out, cols) in [(0u32, 4u8), (1, 2)] {
            for c in 0..cols {
                let args = [
                    s.m.i32(out),
                    s.m.i32(0),
                    s.m.i8(c),
                    s.m.f32(0.5f32.to_bits()),
                ];
                s.op(b, "storeOutput.f32", Attr::NoUnwind, s.t.void, 5, &args);
            }
        }
        s.m.terminate(b, Term::Ret);
        let ps = pixel(vec![
            element("SV_Position", 3, 4, 0, 4),
            element("TEXCOORD", 0, 2, 1, 2),
        ]);
        let gs = barycentric_gs(&s.finish(), &ps).expect("geometry stage");
        validate(&gs);
    }

    /// A pixel program that reads one input both interpolated and per vertex, drawn with its
    /// barycentrics read natively (`attributeAtVertex`, where the device has them) and as
    /// emulated (the geometry stage of [`barycentric_gs`]), each read back and checked against
    /// the values the triangle's vertices hold.
    #[cfg(windows)]
    mod gpu {
        use windows::Win32::Graphics::Direct3D::*;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::*;
        use windows::Win32::Graphics::Dxgi::*;
        use windows::core::{Interface, PCSTR};

        use super::super::super::bitcode::{Attr, Term};
        use super::super::super::container::SigElement;
        use super::super::super::host::{GPU_TEST_LOCK, Host};
        use super::super::super::shader::Shader;
        use super::super::super::{HostShader, lower, validator};
        use super::super::barycentric_gs;
        use crate::native::{HwStage, NativeProgram, PsInput, StageIo, Usage};
        use crate::{io, ir, resource, structure};

        const S_ENDPGM: u32 = 0xBF81_0000;

        /// VINTRP `op vdst, vsrc, attr<attr>.<chan>` (`vsrc` the parameter for
        /// `v_interp_mov_f32`: 0 P10, 1 P20, 2 P0).
        const fn vintrp(op: u32, vdst: u32, vsrc: u32, attr: u32, chan: u32) -> u32 {
            0x32 << 26 | vdst << 18 | op << 16 | attr << 10 | chan << 8 | vsrc
        }

        /// The values of the triangle's vertices 0, 1 and 2 (the first, the provoking one):
        /// channel x is interpolated, y read at P10 and P20, z at P0; all distinct and nonzero.
        const VALUES: [[f32; 4]; 3] = [
            [1.0, 10.0, 100.0, 1000.0],
            [2.0, 13.0, 200.0, 2000.0],
            [4.0, 17.0, 300.0, 3000.0],
        ];

        /// What the program writes for [`VALUES`] at the centre of the one-pixel target, which
        /// the triangle covers with weights 1/2, 1/4, 1/4: x interpolated, P1 - P0 and
        /// P2 - P0 of y, and z at the provoking vertex.
        fn expected() -> [f32; 4] {
            let [v0, v1, v2] = VALUES;
            let x = 0.5 * v0[0] + 0.25 * v1[0] + 0.25 * v2[0];
            [x, v1[1] - v0[1], v2[1] - v0[1], v0[2]]
        }

        fn element(name: &str, kind: u8, comp: u8, interp: u8, row: u32) -> SigElement {
            SigElement {
                name: name.into(),
                index: 0,
                kind,
                comp,
                interp,
                row: Some(row),
                col: 0,
                cols: 4,
                usage: 15,
                half: false,
            }
        }

        /// The console pixel program, translated with barycentrics emulated or not, its
        /// attribute declared of component type `comp` (9 float, 5 uint):
        ///
        /// ```text
        /// v_interp_p1_f32  v2, v0, attr0.x
        /// v_interp_p2_f32  v2, v1, attr0.x
        /// v_interp_mov_f32 v3, p10, attr0.y
        /// v_interp_mov_f32 v4, p20, attr0.y
        /// v_interp_mov_f32 v5, p0, attr0.z
        /// exp mrt0 v2, v3, v4, v5 done vm
        /// ```
        fn pixel(comp: u8, emulated: bool) -> HostShader {
            let words = [
                vintrp(0, 2, 0, 0, 0),
                vintrp(1, 2, 1, 0, 0),
                vintrp(2, 3, 0, 0, 1),
                vintrp(2, 4, 1, 0, 1),
                vintrp(2, 5, 2, 0, 2),
                0xF800_180F,
                0x0504_0302,
                S_ENDPGM,
            ];
            let native = NativeProgram {
                stage: HwStage::Ps,
                wave64: false,
                vgprs: 8,
                layout: Vec::new(),
                used: Vec::new(),
                io: StageIo::Ps {
                    inputs: vec![PsInput {
                        usage: Usage::Generic,
                        row: 1,
                        mask: 0xF,
                        attr: 0,
                        flat: false,
                        fp16: false,
                        pack2: false,
                        row2: 0,
                    }],
                    // The perspective centre's i and j in v0 and v1.
                    input_addr: 1 << 1,
                    db_shader_control: 0,
                    cb_shader_mask: 0xf,
                    patches: Vec::new(),
                },
                code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
            };
            let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
            let st = structure::structure(&p).expect("structure");
            let res = resource::track(&p, &native.layout, native.stage, Some(&st))
                .expect("resource::track");
            let stage_io = io::raise(&p, &native).expect("io::raise");
            let inputs = vec![
                SigElement {
                    usage: 0,
                    ..element("SV_Position", 3, 9, 4, 0)
                },
                SigElement {
                    usage: 0,
                    ..element("TEXCOORD", 0, comp, 2, 1)
                },
            ];
            let target = SigElement {
                interp: 0,
                ..element("SV_Target", 16, 9, 0, 0)
            };
            lower::TEST_EMULATE_BARYCENTRICS.set(Some(emulated));
            let lowered = lower::lower(&lower::Parts {
                native: &native,
                p: &p,
                st: &st,
                io: &stage_io,
                res: &res,
                inputs,
                outputs: vec![target],
                prims: Vec::new(),
                mesh_stride: 0,
            });
            lower::TEST_EMULATE_BARYCENTRICS.set(None);
            let l = lowered.expect("lower");
            validate(&l.dxil);
            HostShader {
                stage: HwStage::Ps,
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
            }
        }

        /// A vertex shader passing its position (row 0) and value (row 1, component type
        /// `comp`) through.
        fn vertex(comp: u8) -> HostShader {
            let mut s = Shader::new(false);
            s.inputs = vec![
                element("POSITION", 0, 9, 0, 0),
                element("VALUE", 0, comp, 0, 1),
            ];
            s.outputs = vec![
                element("SV_Position", 3, 9, 4, 0),
                element("TEXCOORD", 0, comp, 0, 1),
            ];
            let b = s.entry;
            for id in 0..2u32 {
                let (suffix, ty) = if id == 1 && comp != 9 {
                    (".i32", s.t.i32)
                } else {
                    (".f32", s.t.f32)
                };
                for c in 0..4u8 {
                    let args = [s.m.i32(id), s.m.i32(0), s.m.i8(c), s.m.undef(s.t.i32)];
                    let v = s.op(
                        b,
                        &format!("loadInput{suffix}"),
                        Attr::ReadNone,
                        ty,
                        4,
                        &args,
                    );
                    let args = [s.m.i32(id), s.m.i32(0), s.m.i8(c), v];
                    s.op(
                        b,
                        &format!("storeOutput{suffix}"),
                        Attr::NoUnwind,
                        s.t.void,
                        5,
                        &args,
                    );
                }
            }
            s.m.terminate(b, Term::Ret);
            let dxil = s.finish();
            validate(&dxil);
            HostShader {
                stage: HwStage::Vs,
                dxil,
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
            }
        }

        fn validate(dxil: &[u8]) {
            if let Ok(mut v) =
                validator::Validator::load(validator::Validator::default_path().as_deref())
            {
                let mut copy = dxil.to_vec();
                v.validate(&mut copy).expect("DXIL validation failed");
            }
        }

        fn err(e: windows::core::Error) -> String {
            e.message().to_string()
        }

        /// The hardware adapter (not the software one) or WARP, of shader model 6.6.
        fn device(warp: bool) -> Result<Host, String> {
            // SAFETY: plain D3D12/DXGI calls with valid out pointers.
            unsafe {
                let factory: IDXGIFactory4 =
                    CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).map_err(err)?;
                let mut device: Option<ID3D12Device> = None;
                if warp {
                    let adapter: IDXGIAdapter = factory.EnumWarpAdapter().map_err(err)?;
                    D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device)
                        .map_err(err)?;
                } else {
                    D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device).map_err(err)?;
                    if let Some(made) = &device
                        && let Ok(adapter) =
                            factory.EnumAdapterByLuid::<IDXGIAdapter1>(made.GetAdapterLuid())
                        && let Ok(desc) = adapter.GetDesc1()
                        && (desc.Flags & 2 != 0
                            || (desc.VendorId == 0x1414 && desc.DeviceId == 0x8c))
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

        /// Whether `host` reads barycentrics natively (`D3D12_OPTIONS3`).
        fn has_barycentrics(host: &Host) -> bool {
            let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS3::default();
            // SAFETY: a valid out pointer of the size given.
            let asked = unsafe {
                host.device.CheckFeatureSupport(
                    D3D12_FEATURE_D3D12_OPTIONS3,
                    (&raw mut options).cast(),
                    size_of_val(&options) as u32,
                )
            };
            asked.is_ok() && options.BarycentricsSupported.as_bool()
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

        /// Draws the triangle holding [`VALUES`] (as `comp` says: floats, or their bits as
        /// unsigned integers) over a one-pixel target with `vs`, `gs` if any and `ps`; the
        /// target's four channels.
        fn draw(
            host: &Host,
            vs: &HostShader,
            gs: Option<&[u8]>,
            ps: &HostShader,
        ) -> Result<[f32; 4], String> {
            let device = &host.device;
            let root = host.root_signature(vs, ps)?;
            let names = [c"POSITION", c"VALUE"];
            let layout: Vec<D3D12_INPUT_ELEMENT_DESC> = names
                .iter()
                .enumerate()
                .map(|(k, n)| D3D12_INPUT_ELEMENT_DESC {
                    SemanticName: PCSTR(n.as_ptr().cast()),
                    SemanticIndex: 0,
                    Format: if k == 1 {
                        value_format(vs)
                    } else {
                        DXGI_FORMAT_R32G32B32A32_FLOAT
                    },
                    InputSlot: 0,
                    AlignedByteOffset: D3D12_APPEND_ALIGNED_ELEMENT,
                    InputSlotClass: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
                    InstanceDataStepRate: 0,
                })
                .collect();
            let bytecode = |b: &[u8]| D3D12_SHADER_BYTECODE {
                pShaderBytecode: b.as_ptr().cast(),
                BytecodeLength: b.len(),
            };
            let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                // SAFETY: a borrowed pointer the descriptor never releases.
                pRootSignature: unsafe { std::mem::transmute_copy(&root) },
                VS: bytecode(&vs.dxil),
                GS: gs.map(bytecode).unwrap_or_default(),
                PS: bytecode(&ps.dxil),
                SampleMask: u32::MAX,
                RasterizerState: D3D12_RASTERIZER_DESC {
                    FillMode: D3D12_FILL_MODE_SOLID,
                    CullMode: D3D12_CULL_MODE_NONE,
                    DepthClipEnable: true.into(),
                    ..Default::default()
                },
                InputLayout: D3D12_INPUT_LAYOUT_DESC {
                    pInputElementDescs: layout.as_ptr(),
                    NumElements: 2,
                },
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                NumRenderTargets: 1,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                ..Default::default()
            };
            desc.RTVFormats[0] = DXGI_FORMAT_R32G32B32A32_FLOAT;
            desc.BlendState.RenderTarget[0].RenderTargetWriteMask =
                D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8;
            // SAFETY: D3D12 calls on live objects with valid descriptions; the list's
            // resources outlive its execution (waited for below).
            unsafe {
                let pso: ID3D12PipelineState =
                    device.CreateGraphicsPipelineState(&desc).map_err(err)?;
                let queue: ID3D12CommandQueue = device
                    .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                        Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                        ..Default::default()
                    })
                    .map_err(err)?;
                let alloc: ID3D12CommandAllocator = device
                    .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                    .map_err(err)?;
                let list: ID3D12GraphicsCommandList = device
                    .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, &pso)
                    .map_err(err)?;
                // The vertices: a position, then the value (as floats, or their bits).
                let mut words = Vec::new();
                for (pos, v) in [[-1.0f32, -1.0], [3.0, -1.0], [-1.0, 3.0]]
                    .iter()
                    .zip(VALUES)
                {
                    words.extend([pos[0], pos[1], 0.5, 1.0].map(f32::to_bits));
                    words.extend(v.map(f32::to_bits));
                }
                let vb = buffer(
                    device,
                    256,
                    D3D12_HEAP_TYPE_UPLOAD,
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                );
                let mut p = std::ptr::null_mut();
                vb.Map(0, None, Some(&mut p)).map_err(err)?;
                std::ptr::copy_nonoverlapping(words.as_ptr(), p.cast::<u32>(), words.len());
                vb.Unmap(0, None);
                let target_desc = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    Width: 1,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    Format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                    SampleDesc: DXGI_SAMPLE_DESC {
                        Count: 1,
                        Quality: 0,
                    },
                    Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                    ..Default::default()
                };
                let mut target: Option<ID3D12Resource> = None;
                device
                    .CreateCommittedResource(
                        &D3D12_HEAP_PROPERTIES {
                            Type: D3D12_HEAP_TYPE_DEFAULT,
                            ..Default::default()
                        },
                        D3D12_HEAP_FLAG_NONE,
                        &target_desc,
                        D3D12_RESOURCE_STATE_RENDER_TARGET,
                        None,
                        &mut target,
                    )
                    .map_err(err)?;
                let target = target.ok_or("no target")?;
                let rtvs: ID3D12DescriptorHeap = device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                        NumDescriptors: 1,
                        ..Default::default()
                    })
                    .map_err(err)?;
                let rtv = rtvs.GetCPUDescriptorHandleForHeapStart();
                device.CreateRenderTargetView(&target, None, rtv);
                let back = buffer(
                    device,
                    256,
                    D3D12_HEAP_TYPE_READBACK,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                );
                list.SetGraphicsRootSignature(&root);
                list.OMSetRenderTargets(1, Some(&rtv), false, None);
                list.ClearRenderTargetView(rtv, &[0.0; 4], None);
                list.RSSetViewports(&[D3D12_VIEWPORT {
                    Width: 1.0,
                    Height: 1.0,
                    MaxDepth: 1.0,
                    ..Default::default()
                }]);
                list.RSSetScissorRects(&[windows::Win32::Foundation::RECT {
                    left: 0,
                    top: 0,
                    right: 1,
                    bottom: 1,
                }]);
                list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                list.IASetVertexBuffers(
                    0,
                    Some(&[D3D12_VERTEX_BUFFER_VIEW {
                        BufferLocation: vb.GetGPUVirtualAddress(),
                        SizeInBytes: 4 * words.len() as u32,
                        StrideInBytes: 32,
                    }]),
                );
                list.DrawInstanced(3, 1, 0, 0);
                list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
                    Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                    Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                    Anonymous: D3D12_RESOURCE_BARRIER_0 {
                        Transition: std::mem::ManuallyDrop::new(
                            D3D12_RESOURCE_TRANSITION_BARRIER {
                                pResource: std::mem::transmute_copy(&target),
                                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                StateBefore: D3D12_RESOURCE_STATE_RENDER_TARGET,
                                StateAfter: D3D12_RESOURCE_STATE_COPY_SOURCE,
                            },
                        ),
                    },
                }]);
                let dst = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&back),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                            Offset: 0,
                            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                Format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                                Width: 1,
                                Height: 1,
                                Depth: 1,
                                RowPitch: 256,
                            },
                        },
                    },
                };
                let src = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&target),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        SubresourceIndex: 0,
                    },
                };
                list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
                list.Close().map_err(err)?;
                queue.ExecuteCommandLists(&[Some(list.cast().map_err(err)?)]);
                let fence: ID3D12Fence =
                    device.CreateFence(0, D3D12_FENCE_FLAG_NONE).map_err(err)?;
                queue.Signal(&fence, 1).map_err(err)?;
                let start = std::time::Instant::now();
                while fence.GetCompletedValue() < 1 {
                    if let Err(e) = device.GetDeviceRemovedReason() {
                        return Err(format!("device removed: {e}"));
                    }
                    if start.elapsed().as_secs() > 60 {
                        return Err("the draw did not complete".to_owned());
                    }
                    std::thread::yield_now();
                }
                let mut p = std::ptr::null_mut();
                back.Map(0, None, Some(&mut p)).map_err(err)?;
                let out = std::ptr::read(p.cast::<[f32; 4]>());
                back.Unmap(0, None);
                Ok(out)
            }
        }

        /// The vertex buffer format of `vs`'s value (row 1 of its inputs).
        fn value_format(vs: &HostShader) -> DXGI_FORMAT {
            let c = crate::dxbc::Container::parse(&vs.dxil).expect("container");
            let sig = super::super::super::signature(
                c.part(crate::dxbc::FourCC::ISG1).expect("ISG1").data,
            )
            .expect("signature");
            match sig.iter().find(|e| e.row == Some(1)).map(|e| e.comp) {
                Some(9) => DXGI_FORMAT_R32G32B32A32_FLOAT,
                _ => DXGI_FORMAT_R32G32B32A32_UINT,
            }
        }

        fn close(got: [f32; 4], want: [f32; 4]) -> bool {
            // The interpolated channel within rounding; the per-vertex ones exactly.
            (got[0] - want[0]).abs() <= 1e-4 * want[0].abs() && got[1..] == want[1..]
        }

        /// The values an input reads interpolated, at P10 and P20 and at the provoking vertex
        /// are the same with barycentrics emulated (through the geometry stage) as read
        /// natively, and as the vertices hold, for float and integer inputs: every corner of
        /// the emulation is a copy of ours, none depends on the provoking-vertex convention,
        /// and none reads as zero.
        #[test]
        fn emulated_barycentrics_read_what_native_ones_do() {
            if larp_core::agility::tests_lack_shader_model_6_6() {
                return;
            }
            let _one = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            let want = expected();
            let mut ran = 0;
            for (label, warp) in [("hardware", false), ("warp", true)] {
                let host = match device(warp) {
                    Ok(host) => host,
                    Err(e) => {
                        eprintln!("no SM 6.6 {label} device ({e}); skipped");
                        continue;
                    }
                };
                for comp in [9u8, 5] {
                    let vs = vertex(comp);
                    let ps = pixel(comp, true);
                    let gs = barycentric_gs(&vs.dxil, &ps.dxil).expect("geometry stage");
                    validate(&gs);
                    let got = draw(&host, &vs, Some(&gs), &ps)
                        .unwrap_or_else(|e| panic!("{label}, emulated: {e}"));
                    assert!(
                        close(got, want),
                        "{label}, component type {comp}, emulated: {got:?}, want {want:?}"
                    );
                    if has_barycentrics(&host) {
                        let ps = pixel(comp, false);
                        let native = draw(&host, &vs, None, &ps)
                            .unwrap_or_else(|e| panic!("{label}, native: {e}"));
                        assert!(
                            close(native, want),
                            "{label}, component type {comp}, native: {native:?}, want {want:?}"
                        );
                        assert!(
                            close(got, native),
                            "{label}, component type {comp}: emulated {got:?}, native {native:?}"
                        );
                    } else {
                        eprintln!("{label}: no native barycentrics; the native draw skipped");
                    }
                }
                ran += 1;
            }
            assert!(ran > 0, "no SM 6.6 device");
        }
    }
}
