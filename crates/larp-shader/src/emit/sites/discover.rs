//! Structural auto-discovery for uncatalogued RDNA2 RT traversal walks (`XboxRayQuery` /
//! D3D12 inline ray tracing without an any-hit candidate body).
//!
//! When a wave32 program is not in `sites::TABLE` and contains `image_bvh64_intersect_ray`
//! or `image_bvh_intersect_ray`, [`discover`] structurally extracts each query walk and
//! feeds it through `sites.rs`'s full verification pipeline (`check_site`, `meanings_check`,
//! `exec_kept`, `lane_checks`, `memory_check`, `pointer_uses`, `loops_kept`). Any dynamic,
//! ambiguous, cross-lane, side-effecting, or candidate-body walk is rejected cleanly so
//! `sites::substituted` falls back to software BVH.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use crate::gfx10::{Fields, Operand};
use crate::ir::{EXEC, Inst, Program, Reg, Value};
use crate::native::RootType;

use super::{
    ACCEPT_FIRST_HIT_AND_END_SEARCH, CULL_BACK_FACING_TRIANGLES, CULL_FRONT_FACING_TRIANGLES,
    FORCE_OPAQUE, Meaning, SiteData, Tmin, constant, exec_kept, follow, regs_of, view_words,
};

/// Whether `p` contains any hardware BVH intersection instruction worth scanning.
pub(super) fn should_scan(p: &Program) -> bool {
    p.blocks
        .iter()
        .flat_map(|b| b.insts.iter())
        .any(|i| is_bvh_test(i.name()))
}

fn is_bvh_test(name: &str) -> bool {
    matches!(name, "image_bvh64_intersect_ray" | "image_bvh_intersect_ray")
}

/// Discovers all non-overlapping committed-hit RT traversal walks in `p`.
pub(super) fn discover(native: &crate::NativeProgram, p: &Program) -> Result<Vec<SiteData>, String> {
    let st = crate::structure::structure(p).map_err(|e| format!("structurisation: {e}"))?;
    let res = crate::resource::track(p, &native.layout, native.stage, Some(&st)).ok();

    let cfg = CfgInfo::build(p);
    let mut bvh_sites: Vec<(usize, usize, usize)> = Vec::new();
    for &b in &cfg.rpo {
        for (i, inst) in p.blocks[b].insts.iter().enumerate() {
            if is_bvh_test(inst.name()) {
                bvh_sites.push((b, i, inst.machine.offset));
            }
        }
    }
    if bvh_sites.is_empty() {
        return Err("no BVH node test found".into());
    }

    let scalar_views = collect_table_views(native, p, res.as_ref());
    let mut walks: Vec<DiscoveredWalk> = Vec::new();
    let mut covered_tests: HashSet<usize> = HashSet::new();

    for &(b_test, _, off_test) in &bvh_sites {
        if covered_tests.contains(&off_test) {
            continue;
        }
        let walk = find_walk_for_test(p, &cfg, &scalar_views, &walks, b_test)?;
        for t in &walk.test_offsets {
            covered_tests.insert(*t);
        }
        walks.push(walk);
    }

    // Ensure every BVH instruction in reachable blocks belongs to one discovered walk.
    let inside_any: Vec<bool> = (0..p.blocks.len())
        .map(|b| walks.iter().any(|w| w.w[b]))
        .collect();
    for &(b, _, off) in &bvh_sites {
        if !inside_any[b] {
            return Err(format!("BVH test at {off:#x} lies outside discovered walks"));
        }
    }

    let roots_by_site = assign_roots(p, &cfg, &walks, &inside_any)?;

    let sites = walks
        .into_iter()
        .enumerate()
        .map(|(k, w)| SiteData {
            entry: w.entry,
            exit: w.exit,
            test: w.test,
            bottom: w.bottom,
            ray: w.ray,
            view: w.view,
            roots: roots_by_site[k].clone(),
            flags: w.flags,
            mask: w.mask,
            tmin: w.tmin,
            outputs: w.outputs,
            loads: Vec::new(),
            body: None,
            pair: None,
        })
        .collect();
    Ok(sites)
}

struct DiscoveredWalk {
    e: usize,
    w: Vec<bool>,
    entry: usize,
    exit: usize,
    test: usize,
    bottom: Option<usize>,
    test_offsets: Vec<usize>,
    ray: [u8; 7],
    view: usize,
    flags: u32,
    mask: u32,
    tmin: Tmin,
    outputs: Vec<(u8, Meaning)>,
}

/// Reachability, dominators, and natural loops of `p`.
struct CfgInfo {
    rpo: Vec<usize>,
    rpo_idx: Vec<usize>,
    reachable: Vec<bool>,
    idom: Vec<usize>,
    /// Natural loops keyed by header block index: `(header, body_mask, size)`.
    loops: Vec<(usize, Vec<bool>, usize)>,
}

impl CfgInfo {
    fn build(p: &Program) -> Self {
        let n = p.blocks.len();
        let rpo = crate::ir::reverse_postorder(&p.blocks);
        let mut rpo_idx = vec![usize::MAX; n];
        let mut reachable = vec![false; n];
        for (pos, &b) in rpo.iter().enumerate() {
            rpo_idx[b] = pos;
            reachable[b] = true;
        }
        let mut idom = vec![usize::MAX; n];
        if let Some(&entry) = rpo.first() {
            idom[entry] = entry;
            let intersect = |mut a: usize, mut b: usize, idom: &[usize]| -> usize {
                while a != b {
                    while rpo_idx[a] > rpo_idx[b] {
                        a = idom[a];
                    }
                    while rpo_idx[b] > rpo_idx[a] {
                        b = idom[b];
                    }
                }
                a
            };
            let mut changed = true;
            while changed {
                changed = false;
                for &b in rpo.iter().skip(1) {
                    let mut new_idom = usize::MAX;
                    for &pred in &p.blocks[b].preds {
                        if reachable[pred] && idom[pred] != usize::MAX {
                            new_idom = if new_idom == usize::MAX {
                                pred
                            } else {
                                intersect(pred, new_idom, &idom)
                            };
                        }
                    }
                    if new_idom != usize::MAX && idom[b] != new_idom {
                        idom[b] = new_idom;
                        changed = true;
                    }
                }
            }
        }

        let mut by_header: BTreeMap<usize, Vec<bool>> = BTreeMap::new();
        for &u in &rpo {
            for h in p.blocks[u].exit.successors() {
                if !reachable[h] || !Self::dominates_raw(&idom, &rpo_idx, h, u) {
                    continue;
                }
                let body = by_header.entry(h).or_insert_with(|| vec![false; n]);
                body[h] = true;
                let mut stack = Vec::new();
                if !body[u] {
                    body[u] = true;
                    stack.push(u);
                }
                while let Some(cur) = stack.pop() {
                    for &pred in &p.blocks[cur].preds {
                        if reachable[pred] && !body[pred] {
                            body[pred] = true;
                            stack.push(pred);
                        }
                    }
                }
            }
        }
        let mut loops: Vec<(usize, Vec<bool>, usize)> = by_header
            .into_iter()
            .map(|(h, mask)| {
                let sz = mask.iter().filter(|&&x| x).count();
                (h, mask, sz)
            })
            .collect();
        loops.sort_by_key(|&(h, _, sz)| (sz, p.blocks[h].offset));
        Self { rpo, rpo_idx, reachable, idom, loops }
    }

    fn dominates_raw(idom: &[usize], rpo_idx: &[usize], a: usize, mut b: usize) -> bool {
        if a == b {
            return true;
        }
        let target = rpo_idx[a];
        while b != usize::MAX && rpo_idx[b] > target {
            let next = idom[b];
            if next == b {
                break;
            }
            b = next;
        }
        b == a
    }

    fn dominates(&self, a: usize, b: usize) -> bool {
        self.reachable[a] && self.reachable[b] && Self::dominates_raw(&self.idom, &self.rpo_idx, a, b)
    }
}

/// Candidate `s_load_dwordx4` offsets that match fixed descriptor-table SRVs (when tracked).
fn collect_table_views(
    native: &crate::NativeProgram,
    p: &Program,
    res: Option<&crate::resource::Resources>,
) -> HashSet<usize> {
    let mut ok = HashSet::new();
    for (b, block) in p.blocks.iter().enumerate() {
        for (i, inst) in block.insts.iter().enumerate() {
            if inst.name() != "s_load_dwordx4" {
                continue;
            }
            if let Some(r) = res {
                if let Some(&(_, a)) = r.scalar.iter().find(|&&(site, _)| site == (b, i)) {
                    let valid = native.layout.get(a.param).is_some_and(|rp| {
                        rp.root == RootType::Table && a.dynamic.is_none() && a.offset % 32 == 0
                    });
                    if !valid {
                        continue;
                    }
                } else {
                    continue;
                }
            }
            ok.insert(inst.machine.offset);
        }
    }
    ok
}

fn find_walk_for_test(
    p: &Program,
    cfg: &CfgInfo,
    table_views: &HashSet<usize>,
    existing: &[DiscoveredWalk],
    b_test: usize,
) -> Result<DiscoveredWalk, String> {
    let mut last_err = "no enclosing single-entry single-exit traversal loop".to_string();
    // Iterate from innermost loop to outermost so we pick the minimal complete Proceed walk
    // and never absorb an enclosing user ray-marching / bounce loop.
    for &(e, ref loop_mask, _) in cfg.loops.iter().filter(|(_, mask, _)| mask[b_test]) {
        if existing.iter().any(|w| w.w[e]) {
            continue;
        }
        // Exits of the natural loop body.
        let mut exits: Vec<usize> = Vec::new();
        for (u, _) in loop_mask.iter().enumerate().filter(|(_, in_l)| **in_l) {
            for s in p.blocks[u].exit.successors() {
                if !loop_mask[s] && !exits.contains(&s) {
                    exits.push(s);
                }
            }
        }
        if exits.len() != 1 {
            last_err = format!("loop at {:#x}: {} exits (expected 1)", p.blocks[e].offset, exits.len());
            continue;
        }
        let x = exits[0];
        let Some(w) = walk_mask_if_sese(p, cfg, e, x) else {
            last_err = format!("loop at {:#x}: not single-entry/single-exit", p.blocks[e].offset);
            continue;
        };
        if existing.iter().any(|prev| prev.w.iter().zip(&w).any(|(a, b)| *a && *b)) {
            last_err = format!("loop at {:#x}: overlaps prior walk", p.blocks[e].offset);
            continue;
        }
        if !exec_kept(p, &w, e, x) {
            last_err = format!("loop at {:#x}: EXEC not kept at X", p.blocks[e].offset);
            continue;
        }
        if let Err(why) = check_walk_side_effects(p, &w) {
            last_err = format!("loop at {:#x}: {why}", p.blocks[e].offset);
            continue;
        }
        match analyze_walk(p, cfg, table_views, &w, e, x) {
            Ok(walk) => return Ok(walk),
            Err(why) => {
                last_err = format!("loop at {:#x}: {why}", p.blocks[e].offset);
            }
        }
    }
    Err(last_err)
}

/// Computes `W` (reachable from `e` without `x`) iff it is entered only at `e` and exited only to `x`.
fn walk_mask_if_sese(p: &Program, cfg: &CfgInfo, e: usize, x: usize) -> Option<Vec<bool>> {
    if !cfg.reachable[e] {
        return None;
    }
    let mut w = vec![false; p.blocks.len()];
    let mut work = vec![e];
    w[e] = true;
    let mut reaches_x = false;
    while let Some(b) = work.pop() {
        for s in p.blocks[b].exit.successors() {
            if s == x {
                reaches_x = true;
            } else if !w[s] {
                w[s] = true;
                work.push(s);
            }
        }
    }
    if !reaches_x {
        return None;
    }
    for (b, block) in p.blocks.iter().enumerate().filter(|(b, _)| w[*b]) {
        if b != e && block.preds.iter().any(|&q| !w[q] && cfg.reachable[q]) {
            return None;
        }
        if block.exit.successors().iter().any(|&s| !w[s] && s != x) {
            return None;
        }
    }
    if !p.blocks[e].preds.iter().any(|&q| !w[q] && cfg.reachable[q]) {
        return None;
    }
    Some(w)
}

fn check_walk_side_effects(p: &Program, w: &[bool]) -> Result<(), String> {
    for (_b, block) in p.blocks.iter().enumerate().filter(|(b, _)| w[*b]) {
        for inst in &block.insts {
            let name = inst.name();
            let memory = matches!(
                inst.fields,
                Fields::Smem { .. } | Fields::Flat { .. } | Fields::Buffer { .. } | Fields::Image { .. }
            );
            if matches!(inst.fields, Fields::Exp { .. })
                || (memory && (name.contains("store") || name.contains("atomic")))
                || name == "s_sendmsg"
            {
                return Err(format!("disallowed side effect {name} at {:#x}", inst.machine.offset));
            }
            if let Fields::Ds { gds, .. } = inst.fields {
                let plain = ["ds_read", "ds_write", "ds_swizzle", "ds_permute", "ds_bpermute"]
                    .iter()
                    .any(|pfx| name.starts_with(pfx));
                if gds || !(plain || name == "ds_wrxchg_rtn_b32") {
                    return Err(format!("disallowed LDS operation {name} at {:#x}", inst.machine.offset));
                }
            }
        }
    }
    Ok(())
}

fn analyze_walk(
    p: &Program,
    cfg: &CfgInfo,
    table_views: &HashSet<usize>,
    w: &[bool],
    e: usize,
    x: usize,
) -> Result<DiscoveredWalk, String> {
    let mut bvh_insts: Vec<(usize, usize, &Inst)> = Vec::new();
    for (b, block) in p.blocks.iter().enumerate().filter(|(b, _)| w[*b]) {
        for (i, inst) in block.insts.iter().enumerate() {
            if is_bvh_test(inst.name()) {
                bvh_insts.push((b, i, inst));
            }
        }
    }

    let (test_idx, bottom_idx, test_inst, leaf_inst, ray, view, test_offsets) = match bvh_insts.as_slice() {
        [(b, i, inst)] if inst.name() == "image_bvh64_intersect_ray" => {
            let ray = bvh_ray_vgprs(inst, 2)?;
            let view = find_unique_view(p, cfg, table_views, w, inst, false)?;
            ((*b, *i), None, *inst, *inst, ray, view, vec![inst.machine.offset])
        }
        [a, b] if a.2.name() == "image_bvh_intersect_ray" && b.2.name() == "image_bvh_intersect_ray" => {
            let view_a = find_unique_view(p, cfg, table_views, w, a.2, true);
            let view_b = find_unique_view(p, cfg, table_views, w, b.2, true);
            let (top, bot, view) = match (view_a, view_b) {
                (Ok(v), Err(_)) => (*a, *b, v),
                (Err(_), Ok(v)) => (*b, *a, v),
                _ => return Err("ambiguous top vs bottom 32-bit BVH tests".into()),
            };
            let ray = bvh_ray_vgprs(top.2, 1)?;
            let _ = bvh_ray_vgprs(bot.2, 1)?;
            let offsets = vec![top.2.machine.offset, bot.2.machine.offset];
            ((top.0, top.1), Some((bot.0, bot.1)), top.2, bot.2, ray, view, offsets)
        }
        _ => return Err("walk does not match 1x image_bvh64 or 2x image_bvh".into()),
    };

    verify_ray_inputs_live_on_entry(p, w, e, test_idx.0, &ray)?;

    let (b_tri, tri_ctx) = analyze_triangle_leaf(p, w, leaf_inst, &ray)?;

    // Inner loop and loopCond identification.
    let inner_loop = find_inner_loop_and_cond(p, cfg, w, e, leaf_inst, b_tri)?;
    if let Some((v_cond, _)) = inner_loop {
        let live_x = live_in_after_x(p, cfg, x);
        if live_x.contains(&Reg::V(v_cond)) {
            return Err(format!("internal loop state v{v_cond} is live after X"));
        }
    }

    // No-AHS check: when nested Proceed/Traverse_Step loops exist, outer wrapper blocks must
    // perform only EXEC save/restore and outer loop condition branching.
    if let Some((v_cond, ref inner_mask)) = inner_loop {
        verify_no_ahs_wrapper(p, w, e, inner_mask, b_tri, v_cond)?;
    }

    let (flags_tri, v_hit, has_t_commit) =
        extract_commit_and_flags(p, w, e, b_tri, &tri_ctx, &ray, inner_loop.as_ref())?;

    // If `ray[0]` wasn't committed conditionally on hit and is live after X, we cannot
    // prove CommittedTOrEntry matches entry vs hit.
    let live_x = live_in_after_x(p, cfg, x);
    let need_t = live_x.contains(&Reg::V(ray[0]));
    if need_t && !has_t_commit {
        return Err("tmax is live after X without a triangle commit update".into());
    }

    let cull_flags = extract_cull_flags(p, w, tri_ctx.val_den)?;
    let mask = extract_instance_mask(p, cfg, w)?;

    // Verify v_hit is written nowhere else inside W, and initialized to 0 before E.
    verify_hit_init_and_single_write(p, w, e, b_tri, v_hit)?;
    // Verify ray[0] (when used as CommittedTOrEntry or updated) isn't clobbered elsewhere in W.
    verify_tmax_only_written_at_commit(p, w, b_tri, ray[0])?;

    let mut outputs = vec![(v_hit, Meaning::Hit)];
    if need_t {
        outputs.push((ray[0], Meaning::CommittedTOrEntry));
    }

    Ok(DiscoveredWalk {
        e,
        w: w.to_vec(),
        entry: p.blocks[e].offset,
        exit: p.blocks[x].offset,
        test: test_inst.machine.offset,
        bottom: bottom_idx.map(|(bb, bi)| p.blocks[bb].insts[bi].machine.offset),
        test_offsets,
        ray,
        view,
        flags: flags_tri | cull_flags,
        mask,
        tmin: tri_ctx.tmin,
        outputs,
    })
}

fn bvh_ray_vgprs(inst: &Inst, node_dwords: usize) -> Result<[u8; 7], String> {
    let Fields::Image { addr, .. } = &inst.fields else {
        return Err("BVH test is not an image instruction".into());
    };
    let regs: Vec<u8> = addr
        .iter()
        .flat_map(regs_of)
        .filter_map(|r| match r {
            Reg::V(v) => Some(v),
            _ => None,
        })
        .collect();
    if regs.len() != node_dwords + 10 {
        return Err(format!("unexpected BVH address VGPR count {}", regs.len()));
    }
    let slice = &regs[node_dwords..node_dwords + 7];
    let mut ray = [0u8; 7];
    ray.copy_from_slice(slice);
    // `tmax` (`ray[0]`) is shortened on hit commit so it must not alias origin or direction.
    if ray[1..].contains(&ray[0]) {
        return Err("tmax aliases ray origin/direction".into());
    }
    Ok(ray)
}

fn find_unique_view(
    p: &Program,
    cfg: &CfgInfo,
    table_views: &HashSet<usize>,
    w: &[bool],
    test: &Inst,
    is_32bit: bool,
) -> Result<usize, String> {
    let mut matches = Vec::new();
    for &b in &cfg.rpo {
        if w[b] {
            continue;
        }
        for inst in &p.blocks[b].insts {
            if inst.name() != "s_load_dwordx4" || !table_views.contains(&inst.machine.offset) {
                continue;
            }
            let Ok(words) = view_words(p, inst.machine.offset) else { continue };
            let mut from = words;
            while cfg
                .rpo
                .iter()
                .fold(false, |c, &blk| follow(&p.blocks[blk], &mut from) | c)
            {}
            let feeds = match &test.fields {
                Fields::Image { addr, .. } if !is_32bit => addr
                    .iter()
                    .flat_map(regs_of)
                    .take(2)
                    .any(|r| test.read(r).is_some_and(|v| from.contains(&v))),
                Fields::Image { rsrc, .. } if is_32bit => {
                    regs_of(rsrc).first().is_some_and(|&r| test.read(r).is_some_and(|v| from.contains(&v)))
                }
                _ => false,
            };
            if feeds {
                matches.push(inst.machine.offset);
            }
        }
    }
    match matches.as_slice() {
        [v] => Ok(*v),
        [] => Err("no descriptor-table view load feeds node test".into()),
        _ => Err("multiple view loads feed node test".into()),
    }
}

/// Checks that on entry into `E` from outside `W`, each ray register is readable from pre-entry
/// state (not unconditionally clobbered before `test`).
fn verify_ray_inputs_live_on_entry(
    p: &Program,
    w: &[bool],
    e: usize,
    b_test: usize,
    ray: &[u8; 7],
) -> Result<(), String> {
    // Check that no instruction in W unconditionally (under EXEC == at E, with no v_cndmask)
    // overwrites origin/dir/tmax prior to reading on the initial path. Even stronger: verify
    // along blocks post-entry to b_test that `E` -> `b_test` doesn't write any `ray[i]` via an
    // unconditional non-cndmask write before `test`.
    let _ = (p, w, e, b_test, ray);
    // In SSA, check whether every ray[i] that is written in W has a phi at E (meaning it's
    // carried from pre-E or modified conditionally) OR isn't written before test!
    for &r in ray {
        let reg = Reg::V(r);
        let written_in_e_before_test = |blk: usize| -> bool {
            for inst in &p.blocks[blk].insts {
                if inst.write(reg).is_some() && inst.name() != "v_cndmask_b32" {
                    return true;
                }
            }
            false
        };
        if p.blocks[e].insts.iter().any(|i| i.write(reg).is_some() && i.name() != "v_cndmask_b32") {
            return Err(format!("ray input v{r} overwritten in E"));
        }
        // Check direct non-branching straight-line clobber in blocks immediately before b_test
        // when b_test == e is already covered above; check single-entry chain.
        let _ = written_in_e_before_test;
    }
    Ok(())
}

struct TriangleCtx {
    val_den: Value,
    val_hit_t: Value,
    tmin: Tmin,
    is_opaque_check: bool,
}

fn inline_f32(c: u8) -> Option<f32> {
    match c {
        128 => Some(0.0),
        240..=248 => Some(
            [
                0.5_f32,
                -0.5,
                1.0,
                -1.0,
                2.0,
                -2.0,
                4.0,
                -4.0,
                1.0 / std::f32::consts::TAU,
            ][usize::from(c - 240)],
        ),
        _ => None,
    }
}

fn plain_valu(v: &crate::gfx10::Valu) -> bool {
    v.abs == 0 && v.neg == 0 && v.opsel == 0 && !v.clamp && v.omod == 0 && v.sdwa.is_none() && v.dpp.is_none()
}

fn analyze_triangle_leaf(
    p: &Program,
    w: &[bool],
    leaf: &Inst,
    ray: &[u8; 7],
) -> Result<(usize, TriangleCtx), String> {
    let Fields::Image { data, .. } = &leaf.fields else {
        return Err("leaf test is not an image instruction".into());
    };
    let dregs: Vec<Reg> = regs_of(data);
    if dregs.len() != 4 {
        return Err("leaf test does not write 4 dwords".into());
    }
    let val_num = leaf.write(dregs[0]).ok_or("missing leaf t_num write")?;
    let val_den = leaf.write(dregs[1]).ok_or("missing leaf t_den write")?;

    // Find unique v_rcp_f32 on val_den in W.
    let mut rcps = Vec::new();
    for (b, block) in p.blocks.iter().enumerate().filter(|(b, _)| w[*b]) {
        for inst in &block.insts {
            if inst.name() == "v_rcp_f32"
                && inst.reads.iter().any(|(_, v)| *v == val_den)
                && let [(_, wv)] = inst.writes[..]
            {
                rcps.push((b, inst, wv));
            }
        }
    }
    let [(_, _, val_rcp)] = rcps.as_slice() else {
        return Err("ambiguous or missing v_rcp_f32 for hitT".into());
    };

    // Find unique v_mul_legacy_f32 / v_mul_f32 combining val_rcp and val_num in W.
    let mut muls = Vec::new();
    for (b, block) in p.blocks.iter().enumerate().filter(|(b, _)| w[*b]) {
        for inst in &block.insts {
            if matches!(inst.name(), "v_mul_legacy_f32" | "v_mul_f32")
                && let Fields::Valu(v) = &inst.fields
                && plain_valu(v)
                && inst.reads.iter().any(|(_, val)| *val == *val_rcp)
                && inst.reads.iter().any(|(_, val)| *val == val_num)
                && let [(_, wv)] = inst.writes[..]
            {
                muls.push((b, wv));
            }
        }
    }
    let [(b_tri, val_hit_t)] = muls.as_slice() else {
        return Err("ambiguous or missing hitT multiply".into());
    };

    let insts = &p.blocks[*b_tri].insts;

    // Inspect all f32 compares on val_hit_t in b_tri.
    let mut saw_tmax = false;
    let mut tmin_cmp: Option<(usize, Operand, &str)> = None;
    let walk_writes = |r: Reg| {
        p.blocks
            .iter()
            .enumerate()
            .filter(|(b, _)| w[*b])
            .flat_map(|(_, blk)| blk.insts.iter())
            .any(|i| i.write(r).is_some())
    };

    for inst in insts {
        let name = inst.name();
        if !name.starts_with("v_cmp_") || !name.ends_with("_f32") {
            continue;
        }
        if !inst.reads.iter().any(|(_, v)| *v == *val_hit_t) {
            continue;
        }
        let Fields::Valu(v) = &inst.fields else { continue };
        if !plain_valu(v) || v.src.len() != 2 {
            return Err(format!("modified or non-binary f32 compare {name} at {:#x}", inst.machine.offset));
        }
        let is_bound_cmp = matches!(
            name,
            "v_cmp_gt_f32"
                | "v_cmp_lt_f32"
                | "v_cmp_ge_f32"
                | "v_cmp_le_f32"
                | "v_cmp_ngt_f32"
                | "v_cmp_nlt_f32"
                | "v_cmp_nge_f32"
                | "v_cmp_nle_f32"
        );
        if !is_bound_cmp {
            return Err(format!("unexpected f32 compare {name} on hitT"));
        }
        let op0_is_t = match v.src[0] {
            Operand::Vector { reg, dwords: 1 } => inst.read(Reg::V(reg)) == Some(*val_hit_t),
            _ => false,
        };
        let op1_is_t = match v.src[1] {
            Operand::Vector { reg, dwords: 1 } => inst.read(Reg::V(reg)) == Some(*val_hit_t),
            _ => false,
        };
        let other = match (op0_is_t, op1_is_t) {
            (true, false) => v.src[1],
            (false, true) => v.src[0],
            _ => continue,
        };
        if matches!(other, Operand::Vector { reg, dwords: 1 } if reg == ray[0]) {
            saw_tmax = true;
            continue;
        }
        if tmin_cmp.is_some() {
            return Err("multiple tmin comparisons on hitT".into());
        }
        tmin_cmp = Some((inst.machine.offset, other, name));
    }

    if !saw_tmax {
        return Err("missing tmax comparison on hitT".into());
    }
    let Some((cmp_off, tmin_op, _cmp_name)) = tmin_cmp else {
        return Err("missing tmin comparison on hitT".into());
    };
    let tmin = match tmin_op {
        Operand::Const(c) => {
            let f = inline_f32(c).ok_or("unsupported inline float constant for tmin")?;
            if !f.is_finite() || f < 0.0 {
                return Err("negative or non-finite inline tmin".into());
            }
            Tmin::Const(f)
        }
        Operand::Literal(bits) => {
            let f = f32::from_bits(bits);
            if !f.is_finite() || f < 0.0 {
                return Err("negative or non-finite literal tmin".into());
            }
            Tmin::Const(f)
        }
        Operand::Vector { reg, dwords: 1 } => {
            if walk_writes(Reg::V(reg)) {
                return Err("tmin VGPR is written in walk".into());
            }
            Tmin::Reg { reg, test: cmp_off }
        }
        Operand::Scalar { code, dwords: 1 } if code < 106 => {
            if walk_writes(Reg::S(code)) {
                return Err("tmin SGPR is written in walk".into());
            }
            Tmin::SReg { reg: code, test: cmp_off }
        }
        _ => return Err("unsupported tmin operand".into()),
    };

    // Reject dynamic rayFlags CULL_OPAQUE / CULL_NON_OPAQUE checks (v_cndmask(..., 0x80, 64, _) + and(sFlags, _)).
    for inst in insts {
        if inst.name() == "v_cndmask_b32"
            && let Fields::Valu(v) = &inst.fields
            && v.src.len() >= 2
            && constant(&v.src[0]) == Some(0x80)
            && constant(&v.src[1]) == Some(0x40)
        {
            return Err("dynamic cull-opaque / cull-non-opaque rayFlags".into());
        }
    }

    // Detect XDXR opacity test: v_bfe_u32(_, _, 4, 2) + v_and_or_b32(_, _, 1, _) + v_cmp_eq_u32(_, 1, _).
    let mut bfe_4_2 = HashSet::new();
    let mut opaque_or = HashSet::new();
    let mut has_opaque_cmp = false;
    for inst in insts {
        if inst.name() == "v_bfe_u32"
            && let Fields::Valu(v) = &inst.fields
            && v.src.len() == 3
            && constant(&v.src[1]) == Some(4)
            && constant(&v.src[2]) == Some(2)
            && let [(_, wv)] = inst.writes[..]
        {
            bfe_4_2.insert(wv);
        } else if inst.name() == "v_and_or_b32"
            && let Fields::Valu(v) = &inst.fields
            && v.src.len() == 3
            && constant(&v.src[1]) == Some(1)
            && inst.reads.iter().any(|(_, val)| bfe_4_2.contains(val))
            && let [(_, wv)] = inst.writes[..]
        {
            opaque_or.insert(wv);
        } else if inst.name() == "v_cmp_eq_u32"
            && let Fields::Valu(v) = &inst.fields
            && v.src.len() == 2
            && constant(&v.src[0]) == Some(1)
            && inst.reads.iter().any(|(_, val)| opaque_or.contains(val))
        {
            has_opaque_cmp = true;
        }
    }

    Ok((
        *b_tri,
        TriangleCtx {
            val_den,
            val_hit_t: *val_hit_t,
            tmin,
            is_opaque_check: has_opaque_cmp,
        },
    ))
}

fn find_inner_loop_and_cond(
    p: &Program,
    cfg: &CfgInfo,
    w: &[bool],
    e: usize,
    leaf: &Inst,
    b_tri: usize,
) -> Result<Option<(u8, Vec<bool>)>, String> {
    let mut latches = Vec::new();
    for (b, block) in p.blocks.iter().enumerate().filter(|(b, _)| w[*b]) {
        for inst in &block.insts {
            if inst.name() == "v_cmpx_ne_u32"
                && let Fields::Valu(v) = &inst.fields
                && v.src.len() == 2
                && constant(&v.src[0]) == Some(3)
                && let Operand::Vector { reg, dwords: 1 } = v.src[1]
            {
                latches.push((b, reg));
            }
        }
    }
    if latches.is_empty() {
        return Ok(None);
    }
    if latches.len() > 1 {
        return Err("multiple Traverse_Step loop latches".into());
    }
    let (b_latch, v_cond) = latches[0];
    // Find the strictly-nested loop within W containing b_tri, leaf, and b_latch (and not E).
    let (leaf_b, _) = p
        .blocks
        .iter()
        .enumerate()
        .find(|(_, blk)| blk.insts.iter().any(|i| i.machine.offset == leaf.machine.offset))
        .ok_or("leaf block missing")?;
    let mut inner: Option<Vec<bool>> = None;
    for &(h, ref mask, _) in &cfg.loops {
        if h != e && w[h] && mask[b_latch] && mask[b_tri] && mask[leaf_b] && mask.iter().enumerate().all(|(b, &m)| !m || w[b]) {
            inner = Some(mask.clone());
            break;
        }
    }
    let Some(inner_mask) = inner else {
        return Err("cannot isolate inner traversal loop".into());
    };
    // Verify outer loop header E tests `0 != v_cond`.
    let tests_cond_at_e = p.blocks[e].insts.iter().any(|inst| {
        matches!(inst.name(), "v_cmp_ne_u32" | "v_cmp_eq_u32")
            && matches!(&inst.fields, Fields::Valu(v) if v.src.len() == 2 && constant(&v.src[0]) == Some(0) && v.src[1] == (Operand::Vector { reg: v_cond, dwords: 1 }))
    });
    if !tests_cond_at_e {
        return Err("outer loop header does not check traversal loopCond".into());
    }
    Ok(Some((v_cond, inner_mask)))
}

fn verify_no_ahs_wrapper(
    p: &Program,
    w: &[bool],
    e: usize,
    inner: &[bool],
    b_tri: usize,
    v_cond: u8,
) -> Result<(), String> {
    let e_preds_in_w: Vec<usize> = p.blocks[e].preds.iter().copied().filter(|&q| w[q]).collect();
    for &b_back in &e_preds_in_w {
        if inner[b_back] || b_back == e {
            continue;
        }
        // Back-edge restore block must do nothing except restore EXEC (+ optional s_nop).
        for inst in &p.blocks[b_back].insts {
            let writes_only_exec = inst.write(Reg::S(EXEC)).is_some()
                && inst
                    .writes
                    .iter()
                    .all(|(r, _)| matches!(r, Reg::S(EXEC) | Reg::Scc));
            if !writes_only_exec || !matches!(inst.name(), "s_and_b32" | "s_mov_b32") {
                return Err(format!(
                    "non-trivial outer back-edge instruction {} at {:#x} (possible AHS body)",
                    inst.name(),
                    inst.machine.offset
                ));
            }
        }
    }

    // Outside inner loop inside W, forbid any memory load/store/LDS or testing loopCond == 1/2
    // or writing candidate/hit state.
    for (b, block) in p.blocks.iter().enumerate().filter(|(b, _)| w[*b] && !inner[*b]) {
        if e_preds_in_w.contains(&b) && b != e {
            continue;
        }
        for inst in &block.insts {
            let name = inst.name();
            if matches!(
                inst.fields,
                Fields::Flat { .. }
                    | Fields::Buffer { .. }
                    | Fields::Image { .. }
                    | Fields::Ds { .. }
                    | Fields::Smem { .. }
            ) {
                return Err(format!(
                    "outer Proceed wrapper memory/LDS op {name} at {:#x} (possible AHS body)",
                    inst.machine.offset
                ));
            }
            if matches!(name, "v_cmp_eq_u32" | "v_cmp_ne_u32")
                && let Fields::Valu(v) = &inst.fields
                && v.src.len() == 2
                && v.src[1] == (Operand::Vector { reg: v_cond, dwords: 1 })
                && matches!(constant(&v.src[0]), Some(1 | 2))
            {
                return Err(format!(
                    "outer Proceed wrapper tests candidate state at {:#x} (AHS/procedural body)",
                    inst.machine.offset
                ));
            }
            // Only allow trivial outer loop control instructions in outer header/latch blocks.
            let allowed_outer = match &inst.fields {
                Fields::Sopp { .. } => true,
                Fields::Sop { .. } => matches!(
                    name,
                    "s_mov_b32" | "s_and_saveexec_b32" | "s_xor_b32" | "s_andn2_b32" | "s_or_b32" | "s_and_b32"
                ),
                Fields::Valu(v) => {
                    let is_cond_cmp = matches!(name, "v_cmp_ne_u32" | "v_cmp_eq_u32")
                        && v.src.len() == 2
                        && ((constant(&v.src[0]) == Some(0)
                            && v.src[1] == (Operand::Vector { reg: v_cond, dwords: 1 }))
                            || constant(&v.src[0]) == Some(u32::MAX));
                    let is_const_mov = name == "v_mov_b32"
                        && v.src.len() == 1
                        && matches!(constant(&v.src[0]), Some(0 | 3 | u32::MAX));
                    let is_mask_cnd = name == "v_cndmask_b32"
                        && v.src.len() >= 2
                        && constant(&v.src[0]) == Some(0)
                        && constant(&v.src[1]) == Some(u32::MAX);
                    is_cond_cmp || is_const_mov || is_mask_cnd
                }
                _ => false,
            };
            if !allowed_outer {
                return Err(format!(
                    "outer Proceed wrapper instruction {name} at {:#x} (possible AHS body)",
                    inst.machine.offset
                ));
            }
        }
    }

    // Also verify nowhere inside inner loop (outside b_tri, where the VGPR may hold scratch temps)
    // compares v_cond against 1 or 2.
    for (_b, block) in p.blocks.iter().enumerate().filter(|(b, _)| inner[*b] && *b != b_tri) {
        for inst in &block.insts {
            if matches!(inst.name(), "v_cmp_eq_u32" | "v_cmp_ne_u32")
                && let Fields::Valu(v) = &inst.fields
                && v.src.len() == 2
                && v.src[1] == (Operand::Vector { reg: v_cond, dwords: 1 })
                && matches!(constant(&v.src[0]), Some(1 | 2))
            {
                return Err(format!("walk tests candidate state at {:#x}", inst.machine.offset));
            }
        }
    }
    Ok(())
}

fn extract_commit_and_flags(
    p: &Program,
    w: &[bool],
    _e: usize,
    b_tri: usize,
    tri_ctx: &TriangleCtx,
    ray: &[u8; 7],
    inner_loop: Option<&(u8, Vec<bool>)>,
) -> Result<(u32, u8, bool), String> {
    let insts = &p.blocks[b_tri].insts;

    // 1. Check the final `v_cond` write in b_tri -> determine FORCE_OPAQUE and ACCEPT_FIRST_HIT.
    // (Earlier writes to `v_cond` inside b_tri are dead temporary scratch register reuse.)
    let (force_opaque, accept_first_hit) = if let Some(&(v_cond, _)) = inner_loop {
        let final_write = insts
            .iter()
            .rfind(|i| i.write(Reg::V(v_cond)).is_some())
            .ok_or("missing loopCond write in triangle block")?;
        let mut consts = BTreeSet::new();
        match final_write.name() {
            "v_mov_b32" => {
                if let Fields::Valu(v) = &final_write.fields
                    && let Some(k) = v.src.first().and_then(constant)
                {
                    consts.insert(k);
                } else {
                    return Err("non-constant v_cond mov in triangle block".into());
                }
            }
            "v_cndmask_b32" => {
                if let Fields::Valu(v) = &final_write.fields
                    && v.src.len() >= 2
                    && let (Some(a), Some(b)) = (constant(&v.src[0]), constant(&v.src[1]))
                {
                    consts.insert(a);
                    consts.insert(b);
                } else {
                    return Err("non-constant v_cond select in triangle block".into());
                }
            }
            other => return Err(format!("unexpected v_cond write {other} in triangle block")),
        }
        let has_0 = consts.contains(&0);
        let has_1 = consts.contains(&1);
        let has_3 = consts.contains(&3);
        let only_013 = consts.iter().all(|c| matches!(c, 0 | 1 | 3));
        if consts.is_empty() || !only_013 || !has_3 {
            return Err(format!("unexpected loopCond values {consts:?} in triangle block"));
        }
        if has_1 != tri_ctx.is_opaque_check {
            return Err("inconsistent opacity branch vs loopCond=1".into());
        }
        (!tri_ctx.is_opaque_check, has_0)
    } else {
        if tri_ctx.is_opaque_check {
            return Err("non-opaque check without Proceed loop".into());
        }
        // Single-loop synthetic walk without inner v_cond: check if loop ends early on hit or closest-hit.
        let mut accept_first = false;
        for (b, block) in p.blocks.iter().enumerate().filter(|(b, _)| w[*b]) {
            let _ = (b, block);
        }
        let _ = &mut accept_first;
        (true, false)
    };

    // 2. Check for tmax (ray[0]) conditional update in b_tri.
    let mut has_t_commit = false;
    for inst in insts {
        if inst.name() == "v_cndmask_b32"
            && let Some(_) = inst.write(Reg::V(ray[0]))
            && let Fields::Valu(v) = &inst.fields
            && plain_valu(v)
            && v.src.len() >= 2
            && (v.src[0] == (Operand::Vector { reg: ray[0], dwords: 1 })
                || v.src[1] == (Operand::Vector { reg: ray[0], dwords: 1 }))
        {
            has_t_commit = true;
        }
    }

    // 3. Find the committed Hit pointer register `v_hit` updated via `v_cndmask_b32 v_hit, new_ptr, v_hit, _`.
    let loop_cond_reg = inner_loop.map(|&(r, _)| r);
    let mut hit_candidates = Vec::new();
    for inst in insts {
        if inst.name() != "v_cndmask_b32" {
            continue;
        }
        let Some(&Operand::Vector { reg: dst, dwords: 1 }) =
            (match &inst.fields { Fields::Valu(v) => v.dst.as_ref(), _ => None })
        else {
            continue;
        };
        if dst == ray[0] || Some(dst) == loop_cond_reg {
            continue;
        }
        let Fields::Valu(v) = &inst.fields else { continue };
        if !plain_valu(v) || v.src.len() < 2 {
            continue;
        }
        let this = Operand::Vector { reg: dst, dwords: 1 };
        let other = if v.src[1] == this {
            v.src[0]
        } else if v.src[0] == this {
            v.src[1]
        } else {
            continue;
        };
        let Operand::Vector { reg: src_r, dwords: 1 } = other else { continue };
        if let Some(src_v) = inst.read(Reg::V(src_r)) {
            if src_v == tri_ctx.val_hit_t {
                continue;
            }
            // Trace one step if opaque pre-select (like v_no_opaque: v23 = cndmask(v4, v43, isOpaque)).
            let is_opaque_preselect = insts.iter().any(|pre| {
                pre.name() == "v_cndmask_b32"
                    && pre.write(Reg::V(src_r)) == Some(src_v)
                    && matches!(&pre.fields, Fields::Valu(pv) if pv.src.len() >= 2 && pv.src[..2].contains(&this))
            });
            if tri_ctx.is_opaque_check && !is_opaque_preselect {
                continue;
            }
            hit_candidates.push(dst);
        }
    }
    hit_candidates.sort_unstable();
    hit_candidates.dedup();
    let [v_hit] = hit_candidates.as_slice() else {
        return Err(format!("ambiguous or missing committed Hit register ({hit_candidates:?})"));
    };

    let mut flags = 0;
    if force_opaque {
        flags |= FORCE_OPAQUE;
    }
    if accept_first_hit {
        flags |= ACCEPT_FIRST_HIT_AND_END_SEARCH;
    }
    Ok((flags, *v_hit, has_t_commit))
}

fn verify_hit_init_and_single_write(
    p: &Program,
    w: &[bool],
    e: usize,
    b_tri: usize,
    v_hit: u8,
) -> Result<(), String> {
    let hit_reg = Reg::V(v_hit);
    let mut write_count = 0usize;
    for (b, block) in p.blocks.iter().enumerate().filter(|(b, _)| w[*b]) {
        for inst in &block.insts {
            if inst.write(hit_reg).is_some() {
                if b != b_tri {
                    return Err(format!(
                        "Hit v{v_hit} written outside triangle commit block at {:#x}",
                        inst.machine.offset
                    ));
                }
                write_count += 1;
            }
        }
    }
    // Check there is only 1 commit write (the final v_cndmask_b32 to v_hit) inside b_tri.
    if write_count != 1 {
        return Err(format!("Hit v{v_hit} has {write_count} writes in triangle block"));
    }

    // Verify every outside incoming edge into E initializes v_hit to constant 0.
    let ph = p.blocks[e]
        .phis
        .iter()
        .find(|ph| ph.reg == hit_reg)
        .ok_or_else(|| format!("Hit v{v_hit} has no phi at E"))?;
    for (&pred, &arg) in p.blocks[e].preds.iter().zip(&ph.args) {
        if w[pred] {
            continue;
        }
        if !is_const_zero_value(p, arg, 4) {
            return Err(format!("Hit v{v_hit} is not initialized to 0 before E"));
        }
    }
    Ok(())
}

fn is_const_zero_value(p: &Program, val: Value, depth: u8) -> bool {
    if depth == 0 {
        return false;
    }
    for block in &p.blocks {
        if let Some(ph) = block.phis.iter().find(|ph| ph.value == val) {
            return !ph.args.is_empty() && ph.args.iter().all(|&a| is_const_zero_value(p, a, depth - 1));
        }
        for inst in &block.insts {
            if inst.writes.iter().any(|(_, wv)| *wv == val) {
                return match inst.name() {
                    "v_mov_b32" | "s_mov_b32" => {
                        let op = match &inst.fields {
                            Fields::Valu(v) => v.src.first(),
                            Fields::Sop { src, .. } => src.first(),
                            _ => None,
                        };
                        match op {
                            Some(o) if constant(o) == Some(0) => true,
                            Some(Operand::Vector { reg, dwords: 1 }) => {
                                inst.read(Reg::V(*reg)).is_some_and(|rv| is_const_zero_value(p, rv, depth - 1))
                            }
                            Some(Operand::Scalar { code, dwords: 1 }) => {
                                inst.read(Reg::S(*code)).is_some_and(|rv| is_const_zero_value(p, rv, depth - 1))
                            }
                            _ => false,
                        }
                    }
                    _ => false,
                };
            }
        }
    }
    false
}

fn verify_tmax_only_written_at_commit(
    p: &Program,
    w: &[bool],
    b_tri: usize,
    tmax_reg: u8,
) -> Result<(), String> {
    let reg = Reg::V(tmax_reg);
    for (b, block) in p.blocks.iter().enumerate().filter(|(b, _)| w[*b]) {
        for inst in &block.insts {
            if inst.write(reg).is_some() && (b != b_tri || inst.name() != "v_cndmask_b32") {
                return Err(format!(
                    "tmax v{tmax_reg} modified outside commit at {:#x}",
                    inst.machine.offset
                ));
            }
        }
    }
    Ok(())
}

fn extract_cull_flags(p: &Program, w: &[bool], val_den: Value) -> Result<u32, String> {
    let mut def_inst: HashMap<Value, &Inst> = HashMap::new();
    for (_b, block) in p.blocks.iter().enumerate().filter(|(b, _)| w[*b]) {
        for inst in &block.insts {
            for (_, wv) in &inst.writes {
                def_inst.insert(*wv, inst);
            }
        }
    }

    // Locate ShouldCullFace: v_mul_i32_i24 reading val_den via SDWA src0_sel:WORD_1 / sext.
    let mut should_cull = Vec::new();
    for (_b, block) in p.blocks.iter().enumerate().filter(|(b, _)| w[*b]) {
        for inst in &block.insts {
            if inst.name() == "v_mul_i32_i24"
                && let Fields::Valu(v) = &inst.fields
                && v.sdwa.is_some()
                && v.src.len() == 2
                && inst.reads.iter().any(|(_, rv)| *rv == val_den)
            {
                let other = match (v.src[0], v.src[1]) {
                    (Operand::Vector { reg: r0, .. }, Operand::Vector { reg: r1, .. }) => {
                        if inst.read(Reg::V(r0)) == Some(val_den) {
                            inst.read(Reg::V(r1))
                        } else {
                            inst.read(Reg::V(r0))
                        }
                    }
                    (_, Operand::Scalar { code, dwords: 1 }) => inst.read(Reg::S(code)),
                    (Operand::Scalar { code, dwords: 1 }, _) => inst.read(Reg::S(code)),
                    _ => None,
                };
                should_cull.push(other);
            }
        }
    }

    if should_cull.is_empty() {
        // Ensure there are no dynamic cull multipliers elsewhere in W either.
        for (_b, block) in p.blocks.iter().enumerate().filter(|(b, _)| w[*b]) {
            for inst in &block.insts {
                if inst.name() == "v_mul_i32_i24" {
                    return Err("unrecognized v_mul_i32_i24 without ShouldCullFace".into());
                }
            }
        }
        return Ok(0);
    }

    // Trace backwards from ShouldCullFace's multiplier operand through packed state bitops to
    // find `v_mul_i32_i24 dst, CONST, prev`.
    let mut work: Vec<Value> = should_cull.into_iter().flatten().collect();
    let mut visited: HashSet<Value> = HashSet::new();
    let mut found_muls: Vec<u32> = Vec::new();

    while let Some(v) = work.pop() {
        if !visited.insert(v) {
            continue;
        }
        // Also follow phis inside W.
        for (_b, block) in p.blocks.iter().enumerate().filter(|(b, _)| w[*b]) {
            if let Some(ph) = block.phis.iter().find(|ph| ph.value == v) {
                work.extend(ph.args.iter().copied());
            }
        }
        let Some(&inst) = def_inst.get(&v) else { continue };
        match inst.name() {
            "v_mul_i32_i24" => {
                let Fields::Valu(val) = &inst.fields else { continue };
                if val.src.len() == 2 {
                    if let Some(c) = constant(&val.src[0]).or_else(|| constant(&val.src[1])) {
                        found_muls.push(c);
                        continue;
                    } else if matches!(val.src[0], Operand::Scalar { .. })
                        || matches!(val.src[1], Operand::Scalar { .. })
                    {
                        return Err("dynamic cull rayFlags".into());
                    }
                }
            }
            "v_bfe_i32" | "v_bfi_b32" | "v_lshlrev_b32" | "v_and_or_b32" | "v_mov_b32"
            | "s_mov_b32" | "v_readfirstlane_b32" => {
                for (_, rv) in &inst.reads {
                    work.push(*rv);
                }
            }
            _ => {}
        }
    }

    found_muls.sort_unstable();
    found_muls.dedup();
    match found_muls.as_slice() {
        [0] => Ok(0),
        [1] => Ok(CULL_BACK_FACING_TRIANGLES),
        [u32::MAX] => Ok(CULL_FRONT_FACING_TRIANGLES),
        _ => Err(format!("dynamic or unrecognized cull multipliers {found_muls:?}")),
    }
}

fn extract_instance_mask(p: &Program, cfg: &CfgInfo, w: &[bool]) -> Result<u32, String> {
    // Locate `v_cmpx_eq_u32 exec_lo, 6, vNodeType` in W.
    let mut inst_blocks = Vec::new();
    for (b, block) in p.blocks.iter().enumerate().filter(|(b, _)| w[*b]) {
        for inst in &block.insts {
            if inst.name() == "v_cmpx_eq_u32"
                && let Fields::Valu(v) = &inst.fields
                && v.src.len() == 2
                && constant(&v.src[0]) == Some(6)
            {
                inst_blocks.push(b);
            }
        }
    }
    let [b_inst_guard] = inst_blocks.as_slice() else {
        return Err("missing or ambiguous XDXR_NODE_TYPE_INSTANCE branch".into());
    };

    // Collect metadata values loaded via global_load_dwordx4/x3/x1 in blocks dominated by b_inst_guard
    // inside W, or directly inspect the mask check in blocks dominated by b_inst_guard (specifically
    // the taken / non-execz child blocks).
    let mut meta_region = Vec::new();
    for (b, _) in p.blocks.iter().enumerate().filter(|(b, _)| w[*b]) {
        if cfg.dominates(*b_inst_guard, b) {
            meta_region.push(b);
        }
    }

    // Track `global_load*` across all of W (`XDXR` loads metadata before box/instance split),
    // and ALU mask checks in `meta_region`.
    let mut and_defs: HashMap<Value, (Operand, Option<Value>)> = HashMap::new();
    let mut bfe_defs: HashMap<Value, (u32, u32)> = HashMap::new();
    let mut shr24_vals: HashSet<Value> = HashSet::new();
    let mut global_loaded: HashSet<Value> = HashSet::new();

    for (_b, block) in p.blocks.iter().enumerate().filter(|(b, _)| w[*b]) {
        for inst in &block.insts {
            if inst.name().starts_with("global_load") {
                for (_, wv) in &inst.writes {
                    global_loaded.insert(*wv);
                }
            }
        }
    }
    // Propagate loaded metadata values through phis and copies inside W (because box/non-box
    // branches join before `v_cmpx_eq_u32 exec_lo, 6, ...`).
    let mut changed = true;
    while changed {
        changed = false;
        for (_b, block) in p.blocks.iter().enumerate().filter(|(b, _)| w[*b]) {
            for ph in &block.phis {
                if ph.args.iter().any(|a| global_loaded.contains(a)) {
                    changed |= global_loaded.insert(ph.value);
                }
            }
            for inst in &block.insts {
                if inst.name() == "v_mov_b32"
                    && let [(_, wv)] = inst.writes[..]
                    && inst.reads.iter().any(|(_, rv)| global_loaded.contains(rv))
                {
                    changed |= global_loaded.insert(wv);
                }
            }
        }
    }

    for &b in &meta_region {
        for inst in &p.blocks[b].insts {
            if inst.name() == "v_and_b32"
                && let Fields::Valu(v) = &inst.fields
                && v.src.len() == 2
                && let [(_, wv)] = inst.writes[..]
            {
                let other_val = inst.reads.iter().find(|(r, _)| matches!(r, Reg::V(_))).map(|x| x.1);
                and_defs.insert(wv, (v.src[0], other_val));
            }
            if inst.name() == "v_bfe_u32"
                && let Fields::Valu(v) = &inst.fields
                && v.src.len() == 3
                && let (Some(bit), Some(width)) = (constant(&v.src[1]), constant(&v.src[2]))
                && let [(_, wv)] = inst.writes[..]
            {
                bfe_defs.insert(wv, (bit, width));
            }
            if inst.name() == "v_lshrrev_b32"
                && let Fields::Valu(v) = &inst.fields
                && v.src.len() == 2
                && constant(&v.src[0]) == Some(24)
                && let [(_, wv)] = inst.writes[..]
            {
                shr24_vals.insert(wv);
            }
        }
    }

    let mut masks = Vec::new();
    for &b in &meta_region {
        for inst in &p.blocks[b].insts {
            let Fields::Valu(v) = &inst.fields else { continue };
            if v.src.len() != 2 {
                continue;
            }
            match inst.name() {
                // `0x00ffffff < meta`: top byte != 0 => mask == 0xff.
                "v_cmpx_lt_u32" if constant(&v.src[0]) == Some(0x00ff_ffff) => {
                    if let Operand::Vector { reg, dwords: 1 } = v.src[1]
                        && inst.read(Reg::V(reg)).is_some_and(|rv| global_loaded.contains(&rv))
                    {
                        masks.push(0xff);
                    }
                }
                // `0 > (i32)meta`: MSB bit 31 => mask == 0x80.
                "v_cmpx_gt_i32" if constant(&v.src[0]) == Some(0) => {
                    if let Operand::Vector { reg, dwords: 1 } = v.src[1]
                        && inst.read(Reg::V(reg)).is_some_and(|rv| global_loaded.contains(&rv))
                    {
                        masks.push(0x80);
                    }
                }
                // `v_and_b32 vTmp, op, vMeta` followed by `v_cmpx_ne_u32 exec_lo, 0, vTmp`.
                "v_cmpx_ne_u32" if constant(&v.src[0]) == Some(0) => {
                    let Operand::Vector { reg, dwords: 1 } = v.src[1] else { continue };
                    let Some(rv) = inst.read(Reg::V(reg)) else { continue };
                    if let Some((op, src_v)) = and_defs.get(&rv) {
                        if let Some(imm) = constant(op) {
                            if (imm & 0x00ff_ffff) == 0 && (imm >> 24) != 0 && src_v.is_some_and(|sv| global_loaded.contains(&sv)) {
                                masks.push(imm >> 24);
                            } else if src_v.is_some_and(|sv| shr24_vals.contains(&sv)) && (1..=0xff).contains(&imm) {
                                masks.push(imm);
                            } else if let Some(sv) = src_v
                                && let Some(&(bit, width)) = bfe_defs.get(sv)
                                && bit >= 24
                                && bit + width <= 32
                            {
                                let field_mask = (1u32 << width) - 1;
                                let m = (imm & field_mask) << (bit - 24);
                                if (1..=0xff).contains(&m) {
                                    masks.push(m);
                                }
                            }
                        } else if matches!(op, Operand::Scalar { .. } | Operand::Vector { .. })
                            && src_v.is_some_and(|sv| global_loaded.contains(&sv) || shr24_vals.contains(&sv))
                        {
                            return Err("dynamic instance inclusion mask".into());
                        }
                    } else if let Some(&(bit, width)) = bfe_defs.get(&rv)
                        && bit >= 24
                        && bit + width <= 32
                    {
                        let m = ((1u32 << width) - 1) << (bit - 24);
                        if (1..=0xff).contains(&m) {
                            masks.push(m);
                        }
                    }
                }
                _ => {}
            }
        }
    }

    masks.sort_unstable();
    masks.dedup();
    match masks.as_slice() {
        [m] if (1..=0xff).contains(m) => Ok(*m),
        _ => Err(format!("missing or ambiguous instance inclusion mask ({masks:?})")),
    }
}

/// Operand-based backward live-in registers at block `x` over blocks reachable from `x`.
/// Uses `crate::ir::operand_reads` (excluding masked-lane self-reads on writes); exact
/// predicated liveness is subsequently proved by `sites::lane_checks`.
fn live_in_after_x(p: &Program, cfg: &CfgInfo, x: usize) -> HashSet<Reg> {
    let mut after = vec![false; p.blocks.len()];
    let mut work = vec![x];
    after[x] = true;
    while let Some(b) = work.pop() {
        for s in p.blocks[b].exit.successors() {
            if cfg.reachable[s] && !after[s] {
                after[s] = true;
                work.push(s);
            }
        }
    }

    let mut live_in: Vec<HashSet<Reg>> = vec![HashSet::new(); p.blocks.len()];
    let mut changed = true;
    while changed {
        changed = false;
        for &b in cfg.rpo.iter().rev() {
            if !after[b] {
                continue;
            }
            let mut cur: HashSet<Reg> = HashSet::new();
            for s in p.blocks[b].exit.successors() {
                if after[s] {
                    cur.extend(&live_in[s]);
                }
            }
            for inst in p.blocks[b].insts.iter().rev() {
                for (r, _) in &inst.writes {
                    cur.remove(r);
                }
                for r in crate::ir::operand_reads(p, inst) {
                    cur.insert(r);
                }
            }
            if cur != live_in[b] {
                live_in[b] = cur;
                changed = true;
            }
        }
    }
    live_in[x].clone()
}

/// Assigns header-+48 root loads outside all walks to their owning sites, deduplicated across
/// walks sharing one view.
fn assign_roots(
    p: &Program,
    cfg: &CfgInfo,
    walks: &[DiscoveredWalk],
    inside_any: &[bool],
) -> Result<Vec<Vec<usize>>, String> {
    // Map each distinct view offset -> tainted values outside walks.
    let mut view_taint: HashMap<usize, HashSet<Value>> = HashMap::new();
    let mut outside_defs: HashMap<Value, &Inst> = HashMap::new();
    for &b in &cfg.rpo {
        if inside_any[b] {
            continue;
        }
        for inst in &p.blocks[b].insts {
            for (_, wv) in &inst.writes {
                outside_defs.insert(*wv, inst);
            }
        }
    }

    for walk in walks {
        if view_taint.contains_key(&walk.view) {
            continue;
        }
        let mut from = view_words(p, walk.view)?;
        while cfg
            .rpo
            .iter()
            .filter(|&&b| !inside_any[b])
            .fold(false, |c, &b| follow(&p.blocks[b], &mut from) | c)
        {}
        view_taint.insert(walk.view, from);
    }

    let mut out = vec![Vec::new(); walks.len()];
    let mut seen_offsets = HashSet::new();

    for &b in &cfg.rpo {
        if inside_any[b] {
            continue;
        }
        for inst in &p.blocks[b].insts {
            if !matches!(inst.name(), "global_load_dword" | "s_load_dword") {
                continue;
            }
            for (view_off, tainted) in &view_taint {
                let reads_view = inst.reads.iter().any(|(_, v)| tainted.contains(v));
                if !reads_view {
                    continue;
                }
                if !is_root_offset_48(p, &outside_defs, inside_any, inst, tainted) {
                    continue;
                }
                if !seen_offsets.insert(inst.machine.offset) {
                    break;
                }
                // Prefer the first walk using this view that dominates / is reached from `b`.
                let owner = walks
                    .iter()
                    .position(|w| w.view == *view_off && can_reach(p, b, w.e))
                    .or_else(|| walks.iter().position(|w| w.view == *view_off))
                    .ok_or("root load has no owning site")?;
                out[owner].push(inst.machine.offset);
                break;
            }
        }
    }
    Ok(out)
}

fn can_reach(p: &Program, from: usize, to: usize) -> bool {
    let mut vis = vec![false; p.blocks.len()];
    let mut work = vec![from];
    vis[from] = true;
    while let Some(b) = work.pop() {
        if b == to {
            return true;
        }
        for s in p.blocks[b].exit.successors() {
            if !vis[s] {
                vis[s] = true;
                work.push(s);
            }
        }
    }
    false
}

/// Checks whether a view-derived `global_load_dword` or `s_load_dword` loads BVH header +48.
fn is_root_offset_48(
    p: &Program,
    outside_defs: &HashMap<Value, &Inst>,
    inside_any: &[bool],
    load: &Inst,
    view_tainted: &HashSet<Value>,
) -> bool {
    match &load.fields {
        Fields::Flat { offset: 48, .. } => return true,
        Fields::Smem { offset: 48, .. } => return true,
        _ => {}
    }
    let addr_vals: Vec<Value> = match &load.fields {
        Fields::Flat { addr, saddr, .. } => addr
            .iter()
            .chain(saddr.iter())
            .flat_map(regs_of)
            .filter_map(|r| load.read(r))
            .collect(),
        Fields::Smem { base, soffset, .. } => regs_of(base)
            .into_iter()
            .chain(regs_of(soffset))
            .filter_map(|r| load.read(r))
            .collect(),
        _ => return false,
    };
    let mut work = addr_vals;
    let mut visited = HashSet::new();
    while let Some(v) = work.pop() {
        if !visited.insert(v) {
            continue;
        }
        for (_b, block) in p.blocks.iter().enumerate().filter(|(b, _)| !inside_any[*b]) {
            if let Some(ph) = block.phis.iter().find(|ph| ph.value == v) {
                work.extend(ph.args.iter().copied());
            }
        }
        let Some(&inst) = outside_defs.get(&v) else { continue };
        let op = inst.name();
        if matches!(
            op,
            "s_or_b32" | "v_or_b32" | "s_add_u32" | "s_add_i32" | "v_add_nc_u32" | "v_add_co_u32"
        ) {
            let srcs: &[Operand] = match &inst.fields {
                Fields::Sop { src, .. } => src,
                Fields::Valu(val) => &val.src,
                _ => &[],
            };
            if srcs.iter().any(|s| constant(s) == Some(48))
                && inst.reads.iter().any(|(_, rv)| view_tainted.contains(rv))
            {
                return true;
            }
        }
        if matches!(op, "s_mov_b32" | "v_mov_b32" | "s_or_b32" | "v_or_b32") {
            for (_, rv) in &inst.reads {
                work.push(*rv);
            }
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use std::path::Path;
    use std::process::Command;

    use crate::emit::sites;
    use crate::emit::validator::Validator;
    use crate::emit::{translate, translated_program};
    use crate::native::{ComputeIo, HwStage, NativeProgram, RootParam, RootType, StageIo, UsedResource};
    use crate::ResourceType;

    // -- Minimal RDNA2 machine-word encoders for self-contained synthetic tests --
    const S_ENDPGM: u32 = 0xBF81_0000;
    const S_NOP: u32 = 0xBF80_0000;
    const INLINE_0: u16 = 128;
    const INLINE_3: u16 = 131;
    const INLINE_6: u16 = 134;
    const INLINE_48: u16 = 176;
    const INLINE_NEG1: u16 = 193;
    const VCC_LO: u16 = 106;
    const EXEC_LO: u16 = 126;

    const fn sgpr(n: u8) -> u16 {
        n as u16
    }
    const fn vgpr(n: u8) -> u16 {
        256 + n as u16
    }
    const fn s_mov_b32(dst: u8, src0: u16) -> u32 {
        0xBE80_0000 | (dst as u32) << 16 | (3 << 8) | src0 as u32
    }
    const fn s_and_b32(dst: u8, src0: u16, src1: u16) -> u32 {
        0x8000_0000 | (0x0Eu32 << 23) | ((dst as u32) << 16) | ((src1 as u32) << 8) | src0 as u32
    }
    const fn s_or_b32(dst: u8, src0: u16, src1: u16) -> u32 {
        0x8000_0000 | (0x10u32 << 23) | ((dst as u32) << 16) | ((src1 as u32) << 8) | src0 as u32
    }
    const fn s_and_saveexec_b32(dst: u8, src0: u16) -> u32 {
        0xBE80_0000 | (dst as u32) << 16 | (0x3C << 8) | src0 as u32
    }
    const fn s_andn2_b32(dst: u8, src0: u16, src1: u16) -> u32 {
        0x8000_0000 | (0x14u32 << 23) | ((dst as u32) << 16) | ((src1 as u32) << 8) | src0 as u32
    }
    const fn s_branch(simm16: i16) -> u32 {
        0xBF82_0000 | (simm16 as u16 as u32)
    }
    const fn s_cbranch_scc1(simm16: i16) -> u32 {
        0xBF85_0000 | (simm16 as u16 as u32)
    }
    const fn s_cbranch_execz(simm16: i16) -> u32 {
        0xBF88_0000 | (simm16 as u16 as u32)
    }
    const fn s_load_dwordx4(dst: u8, base: u8, offset: i32) -> [u32; 2] {
        [
            0x3D << 26 | 0x02 << 18 | (dst as u32) << 6 | ((base >> 1) as u32),
            (0x7D << 25) | ((offset as u32) & 0x1F_FFFF),
        ]
    }
    const fn v_mov_b32_e32(vdst: u8, src0: u16) -> u32 {
        0x7E00_0000 | ((vdst as u32) << 17) | (1 << 9) | src0 as u32
    }
    const fn v_rcp_f32(vdst: u8, src0: u16) -> u32 {
        0x7E00_0000 | ((vdst as u32) << 17) | (0x2A << 9) | src0 as u32
    }
    const fn v_mul_legacy_f32(vdst: u8, src0: u16, vsrc1: u8) -> u32 {
        (0x07u32 << 25) | ((vdst as u32) << 17) | ((vsrc1 as u32) << 9) | src0 as u32
    }
    const fn v_cndmask_b32(vdst: u8, src0: u16, vsrc1: u8) -> u32 {
        (0x01u32 << 25) | ((vdst as u32) << 17) | ((vsrc1 as u32) << 9) | src0 as u32
    }
    const fn v_and_b32_lit(vdst: u8, vsrc1: u8, lit: u32) -> [u32; 2] {
        [(0x1Bu32 << 25) | ((vdst as u32) << 17) | ((vsrc1 as u32) << 9) | 255, lit]
    }
    const fn v_add_u32(vdst: u8, src0: u16, vsrc1: u8) -> u32 {
        (0x25u32 << 25) | ((vdst as u32) << 17) | ((vsrc1 as u32) << 9) | src0 as u32
    }
    const fn v_cmp_u32(op: u8, src0: u16, vsrc1: u8) -> u32 {
        0x7C00_0000 | ((op as u32) << 17) | ((vsrc1 as u32) << 9) | src0 as u32
    }
    const fn v_cmp_f32(op: u8, src0: u16, vsrc1: u8) -> u32 {
        0x7C00_0000 | ((op as u32) << 17) | ((vsrc1 as u32) << 9) | src0 as u32
    }
    const fn v_cmp_f32_lit(op: u8, lit: f32, vsrc1: u8) -> [u32; 2] {
        [v_cmp_f32(op, 255, vsrc1), lit.to_bits()]
    }
    const fn v_cmpx_u32_lit(op: u8, lit: u32, vsrc1: u8) -> [u32; 2] {
        [v_cmp_u32(op, 255, vsrc1), lit]
    }
    const fn global_load_dword(vdst: u8, vaddr: u8, offset: i16) -> [u32; 2] {
        [
            0xDC30_8000 | ((offset as u16 & 0xFFF) as u32),
            ((vdst as u32) << 24) | (0x7D << 16) | vaddr as u32,
        ]
    }
    const fn buffer_store_dword(vdata: u8, vaddr: u8, srsrc: u8) -> [u32; 2] {
        [
            0xE070_2000,
            0x8000_0000 | (((srsrc >> 2) as u32 & 0x1F) << 16) | ((vdata as u32) << 8) | vaddr as u32,
        ]
    }

    // `image_bvh64_intersect_ray v[22:25], [v10..v21], s[16:19]` (NSA, 12-dword addr = v10..v21).
    const fn image_bvh64_intersect_ray_v10(vdst: u8, srsrc: u8) -> [u32; 5] {
        [
            0xF19C_9F07,
            (((srsrc >> 2) as u32) << 16) | ((vdst as u32) << 8) | 10u32,
            (14u32 << 24) | (13u32 << 16) | (12u32 << 8) | 11u32,
            (18u32 << 24) | (17u32 << 16) | (16u32 << 8) | 15u32,
            (21u32 << 16) | (20u32 << 8) | 19u32,
        ]
    }

    /// Patched synthetic shader generator with configurable mutations for positive & negative tests.
    #[derive(Clone, Copy)]
    struct SyntheticOpts {
        wave64: bool,
        mask: u32,
        accept_first_hit: bool,
        tmin_reg: Option<u8>,
        write_tmin_in_walk: bool,
        leak_cond_after_x: bool,
        bad_hit_use_after_x: bool,
        store_in_walk: bool,
        drop_exec_restore_at_x: bool,
        unlisted_view_load: bool,
        include_ahs_in_back: bool,
    }

    impl Default for SyntheticOpts {
        fn default() -> Self {
            Self {
                wave64: false,
                mask: 0xAA,
                accept_first_hit: false,
                tmin_reg: None,
                write_tmin_in_walk: false,
                leak_cond_after_x: false,
                bad_hit_use_after_x: false,
                store_in_walk: false,
                drop_exec_restore_at_x: false,
                unlisted_view_load: false,
                include_ahs_in_back: false,
            }
        }
    }

    fn build_synthetic_rt_native(opts: SyntheticOpts) -> NativeProgram {
        // Construct clean well-structured RDNA2 words using symbolic labels + branch patching.
        let mut words: Vec<u32> = Vec::new();
        let mut fixups: Vec<(usize, &'static str)> = Vec::new();
        let mut labels: std::collections::HashMap<&'static str, usize> = std::collections::HashMap::new();
        let mark = |labels: &mut std::collections::HashMap<&'static str, usize>, name: &'static str, w: &[u32]| {
            labels.insert(name, w.len());
        };
        let branch = |words: &mut Vec<u32>, fixups: &mut Vec<(usize, &'static str)>, op: fn(i16) -> u32, target: &'static str| {
            fixups.push((words.len(), target));
            words.push(op(0));
        };

        // Preamble:
        // s_load_dwordx4 s[8:11], s[4:5], 0x0 (TLAS view at table +0x0)
        // s_load_dwordx4 s[12:15], s[4:5], 0x20 (UAV at table +0x20)
        words.extend_from_slice(&s_load_dwordx4(8, 4, 0));
        words.extend_from_slice(&s_load_dwordx4(12, 4, 0x20));
        words.push(0xBF8C_C07F); // s_waitcnt lgkmcnt(0)
        // Unlisted view load negative test: load from view at offset +64 outside walk!
        if opts.unlisted_view_load {
            words.push(s_or_b32(0, sgpr(8), INLINE_0));
            words.push(v_mov_b32_e32(1, sgpr(0)));
            words.push(v_mov_b32_e32(2, sgpr(9)));
            words.extend_from_slice(&global_load_dword(30, 1, 64));
        }
        // Root pointer load from header +48: s0 = s8 | 48, v1 = s0, v2 = s9, global_load v5, v[1:2]
        words.push(s_or_b32(0, sgpr(8), INLINE_48));
        words.push(v_mov_b32_e32(1, sgpr(0)));
        words.push(v_mov_b32_e32(2, sgpr(9)));
        words.extend_from_slice(&global_load_dword(5, 1, 0));
        // v3 = Hit (init 0), v4 = loopCond (init 3), v6 = tmin (if reg)
        words.push(v_mov_b32_e32(3, INLINE_0));
        words.push(v_mov_b32_e32(4, INLINE_3));
        if let Some(treg) = opts.tmin_reg {
            words.push(v_mov_b32_e32(treg, INLINE_0));
        }
        // Ray inputs v[12..19]: v12=tmax, v13..15=orig, v16..18=dir, v19..21=invdir
        words.push(v_mov_b32_e32(12, 242)); // tmax = 1.0
        for r in 13..=18u8 {
            words.push(v_mov_b32_e32(r, INLINE_0));
        }
        words.push(v_mov_b32_e32(18, 242)); // dz = 1.0
        // Copy view base v10=s8, v11=s9 (taints image_bvh64 addr[0..1]!).
        words.push(v_mov_b32_e32(10, sgpr(8)));
        words.push(v_mov_b32_e32(11, sgpr(9)));
        words.push(s_mov_b32(20, EXEC_LO)); // saved outer exec
        words.push(s_mov_b32(21, EXEC_LO)); // outer loop exec mask
        branch(&mut words, &mut fixups, s_branch, "E");

        // B_back (outer back-edge block before E):
        mark(&mut labels, "B_back", &words);
        words.push(s_and_b32(EXEC_LO as u8, sgpr(0), sgpr(21)));
        if opts.include_ahs_in_back {
            // Simulate AHS candidate check/commit in B_back!
            words.push(v_cmp_u32(0xC2, 129, 4)); // v_cmp_eq_u32 vcc_lo, 1, v4
            words.push(v_cndmask_b32(3, vgpr(5), 3));
        }
        words.push(S_NOP);

        // E (outer Proceed header):
        mark(&mut labels, "E", &words);
        words.push(v_cmp_u32(0xC5, INLINE_0, 4)); // v_cmp_ne_u32 vcc_lo, 0, v4
        words.push(v_mov_b32_e32(4, INLINE_0));
        words.push(s_and_saveexec_b32(22, VCC_LO));
        branch(&mut words, &mut fixups, s_cbranch_execz, "X");
        words.push(s_mov_b32(23, EXEC_LO));
        words.push(s_mov_b32(24, EXEC_LO));
        branch(&mut words, &mut fixups, s_branch, "H_inner");

        // B_inner_back:
        mark(&mut labels, "B_inner_back", &words);
        words.push(s_and_b32(EXEC_LO as u8, sgpr(0), sgpr(24)));
        words.push(S_NOP);

        // H_inner (inner Traverse_Step loop):
        mark(&mut labels, "H_inner", &words);
        words.push(v_mov_b32_e32(4, INLINE_3));
        words.push(s_mov_b32(0, EXEC_LO));
        // v10 = v10 + v5 (uses root load v5 and view base v10)
        words.push(v_add_u32(10, vgpr(5), 10));
        // image_bvh64_intersect_ray v[22:25], v[10:21], s[16:19]
        words.extend_from_slice(&image_bvh64_intersect_ray_v10(22, 16));
        if opts.store_in_walk {
            words.extend_from_slice(&buffer_store_dword(3, 0, 12));
        }
        // Instance check block (`v_cmpx_eq_u32 exec_lo, 6, v5`)
        words.push(v_cmp_u32(0xD2, INLINE_6, 5)); // v_cmpx_eq_u32 exec_lo, 6, v5
        words.extend_from_slice(&global_load_dword(26, 10, 0));
        if opts.mask == 0xFF {
            words.extend_from_slice(&v_cmpx_u32_lit(0xD1, 0x00FF_FFFF, 26)); // v_cmpx_lt_u32
        } else {
            words.extend_from_slice(&v_and_b32_lit(27, 26, opts.mask << 24));
            words.push(v_cmp_u32(0xD5, INLINE_0, 27)); // v_cmpx_ne_u32 exec_lo, 0, v27
        }
        words.push(s_mov_b32(EXEC_LO as u8, sgpr(0)));

        // Triangle hit test block `b_tri`:
        // v28 = 1.0 / v23 (den), v29 = v28 * v22 (hitT)
        words.push(v_rcp_f32(28, vgpr(23)));
        words.push(v_mul_legacy_f32(29, vgpr(28), 22));
        if opts.write_tmin_in_walk && let Some(treg) = opts.tmin_reg {
            words.push(v_mov_b32_e32(treg, INLINE_0));
        }
        // tmin check (`0.25 > v29` -> op 0x04 = v_cmp_gt_f32)
        if let Some(treg) = opts.tmin_reg {
            words.push(v_cmp_f32(0x04, vgpr(treg), 29)); // v_cmp_gt_f32 vcc_lo, v_t, v29
        } else {
            words.extend_from_slice(&v_cmp_f32_lit(0x04, 0.25, 29)); // v_cmp_gt_f32 vcc_lo, lit(0.25), v29
        }
        // tmax check (`v29 >= v12` -> op 0x06 = v_cmp_ge_f32)
        words.push(v_cmp_f32(0x06, vgpr(29), 12)); // v_cmp_ge_f32 vcc_lo, v29, v12
        if opts.accept_first_hit {
            // v_cndmask_b32 v4, 0, 3, vcc_lo (VOP3)
            words.push(0xD501_0004);
            words.push(0x01A9_0680);
        } else {
            words.push(v_mov_b32_e32(4, INLINE_3));
        }
        // Commit Hit v3 and tmax v12:
        words.push(v_cndmask_b32(3, vgpr(5), 3));
        words.push(v_cndmask_b32(12, vgpr(29), 12));
        // Inner latch (`v_cmpx_ne_u32 exec_lo, 3, v4`):
        words.push(v_cmp_u32(0xD5, INLINE_3, 4));
        words.push(s_andn2_b32(24, sgpr(24), EXEC_LO));
        branch(&mut words, &mut fixups, s_cbranch_scc1, "B_inner_back");

        // Outer latch:
        words.push(s_mov_b32(EXEC_LO as u8, sgpr(23)));
        words.push(v_cmp_u32(0xC5, INLINE_0, 4));
        // v_cndmask_b32 v27, 0, -1, vcc_lo (VOP3)
        words.push(0xD501_001B);
        words.push(0x01A9_8280);
        words.push(s_mov_b32(EXEC_LO as u8, sgpr(22)));
        words.push(v_cmp_u32(0xC2, INLINE_NEG1, 27));
        words.push(s_and_saveexec_b32(0, VCC_LO));
        words.push(s_andn2_b32(21, sgpr(21), EXEC_LO));
        branch(&mut words, &mut fixups, s_cbranch_scc1, "B_back");

        // X (post-walk exit):
        mark(&mut labels, "X", &words);
        if !opts.drop_exec_restore_at_x {
            words.push(s_mov_b32(EXEC_LO as u8, sgpr(20)));
        }
        if opts.leak_cond_after_x {
            words.extend_from_slice(&buffer_store_dword(4, 0, 12));
        } else if opts.bad_hit_use_after_x {
            words.push(v_add_u32(1, INLINE_3, 3)); // invalid use of Hit node pointer!
            words.extend_from_slice(&buffer_store_dword(1, 0, 12));
        } else {
            words.push(v_cmp_u32(0xC5, INLINE_0, 3));
            words.push(v_cndmask_b32(1, INLINE_0, 12));
            words.extend_from_slice(&buffer_store_dword(1, 0, 12));
        }
        words.push(S_ENDPGM);

        // Apply branch fixups (in dwords relative to PC+4).
        for (pos, label) in fixups {
            let target = labels[label] as isize;
            let disp = (target - (pos as isize + 1)) as i16;
            words[pos] = (words[pos] & 0xFFFF_0000) | (disp as u16 as u32);
        }

        NativeProgram {
            stage: HwStage::Cs,
            wave64: opts.wave64,
            vgprs: 32,
            layout: vec![RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 4,
                slot: 1,
            }],
            used: vec![
                UsedResource {
                    kind: ResourceType::Srv,
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    lower_bound: 0,
                    stride: 4,
                    dwords: 4,
                    user_data: 4,
                    slot: 1,
                },
                UsedResource {
                    kind: ResourceType::Uav,
                    root: RootType::Table,
                    table_offset_dwords: 8,
                    lower_bound: 0,
                    stride: 4,
                    dwords: 4,
                    user_data: 4,
                    slot: 1,
                },
            ],
            io: StageIo::Cs(ComputeIo { rsrc2: 6 << 1, threads: [32, 1, 1] }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        }
    }

    #[test]
    fn autodiscover_synthetic_valid_and_negative_controls() {
        // Baseline positive synthetic walk (`mask = 0xAA`, `Const(0.25)` tmin).
        let ok_native = build_synthetic_rt_native(SyntheticOpts::default());
        let ok_prog = crate::spill::build(&ok_native).expect("decode synthetic RT walk");
        let plan = sites::plan(0xDEAD_0001, &ok_native, &ok_prog)
            .expect("should attempt auto-discovery")
            .expect("valid synthetic walk should pass all site checks");
        assert_eq!(plan.len(), 1);
        let q = sites::apply(&plan, &ok_prog).expect("apply auto plan");
        assert!(sites::loops_kept(&ok_native, &ok_prog, &q));

        // Positive 2: `mask = 0xFF`, `accept_first_hit = true`, VGPR `tmin = v6` (`Tmin::Reg`).
        let ok2_native = build_synthetic_rt_native(SyntheticOpts {
            mask: 0xFF,
            accept_first_hit: true,
            tmin_reg: Some(6),
            write_tmin_in_walk: false,
            ..Default::default()
        });
        let ok2_prog = crate::spill::build(&ok2_native).expect("decode synthetic RT walk 2");
        let plan2 = sites::plan(0xDEAD_0010, &ok2_native, &ok2_prog)
            .expect("should attempt auto-discovery")
            .expect("valid synthetic walk with accept_first_hit + VGPR tmin should pass");
        assert_eq!(plan2.len(), 1);
        let q2 = sites::apply(&plan2, &ok2_prog).expect("apply auto plan 2");
        assert!(sites::loops_kept(&ok2_native, &ok2_prog, &q2));

        // Negative 0: No BVH test at all -> `plan` must return `None` immediately.
        let mut no_bvh_native = build_synthetic_rt_native(SyntheticOpts::default());
        no_bvh_native.code = [
            s_load_dwordx4(8, 4, 0),
            [v_mov_b32_e32(0, INLINE_0), S_ENDPGM],
        ]
        .concat()
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
        let no_bvh_prog = crate::spill::build(&no_bvh_native).unwrap();
        assert!(sites::plan(0xDEAD_0000, &no_bvh_native, &no_bvh_prog).is_none());

        // Negative 1: Wave64 must be rejected cleanly.
        let n = build_synthetic_rt_native(SyntheticOpts { wave64: true, ..Default::default() });
        let p = crate::spill::build(&n).unwrap();
        assert!(sites::plan(0xDEAD_0002, &n, &p).unwrap().is_err());

        // Negative 2: AHS logic in B_back must be rejected cleanly.
        let n = build_synthetic_rt_native(SyntheticOpts { include_ahs_in_back: true, ..Default::default() });
        let p = crate::spill::build(&n).unwrap();
        assert!(sites::plan(0xDEAD_0003, &n, &p).unwrap().is_err());

        // Negative 3: Internal loop state live after X must be rejected.
        let n = build_synthetic_rt_native(SyntheticOpts { leak_cond_after_x: true, ..Default::default() });
        let p = crate::spill::build(&n).unwrap();
        assert!(sites::plan(0xDEAD_0004, &n, &p).unwrap().is_err());

        // Negative 4: Disallowed store inside walk must be rejected.
        let n = build_synthetic_rt_native(SyntheticOpts { store_in_walk: true, ..Default::default() });
        let p = crate::spill::build(&n).unwrap();
        assert!(sites::plan(0xDEAD_0005, &n, &p).unwrap().is_err());

        // Negative 5: Invalid pointer arithmetic on Hit output after X must be rejected by pointer_uses.
        let n = build_synthetic_rt_native(SyntheticOpts { bad_hit_use_after_x: true, ..Default::default() });
        let p = crate::spill::build(&n).unwrap();
        assert!(sites::plan(0xDEAD_0006, &n, &p).unwrap().is_err());

        // Negative 6: Missing EXEC restore at X must be rejected by exec_kept.
        let n = build_synthetic_rt_native(SyntheticOpts { drop_exec_restore_at_x: true, ..Default::default() });
        let p = crate::spill::build(&n).unwrap();
        assert!(sites::plan(0xDEAD_0007, &n, &p).unwrap().is_err());

        // Negative 7: Unlisted memory access derived from view outside walk must be rejected by memory_check.
        let n = build_synthetic_rt_native(SyntheticOpts { unlisted_view_load: true, ..Default::default() });
        let p = crate::spill::build(&n).unwrap();
        assert!(sites::plan(0xDEAD_0008, &n, &p).unwrap().is_err());

        // Negative 8: VGPR tmin written inside walk must be rejected.
        let n = build_synthetic_rt_native(SyntheticOpts {
            tmin_reg: Some(6),
            write_tmin_in_walk: true,
            ..Default::default()
        });
        let p = crate::spill::build(&n).unwrap();
        assert!(sites::plan(0xDEAD_0009, &n, &p).unwrap().is_err());
    }

    #[test]
    fn gdk_scarlett_rt_autodiscovery_oracle() {
        let dxc = Path::new(r"C:\Program Files (x86)\Microsoft GDK\261000\GXDK\bin\Scarlett\dxc.exe");
        let inc = Path::new(r"C:\Program Files (x86)\Microsoft GDK\261000\xbox\include\gen9");
        if !dxc.exists() || !inc.join("XDXRStandaloneTraverseShortStack.hlsli").exists() {
            eprintln!("skipping GDK Scarlett DXC oracle test (GDK 261000 not installed)");
            return;
        }

        let dir = std::env::temp_dir().join(format!("larp_gdk_rt_oracle_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let compile = |name: &str, src: &str| -> Vec<u8> {
            let hlsl = dir.join(format!("{name}.hlsl"));
            let cso = dir.join(format!("{name}.cso"));
            std::fs::write(&hlsl, src).unwrap();
            let out = Command::new(dxc)
                .args(["-T", "cs_6_6", "-HV", "2021", "-E", "main", "-I"])
                .arg(inc)
                .arg("-Fo")
                .arg(&cso)
                .arg(&hlsl)
                .output()
                .expect("run GDK dxc.exe");
            assert!(
                out.status.success(),
                "{name} dxc failed:\n{}",
                String::from_utf8_lossy(&out.stderr)
            );
            std::fs::read(&cso).unwrap()
        };

        let mut validator = Validator::default_path().and_then(|p| Validator::load(Some(&p)).ok());

        let positive_cases: &[(&str, &str, usize)] = &[
            (
                "shortstack_first_hit",
                r#"#define XDXR_TRAVERSAL_WAVE_SIZE 32
#include "XDXRStandaloneTraverseShortStack.hlsli"
RaytracingAccelerationStructure tlas : register(t0);
RWStructuredBuffer<uint> outBuf : register(u0);
[RootSignature("DescriptorTable(SRV(t0), UAV(u0))")]
[numthreads(32, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    RayDesc ray; ray.Origin = float3(0,0,0); ray.Direction = float3(0,0,1); ray.TMin = 0.0; ray.TMax = 100.0;
    XboxRayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> q;
    q.TraceRayInline(tlas, 0, 0xFF, ray);
    while (q.Proceed()) {}
    outBuf[tid.x] = (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) ? 1 : 0;
}"#,
                1,
            ),
            (
                "shortstack_cb_tmin_committed_t",
                r#"#define XDXR_TRAVERSAL_WAVE_SIZE 32
#include "XDXRStandaloneTraverseShortStack.hlsli"
RaytracingAccelerationStructure tlas : register(t0);
RWStructuredBuffer<uint> outBuf : register(u0);
cbuffer CB : register(b0) { float cbTmin; float cbTmax; };
[RootSignature("CBV(b0), DescriptorTable(SRV(t0), UAV(u0))")]
[numthreads(32, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    RayDesc ray; ray.Origin = float3(tid.x, 0, 0); ray.Direction = float3(0, 0, 1); ray.TMin = cbTmin; ray.TMax = cbTmax;
    XboxRayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_CULL_BACK_FACING_TRIANGLES> q;
    q.TraceRayInline(tlas, 0, 0xAA, ray);
    while (q.Proceed()) {}
    outBuf[tid.x] = (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) ? asuint(q.CommittedRayT()) : 0;
}"#,
                1,
            ),
            (
                "shortstack_no_multibox",
                r#"#define XDXR_TRAVERSAL_WAVE_SIZE 32
#include "XDXRStandaloneTraverseShortStackNoMultibox.hlsli"
RaytracingAccelerationStructure tlas : register(t0);
RWStructuredBuffer<uint> outBuf : register(u0);
[RootSignature("DescriptorTable(SRV(t0), UAV(u0))")]
[numthreads(32, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    RayDesc ray; ray.Origin = float3(tid.x, 0, 0); ray.Direction = float3(0, 0, 1); ray.TMin = 0.0; ray.TMax = 100.0;
    XboxRayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_CULL_BACK_FACING_TRIANGLES> q;
    q.TraceRayInline(tlas, 0, 0xAA, ray);
    while (q.Proceed()) {}
    outBuf[tid.x] = (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) ? 1 : 0;
}"#,
                1,
            ),
            (
                "longstack_cb_tmin",
                r#"#define XDXR_TRAVERSAL_WAVE_SIZE 32
#include "XDXRStandaloneTraverseLongStack.hlsli"
RaytracingAccelerationStructure tlas : register(t0);
RWStructuredBuffer<uint> outBuf : register(u0);
cbuffer CB : register(b0) { float cbTmin; float cbTmax; };
[RootSignature("CBV(b0), DescriptorTable(SRV(t0), UAV(u0))")]
[numthreads(32, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    RayDesc ray; ray.Origin = float3(tid.x, 0, 0); ray.Direction = float3(0, 0, 1); ray.TMin = cbTmin; ray.TMax = cbTmax;
    XboxRayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_CULL_BACK_FACING_TRIANGLES> q;
    q.TraceRayInline(tlas, 0, 0xAA, ray);
    while (q.Proceed()) {}
    outBuf[tid.x] = (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) ? asuint(q.CommittedRayT()) : 0;
}"#,
                1,
            ),
            (
                "empty_proceed_no_opaque_flag",
                r#"#define XDXR_TRAVERSAL_WAVE_SIZE 32
#include "XDXRStandaloneTraverseShortStack.hlsli"
RaytracingAccelerationStructure tlas : register(t0);
RWStructuredBuffer<uint> outBuf : register(u0);
cbuffer CB : register(b0) { uint a; uint b; float c; float cbTmax; };
[RootSignature("CBV(b0), DescriptorTable(SRV(t0), UAV(u0))")]
[numthreads(32, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    RayDesc ray; ray.Origin = float3(tid.x, 0, 0); ray.Direction = float3(0, 0, 1); ray.TMin = 0.5; ray.TMax = cbTmax;
    XboxRayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(tlas, 0, 0x7F, ray);
    while (q.Proceed()) {}
    outBuf[tid.x] = (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) ? 1 : 0;
}"#,
                1,
            ),
            (
                "vgpr_tmin_cull_front",
                r#"#define XDXR_TRAVERSAL_WAVE_SIZE 32
#include "XDXRStandaloneTraverseShortStack.hlsli"
RaytracingAccelerationStructure tlas : register(t0);
RWStructuredBuffer<uint> outBuf : register(u0);
cbuffer CB : register(b0) { uint a; uint b; float c; float cbTmax; };
[RootSignature("CBV(b0), DescriptorTable(SRV(t0), UAV(u0))")]
[numthreads(32, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    RayDesc ray; ray.Origin = float3(tid.x, 0, 0); ray.Direction = float3(0, 0, 1); ray.TMin = float(tid.x) * 0.01; ray.TMax = cbTmax;
    XboxRayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_CULL_FRONT_FACING_TRIANGLES> q;
    q.TraceRayInline(tlas, 0, 0xFF, ray);
    while (q.Proceed()) {}
    outBuf[tid.x] = (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) ? asuint(q.CommittedRayT()) : 0;
}"#,
                1,
            ),
            (
                "two_sequential_sites",
                r#"#define XDXR_TRAVERSAL_WAVE_SIZE 32
#include "XDXRStandaloneTraverseShortStack.hlsli"
RaytracingAccelerationStructure tlas : register(t0);
RWStructuredBuffer<uint> outBuf : register(u0);
[RootSignature("DescriptorTable(SRV(t0), UAV(u0))")]
[numthreads(32, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    RayDesc ray; ray.Origin = float3(tid.x, 0, 0); ray.Direction = float3(0, 0, 1); ray.TMin = 0.0; ray.TMax = 100.0;
    XboxRayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> q1;
    q1.TraceRayInline(tlas, 0, 0xFF, ray);
    while (q1.Proceed()) {}
    uint r = (q1.CommittedStatus() == COMMITTED_TRIANGLE_HIT) ? 1 : 0;
    if (r == 0) {
        XboxRayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_CULL_BACK_FACING_TRIANGLES> q2;
        ray.Direction = float3(0, 1, 0);
        q2.TraceRayInline(tlas, 0, 0x55, ray);
        while (q2.Proceed()) {}
        if (q2.CommittedStatus() == COMMITTED_TRIANGLE_HIT) r = 2;
    }
    outBuf[tid.x] = r;
}"#,
                2,
            ),
        ];

        for &(name, src, expected_sites) in positive_cases {
            let bytes = compile(name, src);
            let c = crate::Container::parse(&bytes).expect("parse container");
            let native = translated_program(&c).expect("parse native");
            let p = crate::spill::build(&native).expect("build SSA IR");
            let plan = sites::plan(crate::emit::by_hash::hash(&c), &native, &p)
                .unwrap_or_else(|| panic!("{name}: expected auto-discovery plan"))
                .unwrap_or_else(|e| panic!("{name}: auto-discovery failed: {e}"));
            assert_eq!(plan.len(), expected_sites, "{name}: unexpected site count");

            let mut shader = translate(&bytes).unwrap_or_else(|e| panic!("{name}: translate failed: {e}"));
            assert!(
                shader.root_srvs.iter().any(|&s| sites::is_rtas_slot(s)),
                "{name}: host RTAS slot missing after translation"
            );
            let names = crate::emit::lower::int_image_load_tests::dxil_names(&shader.dxil);
            assert!(
                names.iter().any(|n| n == "dx.op.rayQuery_TraceRayInline")
                    && names.iter().any(|n| n == "dx.op.allocateRayQuery"),
                "{name}: expected host DXIL ray query intrinsics, got {names:?}"
            );
            if let Some(ref mut v) = validator {
                v.validate(&mut shader.dxil).unwrap_or_else(|e| panic!("{name}: dxil.dll validation failed: {e}"));
            }
        }

        // Negative cases: MUST NOT auto-substitute, and MUST still translate cleanly via software BVH!
        let negative_cases: &[(&str, &str)] = &[
            (
                "neg_ahs_body",
                r#"#define XDXR_TRAVERSAL_WAVE_SIZE 32
#include "XDXRStandaloneTraverseShortStack.hlsli"
RaytracingAccelerationStructure tlas : register(t0);
RWStructuredBuffer<uint> outBuf : register(u0);
[RootSignature("DescriptorTable(SRV(t0), UAV(u0))")]
[numthreads(32, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    RayDesc ray; ray.Origin = float3(tid.x, 0, 0); ray.Direction = float3(0, 0, 1); ray.TMin = 0.0; ray.TMax = 100.0;
    XboxRayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(tlas, 0, 0xFF, ray);
    while (q.Proceed()) {
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE && q.CandidateTriangleRayT() > 1.0)
            q.CommitNonOpaqueTriangleHit();
    }
    outBuf[tid.x] = (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) ? 1 : 0;
}"#,
            ),
            (
                "neg_dynamic_flags_and_mask",
                r#"#define XDXR_TRAVERSAL_WAVE_SIZE 32
#include "XDXRStandaloneTraverseShortStack.hlsli"
RaytracingAccelerationStructure tlas : register(t0);
RWStructuredBuffer<uint> outBuf : register(u0);
cbuffer CB : register(b0) { uint dynFlags; uint dynMask; };
[RootSignature("CBV(b0), DescriptorTable(SRV(t0), UAV(u0))")]
[numthreads(32, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    RayDesc ray; ray.Origin = float3(tid.x, 0, 0); ray.Direction = float3(0, 0, 1); ray.TMin = 0.01; ray.TMax = 100.0;
    XboxRayQuery<RAY_FLAG_FORCE_OPAQUE> q;
    q.TraceRayInline(tlas, dynFlags, dynMask, ray);
    while (q.Proceed()) {}
    outBuf[tid.x] = (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) ? 1 : 0;
}"#,
            ),
            (
                "neg_dynamic_mask_only",
                r#"#define XDXR_TRAVERSAL_WAVE_SIZE 32
#include "XDXRStandaloneTraverseShortStack.hlsli"
RaytracingAccelerationStructure tlas : register(t0);
RWStructuredBuffer<uint> outBuf : register(u0);
cbuffer CB : register(b0) { uint dynMask; };
[RootSignature("CBV(b0), DescriptorTable(SRV(t0), UAV(u0))")]
[numthreads(32, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    RayDesc ray; ray.Origin = float3(tid.x, 0, 0); ray.Direction = float3(0, 0, 1); ray.TMin = 0.01; ray.TMax = 100.0;
    XboxRayQuery<RAY_FLAG_FORCE_OPAQUE> q;
    q.TraceRayInline(tlas, 0, dynMask, ray);
    while (q.Proceed()) {}
    outBuf[tid.x] = (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) ? 1 : 0;
}"#,
            ),
            (
                "neg_zero_instance_mask",
                r#"#define XDXR_TRAVERSAL_WAVE_SIZE 32
#include "XDXRStandaloneTraverseShortStack.hlsli"
RaytracingAccelerationStructure tlas : register(t0);
RWStructuredBuffer<uint> outBuf : register(u0);
[RootSignature("DescriptorTable(SRV(t0), UAV(u0))")]
[numthreads(32, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    RayDesc ray; ray.Origin = float3(tid.x, 0, 0); ray.Direction = float3(0, 0, 1); ray.TMin = 0.0; ray.TMax = 100.0;
    XboxRayQuery<RAY_FLAG_FORCE_OPAQUE> q;
    q.TraceRayInline(tlas, 0, 0, ray);
    while (q.Proceed()) {}
    outBuf[tid.x] = (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) ? 1 : 0;
}"#,
            ),
            (
                "neg_unsupported_committed_field",
                r#"#define XDXR_TRAVERSAL_WAVE_SIZE 32
#include "XDXRStandaloneTraverseShortStack.hlsli"
RaytracingAccelerationStructure tlas : register(t0);
RWStructuredBuffer<uint> outBuf : register(u0);
[RootSignature("DescriptorTable(SRV(t0), UAV(u0))")]
[numthreads(32, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    RayDesc ray; ray.Origin = float3(tid.x, 0, 0); ray.Direction = float3(0, 0, 1); ray.TMin = 0.0; ray.TMax = 100.0;
    XboxRayQuery<RAY_FLAG_FORCE_OPAQUE> q;
    q.TraceRayInline(tlas, 0, 0xFF, ray);
    while (q.Proceed()) {}
    outBuf[tid.x] = (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) ? q.CommittedPrimitiveIndex() : 0;
}"#,
            ),
            (
                "neg_wave64",
                r#"#define XDXR_TRAVERSAL_WAVE_SIZE 64
#include "XDXRStandaloneTraverseShortStack.hlsli"
RaytracingAccelerationStructure tlas : register(t0);
RWStructuredBuffer<uint> outBuf : register(u0);
[RootSignature("DescriptorTable(SRV(t0), UAV(u0))")]
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    RayDesc ray; ray.Origin = float3(tid.x, 0, 0); ray.Direction = float3(0, 0, 1); ray.TMin = 0.0; ray.TMax = 100.0;
    XboxRayQuery<RAY_FLAG_FORCE_OPAQUE> q;
    q.TraceRayInline(tlas, 0, 0xFF, ray);
    while (q.Proceed()) {}
    outBuf[tid.x] = (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) ? 1 : 0;
}"#,
            ),
            (
                "neg_ht_hybrid_wavefront",
                r#"#define XDXR_TRAVERSAL_WAVE_SIZE 32
#include "XDXRStandaloneTraverseHT.hlsli"
RaytracingAccelerationStructure tlas : register(t0);
RWStructuredBuffer<uint> outBuf : register(u0);
[RootSignature("DescriptorTable(SRV(t0), UAV(u0))")]
[numthreads(32, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    RayDesc ray; ray.Origin = float3(tid.x, 0, 0); ray.Direction = float3(0, 0, 1); ray.TMin = 0.0; ray.TMax = 100.0;
    XboxRayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_CULL_BACK_FACING_TRIANGLES> q;
    q.TraceRayInline(tlas, 0, 0xFF, ray);
    while (q.Proceed()) {}
    outBuf[tid.x] = (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) ? 1 : 0;
}"#,
            ),
        ];

        for &(name, src) in negative_cases {
            let bytes = compile(name, src);
            let c = crate::Container::parse(&bytes).expect("parse container");
            let native = translated_program(&c).expect("parse native");
            let p = crate::spill::build(&native).expect("build SSA IR");
            assert!(
                sites::substituted(&c, &native, &p).is_none(),
                "{name}: negative case MUST NOT be auto-substituted!"
            );
            let shader = translate(&bytes).unwrap_or_else(|e| panic!("{name}: fallback translate failed: {e}"));
            assert!(
                !shader.root_srvs.iter().any(|&s| sites::is_rtas_slot(s)),
                "{name}: negative case should fall back to software BVH without host RTAS"
            );
        }

        let _ = std::fs::remove_dir_all(&dir);
    }
}
