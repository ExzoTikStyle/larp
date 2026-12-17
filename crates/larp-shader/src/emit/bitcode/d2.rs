//! Mesh memory fences and same-block widening of read-only raw SRV loads.
//! Neither pass edits edges, terminators or the set of blocks.

use super::*;

const BARRIER_SYNC: u32 = 1;
const UAV: u32 = 2 | 4;
const TGSM: u32 = 8;

#[derive(Clone, Copy)]
struct Load {
    id: u32,
    pos: usize,
    func: u32,
    handle: V,
    base: Option<V>,
    offset: u32,
    width: u32,
    limit: u32,
}

impl Load {
    fn key(self) -> (u32, V, Option<V>, u32) {
        (self.func, self.handle, self.base, self.offset)
    }
}

impl Module {
    fn is_tgsm(&self, ptr: V) -> bool {
        matches!(self.types[self.type_of(ptr).0 as usize], TypeDef::Ptr(_, 3))
    }

    // Include reads too: a write following a sync must not race an earlier
    // read. Unknown effects conservatively keep both classes of fence.
    fn mesh_access(&self, id: u32, effects: &[Effect]) -> u32 {
        match &self.insts[id as usize].op {
            Op::Load(p) | Op::Store(p, _) | Op::AtomicRmw(_, p, _) | Op::CmpXchg(p, _, _) => {
                if self.is_tgsm(*p) {
                    TGSM
                } else if self.class(effects, id) == Effect::Pure {
                    0
                } else {
                    UAV | TGSM
                }
            }
            Op::Call(f, args) => {
                let name = self.funcs[*f as usize].name.as_str();
                match name {
                    "dx.op.barrier"
                    | "dx.op.setMeshOutputCounts"
                    | "dx.op.emitIndices"
                    | "dx.op.storeVertexOutput.f32"
                    | "dx.op.storeVertexOutput.i32"
                    | "dx.op.storePrimitiveOutput.f32"
                    | "dx.op.storePrimitiveOutput.i32" => 0,
                    _ if name.starts_with("dx.op.atomic")
                        || name.starts_with("dx.op.rawBufferStore.")
                        || name.starts_with("dx.op.bufferStore.")
                        || name.starts_with("dx.op.textureStore.") =>
                    {
                        UAV
                    }
                    _ => match effects[*f as usize] {
                        Effect::Pure | Effect::Lanes => 0,
                        Effect::Reads if args.get(1).is_some_and(|&h| self.read_only_handle(h)) => {
                            0
                        }
                        Effect::Reads => UAV,
                        Effect::Writes => UAV | TGSM,
                    },
                }
            }
            _ => 0,
        }
    }

    /// Keep mesh rendezvous (including those around setMeshOutputCounts).
    /// A fence is redundant only when no path to it accesses that memory.
    pub(super) fn pass_barrier(&mut self) -> bool {
        let Some(&barrier) = self.func_ids.get("dx.op.barrier") else {
            return false;
        };
        let effects = self.effects();
        let reached = self.reached();
        let mut incoming = vec![0; self.blocks.len()];
        let mut outgoing = vec![0; self.blocks.len()];
        let mut work = Vec::new();
        for (b, block) in self.blocks.iter().enumerate() {
            if reached[b] {
                for &id in &block.body {
                    outgoing[b] |= self.mesh_access(id, &effects);
                }
                if outgoing[b] != 0 {
                    work.push(b);
                }
            }
        }
        // A back edge can bring a later access to the first barrier in
        // a loop. Each outgoing bit can enter the worklist only once.
        while let Some(b) = work.pop() {
            for &next in successors(self.blocks[b].term).iter() {
                incoming[next] |= outgoing[b];
                if incoming[next] & !outgoing[next] != 0 {
                    outgoing[next] |= incoming[next];
                    work.push(next);
                }
            }
        }
        let mut changed = false;
        for (b, mut seen) in incoming.into_iter().enumerate() {
            if !reached[b] {
                continue;
            }
            let mut remove = Vec::new();
            for pos in 0..self.blocks[b].body.len() {
                let id = self.blocks[b].body[pos];
                let op = &self.insts[id as usize].op;
                if let Op::Call(f, args) = op
                    && *f == barrier
                    && args.len() == 2
                    && self.int_k(args[0]) == Some((32, 80))
                    && let Some((32, mode @ 1..=15)) = self.int_k(args[1])
                {
                    let mode = mode as u32;
                    let keep = mode & (BARRIER_SYNC | seen);
                    // DXIL requires a memory fence with execution sync.
                    if keep == mode || keep == BARRIER_SYNC {
                        continue;
                    }
                    if keep == 0 {
                        remove.push(id);
                    } else {
                        let flags = self.i32(keep);
                        if let Op::Call(_, args) = &mut self.insts[id as usize].op {
                            args[1] = flags;
                        }
                    }
                    changed = true;
                } else {
                    seen |= self.mesh_access(id, &effects);
                }
            }
            if !remove.is_empty() {
                self.blocks[b].body.retain(|id| !remove.contains(id));
            }
        }
        changed
    }

    /// A read may pass an LDS write, but never a barrier, discard, UAV
    /// write, unknown effect, or a store to an unrecognized address space.
    fn cuts_segment(&self, id: u32, effects: &[Effect]) -> bool {
        match self.insts[id as usize].op {
            Op::Store(p, _) | Op::AtomicRmw(_, p, _) | Op::CmpXchg(p, _, _) => !self.is_tgsm(p),
            Op::Call(f, _) => effects[f as usize] == Effect::Writes,
            _ => false,
        }
    }

    fn srv_load(&self, id: u32, pos: usize, used: u32, ff: &FixedFuncs) -> Option<Load> {
        let Op::Call(func, args) = &self.insts[id as usize].op else {
            return None;
        };
        let f = &self.funcs[*func as usize];
        if f.attr != Some(Attr::ReadOnly)
            || !matches!(
                f.name.as_str(),
                "dx.op.rawBufferLoad.i32" | "dx.op.rawBufferLoad.f32"
            )
        {
            return None;
        }
        let width = match self.raw_load_mask(args)? {
            1 => 1,
            3 => 2,
            7 => 3,
            _ => return None,
        };
        if used == 0 || used > width || !self.is_undef(args[3]) {
            return None;
        }
        let (32, align @ (4 | 8 | 16)) = self.int_k(args[5])? else {
            return None;
        };
        if u64::from(self.known_align(args[2], 12)) < align {
            return None;
        }
        let handle = args[1];
        let heap = self.func_ids.get("dx.op.createHandleFromHeap").copied();
        let kind = self.coalesce_handle_kind(handle, ff, heap, true)?;
        // Use the effective address. Two separate clamps (or guarded
        // view shifts) can turn consecutive addresses into equal ones.
        let off = args[2];
        let (base, offset) = self.decompose_raw_offset(off);
        if self.known_u32_max(off, 12) > 0x7fff_ffc0 {
            return None;
        }
        let limit = match kind {
            CoalesceHandle::HostTable => 4,
            CoalesceHandle::AlignedGranule16 => {
                if base.is_some_and(|v| self.known_align(v, 12) < 16) {
                    return None;
                }
                4 - (offset % 16) / 4
            }
        };
        Some(Load {
            id,
            pos,
            func: *func,
            handle,
            base,
            offset,
            width,
            limit,
        })
    }

    /// Widen contiguous x1/x2/x3 reads without speculating across edges.
    pub(super) fn deschoist_merge_srv_loads(&mut self) -> bool {
        if self.blocks.is_empty()
            || !self
                .funcs
                .iter()
                .any(|f| f.name.starts_with("dx.op.rawBufferLoad."))
        {
            return false;
        }
        let effects = self.effects();
        let ff = self.fixed_funcs();
        let tree = self.dominator_tree();
        // One past the highest extracted lane. The status field and
        // aggregate uses (including phis) disqualify the entire load.
        let mut used = vec![0u32; self.insts.len()];
        let mut defs = vec![None; self.insts.len()];
        for &b in &tree.order {
            let block = &self.blocks[b];
            for &id in &block.phis {
                defs[id as usize] = Some((b, 0));
            }
            for (pos, &id) in block.body.iter().enumerate() {
                defs[id as usize] = Some((b, pos + 1));
            }
            for &id in block.phis.iter().chain(&block.body) {
                match &self.insts[id as usize].op {
                    Op::Extract(V::Inst(src), lane) if *lane < 4 => {
                        let n = &mut used[*src as usize];
                        *n = (*n).max(lane + 1);
                    }
                    op => for_each_operand(op, |v| {
                        if let V::Inst(src) = v {
                            used[src as usize] = u32::MAX;
                        }
                    }),
                }
            }
            if let Some(Term::CondBr(V::Inst(src), ..)) = block.term {
                used[src as usize] = u32::MAX;
            }
        }

        let mut rewrite = vec![None; self.insts.len()];
        let mut changed = false;
        let mut segment = Vec::new();
        for &b in &tree.order {
            let mut start = 0;
            while start < self.blocks[b].body.len() {
                segment.clear();
                let body = &self.blocks[b].body;
                while start < body.len() {
                    let pos = start;
                    start += 1;
                    let id = body[pos];
                    if self.cuts_segment(id, &effects) {
                        break;
                    }
                    if let Some(load) = self.srv_load(id, pos, used[id as usize], &ff) {
                        segment.push(load);
                    }
                }
                if segment.len() < 2 {
                    continue;
                }
                segment.sort_unstable_by_key(|load| (load.key(), load.pos));
                for (i, &first) in segment.iter().enumerate() {
                    if rewrite[first.id as usize].is_some() || first.width >= first.limit {
                        continue;
                    }
                    // Earliest legal insertion point. A phi is available at
                    // entry; other blocks must dominate this one.
                    let mut earliest = 0;
                    for_each_operand(&self.insts[first.id as usize].op, |v| {
                        if let V::Inst(src) = v {
                            match defs[src as usize] {
                                Some((block, after)) if block == b => {
                                    earliest = earliest.max(after)
                                }
                                Some((block, _)) if dominates(&tree.idom, block, b) => {}
                                _ => earliest = usize::MAX,
                            }
                        }
                    });
                    if earliest > first.pos {
                        continue;
                    }
                    let mut anchor = first.pos;
                    let mut width = first.width;
                    for next in &segment[i + 1..] {
                        if width == first.limit {
                            break;
                        }
                        let Some(want) = first.offset.checked_add(4 * width) else {
                            break;
                        };
                        let key = (first.func, first.handle, first.base, want);
                        if next.key() > key {
                            break;
                        }
                        if next.key() != key
                            || next.pos < earliest
                            || rewrite[next.id as usize].is_some()
                            || width + next.width > first.limit
                        {
                            continue;
                        }
                        rewrite[next.id as usize] = Some((first.id, width));
                        width += next.width;
                        anchor = anchor.min(next.pos);
                    }
                    if width == first.width {
                        continue;
                    }
                    // The old anchor is one of the removed calls. Swapping
                    // leaves all other positions valid for the next group.
                    self.blocks[b].body.swap(first.pos, anchor);
                    let mask = self.i8((1 << width) - 1);
                    if let Op::Call(_, args) = &mut self.insts[first.id as usize].op {
                        args[4] = mask;
                    }
                    changed = true;
                }
            }
        }
        if changed {
            for block in &mut self.blocks {
                block.body.retain(|&id| rewrite[id as usize].is_none());
                for &id in &block.body {
                    let op = &mut self.insts[id as usize].op;
                    if let Op::Extract(V::Inst(src), lane) = op
                        && let Some((wide, base)) = rewrite[*src as usize]
                    {
                        *src = wide;
                        *lane += base;
                    }
                }
            }
        }
        changed
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::bitcode::Rmw;
    use crate::emit::shader::Shader;

    fn shared(s: &mut Shader) -> V {
        s.lds_dwords = 16;
        let lds = s.lds();
        let zero = s.m.i32(0);
        s.m.element(s.entry, lds, zero)
    }

    fn barrier(s: &mut Shader, mode: u32) -> V {
        let flags = s.m.i32(mode);
        s.op(
            s.entry,
            "barrier",
            Attr::NoDuplicate,
            s.t.void,
            80,
            &[flags],
        )
    }

    fn store_uav(s: &mut Shader, b: usize, v: V) {
        let h = s.root_uav_handle(0);
        let zero = s.m.i32(0);
        let undef = s.m.undef(s.t.i32);
        let mask = s.m.i8(1);
        let align = s.m.i32(4);
        s.op(
            b,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            s.t.void,
            140,
            &[h, zero, undef, v, undef, undef, undef, mask, align],
        );
    }

    fn args(m: &Module, v: V) -> &[V] {
        let V::Inst(i) = v else {
            panic!("expected instruction, got {v:?}")
        };
        let Op::Call(_, args) = &m.insts[i as usize].op else {
            panic!("expected call {i}")
        };
        args
    }

    #[test]
    fn mesh_keeps_sync_and_fences_only_the_memory_in_use() {
        for (lds, uav, expected) in [(true, false, 9), (false, true, 3), (true, true, 11)] {
            let mut s = Shader::new(false);
            let b = s.entry;
            let one = s.m.i32(1);
            if lds {
                let ptr = shared(&mut s);
                s.m.store(b, ptr, one);
            }
            if uav {
                store_uav(&mut s, b, one);
            }
            let bar = barrier(&mut s, 11);
            store_uav(&mut s, b, one);
            s.m.terminate(b, Term::Ret);
            s.m.pass_barrier();
            assert_eq!(s.m.int_k(args(&s.m, bar)[1]), Some((32, expected)));
            assert_eq!(s.m.blocks.len(), 1);
        }
    }

    #[test]
    fn mesh_retains_loop_carried_writes_and_never_emits_sync_alone() {
        for back_edge in [false, true] {
            let mut s = Shader::new(false);
            let b = s.entry;
            let ptr = shared(&mut s);
            let one = s.m.i32(1);
            s.m.store(b, ptr, one);
            let bar = barrier(&mut s, 11);
            let tail = s.m.new_block();
            s.m.terminate(b, Term::Br(tail));
            store_uav(&mut s, tail, one);
            s.m.terminate(tail, if back_edge { Term::Br(b) } else { Term::Ret });
            s.m.pass_barrier();
            assert_eq!(
                s.m.int_k(args(&s.m, bar)[1]),
                Some((32, if back_edge { 11 } else { 9 }))
            );
            assert_eq!(s.m.blocks.len(), 2);
        }
        let mut s = Shader::new(false);
        let bar = barrier(&mut s, 9);
        let redundant = barrier(&mut s, 2);
        s.m.terminate(s.entry, Term::Ret);
        s.m.pass_barrier();
        assert_eq!(s.m.int_k(args(&s.m, bar)[1]), Some((32, 9)));
        assert!(
            s.m.blocks[s.entry]
                .body
                .iter()
                .all(|&id| V::Inst(id) != redundant)
        );
    }

    #[test]
    fn scalar_coalescing_keeps_declared_alignment_without_d2() {
        let mut s = Shader::new(false);
        let b = s.entry;
        let h = s.root_srv_handle(SLOT_TABLES);
        // The shifted offset is 16-byte aligned, but LOADS alone does not
        // fold the shift. The scalar pass can use the load's alignment.
        let n = s.m.i32(32);
        let one = s.m.i32(1);
        let four = s.m.i32(4);
        let base = s.m.bin(b, Bin::LShr, n, one);
        let next = s.m.bin(b, Bin::Add, base, four);
        let low = s.raw_buffer_load_i32(b, h, base, 1, 16, true);
        let high = s.raw_buffer_load_i32(b, h, next, 1, 4, true);
        s.m.extract(b, low, 0);
        let lane = s.m.extract(b, high, 0);
        s.m.terminate(b, Term::Ret);

        assert!(!s.m.deschoist_merge_srv_loads());
        s.m.optimise_shader(LOADS, false, false);
        assert_eq!(s.m.int_k(args(&s.m, low)[4]), Some((8, 3)));
        assert_eq!(s.m.int_k(args(&s.m, low)[5]), Some((32, 16)));
        assert!(
            matches!(lane, V::Inst(i) if matches!(s.m.insts[i as usize].op, Op::Extract(v, 1) if v == low))
        );
    }

    #[test]
    fn contiguous_vectors_remap_every_lane_and_preserve_alignment() {
        for (lo, hi, offset, align) in [(3, 3, 8, 8), (7, 1, 12, 16), (1, 7, 4, 4)] {
            let mut s = Shader::new(false);
            let b = s.entry;
            let h = s.root_srv_handle(SLOT_TABLES);
            let zero = s.m.i32(0);
            let off = s.m.i32(offset);
            let a = s.raw_buffer_load_i32(b, h, zero, lo, align, true);
            s.m.extract(b, a, 0);
            let z = s.raw_buffer_load_i32(b, h, off, hi, 4, true);
            for lane in 0..hi.count_ones() {
                s.m.extract(b, z, lane);
            }
            s.m.terminate(b, Term::Ret);
            assert!(s.m.deschoist_merge_srv_loads());
            assert_eq!(s.m.int_k(args(&s.m, a)[4]), Some((8, 15)));
            assert_eq!(s.m.int_k(args(&s.m, a)[5]), Some((32, u64::from(align))));
            let lanes: Vec<_> = s.m.blocks[b]
                .body
                .iter()
                .filter_map(|&id| {
                    assert_ne!(V::Inst(id), z);
                    match s.m.insts[id as usize].op {
                        Op::Extract(v, lane) => {
                            assert_eq!(v, a);
                            Some(lane)
                        }
                        _ => None,
                    }
                })
                .collect();
            assert_eq!(
                lanes,
                [0].into_iter().chain(offset / 4..4).collect::<Vec<_>>()
            );
        }
    }

    #[test]
    fn descending_load_dominates_early_extract_across_lds_writes() {
        let mut s = Shader::new(false);
        let b = s.entry;
        let ptr = shared(&mut s);
        let h = s.root_srv_handle(SLOT_TABLES);
        let zero = s.m.i32(0);
        let four = s.m.i32(4);
        let high = s.raw_buffer_load_i32(b, h, four, 1, 4, true);
        let early = s.m.extract(b, high, 0);
        s.m.store(b, ptr, early);
        s.m.atomic(b, Rmw::Add, ptr, early);
        s.m.cmpxchg(b, ptr, zero, early);
        let low = s.raw_buffer_load_i32(b, h, zero, 1, 4, true);
        s.m.extract(b, low, 0);
        s.m.terminate(b, Term::Ret);
        assert!(s.m.deschoist_merge_srv_loads());
        let pos = |v| s.m.blocks[b].body.iter().position(|&id| V::Inst(id) == v);
        assert!(pos(low).expect("wide load") < pos(early).expect("extract"));
        assert!(pos(high).is_none());
        assert_eq!(s.m.int_k(args(&s.m, low)[4]), Some((8, 3)));
        assert!(
            matches!(s.m.insts[s.m.blocks[b].body[pos(early).unwrap()] as usize].op, Op::Extract(v, 1) if v == low)
        );
        assert_eq!(s.m.blocks.len(), 1);
    }

    #[test]
    fn finished_dxil_respects_d2_switch_on_both_hosts() {
        use crate::emit::container::SigElement;
        use crate::emit::lower::TEST_HOST_WAVE32;
        use crate::emit::shader::{LISTING, Mesh};
        use crate::emit::validator::Validator;
        struct Reset(Option<bool>);
        impl Drop for Reset {
            fn drop(&mut self) {
                TEST_HOST_WAVE32.set(self.0);
            }
        }
        let _reset = Reset(TEST_HOST_WAVE32.get());
        let mut validator = Validator::load(Validator::default_path().as_deref());
        if std::env::var_os("LARP_DXIL").is_some() {
            assert!(validator.is_ok(), "explicit validator did not load");
        }
        let enabled = crate::emit::shader_d2();
        if std::env::var_os("LARP_SHADER_D2").is_none() {
            assert!(!enabled, "D2 must remain opt-in by default");
        }
        for wave in [32, 64] {
            TEST_HOST_WAVE32.set(Some(wave == 32));
            for mesh in [false, true] {
                let mut s = Shader::new(false);
                let b = s.entry;
                s.threads = Some([wave, 1, 1]);
                let n = s.m.i32(wave);
                if mesh {
                    s.mesh = Some(Mesh {
                        max_vertices: wave,
                        max_primitives: wave,
                        topology: 2,
                    });
                    s.outputs.push(SigElement {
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
                    });
                    s.op(
                        b,
                        "setMeshOutputCounts",
                        Attr::NoUnwind,
                        s.t.void,
                        168,
                        &[n, n],
                    );
                } else {
                    s.wave_size = Some(wave);
                }
                let tid = s.op(
                    b,
                    "flattenedThreadIdInGroup.i32",
                    Attr::ReadNone,
                    s.t.i32,
                    96,
                    &[],
                );
                s.lds_dwords = wave;
                let lds = s.lds();
                let ptr = s.m.element(b, lds, tid);
                let h = s.root_srv_handle(SLOT_TABLES);
                let zero = s.m.i32(0);
                let (at, mask, align) = if wave == 32 {
                    (8, 3u8, 8)
                } else {
                    (12, 1u8, 4)
                };
                let offset = s.m.i32(at);
                let high = s.raw_buffer_load_i32(b, h, offset, mask, align, true);
                let early = s.m.extract(b, high, mask.count_ones() - 1);
                s.m.store(b, ptr, early);
                s.m.atomic(b, Rmw::Add, ptr, early);
                s.m.cmpxchg(b, ptr, zero, early);
                let low = s.raw_buffer_load_i32(b, h, zero, (1 << (at / 4)) - 1, 16, true);
                let late = s.m.extract(b, low, 0);
                barrier(&mut s, 11);
                s.m.store(b, ptr, late);
                if mesh {
                    let z = s.m.f32(0);
                    for col in 0..4 {
                        let c = s.m.i8(col);
                        s.op(
                            b,
                            "storeVertexOutput.f32",
                            Attr::NoUnwind,
                            s.t.void,
                            171,
                            &[zero, zero, c, z, tid],
                        );
                    }
                    s.op(
                        b,
                        "emitIndices",
                        Attr::NoUnwind,
                        s.t.void,
                        169,
                        &[tid, zero, zero, zero],
                    );
                }
                s.m.terminate(b, Term::Ret);
                let mut dxil = s.finish();
                let listing = LISTING.with_borrow(Clone::clone);
                assert_eq!(listing.matches("block ").count(), 1, "{listing}");
                assert_eq!(
                    listing.matches("Int(139)").count(),
                    if enabled { 1 } else { 2 },
                    "{listing}"
                );
                let mode = if enabled && mesh { 9 } else { 11 };
                assert!(
                    listing.contains(&format!("Int(80), Int({mode})")),
                    "{listing}"
                );
                if enabled {
                    assert!(listing.contains("Int(15), Int(16)"), "{listing}");
                }
                if let Ok(v) = &mut validator {
                    v.validate(&mut dxil)
                        .unwrap_or_else(|e| panic!("wave {wave}, mesh {mesh}: {e:?}"));
                }
            }
        }
    }

    #[test]
    fn float_loads_rewrite_successor_uses_but_never_look_through_independent_clamps() {
        for clamped in [false, true] {
            let mut s = Shader::new(false);
            let h = s.root_srv_handle(SLOT_TABLES);
            let entry = s.entry;
            let body = s.m.new_block();
            let exit = s.m.new_block();
            let four = s.m.i32(4);
            let mask = s.m.i8(1);
            let undef = s.m.undef(s.t.i32);
            let op = s.m.i32(139);
            let i8t = s.m.int(8);
            let ty = s.m.func_ty(
                s.t.res_ret,
                vec![s.t.i32, s.t.handle, s.t.i32, s.t.i32, i8t, s.t.i32],
            );
            let func =
                s.m.function("dx.op.rawBufferLoad.f32", ty, Some(Attr::ReadOnly), false);
            let cap = s.m.i32(0x7fff_ffc0);
            let mut off = |at| {
                let v = s.m.i32(at);
                if clamped {
                    s.op(body, "binary.i32", Attr::ReadNone, s.t.i32, 40, &[v, cap])
                } else {
                    v
                }
            };
            let lo = off(if clamped { 0x7fff_ffc0 } else { 0 });
            let hi = off(if clamped { 0x7fff_ffc4 } else { 4 });
            let high = s.m.call(body, func, vec![op, h, hi, undef, mask, four]);
            let low = s.m.call(body, func, vec![op, h, lo, undef, mask, four]);
            s.m.terminate(entry, Term::Br(body));
            s.m.terminate(body, Term::Br(exit));
            s.m.extract(exit, high, 0);
            s.m.extract(exit, low, 0);
            s.m.terminate(exit, Term::Ret);
            assert_eq!(s.m.deschoist_merge_srv_loads(), !clamped);
            let first = &s.m.insts[s.m.blocks[exit].body[0] as usize].op;
            if clamped {
                assert!(matches!(first, Op::Extract(v, 0) if *v == high));
            } else {
                assert!(matches!(first, Op::Extract(v, 1) if *v == low));
            }
            assert_eq!(s.m.blocks.len(), 3);
            assert!(matches!(s.m.term(body), Some(Term::Br(b)) if b == exit));
        }
    }

    #[test]
    fn unsafe_pairs_stay_apart() {
        for case in [
            "control",
            "uav",
            "structured",
            "barrier",
            "store",
            "late",
            "align",
            "unaligned",
            "overstated",
            "status",
            "unused_lane",
            "page",
        ] {
            let mut s = Shader::new(false);
            let b = s.entry;
            let h = match case {
                "uav" => s.root_uav_handle(0),
                "structured" => {
                    let raw = s.root_srv_handle(SLOT_TABLES);
                    let binding = args(&s.m, raw)[1];
                    s.annotate(b, binding, 12, 4)
                }
                "page" => s.root_srv_handle(SLOT_MEMORY),
                _ => s.root_srv_handle(SLOT_TABLES),
            };
            let start = match case {
                "unaligned" => 2,
                "page" => 12,
                _ => 0,
            };
            let zero = s.m.i32(0);
            let off = s.m.i32(start + 4);
            let high =
                s.raw_buffer_load_i32(b, h, off, 1, if case == "overstated" { 8 } else { 4 }, true);
            let early = s.m.extract(b, high, 0);
            match case {
                "barrier" => {
                    barrier(&mut s, 9);
                }
                "store" => store_uav(&mut s, b, early),
                "status" => {
                    s.m.extract(b, high, 4);
                }
                "unused_lane" => {
                    s.m.extract(b, high, 1);
                }
                _ => {}
            }
            let off = if case == "late" {
                s.m.bin(b, Bin::Add, zero, zero)
            } else {
                s.m.i32(start)
            };
            let low =
                s.raw_buffer_load_i32(b, h, off, 1, if case == "align" { 2 } else { 4 }, true);
            s.m.extract(b, low, 0);
            s.m.terminate(b, Term::Ret);
            let before = s.m.listing();
            assert_eq!(s.m.deschoist_merge_srv_loads(), case == "control", "{case}");
            if case != "control" {
                assert_eq!(s.m.listing(), before, "{case}");
            }
        }
    }
}
