//! Retail call sites, split boundaries and the per-worker bindings skipped by a split.

use super::*;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

static FREE: AtomicUsize = AtomicUsize::new(0);

const PAGE_COUNT: usize = 0x075D_F1C8;
const UNRESERVED_BUDGET: usize = 0x09C3_D7EC;

const MARKER: usize = 0x0036_9A50;
const DEPTH: usize = 0x050C_CB70;
const LOCK_RT: usize = 0x052D_22E0;
const LOCK: usize = 0x04E9_B640;
const EVENT: usize = 0x5930;
const EXEC: usize = 0x043C_4370;
const HISTORY: usize = 0x0329_8510;

unsafe extern "C" {
    fn larp_light_begin();
    fn larp_light_depth();
    fn larp_light_49();
    fn larp_light_lock();
    fn larp_water_begin();
    fn larp_water_6d();
}

/// Compare the complete direct call, including its original destination.
fn calls(
    mut patch: impl FnMut(usize, &[u8; 5], usize) -> Result<(), String>,
) -> Result<(), String> {
    for (site, target, hook) in [
        (0x043C_407A, EVENT, defer_wake as *const ()),
        (0x043C_3B41, LOCK, batch_lock as *const ()),
        (0x043C_42AC, LOCK, pop_lock as *const ()),
        (0x043C_430F, EXEC, execute as *const ()),
        (0x015B_4B71, MARKER, larp_light_begin as *const ()),
        (0x015B_5120, DEPTH, larp_light_depth as *const ()),
        (0x015B_58AE, MARKER, past_46 as *const ()),
        (0x015B_5C66, MARKER, larp_light_49 as *const ()),
        (0x015B_6207, HISTORY, history as *const ()),
        (0x015B_63B4, LOCK_RT, larp_light_lock as *const ()),
        (0x0125_8B62, MARKER, larp_water_begin as *const ()),
        (0x0125_90BA, MARKER, larp_water_6d as *const ()),
    ] {
        let rel = i32::try_from(target as i64 - site as i64 - 5)
            .map_err(|_| format!("call at title+{site:#x} out of range"))?;
        let mut bytes = [0xE8; 5];
        bytes[1..].copy_from_slice(&rel.to_le_bytes());
        patch(site, &bytes, hook as usize)?;
    }
    Ok(())
}

/// Place the entire scheduler before the thread count becomes visible.
pub(in crate::subrender) fn place(
    base: usize,
    detour: impl FnOnce(&str, usize, usize, &AtomicUsize) -> Result<(), String>,
) -> Result<(), String> {
    detour(
        "phase release",
        0x04EA_5B20,
        free_phase as *const () as usize,
        &FREE,
    )?;
    calls(|site, bytes, hook| {
        // SAFETY: the caller checked the retail hash and runner before startup.
        // Each replacement matches this call's ABI, and call_site verifies its bytes.
        unsafe { larp_loader::call_site(base + site, bytes, hook) }
            .map_err(|e| format!("phase call at title+{site:#x} not replaced: {e}"))
    })
}

/// The mapped title's static TLS block on a title thread.
///
/// # Safety
/// Only called on title threads after recording_threads checked the loader's TLS slot.
unsafe fn tls() -> usize {
    let Some(slot) = larp_loader::title_tls_index() else {
        return 0;
    };
    let table: *const usize;
    // SAFETY: the Windows loader installed this thread's array and the mapped image's slot.
    unsafe {
        std::arch::asm!("mov {}, gs:[0x58]", out(reg) table, options(nostack, readonly, preserves_flags));
        *table.add(slot as usize)
    }
}

/// Keep the injected records out of the title's intrusive pool, retaining the
/// original function's clearing of the thread's current phase.
extern "system" fn free_phase(manager: usize, phase: usize) -> u64 {
    if is_extra(phase) {
        // SAFETY: this retail function runs on a title thread and clears this same TLS field.
        unsafe {
            let block = tls();
            if block != 0 {
                ((block + 0x10E8) as *mut usize).write(0);
            }
        }
        return 0;
    }
    // SAFETY: Acquire pairs with detour's Release of the displaced entry before startup.
    let original: extern "system" fn(usize, usize) -> u64 =
        unsafe { std::mem::transmute(FREE.load(Ordering::Acquire)) };
    original(manager, phase)
}

/// # Safety
/// The caller is in the split body's prologue with this worker's active
/// graphics context. The retail image supplies both the global ID and CBV.
unsafe fn bind_cbv(base: usize, ctx: usize, id_rva: usize, cbv_rva: usize) {
    // SAFETY: the two retail IDs index the same per-context tables as the title's setter.
    unsafe {
        let id = u32::from(*((base + id_rva) as *const u16));
        if id == 0 {
            return;
        }
        let slot = (id >> 2) as usize;
        let cbv = base + cbv_rva;
        let cell = (ctx + 0x5540 + slot * 8) as *mut usize;
        if cell.read() != cbv {
            cell.write(cbv);
            let dirty = (ctx + 0x20) as *mut u64;
            dirty.write(dirty.read() | (0x1000u64 << (id & 3)));
            let notify: extern "system" fn(usize, u32, u32) =
                std::mem::transmute(base + 0x04DA_8E20);
            notify(ctx, id, 0);
            *((ctx + 0x70C0 + slot * 2) as *mut u16) = 0;
        }
    }
}

/// Recreate only the per-worker state skipped by the jump. The command
/// lists themselves stay adjacent in the title's submission order.
///
/// # Safety
/// Called at the retail lighting or water prologue on the worker executing
/// this part. For water, rdi is the phase object containing the viewports.
unsafe fn bind_part(base: usize, part: Part, object: usize) {
    // SAFETY: the title has initialized this worker's TLS and graphics context.
    // The viewport array is grown for the added index bytes before hooks go live.
    unsafe {
        let block = tls();
        let ctx = *((block + 0x12A8) as *const usize);
        if part != Part::WaterB {
            *((block + 0x973) as *mut u8) = 1;
            *((block + 0x974) as *mut u32) = 0;
            if part != Part::A2 {
                *((block + 0x9A0) as *mut u32) = 0;
                *((block + 0x9A4) as *mut u8) = 1;
                *((block + 0x9A5) as *mut u8) = 0;
            }
        }
        if ctx != 0 {
            let bind: extern "system" fn(usize) = std::mem::transmute(base + 0x050D_0D10);
            bind(ctx);
            bind_cbv(base, ctx, 0x0876_A790, 0x0876_A750);
            bind_cbv(base, ctx, 0x0876_F2E0, 0x0876_F2A0);
        }
        if part == Part::WaterB {
            let worker = *((block + 0x1294) as *const u8) as usize;
            let viewport: extern "system" fn(usize) = std::mem::transmute(base + 0x0500_3EE0);
            let global: extern "system" fn(u32) = std::mem::transmute(base + 0x050C_C3C0);
            viewport(object + 0x7C0 + worker * 0x730);
            global(0);
        }
        if part != Part::A2 {
            for rva in [DEPTH, 0x001D_9C50, 0x001D_9CF0, 0x0357_4440] {
                let bind: extern "system" fn() = std::mem::transmute(base + rva);
                bind();
            }
        }
    }
}

extern "system" fn past_46(ctx: usize, id: u32) -> u64 {
    if PART.get() == Part::A2 {
        signal(Part::A2);
    }
    // SAFETY: the verified marker call forwards its original arguments.
    let marker: extern "system" fn(usize, u32) -> u64 =
        unsafe { std::mem::transmute(image() + MARKER) };
    marker(ctx, id)
}

extern "system" fn history(a: usize, b: usize, c: usize, d: usize) -> u64 {
    if PART.get() == Part::B {
        wait_for(Part::A2);
    }
    // SAFETY: this is the original history call with all four register arguments.
    let original: extern "system" fn(usize, usize, usize, usize) -> u64 =
        unsafe { std::mem::transmute(image() + HISTORY) };
    original(a, b, c, d)
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Boundary {
    LightBegin,
    Depth,
    Marker49,
    LockRt,
    WaterBegin,
    Marker6d,
}

fn redirect(boundary: Boundary, part: Part) -> Option<usize> {
    use Boundary::*;
    match (boundary, part) {
        (LightBegin, Part::A2) => Some(0x015B_5120),
        (LightBegin, Part::B) => Some(0x015B_5C3C),
        (LightBegin, Part::C) => Some(0x015B_63AB),
        (Depth, Part::A1) | (Marker49, Part::A2) | (LockRt, Part::B) => Some(0x015B_6D84),
        (WaterBegin, Part::WaterB) => Some(0x0125_90B2),
        (Marker6d, Part::WaterA) => Some(0x0125_9375),
        _ => None,
    }
}

extern "C" fn route(site: usize, object: usize) -> usize {
    let boundary = match site {
        0 => Boundary::LightBegin,
        1 => Boundary::Depth,
        2 => Boundary::Marker49,
        3 => Boundary::LockRt,
        4 => Boundary::WaterBegin,
        _ => Boundary::Marker6d,
    };
    let part = PART.get();
    let Some(target) = redirect(boundary, part) else {
        return 0;
    };
    let base = image();
    if matches!(boundary, Boundary::LightBegin | Boundary::WaterBegin) {
        // SAFETY: the prologue installed this worker's state and the thunk passes rdi.
        unsafe { bind_part(base, part, object) };
    }
    base + target
}

// All six calls use at most rcx and rdx. Preserve them across route, with
// Win64 shadow space and alignment. A redirect discards just the return
// address of the replaced call. Lighting's skipped prefix also set rdi.
std::arch::global_asm!(
    r#"
    .macro phase_call name, site, target
    .globl \name
\name:
    push rcx
    push rdx
    sub rsp, 0x28
    mov ecx, \site
    mov rdx, rdi
    call {route}
    add rsp, 0x28
    pop rdx
    pop rcx
    test rax, rax
    jnz 1f
    mov rax, [rip + {image}]
    add rax, \target
    jmp rax
1:
    add rsp, 8
    .if \site == 0
    mov rdi, rbx
    .endif
    jmp rax
    .endm
    phase_call larp_light_begin, 0, {marker}
    phase_call larp_light_depth, 1, {depth}
    phase_call larp_light_49, 2, {marker}
    phase_call larp_light_lock, 3, {lock_rt}
    phase_call larp_water_begin, 4, {marker}
    phase_call larp_water_6d, 5, {marker}
    "#,
    route = sym route, image = sym IMAGE, marker = const MARKER, depth = const DEPTH, lock_rt = const LOCK_RT,
);

// Both rings store the last consumed index, not the next one to consume.
// The worker ring has an additional 24 bytes before its three counters.
/// # Safety
/// Caller exclusively owns the mapped ring for the duration of the closure.
unsafe fn with_ring<T>(entries: usize, counters: usize, f: impl FnOnce(&mut Ring<'_>) -> T) -> T {
    // SAFETY: the two retail ring layouts each have 128 pointers followed
    // by write, read and count fields at the supplied counter address.
    unsafe {
        let indices = counters as *mut u32;
        let mut ring = Ring {
            entries: &mut *(entries as *mut [usize; CAP]),
            write: indices.read() as usize,
            read: indices.add(1).read() as usize,
            count: indices.add(2).read() as usize,
        };
        let before = ring.count;
        let result = f(&mut ring);
        if ring.count != before {
            indices.write(ring.write as u32);
            indices.add(2).write(ring.count as u32);
        }
        result
    }
}

/// Insert adjacent parts before the original runner starts consuming the list.
pub(in crate::subrender) extern "system" fn run(list: usize, b: usize, c: usize, d: usize) -> u64 {
    let base = image();
    let frame = if list == 0 {
        Frame::default()
    } else {
        // SAFETY: only the render thread runs this entry. No worker has
        // access yet, and the previous call joined all users of EXTRA.
        // Entries address live phases and flags has one u32 per phase ID.
        unsafe {
            let flags = *((list + 0x530) as *const usize);
            let mut extra = EXTRA.lock().unwrap_or_else(|e| e.into_inner());
            EXTRA_ADDRESSES
                .get_or_init(|| extra.each_ref().map(|p| std::ptr::from_ref(p) as usize));
            with_ring(list + 0x50, list + 0x450, |ring| {
                ring.split(
                    base,
                    &mut extra,
                    |p| (p as *const Phase).read(),
                    |id| flags != 0 && (flags as *const u32).add(id as usize).read() != 0x8000_0000,
                )
            })
        }
    };
    reset_frame(frame, false);
    let result = super::super::run_phases(list, b, c, d);
    reset_frame(Frame::default(), true);
    flush();
    result
}

#[derive(Clone, Copy, Default)]
struct Wakes {
    events: [usize; 8],
    len: usize,
}

thread_local! {
    static WAKES: Cell<Wakes> = const { Cell::new(Wakes{events:[0;8],len:0}) };
}

fn wake(event: usize) -> usize {
    // SAFETY: the verified call targets the title's SetEvent wrapper.
    let set: extern "system" fn(usize) -> usize = unsafe { std::mem::transmute(image() + EVENT) };
    set(event)
}

extern "system" fn defer_wake(event: usize) -> usize {
    let mut pending = WAKES.get();
    let Some(slot) = pending.events.get_mut(pending.len) else {
        return wake(event);
    };
    *slot = event;
    pending.len += 1;
    WAKES.set(pending);
    1
}

fn flush() {
    let pending = WAKES.take();
    for &event in &pending.events[..pending.len] {
        wake(event);
    }
}

fn lock(mutex: usize) -> usize {
    // SAFETY: this is the checked lock target at both call sites.
    let original: extern "system" fn(usize) -> usize =
        unsafe { std::mem::transmute(image() + LOCK) };
    original(mutex)
}

pub(super) fn decode_headroom(page_count: u32, raw_unreserved: i32) -> Headroom {
    Headroom {
        page_count,
        unreserved: raw_unreserved.max(0) as u32,
    }
}

/// Reads retail transient-pool capacity (`+0x075D_F1C8` `page_count`) and the
/// unmoved signed unreserved budget (`+0x09C3_D7EC`, immediately preceding
/// `subrender_rank_budget` at `+0x09C3_D7F0`).
///
/// # Safety
/// `base` must point to the validated retail title image; both globals are
/// 4-byte aligned in the retail binary and read atomically as advisory counters.
unsafe fn headroom(base: usize) -> Headroom {
    // SAFETY: caller guarantees `base` points to the validated retail image and
    // both globals are 4-byte aligned retail counters read with Relaxed ordering.
    unsafe {
        let page_count = (*((base + PAGE_COUNT) as *const AtomicU32)).load(Ordering::Relaxed);
        let raw_unreserved =
            (*((base + UNRESERVED_BUDGET) as *const AtomicI32)).load(Ordering::Relaxed);
        decode_headroom(page_count, raw_unreserved)
    }
}

/// Reads remaining per-task reserved pages and the Bit-25 go-flag
/// (`0x0200_0000`) from `task + 0x28` (`[0..8]` = allowance, `[8..16]` = used)
/// for a live entry in the `0x30`-stride task table at `+0x09C3_BE60`.
///
/// In retail, bit 25 at `task + 0x28` is the go-flag checked in `0x000049E7`
/// to bypass the page budget and in flushes via `(word & 0x0E00_0000) == 0x0200_0000`
/// (`0x04E80466`, `0x043C5CB1`). Actual retirement is byte `task + 0x20` under
/// `0x09C3D7B0`, which passes rank and pages down via `0x050BB3F0 -> 0x04DEB640`.
///
/// # Safety
/// `task` must point to an entry in the retail `0x30`-stride task table at
/// `base + 0x09C3_BE60` whose `+0x28` budget word is a 4-byte aligned `AtomicU32`
/// updated atomically by the title.
unsafe fn task_budget(task: usize) -> TaskBudget {
    // SAFETY: caller guarantees `task` is a 0x30-stride table entry whose
    // +0x28 budget word is a 4-byte aligned AtomicU32 updated atomically as an
    // advisory counter and go-flag word.
    let word = unsafe { (*((task + 0x28) as *const AtomicU32)).load(Ordering::Relaxed) };
    let allowance = (word & 0xFF) as u8;
    let used = ((word >> 8) & 0xFF) as u8;
    TaskBudget {
        reserved_left: allowance.saturating_sub(used),
        go_flag: (word & 0x0200_0000) != 0,
    }
}

/// Called after acquiring the title's worker queue mutex and before
/// the render thread appends sentinels (`batch == true`) or the worker pops
/// `slot(0)` (`batch == false`).
///
/// # Safety
/// Caller must hold the title's worker queue mutex protecting the ring indices
/// (`+0x09C3_BA30`, `+0x09C3_BE48`) and live task entries up to the first sentinel.
unsafe fn reorder(batch: bool, stale: (bool, u64)) -> (bool, u64) {
    let base = image();
    let Some(live) = super::super::LIVE.get() else {
        if stale.0 {
            state().finish_promoted(stale.0, stale.1);
        }
        return (false, 0);
    };
    let workers = super::super::BUILT + live.added.len();
    // SAFETY: the retail queue lock protects these indices and the live
    // task pointers up to the first sentinel. A nonzero dependency points
    // to the title's aligned semaphore, published by its signalling thread,
    // and headroom/task+0x28 reads invoke the helper contracts documented above.
    unsafe {
        with_ring(base + 0x09C3_BA30, base + 0x09C3_BE48, |ring| {
            let mut s = state();
            s.finish_promoted(stale.0, stale.1);
            let headroom = headroom(base);
            s.reorder(ring, workers, batch, headroom, |s, task| {
                let addr = (task as *const usize).read();
                if addr == 0 {
                    return Job {
                        task,
                        ..Job::default()
                    };
                }
                let phase = (addr as *const Phase).read();
                // Acquire pairs with the title's semaphore release.
                let ready = phase.dep == 0
                    || (*(phase.dep as *const AtomicI32)).load(Ordering::Acquire) < 0;
                s.job(task, addr, phase, base, task_budget(task), ready)
            })
        })
    }
}

extern "system" fn batch_lock(mutex: usize) -> usize {
    let result = lock(mutex);
    if WAKES.get().len != 0 {
        // SAFETY: this call site has just acquired the queue for the first sentinel.
        unsafe { reorder(true, (false, 0)) };
        flush();
    }
    result
}

extern "system" fn pop_lock(mutex: usize) -> usize {
    let result = lock(mutex);
    let stale = PROMOTED.replace((false, 0));
    // SAFETY: this lock immediately precedes the worker's pop.
    PROMOTED.set(unsafe { reorder(false, stale) });
    result
}

extern "system" fn execute(task: usize, ctx: usize, async_ctx: usize) -> u64 {
    let base = image();
    // SAFETY: the worker holds this task until the call returns. Its first
    // field points to the phase whose dependency the worker just consumed.
    let addr = if task == 0 {
        0
    } else {
        unsafe { (task as *const usize).read() }
    };
    let part = state().frame.part(addr);
    let slot = (addr != 0).then(|| {
        // SAFETY: capture before exec, which can return the phase to the pool.
        let phase = unsafe { (addr as *const Phase).read() };
        estimate(part, phase, base).slot
    });
    match part {
        Part::WaterA => signal(Part::WaterA),
        Part::WaterB => wait_for(Part::WaterA),
        _ => {}
    }
    let previous = PART.replace(part);
    // SAFETY: original worker call at the verified site, with its three arguments.
    let exec: extern "system" fn(usize, usize, usize) -> u64 =
        unsafe { std::mem::transmute(base + EXEC) };
    let start = std::time::Instant::now();
    let result = exec(task, ctx, async_ctx);
    let elapsed = start.elapsed().as_micros();
    PART.set(previous);
    // An early return before marker 0x47 must also release B.
    if part == Part::A2 {
        signal(Part::A2);
    }
    let (promoted, gen_id) = PROMOTED.replace((false, 0));
    let mut s = state();
    if let Some(slot) = slot {
        s.timings[slot] = ema(s.timings[slot], elapsed);
    }
    s.finish_promoted(promoted, gen_id);
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retail_call_displacements_and_partial_failure() {
        // Original rel32 operands for the retail runner, worker and two phase bodies.
        let expected = [
            (0x043C_407A, 0xFBC4_18B1u32),
            (0x043C_3B41, 0x00AD_7AFA),
            (0x043C_42AC, 0x00AD_738F),
            (0x043C_430F, 0x0000_005C),
            (0x015B_4B71, 0xFEDB_4EDA),
            (0x015B_5120, 0x03B1_7A4B),
            (0x015B_58AE, 0xFEDB_419D),
            (0x015B_5C66, 0xFEDB_3DE5),
            (0x015B_6207, 0x01CE_2304),
            (0x015B_63B4, 0x03D1_BF27),
            (0x0125_8B62, 0xFF11_0EE9),
            (0x0125_90BA, 0xFF11_0991),
        ];
        for fail in 0..=expected.len() {
            let mut placed = 0;
            let result = calls(|site, bytes, hook| {
                assert_eq!(site, expected[placed].0);
                assert_eq!(bytes[0], 0xe8);
                assert_eq!(bytes[1..], expected[placed].1.to_le_bytes());
                assert_ne!(hook, 0);
                if fail == placed {
                    return Err("wrong bytes".into());
                }
                placed += 1;
                Ok(())
            });
            assert_eq!(placed, fail);
            assert_eq!(result.is_ok(), fail == expected.len());
        }
    }

    #[test]
    fn only_split_parts_redirect_and_part_ends_match_the_next_start() {
        use Boundary::*;
        use Part::*;
        let sites = [LightBegin, Depth, Marker49, LockRt, WaterBegin, Marker6d];
        for (part, expected) in [
            (Whole, [0; 6]),
            (A1, [0, 0x15B6D84, 0, 0, 0, 0]),
            (A2, [0x15B5120, 0, 0x15B6D84, 0, 0, 0]),
            (B, [0x15B5C3C, 0, 0, 0x15B6D84, 0, 0]),
            (C, [0x15B63AB, 0, 0, 0, 0, 0]),
            (WaterA, [0, 0, 0, 0, 0, 0x1259375]),
            (WaterB, [0, 0, 0, 0, 0x12590B2, 0]),
        ] {
            assert_eq!(
                sites.map(|site| redirect(site, part).unwrap_or(0)),
                expected,
                "{part:?}"
            );
        }
    }
}
