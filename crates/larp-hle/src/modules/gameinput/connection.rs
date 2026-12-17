//! Claim a connected controller when direct keyboard actions do not press its buttons.

use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use larp_loader::callhook::{self, Regs};

use super::{Device, FALLBACK, HUB, PADS, mouse};

const SELECT_CALL: usize = 0x006a_ebb1;
const SELECT: usize = 0x006a_ece0;
const COPY: usize = 0x0221_1310;

static BASE: AtomicUsize = AtomicUsize::new(0);
static AFTER: AtomicUsize = AtomicUsize::new(0);
static REPORTED: AtomicBool = AtomicBool::new(false);

#[repr(C)]
struct DeviceRef {
    id: [u8; 32],
    device: *const Device,
    rest: [u8; 32],
}

const _: () = assert!(size_of::<DeviceRef>() == 0x48 && std::mem::offset_of!(DeviceRef, id) == 0 && std::mem::offset_of!(DeviceRef, device) == 0x20 && std::mem::offset_of!(DeviceRef, rest) == 0x28);

#[derive(Clone, Copy)]
struct Context { ret: u64, out: *mut DeviceRef, count: usize, devices: *const DeviceRef }

thread_local! { static CALLS: RefCell<Vec<Context>> = const { RefCell::new(Vec::new()) }; }

pub(super) unsafe fn install(base: usize) -> Result<(), String> {
    let after = callhook::after_stub(selected).map_err(|e| e.to_string())?;
    BASE.store(base, Ordering::Release);
    AFTER.store(after, Ordering::Release);
    // SAFETY: this exact call's arguments and native return slot are preserved by the thunk.
    unsafe { callhook::redirect_call(base + SELECT_CALL, base + SELECT, selecting).map_err(|e| e.to_string())?; }
    tracing::info!("input: direct keyboard can claim a connected controller, including the neutral fallback");
    Ok(())
}

unsafe extern "C" fn selecting(regs: *mut Regs) {
    // SAFETY: the call hook supplies its saved native registers.
    let regs = unsafe { &mut *regs };
    CALLS.with(|calls| calls.borrow_mut().push(Context {
        ret: regs.ret, out: regs.rdx as *mut DeviceRef, count: regs.r8 as u32 as usize, devices: regs.r9 as *const DeviceRef,
    }));
    regs.ret = AFTER.load(Ordering::Acquire) as u64;
}

fn candidate(native_selected: bool, enabled: bool, slots: &[Option<usize>], connected: &[bool; FALLBACK + 1]) -> Option<usize> {
    if native_selected || !enabled { return None; }
    slots.iter().position(|slot| slot.is_some_and(|index| index < PADS && connected[index]))
        .or_else(|| slots.iter().position(|slot| *slot == Some(FALLBACK) && connected[FALLBACK]))
}

unsafe extern "C" fn selected(_: u64, slot: *mut u64) {
    let Some(context) = CALLS.with(|calls| calls.borrow_mut().pop()) else { std::process::abort() };
    // SAFETY: the after thunk's writable return slot belongs to the saved call.
    unsafe { *slot = context.ret; }
    let enabled = mouse::direct_actions_active() && mouse::mnk_enabled();
    if !enabled || context.count == 0 { return; }
    // SAFETY: the original selector just initialised its caller-provided DeviceRef output.
    let selected = unsafe { (*context.out).id.iter().any(|&byte| byte != 0) };
    if selected { return; }
    let (slots, connected) = {
        let state = HUB.state();
        let connected = std::array::from_fn(|index| state.slots[index].connected);
        // SAFETY: these are the same native array and count the original selector just traversed.
        let slots = unsafe { std::slice::from_raw_parts(context.devices, context.count) }.iter()
            .map(|reference| HUB.index(reference.device)).collect::<Vec<_>>();
        (slots, connected)
    };
    let Some(index) = candidate(selected, enabled, &slots, &connected) else { return };
    // The native caller only requests a selection for an unclaimed role, so existing ownership is left alone.
    // SAFETY: the hash-identified native copy constructor retains the SDK device and initialises its DeviceRef lock.
    unsafe {
        let copy: unsafe extern "system" fn(*mut DeviceRef, *const DeviceRef) -> *mut DeviceRef = std::mem::transmute(BASE.load(Ordering::Acquire) + COPY);
        copy(context.out, context.devices.add(index));
    }
    if !REPORTED.swap(true, Ordering::Relaxed) {
        tracing::info!(fallback = slots[index] == Some(FALLBACK), "input: direct keyboard claimed a connected controller");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn claim_prefers_real_pad_preserves_native_selection_and_accepts_fallback() {
        let mut connected = [false; FALLBACK + 1];
        connected[FALLBACK] = true;
        let slots = [Some(super::super::KEYBOARD), Some(FALLBACK), Some(1)];
        assert_eq!(candidate(false, true, &slots, &connected), Some(1));
        connected[1] = true;
        assert_eq!(candidate(false, true, &slots, &connected), Some(2));
        assert_eq!(candidate(true, true, &slots, &connected), None);
        assert_eq!(candidate(false, false, &slots, &connected), None);
        connected[1] = false;
        connected[FALLBACK] = false;
        assert_eq!(candidate(false, true, &slots, &connected), None);
    }

    #[test]
    fn claim_skips_disconnected_and_unknown_devices_before_fallback() {
        let mut connected = [false; FALLBACK + 1];
        connected[0] = true;
        connected[FALLBACK] = true;
        let slots = [None, Some(1), Some(FALLBACK), Some(0)];
        assert_eq!(candidate(false, true, &slots, &connected), Some(3));
        connected[0] = false;
        assert_eq!(candidate(false, true, &slots, &connected), Some(2));
        assert_eq!(candidate(true, true, &slots, &connected), None);
        assert_eq!(candidate(false, false, &slots, &connected), None);
    }
}
