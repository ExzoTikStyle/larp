//! `xmem.dll`: console memory, served from host memory. The GPU side works
//! from CPU addresses (unified memory), so memory types and bandwidth
//! classes change nothing here; what constrains addresses (alignment,
//! 2 MiB pages, address-bit limits) is honoured.
#![allow(non_snake_case)]
// Title code calls these through its import table, passing pointers the real
// API would trust.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::alloc::{Layout, alloc, dealloc};
use std::collections::{BTreeMap, HashMap};
use std::ffi::c_void;
use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard};

#[cfg(test)]
use windows_sys::Win32::Foundation::ERROR_COMMITMENT_LIMIT;
use windows_sys::Win32::Foundation::{
    CloseHandle, ERROR_INVALID_ADDRESS, GetLastError, HANDLE, INVALID_HANDLE_VALUE, SetLastError,
};
use windows_sys::Win32::System::Memory::{
    CreateFileMappingW, GetWriteWatch, MEM_ADDRESS_REQUIREMENTS, MEM_COMMIT, MEM_DECOMMIT,
    MEM_EXTENDED_PARAMETER, MEM_MAPPED, MEM_PRESERVE_PLACEHOLDER, MEM_PRIVATE, MEM_RELEASE,
    MEM_REPLACE_PLACEHOLDER, MEM_RESERVE, MEM_RESERVE_PLACEHOLDER, MEMORY_BASIC_INFORMATION,
    MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile3, MemExtendedParameterAddressRequirements,
    PAGE_NOACCESS, PAGE_READWRITE, SEC_COMMIT, SEC_RESERVE, UnmapViewOfFile2, VirtualAlloc,
    VirtualAlloc2, VirtualFree, VirtualProtect, VirtualQueryEx, WIN32_MEMORY_REGION_INFORMATION,
};
use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
use windows_sys::Win32::System::Threading::GetCurrentProcess;
use windows_sys::core::BOOL;

use crate::{HleModule, hle_export};

#[cfg(not(test))]
use larp_gpu::regions::reserved;
#[cfg(test)]
use tests::reserved;

const MIB: usize = 1 << 20;

/// Standard memory the title has handed to the system.
static TRANSFERRED: AtomicUsize = AtomicUsize::new(0);

// The title's own memory, for `XMemGetWorkingSetStatistics`: what it got
// from this module, counted apart from the rest of the process (the
// layer's own memory and the card's copies of title memory).
// shortcut: memory the title gets from the host directly (its imports of
// `VirtualAlloc` and the heap functions) is not in it.

/// A reservation of the title's: its size, and a number of its own
/// ([`NEXT_RESERVATION`]), so the one at a base can be told from one made
/// there later.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Reservation {
    size: usize,
    id: u64,
}

/// Reservations made by `XMemVirtualAlloc` (not placeholders), by base.
/// Their committed private pages are the title's. Recorded only while the
/// title is told its own memory ([`tracking`]).
static RESERVATIONS: Mutex<BTreeMap<usize, Reservation>> = Mutex::new(BTreeMap::new());
static NEXT_RESERVATION: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn reservations() -> MutexGuard<'static, BTreeMap<usize, Reservation>> {
    RESERVATIONS.lock().unwrap_or_else(|e| e.into_inner())
}

/// Records a reservation of the title's at `base`.
fn record_reservation(base: usize, size: usize) {
    let id = NEXT_RESERVATION.fetch_add(1, Ordering::Relaxed);
    reservations().insert(base, Reservation { size, id });
}

/// Whether reservations are recorded and their releases watched: only when
/// the title is told its own memory (`LARP_TITLE_MEMORY=title`), so the
/// default path takes no lock and no hook. Always in this crate's tests.
fn tracking() -> bool {
    cfg!(test) || report_title_memory()
}

/// Whether an `XMemVirtualAlloc` of `kind` (as made on the host) makes a
/// reservation to record: a new one, not a placeholder (a commit inside a
/// reservation is in it).
fn records(kind: u32) -> bool {
    kind & MEM_RESERVE != 0 && kind & MEM_RESERVE_PLACEHOLDER == 0
}
/// Bytes of `XMemAllocDefault` blocks not freed yet (outside 32-bit
/// memory, which is a reservation above).
static HEAP_BYTES: AtomicUsize = AtomicUsize::new(0);
/// The layout of every live `XMemAllocDefault` block, by the user pointer
/// handed out: the trusted record a free is checked against (the header
/// below the pointer is the title's to corrupt and proves nothing). This
/// map is the free path's only added cost over the header words it
/// replaces: one lock and hash insert/remove per alloc/free pair, both
/// O(1), with capacity reserved fallibly at allocation (see
/// `register_block`) so neither side allocates to grow on the free path.
/// Measured with a temporary bench over 200,000 repeated alloc/free
/// pairs of one block (removed after measuring): about 65 ns/op for the
/// `XMemAllocDefault`/`XMemFreeDefault` pair in a release build — a
/// short locked hash operation per pair and no allocation on the free
/// path, which is the trade for never trusting the title-writable
/// header to choose a deallocation.
static REGISTRY: std::sync::OnceLock<Mutex<HashMap<usize, Layout>>> = std::sync::OnceLock::new();

fn registry() -> &'static Mutex<HashMap<usize, Layout>> {
    REGISTRY.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Records `user`'s layout in `registry`, reserving room for the entry
/// first, under the same lock acquisition: `false` (nothing recorded) when
/// the reserve fails. Reserving fallibly matters because this runs inside
/// `XMemAllocDefault`, an `extern "system"` allocator: an infallible
/// `insert` that had to grow the map under memory pressure would abort
/// across that boundary instead of letting the caller return null. The
/// reserve is injectable so the failure path is testable without forcing
/// a real allocation failure.
fn register_block(
    registry: &Mutex<HashMap<usize, Layout>>,
    user: usize,
    layout: Layout,
    reserve: impl FnOnce(&mut HashMap<usize, Layout>) -> Result<(), std::collections::TryReserveError>,
) -> bool {
    let mut registry = registry.lock().unwrap_or_else(|e| e.into_inner());
    if reserve(&mut registry).is_err() {
        return false;
    }
    // Cannot allocate: the reserve above made room for this entry while
    // holding this same lock.
    registry.insert(user, layout);
    true
}
/// Bytes of physical pages allocated and not freed yet.
static PHYSICAL_BYTES: AtomicUsize = AtomicUsize::new(0);

/// `current + by`, stopping at `usize::MAX`. Byte counters below are told
/// to the title and budget its streaming: wrapping would read as a huge
/// use (and panic on the plain `+` in debug), so a corrupt balance, from
/// a double free or a bad header, clamps instead.
fn saturating_add_bytes(current: usize, by: usize) -> usize {
    current.saturating_add(by)
}

/// `current - by`, stopping at 0.
fn saturating_sub_bytes(current: usize, by: usize) -> usize {
    current.saturating_sub(by)
}

/// Adds to a byte counter without wrapping.
fn counter_add(counter: &AtomicUsize, by: usize) {
    counter
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |v| {
            Some(saturating_add_bytes(v, by))
        })
        .ok();
}

/// Subtracts from a byte counter without wrapping.
fn counter_sub(counter: &AtomicUsize, by: usize) {
    counter
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |v| {
            Some(saturating_sub_bytes(v, by))
        })
        .ok();
}

/// The title's own memory: committed private bytes, heap blocks and
/// physical pages, summed without wrapping.
fn title_used_total(private: usize, heap: usize, physical: usize) -> usize {
    saturating_add_bytes(saturating_add_bytes(private, heap), physical)
}

/// The title's limit: its memory budgets minus what it transferred to
/// the system, without the sum wrapping or the subtraction underflowing
/// (the transferred figure can outlive a smaller `standard`).
fn title_limit_bytes(gpu_optimal: usize, standard: usize, transferred: usize) -> usize {
    saturating_sub_bytes(saturating_add_bytes(gpu_optimal, standard), transferred)
}

/// The committed private bytes of `reservations`; a reservation found
/// released is forgotten and counts nothing.
///
/// A live reservation is one allocation: every region in its span is
/// reserved or committed and has its base as `AllocationBase`. So a region
/// anywhere in the span that is free or belongs to another allocation means
/// it was released (and the span perhaps reused, in part, by memory that
/// is not the title's), checked on every region, not only the first.
///
/// `None` when a query failed partway (the host answered nothing, or a region
/// of no size): a partial total would under-count, so none is given; the
/// reservation is kept, to be walked again.
fn committed_private(reservations: &mut Vec<(usize, usize)>) -> Option<usize> {
    committed_private_with(reservations, query_region)
}

fn query_region(at: usize) -> Option<MEMORY_BASIC_INFORMATION> {
    use windows_sys::Win32::System::Memory::VirtualQuery;
    let mut info = MEMORY_BASIC_INFORMATION::default();
    // SAFETY: queries our own address space into `info`.
    let known = unsafe { VirtualQuery(at as *const c_void, &mut info, size_of::<MEMORY_BASIC_INFORMATION>()) } != 0;
    known.then_some(info)
}

/// [`committed_private`] with the region at an address told by `query`.
fn committed_private_with(
    reservations: &mut Vec<(usize, usize)>,
    mut query: impl FnMut(usize) -> Option<MEMORY_BASIC_INFORMATION>,
) -> Option<usize> {
    use windows_sys::Win32::System::Memory::MEM_FREE;
    let mut total = 0;
    let mut complete = true;
    reservations.retain(|&(base, size)| {
        let end = base.saturating_add(size);
        let mut at = base;
        let mut committed = 0;
        while at < end {
            let Some(info) = query(at).filter(|info| info.RegionSize != 0) else {
                complete = false;
                break;
            };
            if info.State == MEM_FREE || info.AllocationBase as usize != base {
                return false;
            }
            let next = (info.BaseAddress as usize).saturating_add(info.RegionSize).min(end);
            if info.State == MEM_COMMIT && info.Type == MEM_PRIVATE {
                committed = saturating_add_bytes(committed, next.saturating_sub(at));
            }
            at = next;
        }
        total = saturating_add_bytes(total, committed);
        true
    });
    complete.then_some(total)
}

/// Releases the reservation at `base` with `free`, and if it succeeded
/// forgets it: from then on its addresses are not the title's, even if a
/// later allocation of the same base and size takes them, which the walk
/// could not tell apart. Only the entry read before the release is
/// forgotten: another thread can be given the same base between the
/// release and the forgetting, and its new reservation stays.
fn release_reservation(base: usize, free: impl FnOnce() -> bool) -> bool {
    let before = reservations().get(&base).copied();
    let freed = free();
    if freed && let Some(entry) = before {
        let mut map = reservations();
        if map.get(&base) == Some(&entry) {
            map.remove(&base);
        }
    }
    freed
}

/// The title's `VirtualFree` (kernel32 and the memory API set, listed only
/// while [`tracking`]): the host's, and a released reservation of the
/// title's is forgotten ([`release_reservation`]).
extern "system" fn title_virtual_free(address: *mut c_void, size: usize, kind: u32) -> BOOL {
    // SAFETY: the title's own arguments, to the host function of the same name.
    let free = || unsafe { VirtualFree(address, size, kind) };
    if kind & MEM_RELEASE == 0 {
        return free();
    }
    let mut freed = 0;
    release_reservation(address as usize, || {
        let base = address as usize;
        let mut physical = physical();
        let region = physical.wanted(base).and_then(|_| allocation_region(base));
        freed = free();
        if freed != 0 && let Some(region) = region {
            if kind & MEM_PRESERVE_PLACEHOLDER != 0 {
                physical.private_commits.remove(&base);
                physical.placeholders.split(base, size);
            } else if kind & MEM_COALESCE_PLACEHOLDERS != 0 {
                physical.placeholders.one(base, size);
            } else {
                physical.forget_range(base, region.RegionSize);
            }
        }
        freed != 0
    });
    freed
}

/// Forgets the reservations of `recorded` (a copy) that the walk dropped
/// from `walked`, each only if it is still the one copied: one recorded
/// since at the same base has another number and stays.
fn forget_walked_out(recorded: &[(usize, Reservation)], walked: &[(usize, usize)]) {
    let mut live = reservations();
    for (base, entry) in recorded {
        if walked.binary_search_by_key(base, |&(at, _)| at).is_err() && live.get(base) == Some(entry) {
            live.remove(base);
        }
    }
}

/// Reusable storage for the title-memory reservation walk. The set of
/// reservations is stable across most 250 ms samples, so keep contiguous Vec
/// capacity instead of allocating a Vec and BTreeMap again on every sample.
#[derive(Default)]
struct ReservationWalk {
    recorded: Vec<(usize, Reservation)>,
    walked: Vec<(usize, usize)>,
}

impl ReservationWalk {
    /// Refreshes the two sorted snapshots from the live reservation map.
    fn snapshot(&mut self, live: &BTreeMap<usize, Reservation>) {
        self.recorded.clear();
        self.recorded.extend(live.iter().map(|(&base, &entry)| (base, entry)));
        self.walked.clear();
        self.walked.extend(self.recorded.iter().map(|&(base, entry)| (base, entry.size)));
    }
}

static RESERVATION_WALK: LazyLock<Mutex<ReservationWalk>> =
    LazyLock::new(|| Mutex::new(ReservationWalk::default()));

/// The title's own memory in use: what it committed of its `XMemVirtualAlloc`
/// reservations, its `XMemAllocDefault` blocks and its physical pages. Walked
/// again at most every 250 ms (the title asks often). When a walk is not
/// complete ([`committed_private`]) the last complete figure stands, and is
/// walked for again at the next asking; `None` before there is one.
fn title_used() -> Option<usize> {
    use std::time::{Duration, Instant};
    static LAST: Mutex<Option<(Instant, usize)>> = Mutex::new(None);
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((at, used)) = *last
        && at.elapsed() < Duration::from_millis(250)
    {
        return Some(used);
    }
    // Snapshot the reservations without holding their lock during the
    // address walk. Reuse the two sorted Vec buffers across 250 ms samples.
    let mut walk = RESERVATION_WALK.lock().unwrap_or_else(|e| e.into_inner());
    let live = reservations();
    walk.snapshot(&live);
    drop(live);
    let private = committed_private(&mut walk.walked);
    // Those found released are released, complete walk or not.
    if walk.walked.len() < walk.recorded.len() {
        forget_walked_out(&walk.recorded, &walk.walked);
    }
    let Some(private) = private else {
        return last.map(|(_, used)| used);
    };
    // `PHYSICAL_BYTES` counts every physical page the title holds, those of
    // its alias pool too, which commit no memory of the process: so this
    // can exceed the process' own committed figure.
    let used = title_used_total(
        private,
        HEAP_BYTES.load(Ordering::Relaxed),
        PHYSICAL_BYTES.load(Ordering::Relaxed),
    );
    *last = Some((Instant::now(), used));
    Some(used)
}

/// `LARP_TITLE_MEMORY=title`: tell the title its own memory as what it uses
/// ([`title_used`]). Otherwise (`process`, the default) all the process has
/// committed, as before.
pub(crate) fn report_title_memory() -> bool {
    static TITLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *TITLE.get_or_init(|| {
        let value = std::env::var("LARP_TITLE_MEMORY").ok();
        let title = title_mode(value.as_deref()).unwrap_or_else(|| {
            tracing::warn!(value = ?value, "LARP_TITLE_MEMORY is neither `title` nor `process`: taken as `process`");
            false
        });
        tracing::info!(title, "title memory: what the title is told it uses (LARP_TITLE_MEMORY=title|process)");
        title
    })
}

/// What a value of `LARP_TITLE_MEMORY` asks: `Some(true)` for `title`,
/// `Some(false)` for `process` or none, `None` for anything else.
fn title_mode(value: Option<&str>) -> Option<bool> {
    match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        None | Some("" | "process") => Some(false),
        Some("title") => Some(true),
        Some(_) => None,
    }
}

/// What the title is told it uses: its own memory (`own`) when it is told
/// that and there is a figure, otherwise what the process has committed.
fn told(own: Option<usize>, process: usize, title: bool) -> usize {
    own.filter(|_| title).unwrap_or(process)
}

// Console additions to the host's flags.
/// 2 MiB pages; the host reads this bit as large pages, which need a
/// privilege.
const PAGES_2M: u32 = 0x2000_0000;
/// With `PAGES_2M`: 64 KiB pages; the host reads it as AWE memory.
const PAGES_64K_BIT: u32 = 0x40_0000;
const PAGES_64K: u32 = PAGES_2M | PAGES_64K_BIT;
/// The host's protection constants and `PAGE_GUARD`. Above them the console
/// adds GPU access bits (0x800-0x40000). Write-combining and uncached are
/// dropped too: our GPU side reads this memory through the CPU.
const HOST_PROTECTION: u32 = 0x1ff;
/// XMem flags of memory both processors reach: all of ours.
const GRAPHICS: u64 = 3;
/// XMem flag bit of 32-bit graphics memory.
const ADDRESS_32BIT: u64 = 4;
/// The host's write watching (not in windows-sys' memory module).
const MEM_WRITE_WATCH: u32 = 0x20_0000;
/// With `MEM_RELEASE`: joins placeholders that lie side by side (not in
/// windows-sys' memory module).
const MEM_COALESCE_PLACEHOLDERS: u32 = 0x1;

/// Virtual address space reserved below 4 GiB before `D3D12CreateDevice` runs,
/// so AMD's `amdxc64.dll` cannot exhaust the low 4 GiB before the title's
/// `ADDRESS_32BIT` `XMemVirtualAlloc` (185 MiB descriptor heap) runs.
static LOW4G_CUSHION: Mutex<Option<usize>> = Mutex::new(None);

/// Reserves a 512 MiB virtual-only (`MEM_RESERVE`, zero commit) cushion below
/// 4 GiB before the host D3D12 device is created. Released automatically if a
/// 32-bit `XMemVirtualAlloc` needs the space.
pub fn reserve_low4g_cushion() {
    let mut slot = LOW4G_CUSHION.lock().unwrap_or_else(|e| e.into_inner());
    if slot.is_some() {
        return;
    }
    let mut requirements = MEM_ADDRESS_REQUIREMENTS {
        LowestStartingAddress: std::ptr::null_mut(),
        HighestEndingAddress: u32::MAX as usize as *mut c_void,
        Alignment: 0,
    };
    let mut parameter = MEM_EXTENDED_PARAMETER::default();
    parameter.Anonymous1._bitfield = MemExtendedParameterAddressRequirements as u64;
    parameter.Anonymous2.Pointer = (&raw mut requirements).cast();
    for mb in [512usize, 384, 256] {
        // SAFETY: reserves virtual address space only (no commit).
        let at = unsafe {
            VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                mb * MIB,
                MEM_RESERVE,
                PAGE_NOACCESS,
                &mut parameter,
                1,
            )
        };
        if !at.is_null() {
            *slot = Some(at as usize);
            tracing::info!(
                at = format_args!("{at:p}"),
                size_mb = mb,
                "xmem: reserved low-4GiB cushion for 32-bit title allocations"
            );
            return;
        }
    }
}

fn release_low4g_cushion() -> bool {
    let mut slot = LOW4G_CUSHION.lock().unwrap_or_else(|e| e.into_inner());
    let Some(at) = slot.take() else {
        return false;
    };
    // SAFETY: address returned by `VirtualAlloc2(..., MEM_RESERVE, ...)` above.
    unsafe { VirtualFree(at as *mut c_void, 0, MEM_RELEASE) };
    tracing::info!(
        at = format_args!("{at:#x}"),
        "xmem: released low-4GiB cushion for 32-bit title allocation"
    );
    true
}

/// The addresses XMem `flags` allow, first and last: the low 4 GiB for
/// 32-bit memory; else from 4 GiB (kept for 32-bit requests, which the
/// title's big pools would otherwise crowd out) up to 46 down to 40 bits
/// from the field at bit 12, or 40 bits without one: the console keeps
/// title memory there, and its ray-tracing structures must be (
/// the title's BVH builder refuses one above; the title asks for its GPU heap
/// with no field). Decision 0001.
fn address_range(flags: u64) -> (usize, usize) {
    let bits = match (flags & ADDRESS_32BIT, flags >> 12 & 7) {
        (0, 0) => 40,
        (0, field) => 47 - field,
        _ => return (0, u32::MAX as usize),
    };
    (1 << 32, (1 << bits) - 1)
}

/// Counts a commit-limit refusal at one site and reports `(count, say)`, where
/// `say` is `true` only on powers of two (`1, 2, 4, 8, ...`) so a title retry
/// loop at os error 1455 cannot flood the log.
fn commit_limit_hit(counter: &std::sync::atomic::AtomicU64) -> (u64, bool) {
    let count = counter.fetch_add(1, Ordering::Relaxed).saturating_add(1);
    (count, count.is_power_of_two())
}

static VALLOC_COMMIT_LIMIT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static PHYS_WHOLE_COMMIT_LIMIT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static PHYS_ALLOC_COMMIT_LIMIT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static PHYS_COMMIT_LIMIT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub extern "system" fn XMemVirtualAlloc(
    base: *mut c_void,
    size: usize,
    kind: u32,
    flags: u64,
    protect: u32,
) -> *mut c_void {
    virtual_alloc_with(base, size, kind, flags, protect, commit_private)
}

/// Allocates or commits title virtual memory, parameterized by `commit_span`
/// so tests can inject host commit failures without altering production calls.
fn virtual_alloc_with(
    base: *mut c_void,
    size: usize,
    kind: u32,
    flags: u64,
    protect: u32,
    commit_span: impl FnMut(&Range<usize>, u32, u32) -> Result<(), u32>,
) -> *mut c_void {
    let (asked_kind, asked_protect) = (kind, protect);
    let (lowest, highest) = address_range(flags);
    let mut requirements = MEM_ADDRESS_REQUIREMENTS {
        LowestStartingAddress: lowest as *mut c_void,
        HighestEndingAddress: highest as *mut c_void,
        Alignment: if kind & (PAGES_2M | PAGES_64K_BIT) == PAGES_2M {
            2 * MIB
        } else {
            0
        },
    };
    let mut protect = match protect & HOST_PROTECTION {
        0 => PAGE_NOACCESS,
        p => p,
    };
    // A reservation of 64 KiB pages takes physical pages later
    // (`XMemMapPhysicalPages`); on the host only a placeholder can.
    // A later commit replaces only the placeholders between physical views.
    let placeholder = kind & PAGES_64K == PAGES_64K && kind & MEM_COMMIT == 0;
    if placeholder {
        if kind & MEM_REPLACE_PLACEHOLDER != 0 {
            // Part of a placeholder the title split: it stays one.
            larp_gpu::regions::reserved(base as usize, size, asked_kind, flags, asked_protect, true);
            return base;
        }
        protect = PAGE_NOACCESS;
    }
    let mut kind = kind & !(PAGES_2M | PAGES_64K_BIT);
    // The write-combined heap is committed as the title allocates from it
    // (`larp_gpu::wcdemand`), where its allocator's entries are hooked.
    let on_demand = base.is_null() && larp_gpu::wcdemand::on_demand(asked_kind, flags, asked_protect);
    if on_demand {
        kind &= !MEM_COMMIT;
    }
    if placeholder {
        kind |= MEM_RESERVE | MEM_RESERVE_PLACEHOLDER;
    }
    let mut parameter = MEM_EXTENDED_PARAMETER::default();
    parameter.Anonymous1._bitfield = MemExtendedParameterAddressRequirements as u64;
    parameter.Anonymous2.Pointer = (&raw mut requirements).cast();
    // Address requirements apply to reservations at an address of our choice.
    let constrained = base.is_null();
    if constrained {
        kind |= MEM_RESERVE;
        // The GPU side copies only the pages the title wrote since its last
        // copy (`larp_gpu`, decision 0007); placeholders cannot be
        // watched (their physical-page views are copied whole).
        if kind & MEM_RESERVE_PLACEHOLDER == 0 {
            kind |= MEM_WRITE_WATCH;
        }
    }
    let mut allocate = || {
        // SAFETY: the title's own arguments, cleaned of console bits; the
        // parameter points at `requirements`, which outlives the call.
        unsafe {
            let at = VirtualAlloc2(
                GetCurrentProcess(),
                base,
                size,
                kind,
                protect,
                if constrained { &mut parameter } else { std::ptr::null_mut() },
                constrained.into(),
            );
            if at.is_null() { Err(GetLastError()) } else { Ok(at) }
        }
    };
    let mut placeholder_commit = false;
    let result = if !constrained
        && kind == MEM_COMMIT
        && let Some(done) = commit_placeholders_with(base as usize, size, protect, commit_span)
    {
        // The individual private reservations are recorded by commit_placeholders_with.
        placeholder_commit = true;
        done.map(|()| base)
    } else {
        let first = allocate();
        if first.is_err() && constrained && flags & ADDRESS_32BIT != 0 && release_low4g_cushion() {
            allocate()
        } else {
            first
        }
    };
    let (at, code) = match result {
        Ok(at) => (at, 0),
        Err(code) => (std::ptr::null_mut(), code),
    };
    if at.is_null() {
        let error = std::io::Error::from_raw_os_error(code as i32);
        if larp_core::commit::is_commitment_limit(&error) {
            let (refused, say) = commit_limit_hit(&VALLOC_COMMIT_LIMIT);
            if refused == 1 {
                larp_loader::log_crash(&larp_core::commit::format_limit_message(
                    "XMemVirtualAlloc",
                    size,
                    &error,
                    larp_core::commit::system_commit_mib(),
                ));
            }
            if say {
                tracing::warn!(
                    base = format_args!("{base:p}"),
                    size,
                    size_mb = size / MIB,
                    asked_kind = format_args!("{asked_kind:#x}"),
                    kind = format_args!("{kind:#x}"),
                    flags = format_args!("{flags:#x}"),
                    lowest = format_args!("{lowest:#x}"),
                    highest = format_args!("{highest:#x}"),
                    %error,
                    refused,
                    "XMemVirtualAlloc: refused at the commit limit (said at each power of two)"
                );
            }
            if refused == 1 && base.is_null() && flags & ADDRESS_32BIT != 0 {
                log_low4g_map();
            }
        } else {
            tracing::warn!(
                base = format_args!("{base:p}"),
                size,
                size_mb = size / MIB,
                asked_kind = format_args!("{asked_kind:#x}"),
                kind = format_args!("{kind:#x}"),
                flags = format_args!("{flags:#x}"),
                lowest = format_args!("{lowest:#x}"),
                highest = format_args!("{highest:#x}"),
                %error,
                "XMemVirtualAlloc: failed"
            );
            if base.is_null() && flags & ADDRESS_32BIT != 0 {
                log_low4g_map();
            }
        }
        // SAFETY: diagnostics may have overwritten the calling thread's error.
        unsafe { SetLastError(code) };
        return at;
    }
    if base.is_null() {
        tracing::debug!(
            size,
            kind = format_args!("{kind:#x}"),
            flags = format_args!("{flags:#x}"),
            at = format_args!("{at:p}"),
            "XMemVirtualAlloc: placed by the host"
        );
    }
    // Remappable views need safecopy's mapping guard, even in a coherent
    // reservation. Only a heap committed at reservation may bypass it.
    if !placeholder_commit && !constrained && kind & (MEM_COMMIT | MEM_RESERVE) == MEM_COMMIT
        && (!(base as usize).is_multiple_of(PAGE) || !size.is_multiple_of(PAGE))
    {
        // An unaligned commit inside a view goes through the host directly.
        placeholder_commit = physical().wanted(at as usize).is_some();
    }
    let regions_kind = if placeholder_commit { asked_kind & !MEM_COMMIT } else { asked_kind };
    reserved(at as usize, size, regions_kind, flags, asked_protect, !base.is_null());
    if tracking() && records(kind) {
        record_reservation(at as usize, size);
    }
    if on_demand {
        larp_gpu::wcdemand::reserved(at as usize, size, protect);
    }
    // What physical pages are mapped into, for their places
    // (`Physical::wanted`).
    if kind & MEM_RESERVE != 0 {
        let mut physical = physical();
        let start = at as usize;
        physical.forget_range(start, size);
        if kind & MEM_RESERVE_PLACEHOLDER != 0 {
            // Some hosts expose only the older region flags. Check support on
            // a known placeholder before using the bit to reject stale entries.
            if !physical.reports_placeholders {
                physical.reports_placeholders = allocation_region(start).as_ref().is_some_and(is_placeholder);
            }
            physical.reservations.insert(start, size);
            physical.placeholders.one(start, size);
        }
    }
    at
}

/// Logs the largest free gap and large occupied regions (>= 32 MiB) below 4 GiB
/// when a 32-bit `XMemVirtualAlloc` fails.
fn log_low4g_map() {
    use windows_sys::Win32::System::Memory::MEM_FREE;
    let mut addr: usize = 0;
    let limit: usize = 1usize << 32;
    let mut max_free: usize = 0;
    let mut total_free: usize = 0;
    let mut busy = Vec::new();
    while addr < limit {
        let mut info = MEMORY_BASIC_INFORMATION::default();
        // SAFETY: querying our own process.
        let got = unsafe {
            VirtualQueryEx(
                GetCurrentProcess(),
                addr as *const c_void,
                &mut info,
                size_of::<MEMORY_BASIC_INFORMATION>(),
            )
        };
        if got == 0 || info.RegionSize == 0 {
            break;
        }
        let end = addr.saturating_add(info.RegionSize).min(limit);
        let span = end.saturating_sub(addr);
        if info.State == MEM_FREE {
            max_free = max_free.max(span);
            total_free += span;
        } else if span >= 32 * MIB {
            busy.push(format!(
                "{addr:#x}..{end:#x} ({} MiB, state={:#x}, type={:#x})",
                span / MIB,
                info.State,
                info.Type
            ));
        }
        addr = end;
    }
    tracing::warn!(
        max_free_mb = max_free / MIB,
        total_free_mb = total_free / MIB,
        large_regions = ?busy,
        "XMemVirtualAlloc: low 4 GiB address space map"
    );
}

/// `MEMORY_BASIC_INFORMATION` (the console's first 0x30 bytes are the
/// same), then the XMem flags and tag.
#[repr(C)]
pub struct BasicInformation {
    host: MEMORY_BASIC_INFORMATION,
    flags: u64,
    tag_code: u32,
    tag: [u8; 4],
}

// shortcut: every committed page reports graphics memory and no tag, since
// all of it is GPU-reachable here (the title's BVH builder, the
// only caller, wants graphics memory); remember the flags of
// `XMemVirtualAlloc` regions if a title tells CPU-only memory apart.
pub extern "system" fn XMemVirtualQuery(
    process: HANDLE,
    address: *const c_void,
    out: *mut BasicInformation,
) -> BOOL {
    let size = size_of::<MEMORY_BASIC_INFORMATION>();
    // SAFETY: the title passes room for the whole structure; the host
    // fails on a null one.
    unsafe {
        if VirtualQueryEx(process, address, out.cast(), size) == 0 {
            return 0;
        }
        let info = &mut *out;
        info.flags = if info.host.State == MEM_COMMIT {
            GRAPHICS
        } else {
            0
        };
        info.tag_code = 0;
        info.tag = [0; 4];
    }
    1
}

// `XMemAlloc` attributes: alignment as log2 (5 bits at 24, 4 bytes and up
// from 2), then the memory type, then bit 33: a 32-bit address.
const ALIGNMENT_SHIFT: u64 = 24;
const ALLOC_32BIT: u64 = 1 << 33;
/// Our block header: the block's size and alignment, just below the
/// pointer handed out.
const HEADER: usize = 2 * size_of::<usize>();

fn layout(size: usize, attributes: u64) -> Option<Layout> {
    // An alignment of at least 16 leaves room for the header.
    let align = 1usize << (attributes >> ALIGNMENT_SHIFT & 0x1f).max(4);
    Layout::from_size_align(size.checked_add(align)?, align).ok()
}


type AllocRoutine = extern "system" fn(usize, u64) -> *mut c_void;
type FreeRoutine = extern "system" fn(*mut c_void, u64);

/// The allocation and free routines the title's exe exports as
/// `__XMemAllocationHooks__` (the title does): `XMemAlloc` and
/// `XMemFree` call them, for the title's own calls and its middleware's;
/// the `…Default` exports do not.
fn hooks() -> [usize; 2] {
    static AT: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let at = match AT.get() {
        Some(&at) => at,
        // Looked up once the title is mapped, which is before it runs.
        None => match crate::runtime::main_image() {
            Some(base) => *AT.get_or_init(|| {
                use windows_sys::Win32::System::LibraryLoader::GetProcAddress;
                // SAFETY: a mapped image and a NUL-terminated name.
                let at = unsafe {
                    GetProcAddress(base as _, c"__XMemAllocationHooks__".as_ptr().cast())
                }
                .map_or(0, |f| f as usize);
                tracing::debug!(found = at != 0, "xmem allocation hooks: looked up");
                at
            }),
            None => 0,
        },
    };
    if at == 0 {
        return [0; 2];
    }
    // SAFETY: the export is two routine pointers.
    unsafe { (at as *const [usize; 2]).read() }
}

/// The title's general allocator, for middleware too: its hook if it has
/// one, else [`XMemAllocDefault`].
pub extern "system" fn XMemAlloc(size: usize, attributes: u64) -> *mut c_void {
    match hooks()[0] {
        0 => XMemAllocDefault(size, attributes),
        hook => {
            // SAFETY: the title's own routine of this type.
            let alloc: AllocRoutine = unsafe { std::mem::transmute(hook) };
            alloc(size, attributes)
        }
    }
}

/// See [`XMemAlloc`].
pub extern "system" fn XMemFree(address: *mut c_void, attributes: u64) {
    match hooks()[1] {
        0 => XMemFreeDefault(address, attributes),
        hook => {
            // SAFETY: the title's own routine of this type.
            let free: FreeRoutine = unsafe { std::mem::transmute(hook) };
            free(address, attributes)
        }
    }
}

/// The system allocator behind [`XMemAlloc`].
pub extern "system" fn XMemAllocDefault(size: usize, attributes: u64) -> *mut c_void {
    if attributes & ALLOC_32BIT != 0 {
        return XMemVirtualAlloc(
            std::ptr::null_mut(),
            size,
            MEM_RESERVE | MEM_COMMIT,
            GRAPHICS | ADDRESS_32BIT,
            PAGE_READWRITE,
        );
    }
    alloc_default(size, attributes, |user, layout| {
        register_block(registry(), user, layout, |registry| registry.try_reserve(1))
    })
}

/// Allocates one non-32-bit block and records it through `register`
/// (injected so a registration failure is testable without forcing a real
/// one). Registration is attempted before the block is counted in
/// `HEAP_BYTES` or handed out: when it fails, the block is given back and
/// null returned, exactly as a failed `alloc` — nothing was published, so
/// nothing is left counted or registered.
fn alloc_default(
    size: usize,
    attributes: u64,
    register: impl FnOnce(usize, Layout) -> bool,
) -> *mut c_void {
    let Some(layout) = layout(size, attributes) else {
        return std::ptr::null_mut();
    };
    // shortcut: the host heap's addresses lie above 2^40, unlike the
    // console's; nothing seen builds ray-tracing structures in this memory
    // (the title uses its GPU heap). Sub-allocate from a
    // reservation below 2^40 if one does.
    // SAFETY: the layout has a non-zero size.
    let block = unsafe { alloc(layout) };
    if block.is_null() {
        return block.cast();
    }
    // SAFETY: the block holds the alignment (at least the header) and then
    // `size` bytes.
    let user = unsafe { block.add(layout.align()) };
    if !register(user as usize, layout) {
        // SAFETY: `block` came from `alloc(layout)` above and was never
        // published or counted.
        unsafe { dealloc(block, layout) };
        return std::ptr::null_mut();
    }
    counter_add(&HEAP_BYTES, layout.size());
    // SAFETY: as above.
    unsafe {
        user.sub(HEADER)
            .cast::<[usize; 2]>()
            .write([layout.size(), layout.align()]);
    }
    user.cast()
}

/// Frees what [`XMemAllocDefault`] returned, given the same attributes.
pub extern "system" fn XMemFreeDefault(address: *mut c_void, attributes: u64) {
    if address.is_null() {
        return;
    }
    // SAFETY: the address came from `XMemAlloc` with these attributes: a
    // whole reservation, or a header-prefixed block.
    unsafe {
        if attributes & ALLOC_32BIT != 0 {
            let free = || VirtualFree(address, 0, MEM_RELEASE) != 0;
            if tracking() {
                release_reservation(address as usize, free);
            } else {
                free();
            }
            return;
        }
        let user = address.cast::<u8>();
        // The header below the pointer is the title's to corrupt and proves
        // nothing (a plausible-looking altered pair would still select a
        // wrong base): only the layout recorded at allocation, keyed by
        // this exact pointer, may free the block. Anything else — an
        // interior or foreign pointer, a double free — frees nothing.
        let layout = registry().lock().unwrap_or_else(|e| e.into_inner()).remove(&(user as usize));
        let Some(layout) = layout else {
            tracing::warn!(
                "xmem: free of {:#x}, which is no live block of this allocator; nothing is freed",
                user as usize
            );
            return;
        };
        counter_sub(&HEAP_BYTES, layout.size());
        dealloc(user.sub(layout.align()), layout);
    }
}

/// A retail console has no tools memory.
pub extern "system" fn XMemIsToolsMemAvailable() -> BOOL {
    0
}

// Physical pages: on the console, 64 KiB frames a title maps into its own
// reservations, at more than one address if it likes. Here each allocation
// is a pagefile-backed section, its pages are 64 KiB slices of it, and a
// mapping is a view of consecutive slices in place of a host placeholder.

const PAGE: usize = 64 << 10;

fn physical_mapping_size(n: usize) -> Option<usize> {
    n.checked_mul(PAGE)
}

fn physical_mapping_end(base: usize, n: usize) -> Option<usize> {
    physical_mapping_size(n).and_then(|size| base.checked_add(size))
}

/// A section, and which of its pages are committed (a bit each, in order;
/// `commit`; all of them from the start in a section committed whole): once
/// committed through any view, a page is committed for all.
/// Then its bytes, which of its places hold a page, and whether it is the
/// alias pool's ([`alias_pool_pages`]): a view of such a section is not
/// committed when it is mapped.
struct Section(HANDLE, Box<[std::sync::atomic::AtomicU64]>, usize, Mutex<Places>, bool);

/// Tries of a page's commit the host refused in a fault handler, again,
/// after a yield each: a free on another thread meanwhile gives commit back.
const COMMIT_RETRIES: usize = 3;

/// The count of pages the title asks for its alias pool, 0 when not known
/// ([`alias_pool_pages`]).
static ALIAS_POOL_PAGES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// Pages of the alias pool committed for an access of title memory there.
static ALIAS_POOL_TOUCHED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The title's alias pool is the allocation of `count` physical pages (the
/// count the build's hooks gave the title in place of the console's). The
/// pool's targets and buffers live on the card only and neither the title
/// nor the layer reads or writes their bytes in title memory
/// (`larp_gpu::regions`), so its pages are a reserved section whose
/// views stay uncommitted: addresses for the title to place resources at,
/// and no memory. An access there all the same commits its page, with a
/// warning that counts them. Call before the title runs.
pub fn alias_pool_pages(count: usize) {
    ALIAS_POOL_PAGES.store(count, std::sync::atomic::Ordering::Relaxed);
    use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, NTSTATUS};
    use windows_sys::Win32::System::Diagnostics::Debug::{
        AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH, EXCEPTION_POINTERS,
    };
    unsafe extern "system" fn touched(info: *mut EXCEPTION_POINTERS) -> i32 {
        // SAFETY: the system passes the exception being dispatched.
        let r = unsafe { &*(*info).ExceptionRecord };
        if r.ExceptionCode != EXCEPTION_ACCESS_VIOLATION as NTSTATUS || r.NumberParameters < 2 || r.ExceptionInformation[0] > 1 {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        let at = r.ExceptionInformation[1];
        // Whether the page is the pool's is read from the host's own record
        // of it, with no lock: the mapping table is held across a whole
        // change of mapping, a wait for readers included, and a fault passed
        // on while it is held is one no later handler serves: the process
        // dies. A reserved page of a successfully mapped view, outside a
        // change of mapping, is a page of the pool:
        // - only this module of the layer makes sections
        //   (`XMemAllocatePhysicalPages`), so a mapped view of ours is a
        //   view of physical pages (a reserved page of a mapped view made
        //   by another library in the process is committed as well, and
        //   warned of below as the pool's: the address it names tells);
        // - a section committed whole has no reserved page;
        // - a non-pool reserved section has every page of a view committed
        //   before the map succeeds. If both commit and rollback fail, the
        //   title gets no mapping, though the OS view remains until cleanup;
        // - during a change, a fault inside it is waited out by
        //   `larp_gpu::title_memory_remapping`'s handler, which is registered
        //   after this one (at the first change; this one before the title
        //   runs) and so is called first.
        // The state test also keeps a committed page, whatever protection
        // another part of the layer set on it, from being committed again
        // read-write: its fault is not this handler's.
        use windows_sys::Win32::System::Memory::VirtualQuery;
        let page = at & !0xFFF;
        // SAFETY: MEMORY_BASIC_INFORMATION is plain data.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: queries the process's own address space into `info`.
        let known = unsafe { VirtualQuery(page as *const c_void, &mut info, size_of::<MEMORY_BASIC_INFORMATION>()) } != 0;
        if !known || info.Type != MEM_MAPPED || info.State != MEM_RESERVE {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        // SAFETY: a reserved page of a view of the pool's reserved section.
        // The pool's pages are never marked in `Section`'s committed bits
        // (`commit` returns at once for the pool), so none is left unset here
        // for a later `commit` to trust.
        let commit_page = || unsafe { VirtualAlloc(page as *const c_void, 0x1000, MEM_COMMIT, PAGE_READWRITE) };
        // Refused (the commit limit): again after a yield, a few times, with
        // no lock held and nothing allocated; then recorded for the crash
        // report, which this fault, passed on, ends in.
        let mut done = commit_page();
        for _ in 0..COMMIT_RETRIES {
            if !done.is_null() {
                break;
            }
            std::thread::yield_now();
            done = commit_page();
        }
        if done.is_null() {
            // `raw_os_error` of the last error: a plain code, no allocation.
            let code = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
            larp_core::commit::record_failure(larp_core::commit::Subsystem::AliasPoolFault, page, 0x1000, code);
            return EXCEPTION_CONTINUE_SEARCH;
        }
        let n = ALIAS_POOL_TOUCHED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        if n <= 8 || n.is_power_of_two() {
            tracing::warn!(
                n,
                at = format_args!("{at:#x}"),
                code = format_args!("{:#x}", r.ExceptionAddress as usize),
                write = r.ExceptionInformation[0] == 1,
                "alias pool: the title accessed its memory, the page committed"
            );
        }
        EXCEPTION_CONTINUE_EXECUTION
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    // SAFETY: a handler that reads the record it is given and commits
    // memory of a view of ours.
    ONCE.call_once(|| unsafe {
        AddVectoredExceptionHandler(1, Some(touched));
    });
}


/// Which places of a section (64 KiB each, in order) hold a page, a bit
/// each, and where the search for a free one starts.
#[derive(Default)]
struct Places {
    taken: Vec<u64>,
    next: usize,
}

impl Section {
    /// Takes a place for a page: `wanted` if it is in the section and
    /// free, else the first free one. There is one for every page of the
    /// allocation, and none is given back.
    fn take(&self, wanted: Option<usize>) -> usize {
        let n = self.2 / PAGE;
        let mut places = self.3.lock().unwrap_or_else(|e| e.into_inner());
        if places.taken.is_empty() {
            places.taken = vec![0; n.div_ceil(64)];
        }
        let free = |places: &Places, i: usize| places.taken[i / 64] >> (i % 64) & 1 == 0;
        let at = match wanted.filter(|&i| i < n && free(&places, i)) {
            Some(i) => i,
            None => {
                while places.next < n && !free(&places, places.next) {
                    places.next += 1;
                }
                places.next.min(n.saturating_sub(1))
            }
        };
        places.taken[at / 64] |= 1 << (at % 64);
        at
    }
}

// SAFETY: a section handle may be used from any thread.
unsafe impl Send for Section {}
// SAFETY: as above.
unsafe impl Sync for Section {}

impl Drop for Section {
    fn drop(&mut self) {
        // SAFETY: our handle; views keep the section alive on their own.
        unsafe { CloseHandle(self.0) };
    }
}

/// Where a page lives, or what a view starts with: a section and a page
/// index in it.
#[derive(Clone)]
struct Slice {
    section: Arc<Section>,
    index: usize,
}

#[derive(Clone)]
struct View {
    len: usize,
    slice: Slice,
    /// A failed commit and rollback leave an OS mapping to unmap on retry.
    /// Only a successful commit makes it visible to the title and GPU.
    ready: bool,
}

/// A page the title holds: its section, and its place in it once it has
/// one ([`Physical::slice`]).
struct Page {
    section: Arc<Section>,
    place: Option<usize>,
}

#[derive(Default)]
struct Physical {
    next_page: usize,
    pages: HashMap<usize, Page>,
    /// The title's reservations that take physical pages, by base: their
    /// length ([`Physical::wanted`]).
    reservations: BTreeMap<usize, usize>,
    /// Full write-watched allocations made by replacing placeholders.
    private_commits: BTreeMap<usize, usize>,
    reports_placeholders: bool,
    /// Every owned OS view, including those still awaiting rollback.
    views: BTreeMap<usize, View>,
    /// The placeholders known to cover exactly a range (`map` needs no
    /// split there).
    placeholders: Placeholders,
}

/// Placeholders known to cover exactly `[start, start + len)`, by start:
/// what our own calls left behind. A view taken away with its placeholder
/// kept leaves one of exactly its range, and a split one of exactly the
/// range split out (and, if the placeholder split was known, one of exactly
/// each part left over on either side). The system never joins
/// placeholders on its own, and we never ask it to. A mapping, or anything
/// that makes a belief doubtful, forgets every placeholder it touches.
/// Belief is never trusted: a view mapped where a placeholder is believed
/// to be, and failing, is mapped again after the split the belief spared.
#[derive(Default)]
struct Placeholders(BTreeMap<usize, usize>);

/// Both maps contain disjoint allocations. Any overlap invalidates an
/// exact allocation record, including one starting before the new range.
fn forget_allocations(map: &mut BTreeMap<usize, usize>, base: usize, end: usize) {
    while let Some((&at, &size)) = map.range(..end).next_back() {
        if at < base && base - at >= size {
            break;
        }
        map.remove(&at);
    }
}

impl Placeholders {
    /// Whether `[base, base + len)` is known to be exactly one placeholder.
    fn exact(&self, base: usize, len: usize) -> bool {
        self.0.get(&base) == Some(&len)
    }

    /// Whether a placeholder is known to start at `at`.
    fn starts(&self, at: usize) -> bool {
        self.0.contains_key(&at)
    }

    /// Whether a placeholder is known to end at `at`.
    fn ends(&self, at: usize) -> bool {
        self.0.range(..at).next_back().is_some_and(|(&start, &len)| start + len == at)
    }

    /// Forgets the placeholders known to meet `[base, base + len)`.
    fn forget(&mut self, base: usize, len: usize) {
        forget_allocations(&mut self.0, base, base + len);
    }

    /// `[base, base + len)` is now exactly one placeholder: a view of it
    /// taken away with its placeholder kept.
    fn one(&mut self, base: usize, len: usize) {
        self.forget(base, len);
        self.0.insert(base, len);
    }

    /// `[base, base + len)` was split out of the placeholder holding it.
    fn split(&mut self, base: usize, len: usize) {
        let end = base + len;
        let holder = self
            .0
            .range(..=base)
            .next_back()
            .map(|(&at, &size)| (at, at + size))
            .filter(|&(_, past)| past >= end);
        self.one(base, len);
        if let Some((at, past)) = holder {
            if at < base {
                self.0.insert(at, base - at);
            }
            if past > end {
                self.0.insert(end, past - end);
            }
        }
    }
}

impl Physical {
    /// A release may cover just one piece of a reservation split by a
    /// mapping or private commit. Keep both surviving pieces usable.
    fn forget_range(&mut self, base: usize, len: usize) {
        let Some(end) = base.checked_add(len) else { return };
        let first = self.reservations.range(..=base).next_back()
            .filter(|&(&at, &size)| base - at < size)
            .map_or(base, |(&at, _)| at);
        while let Some((&at, &size)) = self.reservations.range(first..end).next_back() {
            self.reservations.remove(&at);
            if let Some(past) = at.checked_add(size) && past > end {
                self.reservations.insert(end, past - end);
            }
            if at < base {
                self.reservations.insert(at, base - at);
                break;
            }
        }
        self.placeholders.forget(base, len);
        forget_allocations(&mut self.private_commits, base, end);
    }

    /// Where `page` lives. A page gets its place in its section the first
    /// time it is asked for: `wanted` if that place is free, else the
    /// first free one. The title chooses which of an allocation's pages go
    /// where, and maps one allocation over a whole reservation in an order
    /// of its own (its graphics heap: the fourth region first); with the
    /// place taken from the address ([`Physical::wanted`]) the section
    /// follows the addresses, and memory that is consecutive for the
    /// title is consecutive in the section.
    fn slice(&mut self, page: usize, wanted: Option<usize>) -> Option<Slice> {
        let p = self.pages.get_mut(&page)?;
        let index = match p.place {
            Some(index) => index,
            None => {
                let index = p.section.take(wanted);
                p.place = Some(index);
                index
            }
        };
        Some(Slice { section: p.section.clone(), index })
    }

    /// Where `page` lives, if it has a place yet.
    fn placed(&self, page: usize) -> Option<Slice> {
        let p = self.pages.get(&page)?;
        Some(Slice { section: p.section.clone(), index: p.place? })
    }

    /// The place that keeps a page mapped at `address` in the order of
    /// the addresses: its distance in pages from the start of the
    /// reservation it is mapped into.
    fn wanted(&self, address: usize) -> Option<usize> {
        let (&base, &len) = self.reservations.range(..=address).next_back()?;
        (address < base + len).then(|| (address - base) / PAGE)
    }
}

static PHYSICAL: LazyLock<Mutex<Physical>> = LazyLock::new(|| {
    Mutex::new(Physical {
        // Page numbers are opaque to titles; 0 stays unused.
        next_page: 0x10_0000,
        ..Default::default()
    })
});

fn physical() -> MutexGuard<'static, Physical> {
    PHYSICAL.lock().unwrap_or_else(|e| e.into_inner())
}

/// Commits every page of the reserved section `section` of `size` bytes,
/// through a view of all of it that is taken away again. Whether it did.
fn commit_whole(section: HANDLE, size: usize) -> bool {
    // SAFETY: a view of our own section, where the system finds room; nothing
    // else knows its address before it is gone again.
    unsafe {
        let process = GetCurrentProcess();
        let view = MapViewOfFile3(section, process, std::ptr::null(), 0, size, 0, PAGE_READWRITE, std::ptr::null_mut(), 0);
        if view.Value.is_null() {
            return false;
        }
        let done = !VirtualAlloc(view.Value, size, MEM_COMMIT, PAGE_READWRITE).is_null();
        UnmapViewOfFile2(process, view, 0);
        done
    }
}

/// Non-alias physical-page sections at or above this size are created
/// `SEC_RESERVE` on native Windows and committed lazily as views are mapped
/// (`commit`), so large title pools (up to 6.1 GiB) do not charge unused
/// Windows commit upfront.
const LAZY_SECTION_MIN_BYTES: usize = 64 * MIB;

/// How [`XMemAllocatePhysicalPages`] creates and initially commits a section.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SectionMode {
    /// `SEC_COMMIT`: every page committed upfront at creation (falling back to
    /// `SEC_RESERVE` if the host refuses).
    CommitUpfront,
    /// `SEC_RESERVE` followed immediately by [`commit_whole`]: Wine workaround
    /// so remapped views stay closed until mapped over placeholders.
    ReserveThenCommitWhole,
    /// `SEC_RESERVE` without [`commit_whole`]: pages commit lazily as views are
    /// mapped (`commit`), or remain reserved for the alias pool.
    ReserveLazy,
}

/// Chooses the creation and initial-commit strategy for a physical-page
/// section of `size` bytes.
const fn section_mode(size: usize, pool: bool, on_wine: bool) -> SectionMode {
    if pool {
        SectionMode::ReserveLazy
    } else if on_wine {
        SectionMode::ReserveThenCommitWhole
    } else if size >= LAZY_SECTION_MIN_BYTES {
        SectionMode::ReserveLazy
    } else {
        SectionMode::CommitUpfront
    }
}

/// `count` is in and out (pages wanted, pages given); all or nothing here.
pub extern "system" fn XMemAllocatePhysicalPages(
    flags: u64,
    count: *mut usize,
    pages: *mut usize,
) -> BOOL {
    if count.is_null() || pages.is_null() {
        return 0;
    }
    // SAFETY: checked non-null.
    let n = unsafe { *count };
    let Some(size) = n.checked_mul(PAGE).filter(|&s| s > 0) else {
        return 0;
    };
    // On native Windows, small non-alias sections are created `SEC_COMMIT`
    // upfront (falling back to `SEC_RESERVE` if the host refuses, e.g. errors
    // 1450/1455). Large non-alias sections (`>= LAZY_SECTION_MIN_BYTES`, where
    // the title asks for up to 6.1 GiB at a time) are created `SEC_RESERVE`
    // directly so unused pages do not charge Windows commit upfront; each
    // mapped view commits its pages lazily (`commit`).
    //
    // Under Wine it is a sparse file, free until touched, and made reserved,
    // then committed ([`commit_whole`]). Wine maps a view of a section made
    // committed in two steps: the placeholder's own empty memory is opened to
    // reads and writes, then the section is mapped over it. For that moment a
    // thread reads zeros there, and its writes are lost, with no fault for
    // the gap's handler (`larp_gpu::title_memory_remapping`) to wait on; and
    // views the title is using are taken away and mapped again all the time
    // ([`lift`]). A view of a section made reserved stays closed until the
    // section is there. (Asking for such a view's protection, or changing it,
    // then costs a request to the wineserver.)
    let make = |kind| {
        // SAFETY: plain section creation.
        unsafe {
            CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE | kind,
                (size as u64 >> 32) as u32,
                size as u32,
                std::ptr::null(),
            )
        }
    };
    let pool = n == ALIAS_POOL_PAGES.load(std::sync::atomic::Ordering::Relaxed);
    let mode = section_mode(size, pool, larp_core::wine::on_wine());
    let (handle, whole) = match mode {
        SectionMode::CommitUpfront => {
            let mut handle = make(SEC_COMMIT);
            let whole = !handle.is_null();
            if handle.is_null() {
                let error = std::io::Error::last_os_error();
                if larp_core::commit::is_commitment_limit(&error) {
                    let (refused, say) = commit_limit_hit(&PHYS_WHOLE_COMMIT_LIMIT);
                    if say {
                        tracing::warn!(
                            n,
                            %error,
                            refused,
                            "physical pages: a section could not be committed whole at the commit limit, made reserved with its pages committed as they are mapped (said at each power of two)"
                        );
                    }
                } else {
                    tracing::warn!(
                        n,
                        %error,
                        "physical pages: a section could not be committed whole, made reserved with its pages committed as they are mapped"
                    );
                }
                handle = make(SEC_RESERVE);
            }
            (handle, whole)
        }
        SectionMode::ReserveThenCommitWhole => {
            let handle = make(SEC_RESERVE);
            let whole = !handle.is_null() && commit_whole(handle, size);
            if !handle.is_null() && !whole {
                // (The view of all of it needs as much free address space in one
                // piece, which a section mapped page by page does not.)
                let error = std::io::Error::last_os_error();
                if larp_core::commit::is_commitment_limit(&error) {
                    let (refused, say) = commit_limit_hit(&PHYS_WHOLE_COMMIT_LIMIT);
                    if say {
                        tracing::warn!(
                            n,
                            %error,
                            refused,
                            "physical pages: a section was not committed whole at the commit limit, its pages are committed as they are mapped (said at each power of two)"
                        );
                    }
                } else {
                    tracing::warn!(n, %error, "physical pages: a section was not committed whole, its pages are committed as they are mapped");
                }
            }
            (handle, whole)
        }
        SectionMode::ReserveLazy => (make(SEC_RESERVE), false),
    };
    if handle.is_null() {
        let error = std::io::Error::last_os_error();
        if larp_core::commit::is_commitment_limit(&error) {
            larp_core::commit::record_failure(
                larp_core::commit::Subsystem::PhysicalPages,
                0,
                size,
                larp_core::commit::ERROR_COMMITMENT_LIMIT,
            );
            let (refused, say) = commit_limit_hit(&PHYS_ALLOC_COMMIT_LIMIT);
            if !COMMIT_LIMIT_SAID.swap(true, Ordering::Relaxed) {
                larp_loader::log_crash(&larp_core::commit::format_limit_message(
                    "physical pages",
                    size,
                    &error,
                    larp_core::commit::system_commit_mib(),
                ));
            } else if say {
                tracing::warn!(
                    n,
                    size,
                    %error,
                    refused,
                    "XMemAllocatePhysicalPages: refused at the commit limit (said at each power of two)"
                );
            }
        } else {
            tracing::warn!(n, %error, "XMemAllocatePhysicalPages: failed");
        }
        // SAFETY: checked non-null.
        unsafe { count.write(0) };
        return 0;
    }
    tracing::debug!(
        n,
        flags = format_args!("{flags:#x}"),
        ?mode,
        whole,
        "XMemAllocatePhysicalPages: allocated"
    );
    // Every page of a section committed whole is committed.
    let committed = (0..n.div_ceil(64)).map(|_| std::sync::atomic::AtomicU64::new(if whole { u64::MAX } else { 0 })).collect();
    let section = Arc::new(Section(handle, committed, size, Mutex::default(), pool));
    counter_add(&PHYSICAL_BYTES, size);
    let mut physical = physical();
    let first = physical.next_page;
    physical.next_page += n * FRAMES;
    for index in 0..n {
        let number = first + index * FRAMES;
        physical.pages.insert(number, Page { section: section.clone(), place: None });
        // SAFETY: the title passes room for `n` page numbers.
        unsafe { pages.add(index).write(number) };
    }
    1
}

/// Page numbers count 4 KiB frames, so a 64 KiB page's is a multiple of
/// 16: the title keeps them as 21-bit `number >> 4` and rebuilds
/// them with `<< 4` (128 GiB of pages at most).
const FRAMES: usize = PAGE >> 12;

/// Pages still mapped stay readable through their views until unmapped.
pub extern "system" fn XMemFreePhysicalPages(n: usize, pages: *const usize) -> BOOL {
    if pages.is_null() {
        return 0;
    }
    let mut physical = physical();
    for i in 0..n {
        // SAFETY: the title passes `n` page numbers.
        if physical.pages.remove(&unsafe { *pages.add(i) }).is_some() {
            counter_sub(&PHYSICAL_BYTES, PAGE);
        }
    }
    1
}

/// Maps `n` pages at `address`, in place of what is mapped there; null
/// `pages` unmaps. Returns `address`, or null if a page or the host fails.
pub extern "system" fn XMemMapPhysicalPages(
    address: *mut c_void,
    n: usize,
    pages: *const usize,
) -> *mut c_void {
    let base = address as usize;
    let Some(end) = physical_mapping_end(base, n) else {
        return std::ptr::null_mut();
    };
    let size = end - base;
    #[cfg(feature = "diagnostics")]
    count_change(n, !pages.is_null());
    let mut physical = physical();
    // Pages already shown where the title maps them are left as they are.
    // Each change of mapping takes whole views away and maps them again,
    // and under Wine each of those holds the lock over the process's memory
    // map across wineserver requests, which every write-watch asking and
    // protection change of ours waits for. Pages that stay where they are
    // show the same bytes: nothing is told to the GPU side either.
    if !pages.is_null() && n > 0 {
        // SAFETY: the title passes `n` page numbers.
        let wanted = unsafe { std::slice::from_raw_parts(pages, n) };
        if shown_already(&physical, base, wanted) {
            larp_gpu::mapping_note(3, n as u64);
            return address;
        }
    }
    // Until the pages are mapped again: `unmap` takes whole views away and
    // maps what stays of them again, and a mapped view is a reservation
    // until it is committed. A read of title memory in place must not fall
    // into that gap (`larp_gpu::title_memory_remapping`); reads of other
    // bytes go on.
    //
    // The table is held across that wait, so a change that waits for a
    // reader in place stops every other mapping call (and `mapped_pages`
    // gives nothing) until the read ends. What that costs is the log's
    // "ms of them waiting for reads in place" on the line of changes of
    // title memory's mapping. No exception handler needs the table
    // (`alias_pool_pages`), so a fault never waits on it. When
    // that figure is no longer zero, the steps that lift it: under the table,
    // compute the range and whether it is shown already; let the table go;
    // wait for the readers holding nothing; take the table again and compute
    // the range again; go on if it lies inside the range waited for, else
    // wait again over the union of the two. The lock order is then the
    // spans' wait before the table, never the table and then the wait.
    let (from, to) = reach(&physical, base, end - base);
    let (from, to) = if pages.is_null() { (from, to) } else { joins(&physical, from, to) };
    let _changing = larp_gpu::title_memory_remapping(from, to - from);
    if !unmap(&mut physical, base, size) {
        return std::ptr::null_mut();
    }
    if pages.is_null() {
        return address;
    }
    // SAFETY: the title passes `n` page numbers.
    let pages = unsafe { std::slice::from_raw_parts(pages, n) };
    // Pages mapped for the first time take their places by their
    // addresses (`Physical::slice`).
    let wanted = physical.wanted(base);
    for (k, page) in pages.iter().enumerate() {
        physical.slice(*page, wanted.map(|w| w + k));
    }
    if let Some(&bad) = pages.iter().find(|&&page| physical.placed(page).is_none()) {
        tracing::warn!(page = bad, "XMemMapPhysicalPages: unknown page");
        return std::ptr::null_mut();
    }
    let mut i = 0;
    while i < n {
        let Some(first) = physical.placed(pages[i]) else {
            tracing::warn!(page = pages[i], "XMemMapPhysicalPages: unknown page");
            if i > 0 {
                unmap(&mut physical, base, i * PAGE);
            }
            return std::ptr::null_mut();
        };
        // One view per run of consecutive slices of one section.
        let run = 1 + pages[i + 1..]
            .iter()
            .zip(1..)
            .take_while(|&(page, k)| {
                physical.placed(*page).is_some_and(|s| {
                    Arc::ptr_eq(&s.section, &first.section) && s.index == first.index + k
                })
            })
            .count();
        if let Some(next) = pages.get(i + run).and_then(|page| physical.placed(*page)) {
            let why = if Arc::ptr_eq(&next.section, &first.section) {
                larp_gpu::ViewShort::Place
            } else {
                larp_gpu::ViewShort::Section
            };
            larp_gpu::title_memory_view_short(why, 1);
        }
        if !map_joined(&mut physical, base + i * PAGE, run * PAGE, first) {
            // Unwind every earlier run mapped in this request (cutting back
            // any left-hand neighbour that run 0 coalesced with).
            if i > 0 {
                unmap(&mut physical, base, i * PAGE);
            }
            return std::ptr::null_mut();
        }
        i += run;
    }
    address
}

#[cfg(feature = "diagnostics")]
thread_local! {
    /// Whether the thread is in `XMemMapPhysicalPagesScatter`.
    static IN_SCATTER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Diagnostics: an `XMemMapPhysicalPages` call of `n` pages, mapping them
/// (`map`) or clearing them, counted by who called: the scattered mapping,
/// or the title from where it returns to (taken from the stack; first frame
/// skipped is this function, the second `XMemMapPhysicalPages`).
#[cfg(feature = "diagnostics")]
#[inline(never)]
fn count_change(n: usize, map: bool) {
    let origin = if IN_SCATTER.get() {
        larp_gpu::MappingOrigin::Scatter
    } else {
        use windows_sys::Win32::System::Diagnostics::Debug::RtlCaptureStackBackTrace;
        let mut frame = std::ptr::null_mut();
        // SAFETY: room for one frame.
        let found = unsafe { RtlCaptureStackBackTrace(2, 1, &mut frame, std::ptr::null_mut()) } == 1;
        larp_gpu::MappingOrigin::Title {
            at: if found { frame as usize } else { 0 },
            image: crate::runtime::main_image().unwrap_or(0),
        }
    };
    larp_gpu::mapping_change(origin, map, n as u64);
}

/// For the alias pool's layout on the host and its diagnostics line
/// (`larp_gpu::regions::pool_pages`, `log_pool`): each 64 KiB page of `[from, to)` a view shows now, as its address and
/// the physical page it shows, named by its section and its place there
/// ([`Physical::slice`]: one place for each page, kept while the page
/// lives). The views are what is mapped, so nothing more is kept for it.
/// `false`, with nothing listed, while a mapping call holds the table: the
/// askers hold locks of `larp_gpu`'s and do not wait for one (a mapping
/// call waits for the title memory's readers under the table's lock).
fn mapped_pages(from: usize, to: usize, out: &mut Vec<(usize, [usize; 2])>) -> bool {
    let physical = match PHYSICAL.try_lock() {
        Ok(physical) => physical,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => return false,
    };
    let first = physical
        .views
        .range(..=from)
        .next_back()
        .filter(|(base, view)| **base + view.len > from)
        .map_or(from, |(&base, _)| base);
    for (&base, view) in physical.views.range(first..to) {
        if !view.ready {
            continue;
        }
        let View { len, slice, .. } = view;
        let section = Arc::as_ptr(&slice.section) as usize;
        let mut at = if base < from { base + (from - base).next_multiple_of(PAGE) } else { base };
        while at < (base + len).min(to) {
            out.push((at, [section, slice.index + (at - base) / PAGE]));
            at += PAGE;
        }
    }
    true
}

/// Whether every page of `pages` is shown at `base` on, page after page, by
/// the views mapped now: mapping them there again changes nothing.
fn shown_already(physical: &Physical, base: usize, pages: &[usize]) -> bool {
    pages.iter().enumerate().all(|(k, page)| {
        let at = base + k * PAGE;
        let Some(want) = physical.placed(*page) else {
            return false;
        };
        physical
            .views
            .range(..=at)
            .next_back()
            .filter(|(start, view)| view.ready && at < *start + view.len)
            .is_some_and(|(start, view)| {
                let slice = &view.slice;
                Arc::ptr_eq(&slice.section, &want.section) && slice.index + (at - start) / PAGE == want.index
            })
    })
}

/// One page at each address; null `pages`, or a page number 0, unmaps
/// (the title passes 0 for addresses to clear).
pub extern "system" fn XMemMapPhysicalPagesScatter(
    addresses: *const *mut c_void,
    n: usize,
    pages: *const usize,
) -> BOOL {
    if addresses.is_null() {
        return 0;
    }
    // Addresses that follow one another and are all mapped or all cleared
    // go to `XMemMapPhysicalPages` as one run: one view for the pages that
    // also follow one another in their section, one call to take a run
    // away. A view per page made tens of thousands of views, and under
    // Wine every view mapped or taken away costs a walk of the server's
    // list of them all, under the lock over the process's memory map (0.3
    // to 0.4 ms each with the world loaded). Windows cannot cut
    // a mapped view, so a later change of one page of a run takes its view
    // away whole and maps the rest again; a title thread touching the rest
    // in that moment faults, waits and goes on
    // (`larp_gpu::title_memory_remapping`'s handler).
    #[cfg(feature = "diagnostics")]
    {
        // SAFETY: the title passes `n` addresses and, unless null, `n` pages.
        let (addresses, pages) = unsafe {
            (std::slice::from_raw_parts(addresses, n), (!pages.is_null()).then(|| std::slice::from_raw_parts(pages, n)))
        };
        let clear = |i: usize| pages.is_none_or(|p| p[i] == 0);
        let runs = (0..n)
            .filter(|&i| {
                i == 0
                    || physical_mapping_end(addresses[i - 1] as usize, 1) != Some(addresses[i] as usize)
                    || clear(i) != clear(i - 1)
            })
            .count();
        larp_gpu::mapping_note(0, 1);
        larp_gpu::mapping_note(1, n as u64);
        larp_gpu::mapping_note(2, runs as u64);
    }
    // The runs' calls below are counted as the scattered mapping's.
    #[cfg(feature = "diagnostics")]
    let _scattering = {
        struct Scattering;
        impl Drop for Scattering {
            fn drop(&mut self) {
                IN_SCATTER.set(false);
            }
        }
        IN_SCATTER.set(true);
        Scattering
    };
    // SAFETY: the title passes `n` addresses and, unless null, `n` pages.
    let address = |i: usize| unsafe { *addresses.add(i) };
    // SAFETY: as above.
    let clear = |i: usize| pages.is_null() || unsafe { *pages.add(i) } == 0;
    // Pages shown already where the title maps them stay out of the runs
    // (a run with one of them inside would be taken away and mapped again
    // whole, a gap over a page that does not change).
    let shown: Vec<bool> = {
        let physical = physical();
        (0..n)
            .map(|i| {
                // SAFETY: inside the title's `n` pages.
                !clear(i) && shown_already(&physical, address(i) as usize, unsafe { std::slice::from_raw_parts(pages.add(i), 1) })
            })
            .collect()
    };
    let mut i = 0;
    while i < n {
        if shown[i] {
            larp_gpu::mapping_note(3, 1);
            i += 1;
            continue;
        }
        let mut run = 1;
        while i + run < n
            && !shown[i + run]
            && physical_mapping_end(address(i) as usize, run) == Some(address(i + run) as usize)
            && clear(i + run) == clear(i)
        {
            run += 1;
        }
        // SAFETY: inside the title's `n` pages.
        let page = if clear(i) { std::ptr::null() } else { unsafe { pages.add(i) } };
        if XMemMapPhysicalPages(address(i), run, page).is_null() {
            return 0;
        }
        i += run;
    }
    1
}

/// Whether the section pages shown by a fresh mapping are already committed.
/// A view with uncommitted pages must be mapped and committed before neighbours
/// are lifted for coalescing, so a commit + rollback-unmap failure cannot hide
/// live neighbours' GPU view records alongside the failed fresh range.
fn pages_already_committed(slice: &Slice, len: usize) -> bool {
    if slice.section.4 || len == 0 {
        return true;
    }
    let Ok(range) = section_page_range(slice, len) else {
        return false;
    };
    for_each_uncommitted_run(&slice.section.1, range, |_| false)
}

fn can_join_left(physical: &Physical, base: usize, len: usize, slice: &Slice) -> Option<usize> {
    physical
        .views
        .range(..base)
        .next_back()
        .filter(|&(&at, view)| {
            view.ready
                && at.checked_add(view.len) == Some(base)
                && view.len.checked_add(len).is_some_and(|total| total <= VIEW_MOST)
                && Arc::ptr_eq(&view.slice.section, &slice.section)
                && view.slice.index.checked_add(view.len / PAGE) == Some(slice.index)
        })
        .map(|(&at, _)| at)
}

fn can_join_right(physical: &Physical, base: usize, len: usize, slice: &Slice) -> Option<usize> {
    let end = base.checked_add(len)?;
    physical
        .views
        .get(&end)
        .filter(|view| {
            view.ready
                && view.len.checked_add(len).is_some_and(|total| total <= VIEW_MOST)
                && Arc::ptr_eq(&view.slice.section, &slice.section)
                && slice.index.checked_add(len / PAGE) == Some(view.slice.index)
        })
        .map(|_| end)
}

/// The most a view grows to by joining its neighbours ([`map_joined`]). A
/// view is taken away and mapped again whole for every page that joins it
/// and for every page of it the title changes, and for that moment none of
/// it is mapped.
const VIEW_MOST: usize = 64 * PAGE;

/// [`map`], after joining the view to its neighbours: where the view that
/// ends at `base` shows the places just before `slice`'s in the same
/// section, or the view that starts at the range's end those just after,
/// that view is taken away and one view is mapped over both, up to
/// [`VIEW_MOST`]. So the views follow the places whatever the order the
/// title maps its pages in: its pool at start-up goes page by page, 47,380
/// calls, and one view a page left as many views for the system to keep,
/// which under Wine every later change of mapping walks (the server's list
/// of a process's views: 0.3 to 0.4 ms a call with 50,000 of them,
/// in two runs). The caller's change of mapping holds the neighbours
/// too ([`joins`]).
fn map_joined(physical: &mut Physical, mut base: usize, mut len: usize, mut slice: Slice) -> bool {
    let fresh = (base, base + len);
    let has_neighbour = can_join_left(physical, base, len, &slice).is_some()
        || can_join_right(physical, base, len, &slice).is_some();
    let mut lifted_fresh: Option<(usize, usize, Slice)> = None;
    let fresh_for_map = if has_neighbour && !pages_already_committed(&slice, len) {
        // Commit fresh pages before lifting compatible neighbours so a failed
        // commit + rollback-unmap never strips their published GPU view records.
        if !map(physical, base, len, slice.clone(), fresh) {
            return false;
        }
        // If `map` fell back to page-by-page mapping, `fresh` is already
        // mapped and published as 1-page views and cannot coalesce further.
        if physical.views.get(&base).is_none_or(|view| !view.ready || view.len != len) {
            return true;
        }
        let Some((size, s)) = lift(physical, base) else {
            return true;
        };
        lifted_fresh = Some((base, size, s));
        (fresh.0, fresh.0)
    } else {
        fresh
    };

    let mut joined = 0;
    let mut lifted_left: Option<(usize, usize, Slice)> = None;
    let mut lifted_right: Option<(usize, usize, Slice)> = None;
    if let Some(at) = can_join_left(physical, base, len, &slice)
        && let Some((size, s)) = lift(physical, at)
    {
        lifted_left = Some((at, size, s.clone()));
        (base, len, slice) = (at, len + size, s);
        joined += 1;
    }
    if let Some(end) = can_join_right(physical, base, len, &slice)
        && let Some((size, s)) = lift(physical, end)
    {
        lifted_right = Some((end, size, s));
        len += size;
        joined += 1;
    }
    if joined == 0
        && let Some((at, size, s)) = lifted_fresh
    {
        return restore_lifted(physical, at, size, s);
    }
    if joined > 0 {
        larp_gpu::title_memory_view_short(larp_gpu::ViewShort::Joined, joined);
        // One placeholder under the view to be: `map` then maps at once.
        join(physical, base, len);
    }
    if map(physical, base, len, slice, fresh_for_map) {
        return true;
    }
    // `map` unwound any pages it mapped during a page-by-page fallback;
    // restore every live view we lifted before returning.
    if let Some((at, size, s)) = lifted_left {
        restore_lifted(physical, at, size, s);
    }
    let fresh_restored = lifted_fresh.is_some_and(|(at, size, s)| restore_lifted(physical, at, size, s));
    if let Some((at, size, s)) = lifted_right {
        restore_lifted(physical, at, size, s);
    }
    fresh_restored
}

/// Restores a live view lifted for coalescing after the combined mapping
/// failed: remaps its exact original slice with no `remapped` notice (the
/// bytes never changed) and puts its GPU view record back. If a failed
/// rollback unmap left any sub-view still mapped inside `[at, at + size)`,
/// restores only the gaps so existing views are never overwritten. Returns
/// `true` if the full range is live (`ready`) again.
fn restore_lifted(physical: &mut Physical, at: usize, size: usize, slice: Slice) -> bool {
    let end = at + size;
    let prior = physical
        .views
        .range(..at)
        .next_back()
        .filter(|&(&start, view)| start + view.len > at)
        .map(|(&start, view)| (start + view.len, view.ready));
    // A failed rollback of the combined view can still cover the entire
    // right neighbour even though its base precedes this range.
    if let Some((prior_end, ready)) = prior
        && prior_end >= end
    {
        return ready;
    }
    if prior.is_none() && physical.views.range(at..end).next().is_none() {
        if !map(physical, at, size, slice, (at, at)) {
            tracing::error!(
                address = format_args!("{at:#x}"),
                size,
                "physical pages: restoring lifted neighbour view failed"
            );
            return false;
        }
        return true;
    }
    let existing: Vec<(usize, usize, bool)> = physical
        .views
        .range(at..end)
        .map(|(&start, view)| (start, view.len, view.ready))
        .collect();
    let mut ok = prior.is_none_or(|(_, ready)| ready);
    let mut cursor = prior.map_or(at, |(prior_end, _)| prior_end);
    for (start, len, ready) in existing {
        if !ready {
            ok = false;
        }
        if cursor < start {
            let gap = start - cursor;
            let gap_slice = Slice { index: slice.index + (cursor - at) / PAGE, section: slice.section.clone() };
            if !map(physical, cursor, gap, gap_slice, (cursor, cursor)) {
                tracing::error!(
                    address = format_args!("{cursor:#x}"),
                    size = gap,
                    "physical pages: restoring lifted neighbour gap failed"
                );
                ok = false;
            }
        }
        cursor = cursor.max(start + len);
    }
    if cursor < end {
        let gap = end - cursor;
        let gap_slice = Slice { index: slice.index + (cursor - at) / PAGE, section: slice.section.clone() };
        if !map(physical, cursor, gap, gap_slice, (cursor, cursor)) {
            tracing::error!(
                address = format_args!("{cursor:#x}"),
                size = gap,
                "physical pages: restoring lifted neighbour gap failed"
            );
            ok = false;
        }
    }
    ok
}

/// The bytes a mapping of `[from, to)` changes with the neighbours
/// [`map_joined`] may join: the view ending at `from` and the one starting
/// at `to`, where they could still grow.
fn joins(physical: &Physical, from: usize, to: usize) -> (usize, usize) {
    let mut reach = (from, to);
    if let Some((&at, view)) = physical.views.range(..from).next_back()
        && at + view.len == from
        && view.len < VIEW_MOST
    {
        reach.0 = at;
    }
    if let Some(view) = physical.views.get(&to)
        && view.len < VIEW_MOST
    {
        reach.1 = to + view.len;
    }
    reach
}

/// Takes the whole view at `at` away, to be mapped again at once as part
/// of a longer one: what it shows does not change, and the GPU side is
/// told so (`larp_gpu::title_memory_view_again`: as for what stays of a
/// view `unmap` cuts). Returns the lifted `(size, slice)` on success; if
/// `UnmapViewOfFile2` fails, keeps ownership in `physical.views` and puts
/// the GPU view record back so no live mapping is forgotten.
fn lift(physical: &mut Physical, at: usize) -> Option<(usize, Slice)> {
    let View { len: size, slice, .. } = physical.views.get(&at).filter(|view| view.ready)?.clone();
    notify_view_again(at, size);
    // SAFETY: a view we mapped; it becomes a placeholder again.
    let unmapped = unmap_view_call(at, size, || {
        larp_gpu::mapping_call(true, || unsafe {
            UnmapViewOfFile2(GetCurrentProcess(), MEMORY_MAPPED_VIEW_ADDRESS { Value: at as *mut c_void }, MEM_PRESERVE_PLACEHOLDER)
        })
    });
    if unmapped == 0 {
        tracing::warn!(
            address = format_args!("{at:#x}"),
            size,
            error = %std::io::Error::last_os_error(),
            "physical pages: lifting neighbour view failed; keeping ownership"
        );
        notify_view(at, size, slice.section.0 as usize, (slice.index * PAGE) as u64);
        return None;
    }
    physical.views.remove(&at);
    physical.placeholders.one(at, size);
    larp_gpu::title_memory_view_call(false, size / PAGE, physical.views.len());
    Some((size, slice))
}

/// Joins the placeholders `[base, base + len)` lies over into one of
/// exactly that range: its first and last page are split out of the
/// placeholders that hold them, which makes the range's ends placeholder
/// ends, and those between are joined. Whether it is one now. None of that
/// asks the server anything under Wine.
///
/// An end of the range known to be a placeholder's end already is not split
/// out first. A view lifted to be joined leaves a placeholder of exactly its
/// range ([`lift`]), so a page that joins the view before it finds the
/// range's start known: at one frame reset the title mapped 28,700 pages one
/// by one, each joining the view before it, and each join split a first page
/// out that the joining put back. If the join fails without a split the
/// belief was wrong, and the range is joined with both, as it was before.
fn join(physical: &mut Physical, base: usize, len: usize) -> bool {
    if physical.placeholders.exact(base, len) {
        return true;
    }
    let known = [physical.placeholders.starts(base), physical.placeholders.ends(base + len)];
    join_split(physical, base, len, known) || (known != [false; 2] && join_split(physical, base, len, [false; 2]))
}

/// [`join`] with the range's first and last page split out, but for the
/// ends `spared` (the start, the end).
fn join_split(physical: &mut Physical, base: usize, len: usize, spared: [bool; 2]) -> bool {
    for (edge, spared) in [base, base + len - PAGE].into_iter().zip(spared) {
        if spared {
            continue;
        }
        // SAFETY: splits a placeholder around one page (failing harmlessly
        // when the page is the whole placeholder); acts only on
        // placeholders.
        let split = larp_gpu::mapping_call_of(
            larp_gpu::MappingCall::Split,
            || unsafe { VirtualFree(edge as *mut c_void, PAGE, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER) != 0 },
            |&split| split,
        );
        if split {
            physical.placeholders.split(edge, PAGE);
        }
    }
    // SAFETY: joins placeholders that lie side by side over exactly the
    // range; fails and changes nothing otherwise.
    let joined = larp_gpu::mapping_call_of(
        larp_gpu::MappingCall::Split,
        || unsafe { VirtualFree(base as *mut c_void, len, MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS) != 0 },
        |&joined| joined,
    );
    if joined {
        physical.placeholders.one(base, len);
    }
    joined
}

/// The full allocation, even if its pages have different protections or
/// commitment states. VirtualQuery alone cannot identify a placeholder.
fn allocation_region(at: usize) -> Option<WIN32_MEMORY_REGION_INFORMATION> {
    use windows_sys::Win32::System::Memory::{MemoryRegionInfo, QueryVirtualMemoryInformation};
    let mut region = WIN32_MEMORY_REGION_INFORMATION::default();
    // SAFETY: query this process into the matching, fully sized region buffer.
    let ok = unsafe {
        QueryVirtualMemoryInformation(
            GetCurrentProcess(), at as *const c_void, MemoryRegionInfo, (&raw mut region).cast(),
            size_of::<WIN32_MEMORY_REGION_INFORMATION>(), std::ptr::null_mut(),
        )
    };
    (ok != 0).then_some(region)
}

fn is_placeholder(region: &WIN32_MEMORY_REGION_INFORMATION) -> bool {
    // MemoryRegionInformation.PlaceholderReservation, unnamed in the Win32 binding.
    const PLACEHOLDER_RESERVATION: u32 = 1 << 8;
    // SAFETY: Flags is the integer representation of the region's bit field.
    unsafe { region.Anonymous.Flags & PLACEHOLDER_RESERVATION != 0 }
}

fn region_bytes(info: &MEMORY_BASIC_INFORMATION, at: usize, end: usize) -> Option<usize> {
    let past = (info.BaseAddress as usize).checked_add(info.RegionSize)?;
    past.min(end).checked_sub(at)
}

/// Capture the allocation error here: splitting, joining and rolling back
/// placeholders all call VirtualFree and can change the thread's last error.
fn commit_private(span: &Range<usize>, kind: u32, protect: u32) -> Result<(), u32> {
    // SAFETY: fixed addresses only. Windows checks the reservation and,
    // for a replacement, requires an exact placeholder.
    unsafe {
        let at = VirtualAlloc2(
            GetCurrentProcess(), span.start as *const c_void, span.len(), kind | MEM_COMMIT,
            protect, std::ptr::null_mut(), 0,
        );
        if at.is_null() { Err(GetLastError()) } else { Ok(()) }
    }
}

/// An unhooked release can leave an ordinary allocation at precisely the
/// old base and size. Probe one byte without resetting the GPU's dirty bits.
fn write_watched(allocation: usize) -> bool {
    let mut page = std::ptr::null_mut();
    let mut count = 1;
    let mut granularity = 0;
    // SAFETY: the kernel validates the address. One byte can report at most
    // one dirty page, and the remaining outputs are local to this call.
    unsafe { GetWriteWatch(0, allocation as *const c_void, 1, &mut page, &mut count, &mut granularity) == 0 }
}

/// Prior host state of an already-private subspan before a late commit walk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PriorState {
    Decommitted,
    Committed { protect: u32 },
}

/// Private subspan within a placeholder reservation and the state to restore
/// if a later step in [`commit_ranges_with`] fails.
#[derive(Clone, Debug, PartialEq, Eq)]
struct PrivateSpan {
    range: Range<usize>,
    prior: PriorState,
}

/// A fixed-address commit inside a physical reservation. None leaves
/// ordinary reservations to VirtualAlloc2.
#[cfg(test)]
fn commit_placeholders(base: usize, len: usize, protect: u32) -> Option<Result<(), u32>> {
    commit_placeholders_with(base, len, protect, commit_private)
}

/// [`commit_placeholders`] with an injectable private-span commit operation.
fn commit_placeholders_with(
    base: usize,
    len: usize,
    protect: u32,
    commit_span: impl FnMut(&Range<usize>, u32, u32) -> Result<(), u32>,
) -> Option<Result<(), u32>> {
    let mut physical = physical();
    let (&start, &size) = physical.reservations.range(..=base).next_back()?;
    if base - start >= size {
        return None;
    }
    let invalid = || Some(Err(ERROR_INVALID_ADDRESS));
    let Some(end) = base.checked_add(len) else { return invalid() };
    if len == 0 {
        return invalid();
    }

    let aligned = base.is_multiple_of(PAGE) && len.is_multiple_of(PAGE) && end - start <= size;
    // Keep mappings in place, including a view starting before the request.
    // A previous commit may already have filled part of a gap with private
    // pages. Never split or release those, even on a failed retry.
    let mut gaps: Vec<Range<usize>> = Vec::new();
    let mut private = Vec::new();
    let mut views = Vec::new();
    let mut at = base;
    while at < end {
        let Some(info) = query_region(at) else { return invalid() };
        let allocation = info.AllocationBase as usize;
        if info.Type != MEM_PRIVATE && (info.Type != MEM_MAPPED || !physical.views.contains_key(&allocation)) {
            // The unhooked release path can leave a hole or an unrelated mapping.
            if let Some((&old, &len)) = physical.private_commits.range(..=at).next_back()
                && at - old < len
            {
                physical.forget_range(old, len);
            }
            return if at == base { None } else { invalid() };
        }
        let mut placeholder = false;
        if info.Type == MEM_PRIVATE {
            let Some(region) = allocation_region(at) else { return invalid() };
            if region.AllocationBase != info.AllocationBase {
                // The allocation changed between the two host queries.
                return invalid();
            }
            placeholder = info.State == MEM_RESERVE && info.AllocationProtect == PAGE_NOACCESS
                && if physical.reports_placeholders {
                    is_placeholder(&region)
                } else {
                    physical.placeholders.starts(allocation)
                };
            if placeholder {
                physical.private_commits.remove(&allocation);
            } else if physical.private_commits.get(&allocation) != Some(&region.RegionSize)
                || !write_watched(allocation)
            {
                // Only an ordinary host call starting here may commit this
                // allocation. A walk from a neighbour must leave it untouched.
                physical.forget_range(allocation, region.RegionSize);
                return if at == base { None } else { invalid() };
            }
            // Without the host flag, a successful plain commit proves reuse.
            // A real placeholder rejects it without changing its state.
            if placeholder && at == base && !physical.reports_placeholders
                && end - allocation <= region.RegionSize && commit_private(&(base..end), 0, protect).is_ok()
            {
                physical.forget_range(allocation, region.RegionSize);
                return Some(Ok(()));
            }
        }
        if !aligned {
            return if at == base && !placeholder { None } else { invalid() };
        }
        // A guard on a system page can split VirtualQuery's report inside
        // one view. The section still spans the entire mapping.
        if info.Type == MEM_MAPPED && let Some(View { len: size, slice, .. }) = physical.views.get(&allocation)
            && at - allocation < *size
        {
            let bytes = (size - (at - allocation)).min(end - at);
            let Some(index) = slice.index.checked_add((at - allocation) / PAGE) else {
                return invalid();
            };
            let part = Slice { section: slice.section.clone(), index };
            views.push((at..at + bytes, part));
            at += bytes;
            continue;
        }
        let Some(bytes) = region_bytes(&info, at, end) else { return invalid() };
        if info.Type != MEM_PRIVATE || bytes == 0 {
            return invalid();
        }
        if placeholder {
            if !at.is_multiple_of(PAGE) || !bytes.is_multiple_of(PAGE) {
                return invalid();
            }
            if let Some(last) = gaps.last_mut() && last.end == at {
                last.end += bytes;
            } else {
                gaps.push(at..at + bytes);
            }
        } else if info.State == MEM_RESERVE {
            // A protection change or decommit can split a private allocation
            // at a system page inside a console page.
            private.push(PrivateSpan { range: at..at + bytes, prior: PriorState::Decommitted });
        } else if info.State == MEM_COMMIT {
            private.push(PrivateSpan {
                range: at..at + bytes,
                prior: PriorState::Committed { protect: info.Protect },
            });
        } else {
            return invalid();
        }
        at += bytes;
    }
    let done = commit_ranges_with(&mut physical, &gaps, &private, &views, protect, commit_span, commit);
    drop(physical);
    if done.is_ok() && tracking() {
        for gap in gaps {
            record_reservation(gap.start, gap.len());
        }
    }
    Some(done)
}

/// Commit views last: section commits are shared by all aliases and cannot
/// be undone. Only this call's replacements can be returned to placeholders.
#[cfg(test)]
fn commit_ranges(
    physical: &mut Physical,
    gaps: &[Range<usize>],
    private: &[PrivateSpan],
    views: &[(Range<usize>, Slice)],
    protect: u32,
) -> Result<(), u32> {
    commit_ranges_with(physical, gaps, private, views, protect, commit_private, commit)
}

/// [`commit_ranges`] with injectable span and view commit operations; rolls
/// back any committed/reprotected private spans and newly replaced placeholder
/// gaps in reverse order while preserving the failing Win32 error code.
fn commit_ranges_with(
    physical: &mut Physical,
    gaps: &[Range<usize>],
    private: &[PrivateSpan],
    views: &[(Range<usize>, Slice)],
    protect: u32,
    mut commit_span: impl FnMut(&Range<usize>, u32, u32) -> Result<(), u32>,
    mut commit_view: impl FnMut(usize, usize, &Slice) -> bool,
) -> Result<(), u32> {
    let mut made = 0;
    let mut result = Ok(());
    for gap in gaps {
        let replaced = replace_placeholder(physical, gap.start, gap.len(), || {
            result = commit_span(gap, MEM_RESERVE | MEM_REPLACE_PLACEHOLDER | MEM_WRITE_WATCH, protect);
            result.is_ok()
        });
        if !replaced {
            break;
        }
        physical.private_commits.insert(gap.start, gap.len());
        made += 1;
    }
    let mut committed_private = 0;
    if result.is_ok() {
        for span in private {
            if let Err(err) = commit_span(&span.range, 0, protect) {
                result = Err(err);
                break;
            }
            committed_private += 1;
        }
    }
    if result.is_ok() {
        for (span, slice) in views {
            if !commit_view(span.start, span.len(), slice) {
                // SAFETY: the section commit restored this thread's error.
                result = Err(unsafe { GetLastError() });
                break;
            }
        }
    }
    let Err(error) = result else { return Ok(()) };
    for span in private[..committed_private].iter().rev() {
        match span.prior {
            PriorState::Decommitted => {
                // SAFETY: `span.range` was in `MEM_RESERVE` (decommitted) inside a
                // tracked private allocation and was committed above; re-decommitting
                // restores its prior uncommitted state.
                if unsafe { VirtualFree(span.range.start as *mut c_void, span.range.len(), MEM_DECOMMIT) } == 0 {
                    let error = std::io::Error::last_os_error();
                    static WARN: std::sync::Once = std::sync::Once::new();
                    WARN.call_once(|| tracing::warn!(%error, "XMemVirtualAlloc: decommitting a rolled-back span failed (said once)"));
                }
            }
            PriorState::Committed { protect: prior_protect } if prior_protect != protect => {
                let mut unused = 0;
                // SAFETY: `span.range` is committed private memory whose protection was
                // changed to `protect` above; restoring `prior_protect` reverts it.
                if unsafe { VirtualProtect(span.range.start as *const c_void, span.range.len(), prior_protect, &mut unused) } == 0 {
                    let error = std::io::Error::last_os_error();
                    static WARN: std::sync::Once = std::sync::Once::new();
                    WARN.call_once(|| tracing::warn!(%error, "XMemVirtualAlloc: restoring protection on rollback failed (said once)"));
                }
            }
            PriorState::Committed { .. } => {}
        }
    }
    for old in gaps[..made].iter().rev() {
        // SAFETY: our private allocation, still held in full. Preserving
        // its placeholder requires the exact size, unlike a plain release.
        if unsafe { VirtualFree(old.start as *mut c_void, old.len(), MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER) } != 0 {
            physical.private_commits.remove(&old.start);
            physical.placeholders.one(old.start, old.len());
        } else {
            let error = std::io::Error::last_os_error();
            static WARN: std::sync::Once = std::sync::Once::new();
            WARN.call_once(|| tracing::warn!(%error, "XMemVirtualAlloc: restoring a placeholder failed (said once)"));
        }
    }
    // SAFETY: rollback calls above may overwrite the calling thread's error.
    unsafe { SetLastError(error) };
    Err(error)
}

/// Replaces exactly one placeholder with a view or private memory, splitting
/// or joining as needed.
fn replace_placeholder(physical: &mut Physical, base: usize, len: usize, mut replace: impl FnMut() -> bool) -> bool {
    // Where the range is known to be exactly one placeholder (a page mapped
    // before and taken away since: every mapping of it after the first), a
    // split would fail and change nothing: the view is mapped without one.
    // If that fails the belief was wrong; it is forgotten and the mapping
    // goes on as it would have: split, map.
    let was_exact = physical.placeholders.exact(base, len);
    if was_exact {
        larp_gpu::mapping_note(4, 1);
        if replace() {
            physical.placeholders.forget(base, len);
            return true;
        }
        larp_gpu::mapping_note(5, 1);
        physical.placeholders.forget(base, len);
    }
    // SAFETY: split out the requested range. A split can fail harmlessly
    // when the range is the whole placeholder or lies over several.
    let split = larp_gpu::mapping_call_of(
        larp_gpu::MappingCall::Split,
        || unsafe { VirtualFree(base as *mut c_void, len, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER) != 0 },
        |&split| split,
    );
    if split {
        physical.placeholders.split(base, len);
    }
    // A range of several pages may lie over several placeholders (pages
    // taken away one by one leave one each, and the split above only works
    // inside one): they are joined into one, which the view replaces.
    let done = replace() || (len > PAGE && join(physical, base, len) && replace());
    if done {
        physical.placeholders.forget(base, len);
    } else if !split && was_exact {
        // SAFETY: preserve the calling thread's mapping error across the query.
        let error = unsafe { GetLastError() };
        if query_region(base).is_some_and(|info| {
            info.AllocationBase as usize == base && info.RegionSize == len && info.Type == MEM_PRIVATE
                && info.State == MEM_RESERVE && info.AllocationProtect == PAGE_NOACCESS
        }) {
            // Hosts without the placeholder bit need this record on retry.
            physical.placeholders.one(base, len);
        }
        // SAFETY: restore only this thread's error.
        unsafe { SetLastError(error) };
    }
    done
}

/// Maps `slice` and the slices after it over `[base, base + len)`, which
/// must lie in one placeholder. `fresh` (start, end) is the part of the
/// range that shows the title something new; the rest showed the same
/// pages a moment ago in a view taken away for this one (what stays of a
/// view cut, a neighbour joined), and the GPU side is told nothing of it
/// but the view.
fn map(physical: &mut Physical, base: usize, len: usize, slice: Slice, fresh: (usize, usize)) -> bool {
    // SAFETY: maps the section in place of the placeholder that is exactly
    // the range; changes nothing where there is none.
    // (Timed with larp_gpu's memory-map calls in diagnostics builds.)
    let mapped = replace_placeholder(physical, base, len, || {
        #[cfg(test)]
        if test_faults::should_fail_map(base, len) {
            return false;
        }
        larp_gpu::mapping_call(false, || unsafe {
            MapViewOfFile3(
                slice.section.0,
                GetCurrentProcess(),
                base as *const c_void,
                (slice.index * PAGE) as u64,
                len,
                MEM_REPLACE_PLACEHOLDER,
                PAGE_READWRITE,
                std::ptr::null_mut(),
                0,
            )
        }).Value as usize == base
    });
    // Still not: page by page, each inside the placeholder that holds it.
    if !mapped && len > PAGE {
        larp_gpu::title_memory_view_short(larp_gpu::ViewShort::Placeholders, len / PAGE);
        for k in 0..len / PAGE {
            let page = Slice { index: slice.index + k, section: slice.section.clone() };
            if !map(physical, base + k * PAGE, PAGE, page, fresh) {
                unmap_rollback(physical, base, k * PAGE, fresh);
                return false;
            }
        }
        return true;
    }
    if !mapped {
        tracing::warn!(
            address = format_args!("{base:#x}"),
            len,
            error = %std::io::Error::last_os_error(),
            "physical pages: mapping failed"
        );
        return false;
    }
    if !commit(base, len, &slice) {
        let view = MEMORY_MAPPED_VIEW_ADDRESS { Value: base as *mut c_void };
        // SAFETY: the view just mapped, back to a placeholder.
        let unmapped = unmap_view_call(base, len, || unsafe {
            UnmapViewOfFile2(GetCurrentProcess(), view, MEM_PRESERVE_PLACEHOLDER)
        });
        if unmapped != 0 {
            physical.placeholders.one(base, len);
        } else {
            tracing::warn!(
                address = format_args!("{base:#x}"),
                len,
                error = %std::io::Error::last_os_error(),
                "physical pages: unmapping uncommitted view failed; keeping ownership"
            );
            physical.views.insert(base, View { len, slice, ready: false });
        }
        return false;
    }
    // New contents, read-write: the GPU side's copies no longer guard it.
    let (from, to) = (fresh.0.clamp(base, base + len), fresh.1.clamp(base, base + len));
    if from < to {
        notify_remapped(from, to - from);
    }
    // What the range shows now: what the GPU side reads in place, and the
    // addresses that show the same bytes (`larp_gpu` `titleviews`).
    notify_view(base, len, slice.section.0 as usize, (slice.index * PAGE) as u64);
    physical.views.insert(base, View { len, slice, ready: true });
    larp_gpu::title_memory_view_call(true, len / PAGE, physical.views.len());
    true
}

/// A page-by-page [`map`] of `[base, base + len)` stopped at `mapped` bytes:
/// every 1-page view it mapped is taken away again, back to placeholders.
/// Pages inside `fresh` are unmapped with `title_memory_remapped`; pages
/// outside `fresh` came from a lifted neighbour that [`map_joined`] restores
/// whole, so they are lifted with `title_memory_view_again` rather than
/// marked remapped.
fn unmap_rollback(physical: &mut Physical, base: usize, mapped: usize, fresh: (usize, usize)) {
    if mapped == 0 {
        return;
    }
    let end = base + mapped;
    let (fresh_from, fresh_to) = (fresh.0.clamp(base, end), fresh.1.clamp(base, end));
    if fresh_from < fresh_to {
        unmap(physical, fresh_from, fresh_to - fresh_from);
    }
    for (from, to) in [(base, fresh_from), (fresh_to, end)] {
        if from >= to {
            continue;
        }
        let views: Vec<usize> = physical.views.range(from..to).map(|(&at, _)| at).collect();
        for at in views {
            let _ = lift(physical, at);
        }
    }
}

/// Whether a refusal at the commit limit was said with the title's output
/// ([`commit`]).
static COMMIT_LIMIT_SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Bitmask for `[start_bit, end_bit)` within one 64-bit bitmap word
/// (`start_bit < end_bit <= 64`).
const fn word_mask(start_bit: usize, end_bit: usize) -> u64 {
    let count = end_bit - start_bit;
    let ones = if count == 64 { u64::MAX } else { (1u64 << count) - 1 };
    ones << start_bit
}

/// Marks every page index in `pages` as committed in `committed`.
fn mark_committed(committed: &[std::sync::atomic::AtomicU64], pages: Range<usize>) {
    let mut idx = pages.start;
    while idx < pages.end {
        let word = idx / 64;
        let word_base = word * 64;
        let start_bit = idx - word_base;
        let end_bit = (pages.end - word_base).min(64);
        let mask = word_mask(start_bit, end_bit);
        // Release: pairs with the Acquire load in `for_each_uncommitted_run`,
        // publishing that the OS committed these pages for every view.
        committed[word].fetch_or(mask, Ordering::Release);
        idx = word_base + end_bit;
    }
}

/// Invokes `f` for each maximal contiguous sub-range of `pages` whose bits are
/// currently `0` in `committed`. Stops early and returns `false` if `f`
/// returns `false`.
fn for_each_uncommitted_run(
    committed: &[std::sync::atomic::AtomicU64],
    pages: Range<usize>,
    mut f: impl FnMut(Range<usize>) -> bool,
) -> bool {
    let mut run: Option<Range<usize>> = None;
    let mut idx = pages.start;
    while idx < pages.end {
        let word = idx / 64;
        let word_base = word * 64;
        let start_bit = idx - word_base;
        let end_bit = (pages.end - word_base).min(64);
        let mask = word_mask(start_bit, end_bit);
        // Acquire: pairs with the Release fetch_or in `mark_committed`.
        let mut missing = !committed[word].load(Ordering::Acquire) & mask;
        if missing == 0 {
            if let Some(pending) = run.take()
                && !f(pending)
            {
                return false;
            }
        } else if missing == mask {
            let span = word_base + start_bit..word_base + end_bit;
            match &mut run {
                Some(pending) if pending.end == span.start => pending.end = span.end,
                _ => {
                    if let Some(pending) = run.replace(span)
                        && !f(pending)
                    {
                        return false;
                    }
                }
            }
        } else {
            while missing != 0 {
                let bit = missing.trailing_zeros() as usize;
                let len = (missing >> bit).trailing_ones() as usize;
                let span = word_base + bit..word_base + bit + len;
                missing &= !word_mask(bit, bit + len);
                match &mut run {
                    Some(pending) if pending.end == span.start => pending.end = span.end,
                    _ => {
                        if let Some(pending) = run.replace(span)
                            && !f(pending)
                        {
                            return false;
                        }
                    }
                }
            }
        }
        idx = word_base + end_bit;
    }
    if let Some(pending) = run {
        return f(pending);
    }
    true
}

fn report_commit_failure(base: usize, len: usize, code: u32) {
    let error = std::io::Error::from_raw_os_error(code as i32);
    if larp_core::commit::is_commitment_limit(&error) {
        larp_core::commit::record_failure(
            larp_core::commit::Subsystem::PhysicalPages,
            base,
            len,
            larp_core::commit::ERROR_COMMITMENT_LIMIT,
        );
        let (refused, say) = commit_limit_hit(&PHYS_COMMIT_LIMIT);
        // With the title's output once (`log_crash` repeats it each time);
        // the rest counted, the count in the crash report.
        if !COMMIT_LIMIT_SAID.swap(true, Ordering::Relaxed) {
            larp_loader::log_crash(&larp_core::commit::format_limit_message(
                "physical pages",
                len,
                &error,
                larp_core::commit::system_commit_mib(),
            ));
        } else if say {
            tracing::warn!(
                base = format_args!("{base:#x}"),
                len,
                %error,
                refused,
                "physical pages: committing refused at the commit limit (said at each power of two)"
            );
        }
    } else {
        tracing::warn!(
            base = format_args!("{base:#x}"),
            len,
            %error,
            "physical pages: committing failed"
        );
    }
}

/// Commits the uncommitted section pages a view shows, `slice` and those after
/// it (once per page, whichever view: a page committed through one view is
/// committed in the section, for all). Contiguous uncommitted spans are
/// committed in one host call so multi-page mappings avoid per-page syscall
/// storms and coalesced `map_joined` views skip already-committed neighbours.
fn commit(base: usize, len: usize, slice: &Slice) -> bool {
    #[cfg(test)]
    if test_faults::should_fail_commit(base, len) {
        return false;
    }
    commit_with(base, len, slice, |at, size| {
        // The whole-view hook above also covers sections committed up front.
        #[cfg(test)]
        if size != len && test_faults::should_fail_commit(at, size) {
            return Err(ERROR_INVALID_ADDRESS);
        }
        // SAFETY: `[at, at + size)` lies inside a mapped view of a reserved section.
        unsafe {
            if VirtualAlloc(at as *const c_void, size, MEM_COMMIT, PAGE_READWRITE).is_null() {
                Err(GetLastError())
            } else {
                Ok(())
            }
        }
    })
}

enum CommitRangeError {
    Overflow,
    OutOfBounds,
}

fn section_page_range(slice: &Slice, len: usize) -> Result<Range<usize>, CommitRangeError> {
    let end_page = slice
        .index
        .checked_add(len.div_ceil(PAGE))
        .ok_or(CommitRangeError::Overflow)?;
    if end_page > slice.section.2 / PAGE || end_page > slice.section.1.len().saturating_mul(64) {
        return Err(CommitRangeError::OutOfBounds);
    }
    Ok(slice.index..end_page)
}

/// [`commit`] parameterized by `commit_span` so unit tests can observe
/// coalesced commit spans and inject host failures (`ERROR_COMMITMENT_LIMIT`).
fn commit_with(
    base: usize,
    len: usize,
    slice: &Slice,
    mut commit_span: impl FnMut(usize, usize) -> Result<(), u32>,
) -> bool {
    if slice.section.4 || len == 0 {
        return true;
    }
    let range = match section_page_range(slice, len) {
        Ok(range) => range,
        Err(CommitRangeError::Overflow) => {
            tracing::warn!(index = slice.index, len, "physical pages: commit page range overflow");
            // SAFETY: report an invalid address error to the caller.
            unsafe { SetLastError(ERROR_INVALID_ADDRESS) };
            return false;
        }
        Err(CommitRangeError::OutOfBounds) => {
            tracing::warn!(
                index = slice.index,
                len,
                section_bytes = slice.section.2,
                "physical pages: commit range exceeds section bounds"
            );
            // SAFETY: report an invalid address error to the caller.
            unsafe { SetLastError(ERROR_INVALID_ADDRESS) };
            return false;
        }
    };
    let committed = &slice.section.1;
    for_each_uncommitted_run(committed, range, |run| {
        let Some(offset) = (run.start - slice.index).checked_mul(PAGE) else {
            // SAFETY: report an invalid address error to the caller.
            unsafe { SetLastError(ERROR_INVALID_ADDRESS) };
            return false;
        };
        let Some(run_base) = base.checked_add(offset) else {
            // SAFETY: report an invalid address error to the caller.
            unsafe { SetLastError(ERROR_INVALID_ADDRESS) };
            return false;
        };
        let Some(run_end_offset) = (run.end - slice.index).checked_mul(PAGE) else {
            // SAFETY: report an invalid address error to the caller.
            unsafe { SetLastError(ERROR_INVALID_ADDRESS) };
            return false;
        };
        let Some(run_len) = run_end_offset.min(len).checked_sub(offset) else {
            // SAFETY: report an invalid address error to the caller.
            unsafe { SetLastError(ERROR_INVALID_ADDRESS) };
            return false;
        };
        match commit_span(run_base, run_len) {
            Ok(()) => {
                mark_committed(committed, run);
                true
            }
            Err(code) => {
                report_commit_failure(run_base, run_len, code);
                // SAFETY: restore only this thread's error for the caller.
                unsafe { SetLastError(code) };
                false
            }
        }
    })
}

/// Start and end of the bytes whose mapping `unmap(physical, base, len)`
/// and mapping `[base, base + len)` again change: the range, and the whole
/// of the views reaching out of it (`unmap` takes them away and maps what
/// stays of them again).
fn reach(physical: &Physical, base: usize, len: usize) -> (usize, usize) {
    let end = base.saturating_add(len);
    if len == 0 {
        return (base, end); // `unmap` changes nothing
    }
    let mut reach = (base, end);
    // As `unmap` finds them: the view holding `base`, the last starting
    // inside (views do not overlap).
    if let Some((&at, view)) = physical.views.range(..=base).next_back()
        && at + view.len > base
    {
        reach = (at, end.max(at + view.len));
    }
    if let Some((&at, view)) = physical.views.range(base + 1..end).next_back() {
        reach.1 = reach.1.max(at + view.len);
    }
    reach
}

/// Returns `[base, base + len)` to placeholders; views reaching past it
/// are mapped again outside it. Returns `false` if any `UnmapViewOfFile2`
/// call failed (in which case that view stays owned in `physical.views` and
/// any previously published GPU view record is put back).
fn unmap(physical: &mut Physical, base: usize, len: usize) -> bool {
    // No bytes: no view to return. The search below would still find the
    // view holding `base` and cut it in two there, and its range of views
    // starting inside would run backwards (which `BTreeMap` panics on).
    if len == 0 {
        return true;
    }
    let end = base + len;
    // Views do not overlap: the one holding `base`, then those starting
    // inside.
    let first = physical
        .views
        .range(..=base)
        .next_back()
        .filter(|(at, view)| *at + view.len > base)
        .map(|(at, _)| *at);
    let hit: Vec<usize> = first
        .into_iter()
        .chain(physical.views.range(base + 1..end).map(|(at, _)| *at))
        .collect();
    let mut all_unmapped = true;
    for at in hit {
        let Some(View { len: size, slice, ready }) = physical.views.get(&at).cloned() else {
            continue;
        };
        // The part that goes shows nothing from here on; the rest is mapped
        // again below at the same addresses and shows what it showed: the
        // GPU side gives up its guards there (the new views are read-write)
        // and is told nothing else, so that no page the title still uses
        // reads as gone for a moment (a placed texture looked at again).
        if ready {
            let (gone, gone_end) = (at.max(base), (at + size).min(end));
            notify_remapped(gone, gone_end - gone);
            if at < gone {
                notify_view_again(at, gone - at);
            }
            if gone_end < at + size {
                notify_view_again(gone_end, at + size - gone_end);
            }
        }
        // SAFETY: a view we mapped; it becomes a placeholder again.
        let unmapped = unmap_view_call(at, size, || {
            larp_gpu::mapping_call(true, || unsafe {
                UnmapViewOfFile2(
                    GetCurrentProcess(),
                    MEMORY_MAPPED_VIEW_ADDRESS {
                        Value: at as *mut c_void,
                    },
                    MEM_PRESERVE_PLACEHOLDER,
                )
            })
        });
        if unmapped == 0 {
            tracing::warn!(
                address = format_args!("{at:#x}"),
                size,
                error = %std::io::Error::last_os_error(),
                "physical pages: unmapping view failed; keeping ownership"
            );
            if ready {
                notify_view(at, size, slice.section.0 as usize, (slice.index * PAGE) as u64);
            }
            all_unmapped = false;
            continue;
        }
        physical.views.remove(&at);
        // A placeholder of exactly the view's range (what is mapped again
        // of it below splits it).
        physical.placeholders.one(at, size);
        larp_gpu::title_memory_view_call(false, size / PAGE, physical.views.len());
        if !ready {
            // A failed `ready: false` view was never published; once unmapped
            // back to a placeholder, no part of it may be resurrected as live.
            continue;
        }
        let again = base.saturating_sub(at) + (at + size).saturating_sub(end);
        if again > 0 {
            larp_gpu::title_memory_view_cut(again / PAGE);
        }
        let prefix = (at < base).then(|| (at, base - at, slice.clone()));
        let suffix = (at + size > end).then(|| {
            let index = slice.index + (end - at) / PAGE;
            (end, at + size - end, Slice { index, section: slice.section.clone() })
        });
        if !restore_unmap_survivors(physical, at, size, &slice, prefix, suffix) {
            all_unmapped = false;
        }
    }
    all_unmapped
}

/// Restores the surviving prefix and/or suffix of a cut view `[at, at + size)`
/// after `UnmapViewOfFile2` succeeded. Retries a failed survivor once; if a
/// survivor still fails, attempts to recover the whole original view so live
/// pages outside the unmapped interval are not silently lost, and falls back
/// to keeping whichever survivor can still be mapped. Returns `true` only when
/// every required survivor is mapped (the cut succeeded intact); returns
/// `false` if whole-view recovery ran or any survivor stayed unmapped.
fn restore_unmap_survivors(
    physical: &mut Physical,
    at: usize,
    size: usize,
    whole: &Slice,
    prefix: Option<(usize, usize, Slice)>,
    suffix: Option<(usize, usize, Slice)>,
) -> bool {
    let try_map = |physical: &mut Physical, start: usize, len: usize, s: &Slice| -> bool {
        map(physical, start, len, s.clone(), (start, start))
            || map(physical, start, len, s.clone(), (start, start))
    };

    let prefix_ok = match &prefix {
        Some((p_at, p_len, p_slice)) => try_map(physical, *p_at, *p_len, p_slice),
        None => true,
    };
    if !prefix_ok {
        // Prefix failed even after retry; try to recover the original whole
        // view before touching the suffix.
        if map(physical, at, size, whole.clone(), (at, at)) {
            tracing::warn!(
                address = format_args!("{at:#x}"),
                size,
                "physical pages: surviving prefix failed; recovered original whole view"
            );
            return false;
        }
        // Whole-view recovery also failed: still preserve the suffix if any.
        if let Some((s_at, s_len, s_slice)) = &suffix
            && !try_map(physical, *s_at, *s_len, s_slice)
        {
            tracing::error!(
                address = format_args!("{s_at:#x}"),
                len = *s_len,
                "physical pages: restoring surviving suffix after unmap failed"
            );
        }
        tracing::error!(
            address = format_args!("{at:#x}"),
            len = prefix.as_ref().map_or(0, |p| p.1),
            "physical pages: restoring surviving prefix after unmap failed"
        );
        return false;
    }

    let suffix_ok = match &suffix {
        Some((s_at, s_len, s_slice)) => try_map(physical, *s_at, *s_len, s_slice),
        None => true,
    };
    if !suffix_ok {
        // Suffix failed even after retry. Lift the mapped prefix (if any) and
        // try to recover the original whole view.
        let prefix_lifted = if let Some((p_at, p_len, _)) = &prefix {
            let views: Vec<usize> = physical.views.range(*p_at..*p_at + *p_len).map(|(&v, _)| v).collect();
            views.into_iter().all(|v| lift(physical, v).is_some())
        } else {
            true
        };
        if prefix_lifted && map(physical, at, size, whole.clone(), (at, at)) {
            tracing::warn!(
                address = format_args!("{at:#x}"),
                size,
                "physical pages: surviving suffix failed; recovered original whole view"
            );
            return false;
        }
        // Whole-view recovery also failed: restore the healthy prefix so it is
        // not lost along with the failed suffix.
        if let Some((p_at, p_len, p_slice)) = &prefix {
            let _ = restore_lifted(physical, *p_at, *p_len, p_slice.clone());
        }
        tracing::error!(
            address = format_args!("{:#x}", suffix.as_ref().map_or(at + size, |s| s.0)),
            len = suffix.as_ref().map_or(0, |s| s.1),
            "physical pages: restoring surviving suffix after unmap failed"
        );
        return false;
    }

    true
}

#[inline]
fn notify_view(at: usize, len: usize, section: usize, offset: u64) {
    larp_gpu::title_memory_view(at, len, section, offset);
    #[cfg(test)]
    test_faults::record_gpu(test_faults::GpuEvent::View { at, len, section, offset });
}

#[inline]
fn notify_view_again(at: usize, len: usize) {
    larp_gpu::title_memory_view_again(at, len);
    #[cfg(test)]
    test_faults::record_gpu(test_faults::GpuEvent::ViewAgain { at, len });
}

#[inline]
fn notify_remapped(at: usize, len: usize) {
    larp_gpu::title_memory_remapped(at, len);
    #[cfg(test)]
    test_faults::record_gpu(test_faults::GpuEvent::Remapped { at, len });
}

#[inline]
fn unmap_view_call(at: usize, size: usize, call: impl FnOnce() -> BOOL) -> BOOL {
    #[cfg(test)]
    if test_faults::should_fail_unmap(at, size) {
        return 0;
    }
    #[cfg(not(test))]
    let _ = (at, size);
    call()
}

#[cfg(test)]
mod test_faults {
    use std::cell::RefCell;

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub(super) enum GpuEvent {
        View { at: usize, len: usize, section: usize, offset: u64 },
        ViewAgain { at: usize, len: usize },
        Remapped { at: usize, len: usize },
    }

    #[derive(Default)]
    struct State {
        fail_map: Option<Box<dyn FnMut(usize, usize) -> bool>>,
        fail_commit: Option<Box<dyn FnMut(usize, usize) -> bool>>,
        fail_unmap: Option<Box<dyn FnMut(usize, usize) -> bool>>,
        events: Option<Vec<GpuEvent>>,
    }

    thread_local! {
        static STATE: RefCell<State> = RefCell::new(State::default());
    }

    pub(super) struct Guard;

    impl Drop for Guard {
        fn drop(&mut self) {
            STATE.with(|s| *s.borrow_mut() = State::default());
        }
    }

    pub(super) fn install(
        fail_map: Option<Box<dyn FnMut(usize, usize) -> bool>>,
        fail_commit: Option<Box<dyn FnMut(usize, usize) -> bool>>,
        fail_unmap: Option<Box<dyn FnMut(usize, usize) -> bool>>,
    ) -> Guard {
        STATE.with(|s| {
            *s.borrow_mut() = State { fail_map, fail_commit, fail_unmap, events: Some(Vec::new()) };
        });
        Guard
    }

    pub(super) fn take_events() -> Vec<GpuEvent> {
        STATE.with(|s| s.borrow_mut().events.as_mut().map(std::mem::take).unwrap_or_default())
    }

    pub(super) fn should_fail_map(base: usize, len: usize) -> bool {
        STATE.with(|s| s.borrow_mut().fail_map.as_mut().is_some_and(|f| f(base, len)))
    }

    pub(super) fn should_fail_commit(base: usize, len: usize) -> bool {
        STATE.with(|s| s.borrow_mut().fail_commit.as_mut().is_some_and(|f| f(base, len)))
    }

    pub(super) fn should_fail_unmap(at: usize, size: usize) -> bool {
        STATE.with(|s| s.borrow_mut().fail_unmap.as_mut().is_some_and(|f| f(at, size)))
    }

    pub(super) fn record_gpu(event: GpuEvent) {
        STATE.with(|s| {
            if let Some(events) = s.borrow_mut().events.as_mut() {
                events.push(event);
            }
        });
    }
}

/// The oldest layout we know; newer titles pass other flag values (Minecraft
/// 0x20000001) and read the same leading fields.
#[repr(C)]
#[derive(Debug, Default)]
pub struct WorkingSet {
    pub title_limit: usize,
    pub title_used: usize,
    pub tools_limit: usize,
    pub tools_used: usize,
    pub stack_used: u32,
    pub physical_pages: u32,
    pub gpu_optimal_limit: usize,
    pub gpu_optimal_used: usize,
    pub tools_gpu_optimal_limit: usize,
    pub tools_gpu_optimal_used: usize,
    pub kernel_pool_used: u32,
    pub kernel_pool_limit: u32,
}

/// The title's budget and what it uses (see below). No tools memory: a
/// retail console.
// shortcut: all fields are filled whatever the flags ask for, and use is
// not split by bandwidth class (GPU-optimal use reads 0); track
// allocations per class if a title budgets from that field.
pub extern "system" fn XMemGetWorkingSetStatistics(_which: u32, out: *mut WorkingSet) -> BOOL {
    if out.is_null() {
        return 0;
    }
    let mut counters = PROCESS_MEMORY_COUNTERS {
        cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, counters.cb) };
    let (gpu_optimal, standard) = larp_gpu::console::current().title_memory();
    // "Used" was all the process has committed, the layer's own memory and
    // the card's included (27 GB in one run's gameplay against a limit of
    // 13.5 GB): a title that budgets its streaming from these two figures
    // believes it is far over its limit. The title's own memory
    // ([`title_used`]) is told with `LARP_TITLE_MEMORY=title`, and then
    // both are logged, to compare.
    // What the title is told, logged at the first asking and at every 1,024th.
    static ASKED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let asked = ASKED.fetch_add(1, Ordering::Relaxed);
    let logged = asked.is_multiple_of(1024);
    // The title's own figure only when it is told it: nothing of it is
    // recorded otherwise ([`tracking`]).
    let title = report_title_memory();
    let own = title.then(title_used).flatten();
    let process = counters.PagefileUsage;
    let stats = WorkingSet {
        title_limit: title_limit_bytes(gpu_optimal, standard, TRANSFERRED.load(Ordering::Relaxed)),
        title_used: told(own, process, title),
        gpu_optimal_limit: gpu_optimal,
        ..Default::default()
    };
    if logged {
        tracing::info!(
            asked = asked + 1,
            which = _which,
            limit_mb = stats.title_limit >> 20,
            told_mb = stats.title_used >> 20,
            title_mb = ?own.map(|own| own >> 20),
            process_mb = process >> 20,
            "title memory: the title asked how much it uses"
        );
    }
    // SAFETY: checked non-null; the title passes room for the structure.
    unsafe { out.write(stats) };
    1
}

/// Hands title memory (standard, in 2 MiB pages) to the system. The other
/// transfers involve tools memory, which a retail console has none of.
pub extern "system" fn XMemTransferMemory(kind: u32, size: usize) -> BOOL {
    const TITLE_TO_SYSTEM: u32 = 0;
    tracing::debug!(kind, size, "XMemTransferMemory: called");
    if size == 0 {
        return 1;
    }
    let Some(size) = size.checked_next_multiple_of(2 * MIB) else {
        return 0;
    };
    let standard = larp_gpu::console::current().title_memory().1;
    let moved = kind == TITLE_TO_SYSTEM
        && TRANSFERRED
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |t| {
                t.checked_add(size).filter(|&t| t <= standard)
            })
            .is_ok();
    moved.into()
}

pub(crate) fn module() -> HleModule {
    larp_gpu::regions::mapped_pages_from(mapped_pages);
    HleModule {
        name: "xmem",
        dlls: &["xmem.dll"],
        exports: vec![
            hle_export!(XMemAlloc),
            hle_export!(XMemFree),
            hle_export!(XMemAllocDefault),
            hle_export!(XMemFreeDefault),
            hle_export!(XMemIsToolsMemAvailable),
            hle_export!(XMemAllocatePhysicalPages),
            hle_export!(XMemFreePhysicalPages),
            hle_export!(XMemMapPhysicalPages),
            hle_export!(XMemMapPhysicalPagesScatter),
            hle_export!(XMemVirtualAlloc),
            hle_export!(XMemVirtualQuery),
            hle_export!(XMemGetWorkingSetStatistics),
            hle_export!(XMemTransferMemory),
        ],
    }
}

/// The title's releases of memory, to forget its reservations as they go
/// (see [`title_virtual_free`]).
pub(crate) fn release_module() -> HleModule {
    HleModule {
        name: "xmem release",
        dlls: &["kernel32.dll", "kernelbase.dll", "api-ms-win-core-memory-*"],
        exports: vec![crate::HleExport {
            name: "VirtualFree",
            address: title_virtual_free as *const () as usize,
        }],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Serializes the tests that snapshot and mutate the global
    /// `HEAP_BYTES` counter: unit tests run in parallel, so without this
    /// an allocation or free in another such test can change the counter
    /// between a snapshot and its assertion and fail nondeterministically.
    static HEAP_BYTES_TEST_LOCK: Mutex<()> = Mutex::new(());

    fn heap_bytes_guard() -> MutexGuard<'static, ()> {
        HEAP_BYTES_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Also serialize address reuse with other tests that could reserve the
    /// address between a direct VirtualFree and a fixed-address allocation.
    static PHYSICAL_BYTES_TEST_LOCK: Mutex<()> = Mutex::new(());

    fn physical_bytes_guard() -> MutexGuard<'static, ()> {
        PHYSICAL_BYTES_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    #[test]
    fn physical_mapping_size_rejects_overflow() {
        assert_eq!(physical_mapping_size(usize::MAX), None);
        assert_eq!(physical_mapping_end(usize::MAX - PAGE + 1, 2), None);
    }

    /// A span that ends exactly at the top of the address space fits, so the
    /// guard must accept it: what it rejects is the overflow, not a base that
    /// is merely close to `usize::MAX`.
    #[test]
    fn physical_mapping_end_accepts_a_span_that_reaches_the_top() {
        let base = usize::MAX - 2 * PAGE;
        assert_eq!(physical_mapping_end(base, 2), Some(usize::MAX));
        // A third page does not fit past the top.
        assert_eq!(physical_mapping_end(base, 3), None);
    }

    /// A complete walk's total.
    fn walk(reservations: &mut Vec<(usize, usize)>) -> usize {
        committed_private(reservations).expect("a complete walk")
    }

    /// A query that fails partway gives no total, and the reservation is
    /// kept to be walked again; one that answers every region gives one.
    #[test]
    fn title_memory_walk_with_a_failed_query_gives_no_total() {
        use windows_sys::Win32::System::Memory::MEM_PRIVATE;
        const BASE: usize = 0x10_0000_0000;
        let region = |at: usize, size: usize| {
            MEMORY_BASIC_INFORMATION {
                BaseAddress: at as *mut c_void,
                AllocationBase: BASE as *mut c_void,
                RegionSize: size,
                State: MEM_COMMIT,
                Type: MEM_PRIVATE,
                ..Default::default()
            }
        };
        let mut reservations = vec![(BASE, 4 * MIB)];
        // The first 1 MiB answered, then nothing.
        let mut asked = 0;
        let total = committed_private_with(&mut reservations, |at| {
            asked += 1;
            (at == BASE).then(|| region(at, MIB))
        });
        assert_eq!(total, None, "a partial total is not given");
        assert_eq!(asked, 2);
        assert!(reservations.iter().any(|&(base, _)| base == BASE), "kept, to be walked again");
        // A region of no size is no answer either.
        let total = committed_private_with(&mut reservations, |at| Some(region(at, if at == BASE { MIB } else { 0 })));
        assert_eq!(total, None);
        // Every region answered: the whole.
        let total = committed_private_with(&mut reservations, |at| Some(region(at, MIB)));
        assert_eq!(total, Some(4 * MIB));
    }

    /// A reservation counts what is committed of it.
    #[test]
    fn title_memory_counts_committed_pages_of_its_reservations() {
        let _guard = physical_bytes_guard();
        const SIZE: usize = 4 * MIB;
        // SAFETY: a fresh reservation of our own.
        let base = unsafe { VirtualAlloc(std::ptr::null(), SIZE, MEM_RESERVE, PAGE_NOACCESS) } as usize;
        assert_ne!(base, 0);
        let mut reservations = vec![(base, SIZE)];
        assert_eq!(walk(&mut reservations), 0, "reserved only");
        // Two separate committed ranges: 64 KiB at the start, 1 MiB at 2 MiB.
        for (at, len) in [(base, 64 << 10), (base + 2 * MIB, MIB)] {
            // SAFETY: inside the reservation.
            assert!(!unsafe { VirtualAlloc(at as *const c_void, len, MEM_COMMIT, PAGE_READWRITE) }.is_null());
        }
        assert_eq!(walk(&mut reservations), (64 << 10) + MIB);
        assert_eq!(reservations.len(), 1);
        // SAFETY: our reservation, released whole.
        assert_ne!(unsafe { VirtualFree(base as *mut c_void, 0, MEM_RELEASE) }, 0);
    }

    /// A reservation whose base was reused by a smaller allocation, with
    /// another allocation right after it, is forgotten: the walk never
    /// counts memory of another allocation. (Told by a fake query, so no
    /// test depends on the system giving an address back.)
    #[test]
    fn title_memory_forgets_a_reservation_whose_base_is_reused_smaller() {
        let _guard = physical_bytes_guard();
        use windows_sys::Win32::System::Memory::MEM_PRIVATE;
        const BASE: usize = 0x11_0000_0000;
        const SIZE: usize = 4 * MIB;
        const SMALL: usize = 64 << 10;
        let mut reservations = vec![(BASE, SIZE)];
        // At the base, a committed 64 KiB allocation of its own base; after
        // it, another allocation's.
        let total = committed_private_with(&mut reservations, |at| {
            Some(MEMORY_BASIC_INFORMATION {
                BaseAddress: at as *mut c_void,
                AllocationBase: (if at < BASE + SMALL { BASE } else { BASE + SMALL }) as *mut c_void,
                RegionSize: SMALL,
                State: MEM_COMMIT,
                Type: MEM_PRIVATE,
                ..Default::default()
            })
        });
        assert_eq!(total, Some(0), "nothing of another allocation is counted");
        assert!(reservations.is_empty(), "the stale reservation is forgotten");
    }

    /// A reservation the title releases is counted until then and forgotten
    /// at the release, so a later allocation of exactly the same base and
    /// size (which the walk alone could not tell apart) is never counted.
    #[test]
    fn title_memory_forgets_a_reservation_at_its_release() {
        let _guard = physical_bytes_guard();
        const SIZE: usize = 4 * MIB;
        // SAFETY: a fresh reservation of our own, committed in full.
        let base = unsafe { VirtualAlloc(std::ptr::null(), SIZE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(base, 0);
        record_reservation(base, SIZE);
        assert_eq!(walk(&mut vec![(base, SIZE)]), SIZE, "counted before the release");
        assert_ne!(title_virtual_free(base as *mut c_void, 0, MEM_RELEASE), 0);
        assert!(!reservations().contains_key(&base), "forgotten at the release");
    }

    /// A release forgets only the entry it found: one recorded at the same
    /// base by another thread between the release and the forgetting stays.
    /// A failed release forgets nothing.
    #[test]
    fn a_release_forgets_only_the_reservation_it_released() {
        const SIZE: usize = 4 * MIB;
        // Addresses no test allocates; `free` stands in for the host.
        let (raced, plain, failed) = (0x7d_0000_0000, 0x7d_1000_0000, 0x7d_2000_0000);
        record_reservation(raced, SIZE);
        let first = reservations()[&raced];
        assert!(release_reservation(raced, || {
            record_reservation(raced, SIZE);
            true
        }));
        let after = reservations().get(&raced).copied();
        assert!(after.is_some_and(|r| r != first), "the new reservation stays: {after:?}");
        record_reservation(plain, SIZE);
        assert!(release_reservation(plain, || true));
        assert!(!reservations().contains_key(&plain));
        record_reservation(failed, SIZE);
        assert!(!release_reservation(failed, || false));
        assert!(reservations().contains_key(&failed), "not released, not forgotten");
        reservations().retain(|&at, _| at != raced && at != failed);
    }

    /// `XMemVirtualAlloc` records a reservation of its own but not a
    /// placeholder for 64 KiB pages, and the 32-bit default allocator's
    /// block is a reservation forgotten at `XMemFreeDefault`.
    #[test]
    fn xmem_records_its_reservations_but_not_placeholders() {
        let _guard = physical_bytes_guard();
        const SIZE: usize = 4 * MIB;
        let at = XMemVirtualAlloc(std::ptr::null_mut(), SIZE, MEM_RESERVE | MEM_COMMIT, 0, PAGE_READWRITE) as usize;
        assert_ne!(at, 0);
        assert_eq!(reservations().get(&at).map(|r| r.size), Some(SIZE));
        assert_ne!(title_virtual_free(at as *mut c_void, 0, MEM_RELEASE), 0);
        assert!(!reservations().contains_key(&at));
        assert!(records(MEM_RESERVE) && records(MEM_RESERVE | MEM_COMMIT));
        assert!(!records(MEM_COMMIT) && !records(MEM_RESERVE | MEM_RESERVE_PLACEHOLDER));
        let placeholder = XMemVirtualAlloc(std::ptr::null_mut(), SIZE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE) as usize;
        assert_ne!(placeholder, 0);
        assert!(!reservations().contains_key(&placeholder), "a placeholder is not recorded");
        assert_ne!(title_virtual_free(placeholder as *mut c_void, 0, MEM_RELEASE), 0);
        let block = XMemAllocDefault(SIZE, ALLOC_32BIT);
        assert!(!block.is_null());
        assert!(reservations().contains_key(&(block as usize)), "a 32-bit block is a reservation");
        XMemFreeDefault(block, ALLOC_32BIT);
        assert!(!reservations().contains_key(&(block as usize)), "forgotten at its free");
    }

    /// `LARP_TITLE_MEMORY` and what the title is told.
    #[test]
    fn the_title_is_told_its_own_memory_only_when_asked_and_known() {
        assert_eq!(title_mode(None), Some(false));
        assert_eq!(title_mode(Some("process")), Some(false));
        assert_eq!(title_mode(Some(" Title ")), Some(true));
        for unknown in ["1", "on", "titel"] {
            assert_eq!(title_mode(Some(unknown)), None, "{unknown}");
        }
        assert_eq!(told(Some(5), 9, true), 5);
        assert_eq!(told(Some(5), 9, false), 9);
        assert_eq!(told(None, 9, true), 9, "no figure yet: the process'");
    }

    /// The release hook serves the title's `VirtualFree` from kernel32,
    /// kernelbase and the memory API set, and is listed only when asked.
    #[test]
    fn the_release_hook_is_listed_only_with_title_memory() {
        let hook = release_module();
        assert_eq!(hook.dlls, ["kernel32.dll", "kernelbase.dll", "api-ms-win-core-memory-*"]);
        assert_eq!(hook.exports[0].address, title_virtual_free as *const () as usize);
        let listed = |title| super::super::all_with(title).iter().any(|m| m.name == hook.name);
        assert!(listed(true) && !listed(false));
    }

    /// Repeated snapshots reuse both Vec allocations and reconcile changed
    /// reservations without allocating a tree of per-entry nodes.
    #[test]
    fn title_memory_walk_reuses_snapshot_storage() {
        let first = BTreeMap::from([
            (0x7f_0000_0000, Reservation { size: MIB, id: 1 }),
            (0x7f_0002_0000, Reservation { size: 2 * MIB, id: 2 }),
        ]);
        let mut walk = ReservationWalk::default();
        walk.snapshot(&first);
        let recorded_capacity = walk.recorded.capacity();
        let walked_capacity = walk.walked.capacity();
        assert_eq!(walk.walked, vec![(0x7f_0000_0000, MIB), (0x7f_0002_0000, 2 * MIB)]);

        walk.snapshot(&first);
        assert_eq!(walk.recorded.capacity(), recorded_capacity);
        assert_eq!(walk.walked.capacity(), walked_capacity);

        let next = BTreeMap::from([
            (0x7f_0002_0000, Reservation { size: 3 * MIB, id: 3 }),
            (0x7f_0004_0000, Reservation { size: 4 * MIB, id: 4 }),
        ]);
        walk.snapshot(&next);
        assert_eq!(walk.recorded.len(), 2);
        assert_eq!(walk.walked, vec![(0x7f_0002_0000, 3 * MIB), (0x7f_0004_0000, 4 * MIB)]);
    }

    /// Manual A/B: the previous per-sample Vec+BTreeMap snapshot rebuild
    /// versus the reusable, sorted Vec snapshot used by title_used.
    #[test]
    #[ignore = "manual synthetic A/B benchmark; run with --ignored --nocapture"]
    fn bench_title_memory_walk_snapshot_reuse() {
        use std::time::Instant;

        const COUNT: usize = 4096;
        const ITERATIONS: usize = 128;
        const REGION: usize = 64 << 10;
        let source: BTreeMap<usize, Reservation> = (0..COUNT)
            .map(|i| (0x20_0000_0000 + i * (2 * REGION), Reservation { size: REGION, id: i as u64 }))
            .collect();
        let expected: Vec<(usize, usize)> =
            source.iter().map(|(&base, entry)| (base, entry.size)).collect();

        let start = Instant::now();
        for _ in 0..ITERATIONS {
            let recorded: Vec<(usize, Reservation)> =
                source.iter().map(|(&base, &entry)| (base, entry)).collect();
            let walked: BTreeMap<usize, usize> =
                recorded.iter().map(|&(base, entry)| (base, entry.size)).collect();
            std::hint::black_box((recorded, walked));
        }
        let baseline = start.elapsed();

        let mut scratch = ReservationWalk::default();
        let start = Instant::now();
        for _ in 0..ITERATIONS {
            scratch.snapshot(&source);
            std::hint::black_box((&scratch.recorded, &scratch.walked));
        }
        let reused = start.elapsed();
        assert_eq!(scratch.walked, expected);
        println!(
            "title-memory snapshot A/B: {COUNT} reservations x {ITERATIONS} samples; Vec+BTreeMap={baseline:?}, reused Vec={reused:?}, speedup={:.2}x",
            baseline.as_secs_f64() / reused.as_secs_f64()
        );
    }

    /// The walk of a copy forgets a reservation found released, but not a
    /// new one recorded at the same base meanwhile (another number).
    #[test]
    fn title_memory_walk_forgets_released_but_keeps_one_recorded_since() {
        use windows_sys::Win32::System::Memory::MEM_FREE;
        const SIZE: usize = 4 * MIB;
        // An address no test allocates; the walk is told it is free.
        let base = 0x7e_0000_0000;
        record_reservation(base, SIZE);
        let first = reservations()[&base];
        // The walk's copy, and its finding: released.
        let recorded = [(base, first)];
        let mut walked = vec![(base, SIZE)];
        let free = |at: usize| {
            Some(MEMORY_BASIC_INFORMATION {
                BaseAddress: at as *mut c_void,
                RegionSize: SIZE,
                State: MEM_FREE,
                ..Default::default()
            })
        };
        assert_eq!(committed_private_with(&mut walked, free), Some(0));
        assert!(walked.is_empty(), "found released");
        // Meanwhile the title made it again.
        record_reservation(base, SIZE);
        let second = reservations()[&base];
        assert_ne!(first, second);
        forget_walked_out(&recorded, &walked);
        assert_eq!(reservations().get(&base), Some(&second), "the newer one stays");
        // Without one made since, the released one is forgotten.
        forget_walked_out(&[(base, second)], &walked);
        assert!(!reservations().contains_key(&base));
    }

    /// Physical pages count from their allocation to their release, a page
    /// at a time, and a page released twice counts once.
    #[test]
    fn title_memory_counts_physical_pages_while_they_are_held() {
        let _guard = physical_bytes_guard();
        let before = PHYSICAL_BYTES.load(Ordering::Relaxed);
        let mut count = 3usize;
        let mut pages = [0usize; 3];
        assert_eq!(XMemAllocatePhysicalPages(0, &mut count, pages.as_mut_ptr()), 1);
        assert_eq!(count, 3);
        assert_eq!(PHYSICAL_BYTES.load(Ordering::Relaxed), before + 3 * PAGE);
        assert_eq!(XMemFreePhysicalPages(2, pages.as_ptr()), 1);
        assert_eq!(PHYSICAL_BYTES.load(Ordering::Relaxed), before + PAGE);
        // The first again (already released) and the last: only the last counts.
        let again = [pages[0], pages[2]];
        assert_eq!(XMemFreePhysicalPages(2, again.as_ptr()), 1);
        assert_eq!(PHYSICAL_BYTES.load(Ordering::Relaxed), before);
        // A failed allocation counts nothing.
        let mut none = 0usize;
        assert_eq!(XMemAllocatePhysicalPages(0, &mut none, pages.as_mut_ptr()), 0);
        assert_eq!(PHYSICAL_BYTES.load(Ordering::Relaxed), before);
    }

    /// `XMemAllocDefault` blocks count while they live.
    #[test]
    fn title_memory_counts_default_allocator_blocks() {
        let _guard = heap_bytes_guard();
        let before = HEAP_BYTES.load(Ordering::Relaxed);
        let block = XMemAllocDefault(1000, 0);
        assert!(!block.is_null());
        assert!(HEAP_BYTES.load(Ordering::Relaxed) >= before + 1000);
        XMemFreeDefault(block, 0);
        assert_eq!(HEAP_BYTES.load(Ordering::Relaxed), before);
    }

    /// A free that names no live block frees nothing: not an interior
    /// pointer, not a foreign one, not a double free.
    #[test]
    fn a_free_that_names_no_live_block_frees_nothing() {
        let _guard = heap_bytes_guard();
        let before = HEAP_BYTES.load(Ordering::Relaxed);
        let block = XMemAllocDefault(1000, 0);
        assert!(!block.is_null());
        let counted = HEAP_BYTES.load(Ordering::Relaxed);
        assert!(counted >= before + 1000);
        // Interior and foreign pointers free nothing (and read nothing).
        XMemFreeDefault((block as *const u8).wrapping_add(8) as *mut _, 0);
        XMemFreeDefault(0x1_0000usize as *mut _, 0);
        assert_eq!(HEAP_BYTES.load(Ordering::Relaxed), counted);
        // The real free counts the block out; a second one does not again.
        XMemFreeDefault(block, 0);
        let freed = HEAP_BYTES.load(Ordering::Relaxed);
        XMemFreeDefault(block, 0);
        assert_eq!(HEAP_BYTES.load(Ordering::Relaxed), freed);
    }

    /// A forged-but-plausible header changes nothing: the words below the
    /// pointer are the title's to alter, so a free must still take the
    /// layout recorded at allocation. The altered pair below (a larger
    /// size at a wider alignment) is what a header-trusting free would
    /// have deallocated at the wrong base, counting out bytes the block
    /// never had.
    #[test]
    fn a_forged_header_does_not_change_the_free() {
        let _guard = heap_bytes_guard();
        let before = HEAP_BYTES.load(Ordering::Relaxed);
        let block = XMemAllocDefault(1000, 0);
        assert!(!block.is_null());
        // SAFETY: the header words sit in the block's own alignment
        // padding, just below the pointer handed out (see
        // `XMemAllocDefault`).
        unsafe {
            (block as *mut u8)
                .sub(HEADER)
                .cast::<[usize; 2]>()
                .write([2048, 32]);
        }
        XMemFreeDefault(block, 0);
        assert_eq!(HEAP_BYTES.load(Ordering::Relaxed), before);
    }

    /// A registration whose reserve fails records nothing (and the caller
    /// in `alloc_default` rolls the block back); a successful reserve
    /// records the layout.
    #[test]
    fn a_failed_registry_reserve_records_nothing() {
        let registry = Mutex::new(HashMap::new());
        let layout = layout(1000, 0).expect("a plain block's layout");
        let failed = register_block(&registry, 42, layout, |map| map.try_reserve(usize::MAX));
        assert!(!failed, "an impossible reserve fails");
        assert!(registry.lock().unwrap().is_empty(), "nothing is recorded on failure");
        let recorded = register_block(&registry, 42, layout, |map| map.try_reserve(1));
        assert!(recorded);
        assert_eq!(registry.lock().unwrap().get(&42), Some(&layout));
    }

    /// When registration fails, the allocation comes back null and the
    /// block is given back uncounted: the same answer a failed `alloc`
    /// gives, instead of an abort from growing the registry under memory
    /// pressure.
    #[test]
    fn an_allocation_whose_registration_fails_is_null_and_uncounted() {
        let _guard = heap_bytes_guard();
        let before = HEAP_BYTES.load(Ordering::Relaxed);
        let block = alloc_default(1000, 0, |_, _| false);
        assert!(block.is_null());
        assert_eq!(HEAP_BYTES.load(Ordering::Relaxed), before);
    }

    /// Byte counters saturate instead of wrapping: adding past the top
    /// stays there, and subtracting past zero (a second free of a block
    /// already accounted) stops at zero, so usage is never read as a
    /// huge figure from a wrapped counter.
    #[test]
    fn byte_counters_saturate_instead_of_wrapping() {
        assert_eq!(saturating_add_bytes(5, 3), 8);
        assert_eq!(saturating_add_bytes(usize::MAX - 1, 1), usize::MAX);
        assert_eq!(saturating_add_bytes(usize::MAX, 1), usize::MAX);
        assert_eq!(saturating_sub_bytes(5, 3), 2);
        assert_eq!(saturating_sub_bytes(3, 5), 0);
        assert_eq!(saturating_sub_bytes(0, 1), 0);

        let full = AtomicUsize::new(usize::MAX);
        counter_add(&full, 1);
        assert_eq!(full.load(Ordering::Relaxed), usize::MAX);

        let counter = AtomicUsize::new(1000);
        counter_sub(&counter, 1000);
        assert_eq!(counter.load(Ordering::Relaxed), 0);
        // The second free counts nothing more: the balance stays at zero.
        counter_sub(&counter, 1000);
        assert_eq!(counter.load(Ordering::Relaxed), 0);
    }

    /// The figures told to the title saturate in both directions: the
    /// used sum stops at the top, and a transferred figure larger than
    /// the budgets (a `standard` since shrunk) leaves a limit of zero.
    #[test]
    fn title_figures_saturate_instead_of_wrapping() {
        assert_eq!(title_used_total(1, 2, 3), 6);
        assert_eq!(title_used_total(usize::MAX - 1, 1, 1), usize::MAX);
        assert_eq!(title_used_total(usize::MAX, 1, 1), usize::MAX);
        assert_eq!(title_limit_bytes(10, 5, 3), 12);
        assert_eq!(title_limit_bytes(10, 5, 15), 0);
        assert_eq!(title_limit_bytes(10, 5, 20), 0);
        assert_eq!(title_limit_bytes(usize::MAX, 1, 0), usize::MAX);
        assert_eq!(title_limit_bytes(usize::MAX, usize::MAX, usize::MAX), 0);
    }

    /// A reservation of `PAGES` placeholder pages cut at `cuts` (pages from
    /// its start), with the placeholders `known` (start and length in
    /// pages) believed, and a view mapped in place of the placeholder that
    /// starts at page `view`: its base and the beliefs.
    fn placeholders_cut(cuts: &[usize], known: &[(usize, usize)], view: Option<usize>) -> (usize, Physical) {
        // SAFETY: reserves a placeholder of our own.
        let base = unsafe {
            VirtualAlloc2(
                std::ptr::null_mut(),
                std::ptr::null(),
                PAGES * PAGE,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            )
        } as usize;
        assert_ne!(base, 0);
        let mut from = 0;
        for &cut in cuts {
            // SAFETY: splits `[from, cut)` out of the placeholder that is the reservation's rest.
            let split = unsafe {
                VirtualFree((base + from * PAGE) as *mut c_void, (cut - from) * PAGE, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER)
            };
            assert_ne!(split, 0);
            if view == Some(from) {
                let len = (cut - from) * PAGE;
                // SAFETY: a section of our own, mapped in place of the
                // placeholder just split out; the view keeps the section.
                let mapped = unsafe {
                    let section =
                        CreateFileMappingW(INVALID_HANDLE_VALUE, std::ptr::null(), PAGE_READWRITE | SEC_RESERVE, 0, len as u32, std::ptr::null());
                    assert!(!section.is_null());
                    let mapped = MapViewOfFile3(
                        section,
                        GetCurrentProcess(),
                        (base + from * PAGE) as *const c_void,
                        0,
                        len,
                        MEM_REPLACE_PLACEHOLDER,
                        PAGE_READWRITE,
                        std::ptr::null_mut(),
                        0,
                    );
                    CloseHandle(section);
                    mapped
                };
                assert_eq!(mapped.Value as usize, base + from * PAGE);
            }
            from = cut;
        }
        let mut physical = Physical::default();
        for &(at, len) in known {
            physical.placeholders.0.insert(base + at * PAGE, len * PAGE);
        }
        (base, physical)
    }
    const PAGES: usize = 16;

    /// The placeholders (and any replacements) the system has over the
    /// reservation at `base` (start and length in pages), which are then
    /// released.
    fn placeholders_there(base: usize) -> Vec<(usize, usize)> {
        let (mut there, mut at) = (Vec::new(), base);
        while at < base + PAGES * PAGE {
            // SAFETY: a plain query of our own reservation.
            let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            let got = unsafe { VirtualQueryEx(GetCurrentProcess(), at as *const c_void, &mut info, size_of::<MEMORY_BASIC_INFORMATION>()) };
            assert_ne!(got, 0);
            assert_eq!(info.AllocationBase as usize, at, "a placeholder starts where the one before ends");
            there.push(((at - base) / PAGE, info.RegionSize / PAGE));
            // SAFETY: releases a placeholder of our own, or takes our view away.
            let released = unsafe {
                if info.Type == windows_sys::Win32::System::Memory::MEM_MAPPED {
                    UnmapViewOfFile2(GetCurrentProcess(), MEMORY_MAPPED_VIEW_ADDRESS { Value: at as *mut c_void }, 0)
                } else {
                    VirtualFree(at as *mut c_void, 0, MEM_RELEASE)
                }
            };
            assert_ne!(released, 0);
            at += info.RegionSize;
        }
        there
    }

    /// `join` leaves what it left when it split both ends out every time
    /// (`join_split` with nothing spared, which is the body it had): the same
    /// answer, the same placeholders in the system and the same beliefs,
    /// whether the ends are known, unknown or wrongly believed, and where
    /// the range cannot be joined (it lies over a mapped view).
    #[test]
    fn a_join_that_spares_known_ends_leaves_what_both_splits_left() {
        let _guard = physical_bytes_guard();
        type Case = (&'static str, &'static [usize], &'static [(usize, usize)], (usize, usize), Option<usize>);
        let cases: [Case; 10] = [
            ("a page joins the view lifted before it", &[2, 6], &[(2, 4)], (2, 5), None),
            ("a page joins the view lifted after it", &[7, 11], &[(7, 4)], (6, 5), None),
            ("a page between two views lifted", &[2, 6, 7, 10], &[(2, 4), (7, 3)], (2, 8), None),
            ("nothing known", &[], &[], (3, 5), None),
            ("pages taken away one by one", &[4, 5, 6, 7, 8], &[(4, 1), (5, 1), (6, 1), (7, 1)], (4, 4), None),
            ("a start wrongly believed", &[], &[(3, 2)], (3, 5), None),
            ("an end wrongly believed", &[2], &[(2, 6)], (2, 5), None),
            ("both ends wrongly believed", &[], &[(3, 2), (6, 2)], (3, 5), None),
            ("a view after the view lifted", &[2, 6, 8], &[(2, 4)], (2, 5), Some(6)),
            ("a view in a range with nothing known", &[4, 6], &[], (3, 5), Some(4)),
        ];
        for (what, cuts, known, (at, len), view) in cases {
            let after = |spare: bool| {
                let (base, mut physical) = placeholders_cut(cuts, known, view);
                let joined = if spare {
                    join(&mut physical, base + at * PAGE, len * PAGE)
                } else {
                    join_split(&mut physical, base + at * PAGE, len * PAGE, [false; 2])
                };
                let believed: Vec<(usize, usize)> =
                    physical.placeholders.0.iter().map(|(&start, &len)| ((start - base) / PAGE, len / PAGE)).collect();
                (joined, placeholders_there(base), believed)
            };
            let (spared, both) = (after(true), after(false));
            assert_eq!(spared, both, "{what}");
            assert_eq!(spared.0, view.is_none(), "{what}");
            // Joined: one placeholder of exactly the range, and known to be.
            assert_eq!(spared.1.contains(&(at, len)), spared.0, "{what}: the system's, {:?}", spared.1);
            assert_eq!(spared.2.contains(&(at, len)), spared.0, "{what}: believed, {:?}", spared.2);
        }
    }

    /// Pages mapped beside a view, and taken out of it again, make the
    /// layer take the whole view away and map it again ([`lift`],
    /// [`unmap`]). On the console its other pages never stop being mapped:
    /// a thread that uses them meanwhile reads what is there and loses no
    /// write.
    #[test]
    fn pages_in_use_keep_their_bytes_while_their_view_is_mapped_again() {
        let _guard = physical_bytes_guard();
        use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::{Acquire, Relaxed, Release}};
        const ROUNDS: usize = 4000;
        const MARK: u64 = 0x1111_2222_3333_4444;
        let (base, _) = placeholders_cut(&[], &[], None);
        let mut count = PAGES;
        let mut pages = [0usize; PAGES];
        assert_eq!(XMemAllocatePhysicalPages(0, &mut count, pages.as_mut_ptr()), 1);
        let last = base + (PAGES - 1) * PAGE;
        assert_eq!(XMemMapPhysicalPages(base as *mut c_void, PAGES - 1, pages.as_ptr()) as usize, base);
        // The first page counts, the others hold the mark.
        let words = PAGE / size_of::<u64>();
        for at in (base + PAGE..last).step_by(size_of::<u64>()) {
            // SAFETY: a page mapped read-write above.
            unsafe { (at as *mut u64).write_volatile(MARK) };
        }
        // SAFETY: as above.
        unsafe { (base as *mut u64).write_volatile(0) };
        let (done, wrong, lost) = (AtomicBool::new(false), AtomicU64::new(0), AtomicU64::new(0));
        // How often each thread has looked: the two readers, then the writer.
        let looked = [const { AtomicU64::new(0) }; 3];
        let start = std::sync::Barrier::new(4);
        std::thread::scope(|s| {
            for (thread, looked) in looked[..2].iter().enumerate() {
                let (done, wrong, start) = (&done, &wrong, &start);
                s.spawn(move || {
                    let mut i = thread * 977;
                    start.wait();
                    while !done.load(Acquire) {
                        i = (i + 513) % ((PAGES - 2) * words);
                        // SAFETY: a page of the title's that stays mapped, as it sees it.
                        let read = unsafe { ((base + PAGE) as *const u64).add(i).read_volatile() };
                        wrong.fetch_add(u64::from(read != MARK), Relaxed);
                        looked.fetch_add(1, Relaxed);
                    }
                });
            }
            s.spawn(|| {
                let counter = base as *mut u64;
                // SAFETY: as above, and this thread alone uses the page.
                let there = || unsafe { counter.read_volatile() };
                let mut n = 0;
                start.wait();
                while !done.load(Acquire) {
                    // Looked at before the next write, not right after its
                    // own: there a read can see the write in memory that is
                    // about to be replaced.
                    lost.fetch_add(u64::from(there() != n), Relaxed);
                    n += 1;
                    // SAFETY: as for `there`.
                    unsafe { counter.write_volatile(n) };
                    looked[2].fetch_add(1, Relaxed);
                }
                lost.fetch_add(u64::from(there() != n), Relaxed);
            });
            let mut failed = false;
            let mut remap = || {
                failed |= XMemMapPhysicalPages(last as *mut c_void, 1, &pages[PAGES - 1]).is_null();
                XMemMapPhysicalPages(last as *mut c_void, 1, std::ptr::null());
            };
            start.wait();
            (0..ROUNDS / 2).for_each(|_| remap());
            // From here on every thread has to look again before the end.
            let halfway = looked.each_ref().map(|n| n.load(Relaxed));
            let all_looked = || looked.iter().zip(halfway).all(|(now, then)| now.load(Relaxed) > then);
            (0..ROUNDS / 2).for_each(|_| remap());
            let limit = std::time::Instant::now() + std::time::Duration::from_secs(60);
            while !all_looked() && std::time::Instant::now() < limit {
                remap();
            }
            let all_looked = all_looked();
            done.store(true, Release);
            assert!(all_looked, "a thread did not run during the rounds: {looked:?}");
            assert!(!failed, "the page beside the view was not mapped");
        });
        assert_eq!((wrong.into_inner(), lost.into_inner()), (0, 0), "wrong reads, lost writes in {ROUNDS} rounds");
        XMemMapPhysicalPages(base as *mut c_void, PAGES, std::ptr::null());
        placeholders_there(base);
        assert_eq!(XMemFreePhysicalPages(PAGES, pages.as_ptr()), 1);
    }

    fn reserve_pages(count: usize) -> *mut c_void {
        let base = XMemVirtualAlloc(std::ptr::null_mut(), count * PAGE, MEM_RESERVE | PAGES_64K, GRAPHICS, PAGE_READWRITE);
        assert!(!base.is_null());
        base
    }

    fn release_parts(parts: &[*mut c_void]) {
        for &ptr in parts {
            assert_ne!(title_virtual_free(ptr, 0, MEM_RELEASE), 0);
        }
    }

    fn commit_at(at: *mut c_void, len: usize) -> *mut c_void {
        XMemVirtualAlloc(at, len, MEM_COMMIT, GRAPHICS, PAGE_READWRITE)
    }

    #[test]
    fn late_commit_rejects_an_ordinary_allocation_reusing_a_private_page() {
        use windows_sys::Win32::System::Memory::PAGE_READONLY;
        let _guard = physical_bytes_guard();
        let base = reserve_pages(2);
        let other = base.wrapping_byte_add(PAGE);
        assert_eq!(commit_at(other, PAGE), other);
        // SAFETY: release our second page directly, then reuse the same address and size.
        unsafe {
            assert_ne!(VirtualFree(other, 0, MEM_RELEASE), 0);
            assert_eq!(VirtualAlloc(other, PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READONLY), other);
        }
        let result = commit_at(base, 2 * PAGE);
        let first = query_region(base as usize).unwrap();
        let second = query_region(other as usize).unwrap();
        let intact = physical().placeholders.exact(base as usize, PAGE);
        let forgotten = physical().wanted(other as usize).is_none();
        release_parts(&[base, other]);
        assert_eq!((result, first.State, second.State, second.Protect),
            (std::ptr::null_mut(), MEM_RESERVE, MEM_COMMIT, PAGE_READONLY));
        assert!(intact && forgotten);
    }

    #[test]
    fn late_commit_defers_unaligned_view_requests_to_the_host() {
        let _guard = physical_bytes_guard();
        let base = reserve_pages(2);
        let mut page = 0;
        let mut count = 1;
        assert_eq!(XMemAllocatePhysicalPages(0, &mut count, &mut page), 1);
        assert_eq!(XMemMapPhysicalPages(base, 1, &page), base);
        let inner = base.wrapping_byte_add(4096);
        assert_eq!(commit_placeholders(inner as usize, 4096, PAGE_READWRITE), None);
        let host = commit_private(&(inner as usize..inner as usize + 4096), 0, PAGE_READWRITE);
        let result = XMemVirtualAlloc(inner, 4096, MEM_COMMIT, GRAPHICS, 0x22004);
        // SAFETY: read the calling thread's error before any other host call.
        let error = unsafe { GetLastError() };
        match host {
            Ok(()) => {
                assert_eq!(result, inner);
                assert_eq!(LAST_REGION.get(), (inner as usize, 4096, 0, 0x22004));
            }
            Err(code) => {
                assert!(result.is_null());
                assert_eq!(error, code);
            }
        }
        let gap = base.wrapping_byte_add(PAGE);
        assert_eq!(commit_placeholders(gap as usize, 4096, PAGE_READWRITE), Some(Err(ERROR_INVALID_ADDRESS)));
        assert_eq!(XMemMapPhysicalPages(base, 1, std::ptr::null()), base);
        assert_eq!(XMemFreePhysicalPages(1, &page), 1);
        release_parts(&[base, gap]);
    }

    #[test]
    fn late_commit_recommits_system_pages_inside_a_private_page() {
        use windows_sys::Win32::System::Memory::{MEM_DECOMMIT, PAGE_READONLY, VirtualProtect};
        let _guard = physical_bytes_guard();
        let base = reserve_pages(2);
        let next = base.wrapping_byte_add(PAGE);
        assert_eq!(commit_at(base, PAGE), base);
        let guarded = base.wrapping_byte_add(4096);
        let hole = base.wrapping_byte_add(8192);
        // SAFETY: both system pages are within the committed first page.
        assert_ne!(unsafe { VirtualProtect(guarded, 4096, PAGE_READONLY, &mut 0) }, 0);
        assert_ne!(title_virtual_free(hole, 4096, MEM_DECOMMIT), 0);
        assert_eq!(query_region(guarded as usize).unwrap().Protect, PAGE_READONLY);
        assert_eq!(query_region(hole as usize).unwrap().State, MEM_RESERVE);
        assert_eq!(commit_at(base, 2 * PAGE), base);
        for at in [base, guarded, hole, next] {
            let info = query_region(at as usize).unwrap();
            assert_eq!((info.State, info.Protect), (MEM_COMMIT, PAGE_READWRITE));
        }
        release_parts(&[base, next]);
    }

    #[test]
    fn late_commit_retries_an_exact_placeholder_without_the_host_flag() {
        let _guard = physical_bytes_guard();
        let base = reserve_pages(1);
        let reports = std::mem::replace(&mut physical().reports_placeholders, false);
        let failed = commit_placeholders(base as usize, PAGE, 0);
        let retry = commit_at(base, PAGE);
        physical().reports_placeholders = reports;
        release_parts(&[base]);
        assert!(matches!(failed, Some(Err(_))));
        assert_eq!(retry, base);
    }

    #[test]
    fn late_commit_preserves_the_allocation_error_across_logging() {
        use tracing::span::{Attributes, Id, Record};
        use windows_sys::Win32::Foundation::ERROR_INVALID_PARAMETER;

        struct Logger;
        impl tracing::Subscriber for Logger {
            fn enabled(&self, _: &tracing::Metadata<'_>) -> bool { true }
            fn new_span(&self, _: &Attributes<'_>) -> Id { Id::from_u64(1) }
            fn record(&self, _: &Id, _: &Record<'_>) {}
            fn record_follows_from(&self, _: &Id, _: &Id) {}
            fn enter(&self, _: &Id) {}
            fn exit(&self, _: &Id) {}
            fn event(&self, _: &tracing::Event<'_>) {
                // SAFETY: simulate a logger overwriting the caller's thread-local error.
                unsafe { SetLastError(0) };
            }
        }
        let _guard = physical_bytes_guard();
        let base = reserve_pages(2);
        let next = base.wrapping_byte_add(PAGE);
        assert_eq!(commit_at(next, PAGE), next);
        let (at, error) = tracing::subscriber::with_default(Logger, || {
            // Two mutually exclusive protections make the replacement fail.
            let at = XMemVirtualAlloc(base, 2 * PAGE, MEM_COMMIT, GRAPHICS, PAGE_NOACCESS | PAGE_READWRITE);
            // SAFETY: read the calling thread's error immediately after the failure.
            (at, unsafe { GetLastError() })
        });
        release_parts(&[base, next]);
        assert!(at.is_null());
        assert_eq!(error, ERROR_INVALID_PARAMETER);
    }

    #[test]
    fn late_commit_overlaps_private_pages_and_updates_protection() {
        use windows_sys::Win32::System::Memory::PAGE_READONLY;
        let _guard = physical_bytes_guard();
        let base = reserve_pages(3);
        let second = base.wrapping_byte_add(PAGE);
        let third = base.wrapping_byte_add(2 * PAGE);
        assert_eq!(XMemVirtualAlloc(base, 2 * PAGE, MEM_COMMIT, GRAPHICS, PAGE_READONLY), base);
        assert_eq!(query_region(third as usize).unwrap().State, MEM_RESERVE);
        assert_eq!(commit_at(second, 2 * PAGE), second);
        assert_eq!(query_region(base as usize).unwrap().Protect, PAGE_READONLY);
        for ptr in [third, second] {
            let info = query_region(ptr as usize).unwrap();
            assert_eq!((info.State, info.Protect), (MEM_COMMIT, PAGE_READWRITE));
            // SAFETY: checked the page is committed and writable above.
            unsafe { ptr.cast::<u32>().write_volatile(19) };
        }
        release_parts(&[base, third]);
    }

    #[test]
    fn late_commit_recommits_part_of_a_decommitted_private_allocation() {
        use windows_sys::Win32::System::Memory::MEM_DECOMMIT;
        let _guard = physical_bytes_guard();
        let base = reserve_pages(2);
        let second = base.wrapping_byte_add(PAGE);
        assert_eq!(commit_at(base, 2 * PAGE), base);
        assert_ne!(title_virtual_free(base, 2 * PAGE, MEM_DECOMMIT), 0);
        assert_eq!(query_region(second as usize).unwrap().State, MEM_RESERVE);
        assert_eq!(commit_at(second, PAGE), second);
        let info = query_region(second as usize).unwrap();
        assert_eq!((info.AllocationBase, info.State, info.Protect), (base, MEM_COMMIT, PAGE_READWRITE));
        assert_eq!(query_region(base as usize).unwrap().State, MEM_RESERVE);
        release_parts(&[base]);
    }

    #[test]
    fn late_commit_forgets_released_placeholders_with_and_without_the_hook() {
        let _guard = physical_bytes_guard();
        for hooked in [false, true] {
            let base = reserve_pages(2);
            assert!(physical().reservations.contains_key(&(base as usize)));
            if hooked {
                release_parts(&[base]);
                assert!(!physical().reservations.contains_key(&(base as usize)));
            } else {
                // SAFETY: release our intact placeholder as the default pass-through does.
                assert_ne!(unsafe { VirtualFree(base, 0, MEM_RELEASE) }, 0);
            }
            // SAFETY: reserve the released address as ordinary private memory,
            // indistinguishable from a placeholder by VirtualQuery alone.
            assert_eq!(unsafe { VirtualAlloc(base, 2 * PAGE, MEM_RESERVE, PAGE_NOACCESS) }, base);
            let inner = base.wrapping_byte_add(4096);
            assert_eq!(commit_at(inner, 4096), inner);
            assert_eq!(query_region(inner as usize).unwrap().State, MEM_COMMIT);
            assert!(!physical().reservations.contains_key(&(base as usize)));
            release_parts(&[base]);
        }
        let base = reserve_pages(2);
        // SAFETY: release our intact placeholder through the unhooked path.
        assert_ne!(unsafe { VirtualFree(base, 0, MEM_RELEASE) }, 0);
        let at = XMemVirtualAlloc(base, 2 * PAGE, MEM_RESERVE | MEM_COMMIT, GRAPHICS, PAGE_READWRITE);
        assert_eq!(at, base);
        assert!(!physical().reservations.contains_key(&(base as usize)));
        assert_eq!(query_region(base as usize).unwrap().State, MEM_COMMIT);
        release_parts(&[base]);
    }

    #[test]
    fn late_commit_keeps_the_physical_page_and_the_remaining_placeholders() {
        let _guard = physical_bytes_guard();
        let base = reserve_pages(4);
        let mut pages = [0usize; 2];
        let mut count = pages.len();
        assert_eq!(XMemAllocatePhysicalPages(0, &mut count, pages.as_mut_ptr()), 1);
        assert_eq!(XMemMapPhysicalPages(base, 1, pages.as_ptr()), base);
        // SAFETY: the first page is our writable physical mapping.
        unsafe { base.cast::<u32>().write_volatile(0x1234_abcd) };

        let second = base.wrapping_byte_add(PAGE);
        let at = XMemVirtualAlloc(second, PAGE, MEM_COMMIT | PAGES_64K, GRAPHICS, PAGE_READWRITE);
        assert_eq!(at, second, "late commit failed: {}", std::io::Error::last_os_error());
        // SAFETY: the second page was committed read-write above.
        unsafe { second.cast::<u32>().write_volatile(0x5678_ef01) };
        let tail = base.wrapping_byte_add(2 * PAGE);
        assert_eq!(XMemMapPhysicalPages(tail, 2, pages.as_ptr()), tail);
        // SAFETY: the tail maps the first physical page again and another
        // writable page. Writes through either alias must reach the other.
        unsafe {
            assert_eq!(tail.cast::<u32>().read_volatile(), 0x1234_abcd);
            tail.cast::<u32>().write_volatile(42);
            assert_eq!(base.cast::<u32>().read_volatile(), 42);
            assert_eq!(second.cast::<u32>().read_volatile(), 0x5678_ef01);
        }
        assert_eq!(XMemMapPhysicalPages(base, 4, std::ptr::null()), base);
        assert_eq!(XMemFreePhysicalPages(pages.len(), pages.as_ptr()), 1);
        release_parts(&[base, second, tail]);
    }

    // The GPU crate keeps its heap tables private. Observe the actual inputs
    // to its committed_heap and coherent classifiers on this thread.
    thread_local! {
        static LAST_REGION: std::cell::Cell<(usize, usize, u32, u32)> = const { std::cell::Cell::new((0, 0, 0, 0)) };
    }

    /// Forward the real notification and remember its heap classification inputs.
    pub(super) fn reserved(base: usize, len: usize, kind: u32, flags: u64, protect: u32, placed: bool) {
        larp_gpu::regions::reserved(base, len, kind, flags, protect, placed);
        LAST_REGION.set((base, len, kind, protect));
    }

    #[test]
    fn late_commit_leaves_alias_pool_views_reserved() {
        const COHERENT_RW: u32 = 0x22004;
        let _guard = physical_bytes_guard();
        let base = reserve_pages(3);
        let ordinary = XMemVirtualAlloc(std::ptr::null_mut(), PAGE, MEM_RESERVE | MEM_COMMIT, GRAPHICS, COHERENT_RW);
        assert!(!ordinary.is_null());
        assert_eq!(LAST_REGION.get(), (ordinary as usize, PAGE, MEM_RESERVE | MEM_COMMIT, COHERENT_RW));
        release_parts(&[ordinary]);
        let tail = base.wrapping_byte_add(2 * PAGE);
        let mut pages = [0usize; 2];
        let mut count = pages.len();
        // All physical allocators in these tests hold physical_bytes_guard.
        // Make a reserved section without installing a process-wide fault handler.
        let previous = ALIAS_POOL_PAGES.swap(count, Ordering::Relaxed);
        let allocated = XMemAllocatePhysicalPages(0, &mut count, pages.as_mut_ptr());
        ALIAS_POOL_PAGES.store(previous, Ordering::Relaxed);
        assert_eq!(allocated, 1);
        assert_eq!(XMemMapPhysicalPages(base, 2, pages.as_ptr()), base);
        assert_eq!(query_region(base as usize).unwrap().State, MEM_RESERVE);
        assert_eq!(XMemVirtualAlloc(base, 3 * PAGE, MEM_COMMIT, GRAPHICS, COHERENT_RW), base);
        assert_eq!(LAST_REGION.get(), (base as usize, 3 * PAGE, 0, COHERENT_RW));
        assert_eq!(query_region(tail as usize).unwrap().State, MEM_COMMIT);
        for ptr in [base, base.wrapping_byte_add(PAGE)] {
            let info = query_region(ptr as usize).unwrap();
            assert_eq!((info.State, info.Type), (MEM_RESERVE, MEM_MAPPED));
        }
        assert_eq!(XMemMapPhysicalPages(base, 2, std::ptr::null()), base);
        assert_eq!(XMemFreePhysicalPages(pages.len(), pages.as_ptr()), 1);
        release_parts(&[base, tail]);
    }

    #[test]
    fn late_commit_starts_inside_a_placeholder_and_spans_a_reserved_view() {
        let _guard = physical_bytes_guard();
        let base = reserve_pages(6);
        let second = base.wrapping_byte_add(PAGE);
        let view = base.wrapping_byte_add(2 * PAGE);
        let tail = base.wrapping_byte_add(4 * PAGE);
        // Build a real non-pool view before the eager commit normally done by map.
        // SAFETY: an unnamed pagefile section, owned by Section below.
        let handle = unsafe {
            CreateFileMappingW(INVALID_HANDLE_VALUE, std::ptr::null(), PAGE_READWRITE | SEC_RESERVE, 0, (2 * PAGE) as u32, std::ptr::null())
        };
        assert!(!handle.is_null());
        let section = Arc::new(Section(handle, Box::new([0.into()]), 2 * PAGE, Mutex::default(), false));
        {
            let mut physical = physical();
            assert!(replace_placeholder(&mut physical, view as usize, 2 * PAGE, || {
                // SAFETY: replace only the exact placeholder with our two-page section.
                unsafe {
                    MapViewOfFile3(handle, GetCurrentProcess(), view, 0, 2 * PAGE, MEM_REPLACE_PLACEHOLDER,
                        PAGE_READWRITE, std::ptr::null_mut(), 0).Value == view
                }
            }));
            physical.views.insert(view as usize, View { len: 2 * PAGE, slice: Slice { section, index: 0 }, ready: true });
        }
        let inner = view.wrapping_byte_add(PAGE);
        assert_eq!(query_region(inner as usize).unwrap().State, MEM_RESERVE);
        assert_eq!(commit_at(inner, PAGE), inner);
        assert_eq!(query_region(inner as usize).unwrap().State, MEM_COMMIT);
        assert_eq!(query_region(view as usize).unwrap().State, MEM_RESERVE);
        // SAFETY: the second page of our view was just committed read-write.
        unsafe { inner.cast::<u32>().write_volatile(37) };
        assert!(commit_at(tail, 3 * PAGE).is_null());
        assert!(commit_at(tail, usize::MAX).is_null());
        assert!(commit_at(tail, 0).is_null());
        assert_eq!(query_region(tail as usize).unwrap().State, MEM_RESERVE);
        assert_eq!(commit_at(second, 5 * PAGE), second);
        assert_eq!(query_region(base as usize).unwrap().State, MEM_RESERVE);
        assert_eq!(query_region(view as usize).unwrap().State, MEM_COMMIT);
        for (ptr, size) in [(second, PAGE), (tail, 2 * PAGE)] {
            let info = query_region(ptr as usize).unwrap();
            assert_eq!((info.State, info.Protect, info.RegionSize), (MEM_COMMIT, PAGE_READWRITE, size));
            assert!(!physical().placeholders.starts(ptr as usize));
        }
        // SAFETY: both private regions are writable and the view is still mapped.
        unsafe {
            tail.cast::<u32>().write_volatile(91);
            assert_eq!(commit_at(inner, 2 * PAGE), inner);
            assert_eq!(inner.cast::<u32>().read_volatile(), 37);
            assert_eq!(tail.cast::<u32>().read_volatile(), 91);
        }
        assert_eq!(query_region(inner as usize).unwrap().AllocationBase, view);
        assert_eq!(XMemMapPhysicalPages(view, 2, std::ptr::null()), view);
        release_parts(&[base, second, view, tail]);
    }

    #[test]
    fn late_commit_walk_counts_only_bytes_after_the_cursor() {
        let info = MEMORY_BASIC_INFORMATION {
            BaseAddress: PAGE as *mut c_void,
            RegionSize: 3 * PAGE,
            ..Default::default()
        };
        assert_eq!(region_bytes(&info, 2 * PAGE, 6 * PAGE), Some(2 * PAGE));
        assert_eq!(region_bytes(&info, 2 * PAGE, 3 * PAGE), Some(PAGE));
        assert_eq!(region_bytes(&info, 4 * PAGE, 6 * PAGE), Some(0));
    }

    #[test]
    fn late_commit_keeps_both_neighbors_of_a_released_private_piece() {
        use windows_sys::Win32::System::Memory::MEM_DECOMMIT;
        let _guard = physical_bytes_guard();
        let base = reserve_pages(4);
        let middle = base.wrapping_byte_add(PAGE);
        let tail = base.wrapping_byte_add(3 * PAGE);
        assert_eq!(commit_at(middle, 2 * PAGE), middle);
        assert_ne!(title_virtual_free(middle, PAGE, MEM_DECOMMIT), 0);
        release_parts(&[middle]);
        assert!(physical().wanted(middle as usize + PAGE).is_none());
        assert!(!physical().private_commits.contains_key(&(middle as usize)));
        assert_eq!(commit_at(base, PAGE), base);
        assert_eq!(commit_at(tail, PAGE), tail);
        release_parts(&[base, tail]);
    }

    #[test]
    fn late_commit_restores_a_joined_gap_when_the_next_replacement_fails() {
        let _guard = physical_bytes_guard();
        // The last target is deliberately occupied by a section, so Windows
        // refuses the second replacement after the first two pages joined.
        let (base, mut physical) = placeholders_cut(&[1, 2, 3, 4], &[], Some(3));
        let gaps = [base..base + 2 * PAGE, base + 3 * PAGE..base + 4 * PAGE];
        let expected = commit_private(&gaps[1], MEM_RESERVE | MEM_REPLACE_PLACEHOLDER | MEM_WRITE_WATCH, PAGE_READWRITE)
            .expect_err("the section occupies the requested address");
        assert_eq!(commit_ranges(&mut physical, &gaps, &[], &[], PAGE_READWRITE), Err(expected));
        assert!(physical.private_commits.is_empty());
        assert!(physical.placeholders.exact(base, 2 * PAGE));
        assert_eq!(query_region(base).unwrap().State, MEM_RESERVE);
        assert_eq!(commit_ranges(&mut physical, &gaps[..1], &[], &[], PAGE_READWRITE), Ok(()));
        assert_eq!(query_region(base).unwrap().State, MEM_COMMIT);
        assert_eq!(placeholders_there(base), [(0, 2), (2, 1), (3, 1), (4, PAGES - 4)]);
    }

    /// Every page of an allocation is committed before a view shows it, on
    /// Windows and under Wine, and can be made read-only and writable again
    /// as the layer's guards do.
    #[test]
    fn mapped_physical_pages_are_committed_and_can_be_guarded() {
        let _guard = physical_bytes_guard();
        use windows_sys::Win32::System::Memory::{PAGE_READONLY, VirtualProtect};
        let (base, _) = placeholders_cut(&[], &[], None);
        let mut count = PAGES;
        let mut pages = [0usize; PAGES];
        assert_eq!(XMemAllocatePhysicalPages(0, &mut count, pages.as_mut_ptr()), 1);
        assert_eq!(XMemMapPhysicalPages(base as *mut c_void, PAGES, pages.as_ptr()) as usize, base);
        // SAFETY: a plain query of our own view, and changes of its protection.
        unsafe {
            let mut info: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
            VirtualQueryEx(GetCurrentProcess(), base as *const c_void, &mut info, size_of::<MEMORY_BASIC_INFORMATION>());
            assert_eq!((info.State, info.Protect, info.RegionSize), (MEM_COMMIT, PAGE_READWRITE, PAGES * PAGE));
            let mut old = 0;
            assert_ne!(VirtualProtect(base as *const c_void, PAGE, PAGE_READONLY, &mut old), 0);
            assert_eq!(old, PAGE_READWRITE);
            assert_ne!(VirtualProtect(base as *const c_void, PAGE, PAGE_READWRITE, &mut old), 0);
            assert_eq!(old, PAGE_READONLY);
            (base as *mut u64).write_volatile(1);
        }
        XMemMapPhysicalPages(base as *mut c_void, PAGES, std::ptr::null());
        placeholders_there(base);
        assert_eq!(XMemFreePhysicalPages(PAGES, pages.as_ptr()), 1);
    }

    #[test]
    fn fixed_reserve_and_commit_rejects_occupied_placeholders_and_private_allocations() {
        use windows_sys::Win32::System::Memory::PAGE_READONLY;
        let _guard = physical_bytes_guard();

        let base = reserve_pages(3);
        let second = base.wrapping_byte_add(PAGE);
        let third = base.wrapping_byte_add(2 * PAGE);

        // Collision at a live 64 KiB placeholder (base and interior) must fail.
        for (at, kind) in [
            (base, MEM_RESERVE | MEM_COMMIT),
            (second, MEM_RESERVE | MEM_COMMIT | PAGES_64K),
        ] {
            let result = XMemVirtualAlloc(at, PAGE, kind, GRAPHICS, PAGE_READWRITE);
            // SAFETY: read the calling thread's error right after the failure.
            let error = unsafe { GetLastError() };
            assert!(result.is_null(), "fixed reserve+commit at placeholder {at:p} must fail");
            assert_eq!(error, ERROR_INVALID_ADDRESS);
        }
        assert!(physical().placeholders.exact(base as usize, 3 * PAGE));
        assert!(physical().private_commits.is_empty());
        assert!(!reservations().contains_key(&(base as usize)));

        // Commit-only late partial MEM_COMMIT on placeholders continues working.
        assert_eq!(XMemVirtualAlloc(base, PAGE, MEM_COMMIT, GRAPHICS, PAGE_READWRITE), base);
        assert_eq!(XMemVirtualAlloc(second, PAGE, MEM_COMMIT | PAGES_64K, GRAPHICS, PAGE_READONLY), second);
        // SAFETY: `base` was committed read-write above.
        unsafe { base.cast::<u32>().write_volatile(0xCAFE_BABE) };
        assert_eq!(query_region(third as usize).unwrap().State, MEM_RESERVE);

        // Collision at existing late-committed private allocations and mixed spans must fail.
        for at in [base, second] {
            let result = XMemVirtualAlloc(at, PAGE, MEM_RESERVE | MEM_COMMIT, GRAPHICS, PAGE_READWRITE);
            // SAFETY: read the calling thread's error right after the failure.
            let error = unsafe { GetLastError() };
            assert!(result.is_null(), "fixed reserve+commit at private allocation {at:p} must fail");
            assert_eq!(error, ERROR_INVALID_ADDRESS);
        }
        let mixed = XMemVirtualAlloc(second, 2 * PAGE, MEM_RESERVE | MEM_COMMIT, GRAPHICS, PAGE_READWRITE);
        // SAFETY: read the calling thread's error right after the failure.
        let mixed_err = unsafe { GetLastError() };
        assert!(mixed.is_null());
        assert_eq!(mixed_err, ERROR_INVALID_ADDRESS);
        assert_eq!(query_region(second as usize).unwrap().Protect, PAGE_READONLY);
        // SAFETY: `base` stayed committed read-write with its written value intact.
        assert_eq!(unsafe { base.cast::<u32>().read_volatile() }, 0xCAFE_BABE);
        assert_eq!(query_region(third as usize).unwrap().State, MEM_RESERVE);

        // Collision at a standalone existing private allocation must fail.
        let standalone = XMemVirtualAlloc(std::ptr::null_mut(), PAGE, MEM_RESERVE | MEM_COMMIT, GRAPHICS, PAGE_READWRITE);
        assert!(!standalone.is_null());
        let dup = XMemVirtualAlloc(standalone, PAGE, MEM_RESERVE | MEM_COMMIT, GRAPHICS, PAGE_READWRITE);
        // SAFETY: read the calling thread's error right after the failure.
        let dup_err = unsafe { GetLastError() };
        assert!(dup.is_null());
        assert_eq!(dup_err, ERROR_INVALID_ADDRESS);

        // Explicit MEM_REPLACE_PLACEHOLDER matches VirtualAlloc2 semantics:
        // rejects unsplit subranges, existing private pages, and commit-only flags;
        // succeeds on an exact (split) placeholder while preserving neighbors.
        let explicit = reserve_pages(2);
        let explicit_second = explicit.wrapping_byte_add(PAGE);
        assert!(XMemVirtualAlloc(explicit, PAGE, MEM_RESERVE | MEM_COMMIT | MEM_REPLACE_PLACEHOLDER, GRAPHICS, PAGE_READWRITE).is_null());
        assert!(XMemVirtualAlloc(base, PAGE, MEM_RESERVE | MEM_COMMIT | MEM_REPLACE_PLACEHOLDER, GRAPHICS, PAGE_READWRITE).is_null());
        assert!(XMemVirtualAlloc(explicit, 2 * PAGE, MEM_COMMIT | MEM_REPLACE_PLACEHOLDER, GRAPHICS, PAGE_READWRITE).is_null());
        assert_ne!(title_virtual_free(explicit, PAGE, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER), 0);
        assert_eq!(
            XMemVirtualAlloc(explicit, PAGE, MEM_RESERVE | MEM_COMMIT | MEM_REPLACE_PLACEHOLDER, GRAPHICS, PAGE_READWRITE),
            explicit
        );
        assert_eq!(commit_at(explicit_second, PAGE), explicit_second);

        // Free-address fixed MEM_RESERVE | MEM_COMMIT control succeeds.
        let fence = reserve_pages(3);
        let middle = fence.wrapping_byte_add(PAGE);
        let fence_tail = fence.wrapping_byte_add(2 * PAGE);
        assert_ne!(title_virtual_free(middle, PAGE, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER), 0);
        assert_ne!(title_virtual_free(middle, 0, MEM_RELEASE), 0);
        assert_eq!(
            XMemVirtualAlloc(middle, PAGE, MEM_RESERVE | MEM_COMMIT, GRAPHICS, PAGE_READWRITE),
            middle
        );
        assert_eq!(query_region(middle as usize).unwrap().State, MEM_COMMIT);
        assert!(reservations().contains_key(&(middle as usize)));

        release_parts(&[base, second, third, standalone, explicit, explicit_second, fence, middle, fence_tail]);
    }

    #[test]
    fn late_commit_failure_rolls_back_private_spans_protections_and_accounting() {
        use windows_sys::Win32::System::Memory::PAGE_READONLY;
        let _guard = physical_bytes_guard();

        let base = reserve_pages(2);
        let second_page = base.wrapping_byte_add(PAGE);
        assert_eq!(commit_at(base, PAGE), base);

        let earlier = base.wrapping_byte_add(4096);
        let decommit_1 = base.wrapping_byte_add(2 * 4096);
        let decommit_2 = base.wrapping_byte_add(4 * 4096);
        // SAFETY: all sub-spans lie within the committed first 64 KiB private allocation.
        assert_ne!(unsafe { VirtualProtect(earlier, 4096, PAGE_READONLY, &mut 0) }, 0);
        assert_ne!(title_virtual_free(decommit_1, 4096, MEM_DECOMMIT), 0);
        assert_ne!(title_virtual_free(decommit_2, 4096, MEM_DECOMMIT), 0);

        let fixture_committed = || -> usize {
            let mut tracked: Vec<(usize, usize)> = reservations()
                .iter()
                .filter(|&(&at, _)| at >= base as usize && at < base as usize + 2 * PAGE)
                .map(|(&at, &entry)| (at, entry.size))
                .collect();
            committed_private(&mut tracked).expect("complete fixture walk")
        };

        assert_eq!(fixture_committed(), 57_344);
        let physical_before = PHYSICAL_BYTES.load(Ordering::Relaxed);

        let mut injected = false;
        let failed = virtual_alloc_with(
            base,
            2 * PAGE,
            MEM_COMMIT,
            GRAPHICS,
            PAGE_READWRITE,
            |span, kind, protect| {
                if span.start == decommit_2 as usize {
                    injected = true;
                    // SAFETY: simulate Windows failing commit on the second decommitted span.
                    unsafe { SetLastError(ERROR_COMMITMENT_LIMIT) };
                    Err(ERROR_COMMITMENT_LIMIT)
                } else {
                    commit_private(span, kind, protect)
                }
            },
        );
        // SAFETY: read the calling thread's error immediately after failure.
        let error = unsafe { GetLastError() };

        assert!(injected);
        assert!(failed.is_null());
        assert_eq!(error, ERROR_COMMITMENT_LIMIT);
        assert_eq!(
            query_region(decommit_1 as usize).unwrap().State,
            MEM_RESERVE,
            "first decommitted span must be restored to MEM_RESERVE"
        );
        assert_eq!(query_region(decommit_2 as usize).unwrap().State, MEM_RESERVE);
        let earlier_info = query_region(earlier as usize).unwrap();
        assert_eq!(
            (earlier_info.State, earlier_info.Protect),
            (MEM_COMMIT, PAGE_READONLY),
            "earlier span protection must be restored"
        );
        assert_eq!(query_region(second_page as usize).unwrap().State, MEM_RESERVE);
        assert!(physical().placeholders.exact(second_page as usize, PAGE));
        assert!(!physical().private_commits.contains_key(&(second_page as usize)));
        assert_eq!(fixture_committed(), 57_344, "accounting must remain unchanged after rollback");
        assert_eq!(PHYSICAL_BYTES.load(Ordering::Relaxed), physical_before);

        // Clean retry without fault injection must succeed.
        assert_eq!(commit_at(base, 2 * PAGE), base);
        for ptr in [base, earlier, decommit_1, decommit_2, second_page] {
            let info = query_region(ptr as usize).unwrap();
            assert_eq!((info.State, info.Protect), (MEM_COMMIT, PAGE_READWRITE));
            // SAFETY: all pages in the 2-page range are now committed read-write.
            unsafe { ptr.cast::<u32>().write_volatile(77) };
        }
        assert_eq!(fixture_committed(), 2 * PAGE);
        release_parts(&[base, second_page]);
    }

    #[test]
    fn late_commit_view_failure_rolls_back_gaps_and_private_spans() {
        use windows_sys::Win32::System::Memory::PAGE_READONLY;
        let _guard = physical_bytes_guard();

        let (base, mut physical) = placeholders_cut(&[1, 2, 3], &[], Some(2));
        let first = base;
        let gap = base + PAGE;
        let view = base + 2 * PAGE;
        // Commit first page via commit_ranges_with so it enters `private_commits`.
        assert_eq!(
            commit_ranges_with(&mut physical, &[first..first + PAGE], &[], &[], PAGE_READWRITE, commit_private, commit),
            Ok(())
        );
        let earlier = first + 4096;
        let decommitted = first + 2 * 4096;
        // SAFETY: both sub-spans lie within the committed private first page.
        assert_ne!(unsafe { VirtualProtect(earlier as *const c_void, 4096, PAGE_READONLY, &mut 0) }, 0);
        assert_ne!(unsafe { VirtualFree(decommitted as *mut c_void, 4096, MEM_DECOMMIT) }, 0);

        // Build a Section handle for the view slice passed to commit_ranges_with.
        // SAFETY: an unnamed pagefile section owned by `Section` below.
        let handle = unsafe {
            CreateFileMappingW(INVALID_HANDLE_VALUE, std::ptr::null(), PAGE_READWRITE | SEC_RESERVE, 0, PAGE as u32, std::ptr::null())
        };
        assert!(!handle.is_null());
        let section = Arc::new(Section(handle, Box::new([0.into()]), PAGE, Mutex::default(), false));
        let slice = Slice { section, index: 0 };

        let private_spans = [
            PrivateSpan { range: first..earlier, prior: PriorState::Committed { protect: PAGE_READWRITE } },
            PrivateSpan { range: earlier..decommitted, prior: PriorState::Committed { protect: PAGE_READONLY } },
            PrivateSpan { range: decommitted..first + 3 * 4096, prior: PriorState::Decommitted },
            PrivateSpan { range: first + 3 * 4096..first + PAGE, prior: PriorState::Committed { protect: PAGE_READWRITE } },
        ];
        let result = commit_ranges_with(
            &mut physical,
            &[gap..gap + PAGE],
            &private_spans,
            &[(view..view + PAGE, slice.clone())],
            PAGE_READWRITE,
            commit_private,
            |_, _, _| {
                // SAFETY: simulate view commit failing with ERROR_COMMITMENT_LIMIT.
                unsafe { SetLastError(ERROR_COMMITMENT_LIMIT) };
                false
            },
        );
        // SAFETY: read the calling thread's error immediately after rollback.
        let error = unsafe { GetLastError() };
        assert_eq!(result, Err(ERROR_COMMITMENT_LIMIT));
        assert_eq!(error, ERROR_COMMITMENT_LIMIT);
        assert_eq!(query_region(decommitted).unwrap().State, MEM_RESERVE);
        let earlier_info = query_region(earlier).unwrap();
        assert_eq!((earlier_info.State, earlier_info.Protect), (MEM_COMMIT, PAGE_READONLY));
        assert_eq!(query_region(gap).unwrap().State, MEM_RESERVE);
        assert!(physical.placeholders.exact(gap, PAGE));
        assert!(!physical.private_commits.contains_key(&gap));

        // Clean retry with real view commit succeeds.
        assert_eq!(
            commit_ranges_with(
                &mut physical,
                &[gap..gap + PAGE],
                &private_spans,
                &[(view..view + PAGE, slice)],
                PAGE_READWRITE,
                commit_private,
                commit,
            ),
            Ok(())
        );
        assert_eq!(query_region(decommitted).unwrap().State, MEM_COMMIT);
        assert_eq!(query_region(earlier).unwrap().Protect, PAGE_READWRITE);
        assert_eq!(query_region(gap).unwrap().State, MEM_COMMIT);
        assert_eq!(query_region(view).unwrap().State, MEM_COMMIT);
        placeholders_there(base);
    }

    /// What `Placeholders::starts` and `ends` say of the placeholders known.
    #[test]
    fn placeholders_known_to_start_and_end() {
        let mut known = Placeholders::default();
        known.one(4 * PAGE, 2 * PAGE);
        assert!(known.starts(4 * PAGE) && known.ends(6 * PAGE));
        assert!(!known.starts(5 * PAGE) && !known.starts(6 * PAGE));
        assert!(!known.ends(4 * PAGE) && !known.ends(5 * PAGE) && !known.ends(7 * PAGE));
        known.one(6 * PAGE, PAGE);
        assert!(known.starts(6 * PAGE) && known.ends(6 * PAGE) && known.ends(7 * PAGE));
    }

    fn page_state(at: usize) -> (u32, u32) {
        // SAFETY: plain VirtualQueryEx on our own test reservation.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        let got = unsafe {
            VirtualQueryEx(GetCurrentProcess(), at as *const c_void, &mut info, size_of::<MEMORY_BASIC_INFORMATION>())
        };
        assert_ne!(got, 0);
        (info.State, info.Type)
    }

    /// Second-run failure with a coalesced left neighbour on run 1 and a
    /// lifted right neighbour on run 2 must unwind run 1, restore both live
    /// neighbours (bytes, `physical.views`, and GPU view records), leave no
    /// fresh views behind, and allow a clean retry at the same address.
    #[test]
    fn second_run_failure_restores_lifted_neighbour_unwinds_first_run_and_retries() {
        let _guard = physical_bytes_guard();
        const LEFT_MARK: u64 = 0x1122_3344_5566_7788;
        const RIGHT_MARK: u64 = 0x99AA_BBCC_DDEE_FF00;
        let (base, _) = placeholders_cut(&[], &[], None);

        // Two distinct sections of 2 pages each so [a[1], b[0]] spans two runs:
        // run 1 (a[1]) abuts left neighbour a[0], run 2 (b[0]) abuts right neighbour b[1].
        let (mut ca, mut cb) = (2usize, 2usize);
        let (mut a, mut b) = ([0usize; 2], [0usize; 2]);
        assert_eq!(XMemAllocatePhysicalPages(0, &mut ca, a.as_mut_ptr()), 1);
        assert_eq!(XMemAllocatePhysicalPages(0, &mut cb, b.as_mut_ptr()), 1);

        // Map left neighbour a[0] at `base` (index 0) and write sentinel bytes.
        assert_eq!(XMemMapPhysicalPages(base as *mut c_void, 1, &a[0]) as usize, base);
        // SAFETY: mapped read-write above.
        unsafe { (base as *mut u64).write_volatile(LEFT_MARK) };

        // Map [b[0], b[1]] once so b[0] gets index 0 and b[1] gets index 1,
        // write sentinel bytes to b[1] at `base + 3*PAGE`, then unmap b[0].
        assert_eq!(XMemMapPhysicalPages((base + 2 * PAGE) as *mut c_void, 2, b.as_ptr()) as usize, base + 2 * PAGE);
        // SAFETY: mapped read-write above.
        unsafe { ((base + 3 * PAGE) as *mut u64).write_volatile(RIGHT_MARK) };
        assert_eq!(XMemMapPhysicalPages((base + 2 * PAGE) as *mut c_void, 1, std::ptr::null()) as usize, base + 2 * PAGE);

        let (sec_a, sec_b) = {
            let p = physical();
            let sa = p.placed(a[0]).unwrap().section.0 as usize;
            let sb = p.placed(b[1]).unwrap().section.0 as usize;
            assert_ne!(sa, sb);
            (sa, sb)
        };

        // Inject run 2 combined-map failure (forces page-by-page fallback)
        // followed by a fresh-page commit failure on b[0] before reaching b[1].
        let run2_at = base + 2 * PAGE;
        let fault = test_faults::install(
            Some(Box::new(move |at, len| at == run2_at && len == 2 * PAGE)),
            Some(Box::new(move |at, len| at == run2_at && len == PAGE)),
            None,
        );
        let req = [a[1], b[0]];
        assert!(XMemMapPhysicalPages((base + PAGE) as *mut c_void, 2, req.as_ptr()).is_null());
        let events = test_faults::take_events();
        drop(fault);

        // Both live neighbours are intact at their original addresses and bytes.
        // SAFETY: both neighbours must still be mapped read-write.
        unsafe {
            assert_eq!((base as *const u64).read_volatile(), LEFT_MARK);
            assert_eq!(((base + 3 * PAGE) as *const u64).read_volatile(), RIGHT_MARK);
        }
        // Neither fresh page stayed mapped in the OS or in `physical.views`.
        assert_eq!(page_state(base + PAGE).0, MEM_RESERVE);
        assert_eq!(page_state(base + 2 * PAGE).0, MEM_RESERVE);
        {
            let p = physical();
            let left = p.views.get(&base).expect("left neighbour view restored");
            assert_eq!((left.len, left.slice.section.0 as usize, left.slice.index), (PAGE, sec_a, 0));
            let right = p.views.get(&(base + 3 * PAGE)).expect("right neighbour view restored");
            assert_eq!((right.len, right.slice.section.0 as usize, right.slice.index), (PAGE, sec_b, 1));
            assert!(
                p.views.range(base + PAGE..base + 3 * PAGE).next().is_none(),
                "no fresh views may remain in failed range"
            );
        }
        // GPU side never saw `remapped` on either live neighbour, and received
        // restored `View` records for both.
        let overlaps = |at: usize, len: usize, target: usize| at < target + PAGE && target < at + len;
        assert!(
            !events.iter().any(|e| matches!(*e, test_faults::GpuEvent::Remapped { at, len } if overlaps(at, len, base) || overlaps(at, len, base + 3 * PAGE))),
            "neighbours must not be marked remapped: {events:?}"
        );
        assert_eq!(
            events.iter().rev().find(|e| matches!(**e, test_faults::GpuEvent::View { at, .. } if at == base)),
            Some(&test_faults::GpuEvent::View { at: base, len: PAGE, section: sec_a, offset: 0 })
        );
        assert_eq!(
            events.iter().rev().find(|e| matches!(**e, test_faults::GpuEvent::View { at, .. } if at == base + 3 * PAGE)),
            Some(&test_faults::GpuEvent::View { at: base + 3 * PAGE, len: PAGE, section: sec_b, offset: PAGE as u64 })
        );

        // Retrying the exact same request at the same address succeeds.
        assert_eq!(XMemMapPhysicalPages((base + PAGE) as *mut c_void, 2, req.as_ptr()) as usize, base + PAGE);
        // SAFETY: all four pages are now mapped read-write.
        unsafe {
            assert_eq!((base as *const u64).read_volatile(), LEFT_MARK);
            assert_eq!(((base + 3 * PAGE) as *const u64).read_volatile(), RIGHT_MARK);
            ((base + PAGE) as *mut u64).write_volatile(0xAAAA);
            ((base + 2 * PAGE) as *mut u64).write_volatile(0xBBBB);
            assert_eq!(((base + PAGE) as *const u64).read_volatile(), 0xAAAA);
            assert_eq!(((base + 2 * PAGE) as *const u64).read_volatile(), 0xBBBB);
        }

        XMemMapPhysicalPages(base as *mut c_void, 4, std::ptr::null());
        placeholders_there(base);
        assert_eq!(XMemFreePhysicalPages(2, a.as_ptr()), 1);
        assert_eq!(XMemFreePhysicalPages(2, b.as_ptr()), 1);
    }

    /// A page-by-page fallback that already remapped a lifted left neighbour
    /// and a fresh prefix before failing on a later fresh page must remove the
    /// fresh prefix and restore both lifted neighbours whole.
    #[test]
    fn mid_fallback_failure_with_both_neighbours_lifted_restores_both_and_clears_fresh() {
        let _guard = physical_bytes_guard();
        const LEFT_MARK: u64 = 0x1234_5678_9ABC_DEF0;
        const RIGHT_MARK: u64 = 0x0FED_CBA9_8765_4321;
        let (base, _) = placeholders_cut(&[], &[], None);

        let mut count = 4usize;
        let mut p = [0usize; 4];
        assert_eq!(XMemAllocatePhysicalPages(0, &mut count, p.as_mut_ptr()), 1);
        // Place all 4 pages at consecutive indices 0..4, seed L and R, unmap middle two.
        assert_eq!(XMemMapPhysicalPages(base as *mut c_void, 4, p.as_ptr()) as usize, base);
        // SAFETY: mapped read-write above.
        unsafe {
            (base as *mut u64).write_volatile(LEFT_MARK);
            ((base + 3 * PAGE) as *mut u64).write_volatile(RIGHT_MARK);
        }
        assert_eq!(XMemMapPhysicalPages((base + PAGE) as *mut c_void, 2, std::ptr::null()) as usize, base + PAGE);

        let fail_page = base + 2 * PAGE;
        let fault = test_faults::install(
            Some(Box::new(move |at, len| at == base && len == 4 * PAGE)),
            Some(Box::new(move |at, len| at == fail_page && len == PAGE)),
            None,
        );
        assert!(XMemMapPhysicalPages((base + PAGE) as *mut c_void, 2, &p[1]).is_null());
        let events = test_faults::take_events();
        drop(fault);

        // SAFETY: both neighbours must still be mapped read-write.
        unsafe {
            assert_eq!((base as *const u64).read_volatile(), LEFT_MARK);
            assert_eq!(((base + 3 * PAGE) as *const u64).read_volatile(), RIGHT_MARK);
        }
        assert_eq!(page_state(base + PAGE).0, MEM_RESERVE);
        assert_eq!(page_state(base + 2 * PAGE).0, MEM_RESERVE);
        {
            let phys = physical();
            assert_eq!(phys.views.get(&base).map(|view| (view.len, view.slice.index)), Some((PAGE, 0)));
            assert_eq!(phys.views.get(&(base + 3 * PAGE)).map(|view| (view.len, view.slice.index)), Some((PAGE, 3)));
            assert!(phys.views.range(base + PAGE..base + 3 * PAGE).next().is_none());
        }
        let overlaps = |at: usize, len: usize, target: usize| at < target + PAGE && target < at + len;
        assert!(
            !events.iter().any(|e| matches!(*e, test_faults::GpuEvent::Remapped { at, len } if overlaps(at, len, base) || overlaps(at, len, base + 3 * PAGE))),
            "neighbours must not be marked remapped: {events:?}"
        );

        // Retry succeeds cleanly.
        assert_eq!(XMemMapPhysicalPages((base + PAGE) as *mut c_void, 2, &p[1]) as usize, base + PAGE);
        XMemMapPhysicalPages(base as *mut c_void, 4, std::ptr::null());
        placeholders_there(base);
        assert_eq!(XMemFreePhysicalPages(4, p.as_ptr()), 1);
    }

    /// A failed `UnmapViewOfFile2` in `unmap` or `lift` keeps the live view
    /// owned in `physical.views` and restores its GPU view record instead of
    /// forgetting it.
    #[test]
    fn failed_unmap_preserves_view_ownership_and_gpu_record() {
        let _guard = physical_bytes_guard();
        const MARK: u64 = 0xCAFE_BABE_DEAD_BEEF;
        let (base, _) = placeholders_cut(&[], &[], None);

        let mut count = 2usize;
        let mut p = [0usize; 2];
        assert_eq!(XMemAllocatePhysicalPages(0, &mut count, p.as_mut_ptr()), 1);
        assert_eq!(XMemMapPhysicalPages(base as *mut c_void, 1, &p[0]) as usize, base);
        // SAFETY: mapped read-write above.
        unsafe { (base as *mut u64).write_volatile(MARK) };
        let sec = physical().placed(p[0]).unwrap().section.0 as usize;

        // 1. Direct unmap failure: returns null, keeps ownership and GPU view record.
        let fault = test_faults::install(None, None, Some(Box::new(move |at, _| at == base)));
        assert!(XMemMapPhysicalPages(base as *mut c_void, 1, std::ptr::null()).is_null());
        let events = test_faults::take_events();
        assert_eq!(physical().views.get(&base).map(|view| (view.len, view.slice.index)), Some((PAGE, 0)));
        // SAFETY: OS view is still mapped.
        unsafe { assert_eq!((base as *const u64).read_volatile(), MARK) };
        assert_eq!(
            events.last(),
            Some(&test_faults::GpuEvent::View { at: base, len: PAGE, section: sec, offset: 0 })
        );

        // 2. Lift failure during neighbour coalescing: skips coalescing, keeps
        //    left neighbour owned, and maps p[1] beside it cleanly.
        assert_eq!(XMemMapPhysicalPages((base + PAGE) as *mut c_void, 1, &p[1]) as usize, base + PAGE);
        drop(fault);
        {
            let phys = physical();
            assert_eq!(phys.views.get(&base).map(|view| (view.len, view.slice.index)), Some((PAGE, 0)));
            assert_eq!(phys.views.get(&(base + PAGE)).map(|view| (view.len, view.slice.index)), Some((PAGE, 1)));
        }
        // SAFETY: left neighbour bytes stayed intact.
        unsafe { assert_eq!((base as *const u64).read_volatile(), MARK) };

        // Clearing the fault allows normal unmap and teardown.
        assert_eq!(XMemMapPhysicalPages(base as *mut c_void, 2, std::ptr::null()) as usize, base);
        assert!(physical().views.range(base..base + 2 * PAGE).next().is_none());
        placeholders_there(base);
        assert_eq!(XMemFreePhysicalPages(2, p.as_ptr()), 1);
    }

    /// Partial unmap of a 3-page view retries a transient survivor failure and
    /// otherwise recovers the original 3-page view while propagating failure.
    #[test]
    fn partial_unmap_recovers_on_transient_or_whole_view_survivor_failure() {
        let _guard = physical_bytes_guard();
        const LEFT_MARK: u64 = 0x1010_2020_3030_4040;
        const MID_MARK: u64 = 0x5050_6060_7070_8080;
        const RIGHT_MARK: u64 = 0x9090_A0A0_B0B0_C0C0;
        let (base, _) = placeholders_cut(&[], &[], None);

        let mut count = 3usize;
        let mut p = [0usize; 3];
        assert_eq!(XMemAllocatePhysicalPages(0, &mut count, p.as_mut_ptr()), 1);
        let setup_three = |base: usize, p: &[usize; 3]| {
            assert_eq!(XMemMapPhysicalPages(base as *mut c_void, 3, p.as_ptr()) as usize, base);
            assert_eq!(physical().views.get(&base).map(|view| (view.len, view.slice.index)), Some((3 * PAGE, 0)));
            // SAFETY: 3-page view mapped read-write above.
            unsafe {
                (base as *mut u64).write_volatile(LEFT_MARK);
                ((base + PAGE) as *mut u64).write_volatile(MID_MARK);
                ((base + 2 * PAGE) as *mut u64).write_volatile(RIGHT_MARK);
            }
        };

        // 1. Transient failure on left survivor: retry succeeds, middle page unmapped.
        setup_three(base, &p);
        let sec = physical().placed(p[0]).unwrap().section.0 as usize;
        let mut failed_once = false;
        let fault = test_faults::install(
            Some(Box::new(move |at, len| {
                if at == base && len == PAGE && !failed_once {
                    failed_once = true;
                    return true;
                }
                false
            })),
            None,
            None,
        );
        assert_eq!(XMemMapPhysicalPages((base + PAGE) as *mut c_void, 1, std::ptr::null()) as usize, base + PAGE);
        let events = test_faults::take_events();
        drop(fault);
        // SAFETY: both survivors must be mapped read-write.
        unsafe {
            assert_eq!((base as *const u64).read_volatile(), LEFT_MARK);
            assert_eq!(((base + 2 * PAGE) as *const u64).read_volatile(), RIGHT_MARK);
        }
        assert_eq!(page_state(base + PAGE).0, MEM_RESERVE);
        assert_eq!(physical().views.get(&base).map(|view| (view.len, view.slice.index)), Some((PAGE, 0)));
        assert_eq!(physical().views.get(&(base + 2 * PAGE)).map(|view| (view.len, view.slice.index)), Some((PAGE, 2)));
        assert!(events.contains(&test_faults::GpuEvent::View { at: base, len: PAGE, section: sec, offset: 0 }));
        assert!(events.contains(&test_faults::GpuEvent::View {
            at: base + 2 * PAGE,
            len: PAGE,
            section: sec,
            offset: (2 * PAGE) as u64,
        }));

        // 2. Persistent prefix failure: whole 3-page view recovered, failure propagated.
        assert_eq!(XMemMapPhysicalPages(base as *mut c_void, 3, std::ptr::null()) as usize, base);
        setup_three(base, &p);
        let fault = test_faults::install(Some(Box::new(move |at, len| at == base && len == PAGE)), None, None);
        assert!(XMemMapPhysicalPages((base + PAGE) as *mut c_void, 1, std::ptr::null()).is_null());
        let events = test_faults::take_events();
        drop(fault);
        // SAFETY: original 3-page view recovered read-write.
        unsafe {
            assert_eq!((base as *const u64).read_volatile(), LEFT_MARK);
            assert_eq!(((base + PAGE) as *const u64).read_volatile(), MID_MARK);
            assert_eq!(((base + 2 * PAGE) as *const u64).read_volatile(), RIGHT_MARK);
        }
        assert_eq!(physical().views.get(&base).map(|view| (view.len, view.slice.index)), Some((3 * PAGE, 0)));
        assert_eq!(
            events.last(),
            Some(&test_faults::GpuEvent::View { at: base, len: 3 * PAGE, section: sec, offset: 0 })
        );

        // 3. Persistent suffix failure: prefix lifted and whole 3-page view recovered, failure propagated.
        let right = base + 2 * PAGE;
        let fault = test_faults::install(Some(Box::new(move |at, len| at == right && len == PAGE)), None, None);
        assert!(XMemMapPhysicalPages((base + PAGE) as *mut c_void, 1, std::ptr::null()).is_null());
        let events = test_faults::take_events();
        drop(fault);
        // SAFETY: original 3-page view recovered read-write.
        unsafe {
            assert_eq!((base as *const u64).read_volatile(), LEFT_MARK);
            assert_eq!(((base + PAGE) as *const u64).read_volatile(), MID_MARK);
            assert_eq!(((base + 2 * PAGE) as *const u64).read_volatile(), RIGHT_MARK);
        }
        assert_eq!(physical().views.get(&base).map(|view| (view.len, view.slice.index)), Some((3 * PAGE, 0)));
        assert_eq!(
            events.last(),
            Some(&test_faults::GpuEvent::View { at: base, len: 3 * PAGE, section: sec, offset: 0 })
        );

        assert_eq!(XMemMapPhysicalPages(base as *mut c_void, 3, std::ptr::null()) as usize, base);
        placeholders_there(base);
        assert_eq!(XMemFreePhysicalPages(3, p.as_ptr()), 1);
    }

    /// When both survivor restoration and whole-view recovery keep failing on
    /// either side of a partial unmap, `XMemMapPhysicalPages` returns null,
    /// keeps the healthy opposite survivor mapped with its sentinel bytes, and
    /// leaves GPU view records consistent with what remains mapped.
    #[test]
    fn partial_unmap_propagates_failure_and_keeps_gpu_views_consistent_when_restoration_keeps_failing() {
        let _guard = physical_bytes_guard();
        const LEFT_MARK: u64 = 0xAA11_BB22_CC33_DD44;
        const MID_MARK: u64 = 0x5566_7788_99AA_BBCC;
        const RIGHT_MARK: u64 = 0xEE55_FF66_1177_2288;
        let (base, _) = placeholders_cut(&[], &[], None);

        let mut count = 3usize;
        let mut p = [0usize; 3];
        assert_eq!(XMemAllocatePhysicalPages(0, &mut count, p.as_mut_ptr()), 1);
        let setup_three = |base: usize, p: &[usize; 3]| {
            assert_eq!(XMemMapPhysicalPages(base as *mut c_void, 3, p.as_ptr()) as usize, base);
            assert_eq!(physical().views.get(&base).map(|view| (view.len, view.slice.index)), Some((3 * PAGE, 0)));
            // SAFETY: 3-page view mapped read-write above.
            unsafe {
                (base as *mut u64).write_volatile(LEFT_MARK);
                ((base + PAGE) as *mut u64).write_volatile(MID_MARK);
                ((base + 2 * PAGE) as *mut u64).write_volatile(RIGHT_MARK);
            }
        };
        let last_event_for = |events: &[test_faults::GpuEvent], page: usize| -> Option<test_faults::GpuEvent> {
            events
                .iter()
                .rev()
                .copied()
                .find(|e| match *e {
                    test_faults::GpuEvent::View { at, len, .. }
                    | test_faults::GpuEvent::ViewAgain { at, len }
                    | test_faults::GpuEvent::Remapped { at, len } => at <= page && page < at + len,
                })
        };

        // 1. Prefix and whole-view recovery both keep failing: returns null,
        //    right survivor preserved, GPU view records drop missing left/middle.
        setup_three(base, &p);
        let sec = physical().placed(p[0]).unwrap().section.0 as usize;
        let fault = test_faults::install(
            Some(Box::new(move |at, len| at == base && (len == PAGE || len == 3 * PAGE))),
            None,
            None,
        );
        assert!(XMemMapPhysicalPages((base + PAGE) as *mut c_void, 1, std::ptr::null()).is_null());
        let events = test_faults::take_events();
        drop(fault);

        assert_eq!(page_state(base).0, MEM_RESERVE);
        assert_eq!(page_state(base + PAGE).0, MEM_RESERVE);
        // SAFETY: right survivor must still be mapped read-write.
        unsafe { assert_eq!(((base + 2 * PAGE) as *const u64).read_volatile(), RIGHT_MARK) };
        {
            let phys = physical();
            assert!(phys.views.get(&base).is_none());
            assert!(phys.views.get(&(base + PAGE)).is_none());
            assert_eq!(phys.views.get(&(base + 2 * PAGE)).map(|view| (view.len, view.slice.index)), Some((PAGE, 2)));
        }
        assert!(matches!(last_event_for(&events, base), Some(test_faults::GpuEvent::ViewAgain { .. })));
        assert_eq!(
            last_event_for(&events, base + 2 * PAGE),
            Some(test_faults::GpuEvent::View {
                at: base + 2 * PAGE,
                len: PAGE,
                section: sec,
                offset: (2 * PAGE) as u64,
            })
        );

        // 2. Suffix and whole-view recovery both keep failing: returns null,
        //    left survivor restored, GPU view records drop missing middle/right.
        assert_eq!(XMemMapPhysicalPages(base as *mut c_void, 3, std::ptr::null()) as usize, base);
        setup_three(base, &p);
        let right = base + 2 * PAGE;
        let fault = test_faults::install(
            Some(Box::new(move |at, len| (at == right && len == PAGE) || (at == base && len == 3 * PAGE))),
            None,
            None,
        );
        assert!(XMemMapPhysicalPages((base + PAGE) as *mut c_void, 1, std::ptr::null()).is_null());
        let events = test_faults::take_events();
        drop(fault);

        // SAFETY: left survivor must still be mapped read-write.
        unsafe { assert_eq!((base as *const u64).read_volatile(), LEFT_MARK) };
        assert_eq!(page_state(base + PAGE).0, MEM_RESERVE);
        assert_eq!(page_state(base + 2 * PAGE).0, MEM_RESERVE);
        {
            let phys = physical();
            assert_eq!(phys.views.get(&base).map(|view| (view.len, view.slice.index)), Some((PAGE, 0)));
            assert!(phys.views.get(&(base + PAGE)).is_none());
            assert!(phys.views.get(&(base + 2 * PAGE)).is_none());
        }
        assert_eq!(
            last_event_for(&events, base),
            Some(test_faults::GpuEvent::View { at: base, len: PAGE, section: sec, offset: 0 })
        );
        assert!(matches!(
            last_event_for(&events, base + 2 * PAGE),
            Some(test_faults::GpuEvent::ViewAgain { .. })
        ));

        assert_eq!(XMemMapPhysicalPages(base as *mut c_void, 3, std::ptr::null()) as usize, base);
        placeholders_there(base);
        assert_eq!(XMemFreePhysicalPages(3, p.as_ptr()), 1);
    }

    #[test]
    fn commit_limit_warnings_rate_limit_to_powers_of_two() {
        let counter = std::sync::atomic::AtomicU64::new(0);
        let mut said = Vec::new();
        for _ in 0..1000 {
            let (count, say) = commit_limit_hit(&counter);
            if say {
                said.push(count);
            }
        }
        assert_eq!(said, vec![1, 2, 4, 8, 16, 32, 64, 128, 256, 512]);
    }

    #[test]
    fn section_mode_uses_reserve_lazy_for_large_native_sections_and_preserves_small_and_wine() {
        // Native Windows, non-alias: small stays SEC_COMMIT upfront; >= 64 MiB uses SEC_RESERVE lazily.
        assert_eq!(section_mode(PAGE, false, false), SectionMode::CommitUpfront);
        assert_eq!(section_mode(MIB, false, false), SectionMode::CommitUpfront);
        assert_eq!(
            section_mode(LAZY_SECTION_MIN_BYTES - PAGE, false, false),
            SectionMode::CommitUpfront
        );
        assert_eq!(section_mode(LAZY_SECTION_MIN_BYTES, false, false), SectionMode::ReserveLazy);
        assert_eq!(
            section_mode(LAZY_SECTION_MIN_BYTES + PAGE, false, false),
            SectionMode::ReserveLazy
        );
        assert_eq!(section_mode(6 * 1024 * MIB, false, false), SectionMode::ReserveLazy);

        // Wine, non-alias: keeps SEC_RESERVE + commit_whole for every size.
        for size in [PAGE, LAZY_SECTION_MIN_BYTES - PAGE, LAZY_SECTION_MIN_BYTES, 6 * 1024 * MIB] {
            assert_eq!(section_mode(size, false, true), SectionMode::ReserveThenCommitWhole);
        }

        // Alias pool: always SEC_RESERVE without commit_whole on both native Windows and Wine.
        for on_wine in [false, true] {
            for size in [PAGE, LAZY_SECTION_MIN_BYTES] {
                assert_eq!(section_mode(size, true, on_wine), SectionMode::ReserveLazy);
            }
        }
    }

    fn release_placeholder_span(base: usize, len: usize) {
        let mut at = base;
        while at < base + len {
            let info = query_region(at).expect("placeholder span region");
            assert_eq!(info.AllocationBase as usize, at);
            assert_ne!(title_virtual_free(at as *mut c_void, 0, MEM_RELEASE), 0);
            at += info.RegionSize;
        }
    }

    #[test]
    fn failed_lazy_commit_and_rollback_keep_the_view_hidden_until_retry() {
        if larp_core::wine::on_wine() {
            return; // Wine commits the section whole.
        }
        let _guard = physical_bytes_guard();
        let mut count = LAZY_SECTION_MIN_BYTES / PAGE;
        let mut pages = vec![0; count];
        assert_eq!(XMemAllocatePhysicalPages(0, &mut count, pages.as_mut_ptr()), 1);
        let address = reserve_pages(5);
        let base = address as usize;
        let middle = (base + PAGE) as *mut c_void;
        // Commit page 1 first so the next mapping must commit two separate runs.
        assert_eq!(XMemMapPhysicalPages(middle, 1, &pages[1]), middle);
        assert_eq!(XMemMapPhysicalPages(middle, 1, std::ptr::null()), middle);
        let section = physical().placed(pages[1]).expect("placed middle page").section;
        let fault = test_faults::install(
            None,
            Some(Box::new(move |at, len| at == base + 2 * PAGE && len == 2 * PAGE)),
            Some(Box::new(move |at, len| at == base && len == 4 * PAGE)),
        );
        assert!(XMemMapPhysicalPages(address, 4, pages.as_ptr()).is_null());
        assert_eq!(page_state(base), (MEM_COMMIT, MEM_MAPPED));
        assert_eq!(page_state(base + 2 * PAGE), (MEM_RESERVE, MEM_MAPPED));
        assert_eq!(section.1[0].load(Ordering::Relaxed), 0b0011);
        assert!(physical().views.contains_key(&base));
        assert!(!shown_already(&physical(), base, &pages[..4]));
        assert!(!shown_already(&physical(), base + 2 * PAGE, &pages[2..3]));
        // Another failed unmap must not restore a GPU record that never existed.
        assert!(XMemMapPhysicalPages(address, 4, std::ptr::null()).is_null());
        assert!(test_faults::take_events().is_empty());
        // A new neighbour must not lift or republish the incomplete view.
        let next = (base + 4 * PAGE) as *mut c_void;
        assert_eq!(XMemMapPhysicalPages(next, 1, &pages[4]), next);
        let events = test_faults::take_events();
        assert_eq!(events, [
            test_faults::GpuEvent::Remapped { at: base + 4 * PAGE, len: PAGE },
            test_faults::GpuEvent::View {
                at: base + 4 * PAGE, len: PAGE, section: section.0 as usize, offset: (4 * PAGE) as u64,
            },
        ]);
        assert_eq!(XMemMapPhysicalPages(next, 1, std::ptr::null()), next);
        drop(fault);

        // Only the missing tail may need a host commit on retry.
        let runs = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
        let observed = runs.clone();
        let _retry = test_faults::install(
            None,
            Some(Box::new(move |at, len| {
                if len != 4 * PAGE {
                    observed.borrow_mut().push((at, len));
                }
                false
            })),
            None,
        );
        assert_eq!(XMemMapPhysicalPages(address, 4, pages.as_ptr()), address);
        assert_eq!(*runs.borrow(), [(base + 2 * PAGE, 2 * PAGE)]);
        for i in 0..4 {
            assert_eq!(page_state(base + i * PAGE), (MEM_COMMIT, MEM_MAPPED));
        }
        assert!(shown_already(&physical(), base, &pages[..4]));
        assert_eq!(test_faults::take_events(), [
            test_faults::GpuEvent::Remapped { at: base, len: 4 * PAGE },
            test_faults::GpuEvent::View { at: base, len: 4 * PAGE, section: section.0 as usize, offset: 0 },
        ]);
        assert_eq!(XMemMapPhysicalPages(address, 4, pages.as_ptr()), address);
        assert!(test_faults::take_events().is_empty());
        assert_eq!(XMemMapPhysicalPages(address, 4, std::ptr::null()), address);
        release_placeholder_span(base, 5 * PAGE);
        assert_eq!(XMemFreePhysicalPages(count, pages.as_ptr()), 1);
    }

    #[test]
    fn failed_fresh_commit_keeps_live_left_and_right_neighbors_published() {
        if larp_core::wine::on_wine() {
            return; // Wine commits the section whole.
        }
        const LEFT_MARK: u64 = 0x1122_3344_5566_7788;
        const RIGHT_MARK: u64 = 0x8877_6655_4433_2211;
        let _guard = physical_bytes_guard();
        let mut count = LAZY_SECTION_MIN_BYTES / PAGE;
        let mut pages = vec![0; count];
        assert_eq!(XMemAllocatePhysicalPages(0, &mut count, pages.as_mut_ptr()), 1);
        let address = reserve_pages(5);
        let base = address as usize;
        let fresh = base + PAGE;
        let right = base + 4 * PAGE;

        // Keep both neighbours live while the three-page middle range stays uncommitted.
        assert_eq!(XMemMapPhysicalPages(address, 1, &pages[0]), address);
        assert_eq!(XMemMapPhysicalPages(right as *mut c_void, 1, &pages[4]) as usize, right);
        // SAFETY: both neighbours are mapped read-write above.
        unsafe {
            (base as *mut u64).write_volatile(LEFT_MARK);
            (right as *mut u64).write_volatile(RIGHT_MARK);
        }
        let section_ptr = {
            let physical = physical();
            let left = physical.placed(pages[0]).expect("placed left page");
            let right_slice = physical.placed(pages[4]).expect("placed right page");
            assert!(Arc::ptr_eq(&left.section, &right_slice.section));
            assert_eq!((left.index, right_slice.index), (0, 4));
            Arc::as_ptr(&left.section) as usize
        };

        let _ = test_faults::take_events();
        let fail_unmap_active = std::rc::Rc::new(std::cell::Cell::new(true));
        let fail_unmap_flag = fail_unmap_active.clone();
        let fault = test_faults::install(
            None,
            Some(Box::new(move |at, len| at == fresh && len == 3 * PAGE)),
            Some(Box::new(move |at, len| {
                fail_unmap_flag.get()
                    && ((at == fresh && len == 3 * PAGE) || (at == base && len == 5 * PAGE))
            })),
        );

        assert!(XMemMapPhysicalPages(fresh as *mut c_void, 3, &pages[1]).is_null());
        {
            let physical = physical();
            assert_eq!(
                physical.views.get(&base).map(|view| (view.ready, view.len, view.slice.index)),
                Some((true, PAGE, 0))
            );
            assert_eq!(
                physical.views.get(&fresh).map(|view| (view.ready, view.len, view.slice.index)),
                Some((false, 3 * PAGE, 1))
            );
            assert_eq!(
                physical.views.get(&right).map(|view| (view.ready, view.len, view.slice.index)),
                Some((true, PAGE, 4))
            );
            assert!(shown_already(&physical, base, &pages[..1]));
            assert!(!shown_already(&physical, fresh, &pages[1..2]));
            assert!(shown_already(&physical, right, &pages[4..5]));
        }
        for k in 0..3 {
            assert_eq!(page_state(fresh + k * PAGE), (MEM_RESERVE, MEM_MAPPED));
        }
        // SAFETY: both neighbours remain mapped read-write with their original bytes.
        unsafe {
            assert_eq!((base as *const u64).read_volatile(), LEFT_MARK);
            assert_eq!((right as *const u64).read_volatile(), RIGHT_MARK);
        }
        let mut mapped = Vec::new();
        assert!(mapped_pages(base, base + 5 * PAGE, &mut mapped));
        assert_eq!(mapped, vec![(base, [section_ptr, 0]), (right, [section_ptr, 4])]);
        // Neither neighbour may be marked ViewAgain or Remapped on the failed fresh commit.
        assert!(test_faults::take_events().is_empty());

        // Partial cleanup while rollback unmap still fails keeps fresh hidden and neighbours live.
        assert!(XMemMapPhysicalPages((fresh + PAGE) as *mut c_void, 1, std::ptr::null()).is_null());
        assert!(test_faults::take_events().is_empty());
        mapped.clear();
        assert!(mapped_pages(base, base + 5 * PAGE, &mut mapped));
        assert_eq!(mapped, vec![(base, [section_ptr, 0]), (right, [section_ptr, 4])]);

        // Partial cleanup once unmap succeeds must return the unready span to placeholders
        // without resurrecting or publishing its edge pages.
        fail_unmap_active.set(false);
        assert_eq!(
            XMemMapPhysicalPages((fresh + PAGE) as *mut c_void, 1, std::ptr::null()) as usize,
            fresh + PAGE
        );
        assert!(test_faults::take_events().is_empty());
        {
            let physical = physical();
            assert!(physical.views.get(&base).is_some_and(|view| view.ready));
            assert!(physical.views.range(fresh..right).next().is_none());
            assert!(physical.views.get(&right).is_some_and(|view| view.ready));
        }
        for k in 0..3 {
            assert_eq!(page_state(fresh + k * PAGE), (MEM_RESERVE, MEM_PRIVATE));
        }
        mapped.clear();
        assert!(mapped_pages(base, base + 5 * PAGE, &mut mapped));
        assert_eq!(mapped, vec![(base, [section_ptr, 0]), (right, [section_ptr, 4])]);
        // SAFETY: both neighbours remain mapped read-write.
        unsafe {
            assert_eq!((base as *const u64).read_volatile(), LEFT_MARK);
            assert_eq!((right as *const u64).read_volatile(), RIGHT_MARK);
        }
        drop(fault);

        // Retry succeeds, coalesces all five pages, and preserves neighbour bytes.
        assert_eq!(XMemMapPhysicalPages(fresh as *mut c_void, 3, &pages[1]) as usize, fresh);
        // SAFETY: all five pages are mapped read-write.
        unsafe {
            assert_eq!((base as *const u64).read_volatile(), LEFT_MARK);
            assert_eq!((right as *const u64).read_volatile(), RIGHT_MARK);
        }
        mapped.clear();
        assert!(mapped_pages(base, base + 5 * PAGE, &mut mapped));
        assert_eq!(mapped.len(), 5);
        assert_eq!(XMemMapPhysicalPages(address, 5, std::ptr::null()), address);
        release_placeholder_span(base, 5 * PAGE);
        assert_eq!(XMemFreePhysicalPages(count, pages.as_ptr()), 1);
    }

    #[test]
    fn pre_mapped_combined_map_failure_restores_lifted_views_and_neighbors() {
        if larp_core::wine::on_wine() {
            return; // Wine commits the section whole.
        }
        const LEFT_MARK: u64 = 0xABCD_1111_2222_3333;
        const RIGHT_MARK: u64 = 0xDCBA_4444_5555_6666;
        let _guard = physical_bytes_guard();
        let setup_five = || {
            let mut count = LAZY_SECTION_MIN_BYTES / PAGE;
            let mut pages = vec![0; count];
            assert_eq!(XMemAllocatePhysicalPages(0, &mut count, pages.as_mut_ptr()), 1);
            let address = reserve_pages(5);
            let base = address as usize;
            let fresh = base + PAGE;
            let right = base + 4 * PAGE;
            assert_eq!(XMemMapPhysicalPages(address, 1, &pages[0]), address);
            assert_eq!(XMemMapPhysicalPages(right as *mut c_void, 1, &pages[4]) as usize, right);
            // SAFETY: both neighbours are mapped read-write above.
            unsafe {
                (base as *mut u64).write_volatile(LEFT_MARK);
                (right as *mut u64).write_volatile(RIGHT_MARK);
            }
            let section_ptr = {
                let physical = physical();
                let left = physical.placed(pages[0]).expect("placed left page");
                Arc::as_ptr(&left.section) as usize
            };
            (pages, address, base, fresh, right, section_ptr)
        };
        let teardown_five = |pages: Vec<usize>, address: *mut c_void, base: usize| {
            assert_eq!(XMemMapPhysicalPages(address, 5, std::ptr::null()), address);
            release_placeholder_span(base, 5 * PAGE);
            assert_eq!(XMemFreePhysicalPages(pages.len(), pages.as_ptr()), 1);
        };
        let overlaps = |at: usize, len: usize, target: usize| at < target + PAGE && target < at + len;

        // 1. Pre-map succeeds, lift takes fresh + left + right, combined map fails
        //    during page-by-page fallback at `right` (both `replace_placeholder`
        //    attempts) -> rollback restores left, fresh (whole 3-page view), and right.
        let (pages, address, base, fresh, right, _) = setup_five();
        let _ = test_faults::take_events();
        let fail_right_remaining = std::rc::Rc::new(std::cell::Cell::new(2u8));
        let fail_right_count = fail_right_remaining.clone();
        let fault = test_faults::install(
            Some(Box::new(move |at, len| {
                if at == base && len == 5 * PAGE {
                    return true;
                }
                if at == right && len == PAGE && fail_right_count.get() > 0 {
                    fail_right_count.set(fail_right_count.get() - 1);
                    return true;
                }
                false
            })),
            None,
            None,
        );
        assert_eq!(XMemMapPhysicalPages(fresh as *mut c_void, 3, &pages[1]) as usize, fresh);
        let events = test_faults::take_events();
        drop(fault);
        {
            let physical = physical();
            assert_eq!(physical.views.get(&base).map(|v| (v.ready, v.len, v.slice.index)), Some((true, PAGE, 0)));
            assert_eq!(physical.views.get(&fresh).map(|v| (v.ready, v.len, v.slice.index)), Some((true, 3 * PAGE, 1)));
            assert_eq!(physical.views.get(&right).map(|v| (v.ready, v.len, v.slice.index)), Some((true, PAGE, 4)));
        }
        let mut mapped = Vec::new();
        assert!(mapped_pages(base, base + 5 * PAGE, &mut mapped));
        assert_eq!(mapped.len(), 5);
        // SAFETY: both neighbours remain mapped read-write.
        unsafe {
            assert_eq!((base as *const u64).read_volatile(), LEFT_MARK);
            assert_eq!((right as *const u64).read_volatile(), RIGHT_MARK);
        }
        assert!(
            !events.iter().any(|e| matches!(*e, test_faults::GpuEvent::Remapped { at, len }
                if overlaps(at, len, base) || overlaps(at, len, right))),
            "neighbours must not be marked remapped: {events:?}"
        );
        assert_eq!(
            events.iter().filter(|e| matches!(**e, test_faults::GpuEvent::Remapped { at, len } if at == fresh && len == 3 * PAGE)).count(),
            1
        );
        teardown_five(pages, address, base);

        // 2. Pre-map itself falls back to page-by-page mapping -> leaves neighbours
        //    untouched and keeps all three fresh 1-page views published.
        let (pages, address, base, fresh, right, _) = setup_five();
        let _ = test_faults::take_events();
        let fault = test_faults::install(
            Some(Box::new(move |at, len| at == fresh && len == 3 * PAGE)),
            None,
            None,
        );
        assert_eq!(XMemMapPhysicalPages(fresh as *mut c_void, 3, &pages[1]) as usize, fresh);
        let events = test_faults::take_events();
        drop(fault);
        {
            let physical = physical();
            assert_eq!(physical.views.get(&base).map(|v| (v.ready, v.len)), Some((true, PAGE)));
            for k in 0..3 {
                assert_eq!(physical.views.get(&(fresh + k * PAGE)).map(|v| (v.ready, v.len)), Some((true, PAGE)));
            }
            assert_eq!(physical.views.get(&right).map(|v| (v.ready, v.len)), Some((true, PAGE)));
        }
        assert!(
            !events.iter().any(|e| matches!(*e, test_faults::GpuEvent::ViewAgain { at, len } | test_faults::GpuEvent::Remapped { at, len }
                if overlaps(at, len, base) || overlaps(at, len, right))),
            "neighbours must stay untouched when pre-map falls back: {events:?}"
        );
        teardown_five(pages, address, base);

        // 3. Pre-map succeeds and lifts all three, combined map and fresh restoration
        //    both fail (including `fresh[2]` in fallback) -> returns null, restores
        //    left and right intact, and leaves no fresh view published.
        let (pages, address, base, fresh, right, section_ptr) = setup_five();
        let _ = test_faults::take_events();
        let fail_fresh_mid = fresh + 2 * PAGE;
        let mut allow_pre_map_fresh = true;
        let fault = test_faults::install(
            Some(Box::new(move |at, len| {
                if at == fresh && len == 3 * PAGE {
                    let allow = allow_pre_map_fresh;
                    allow_pre_map_fresh = false;
                    return !allow;
                }
                (at == base && len == 5 * PAGE) || (at == fail_fresh_mid && len == PAGE)
            })),
            None,
            None,
        );
        assert!(XMemMapPhysicalPages(fresh as *mut c_void, 3, &pages[1]).is_null());
        let events = test_faults::take_events();
        drop(fault);
        {
            let physical = physical();
            assert_eq!(physical.views.get(&base).map(|v| (v.ready, v.len, v.slice.index)), Some((true, PAGE, 0)));
            assert!(physical.views.range(fresh..right).next().is_none());
            assert_eq!(physical.views.get(&right).map(|v| (v.ready, v.len, v.slice.index)), Some((true, PAGE, 4)));
        }
        mapped.clear();
        assert!(mapped_pages(base, base + 5 * PAGE, &mut mapped));
        assert_eq!(mapped, vec![(base, [section_ptr, 0]), (right, [section_ptr, 4])]);
        // SAFETY: both neighbours remain mapped read-write.
        unsafe {
            assert_eq!((base as *const u64).read_volatile(), LEFT_MARK);
            assert_eq!((right as *const u64).read_volatile(), RIGHT_MARK);
        }
        assert!(
            !events.iter().any(|e| matches!(*e, test_faults::GpuEvent::Remapped { at, len }
                if overlaps(at, len, base) || overlaps(at, len, right))),
            "neighbours must not be marked remapped: {events:?}"
        );
        teardown_five(pages, address, base);
    }

    /// On native Windows, large (`>= 64 MiB`) physical-page sections use
    /// `SEC_RESERVE` and commit only mapped pages lazily (leaving unmapped
    /// pages `MEM_RESERVE`), while small (`< 64 MiB`) sections keep upfront
    /// `SEC_COMMIT`. Contiguous multi-page maps, `map_joined` growth, aliases,
    /// and unmap/remap cycles all remain committed and preserve data.
    #[test]
    fn large_section_commits_lazily_on_map_while_unmapped_pages_stay_reserved_and_small_stays_upfront() {
        let _guard = physical_bytes_guard();
        let before_bytes = PHYSICAL_BYTES.load(Ordering::Relaxed);

        // Control: small section (< 64 MiB) commits whole upfront.
        let small_base = reserve_pages(4) as usize;
        let mut small_count = 4usize;
        let mut small_pages = [0usize; 4];
        assert_eq!(XMemAllocatePhysicalPages(0, &mut small_count, small_pages.as_mut_ptr()), 1);
        assert_eq!(XMemMapPhysicalPages(small_base as *mut c_void, 1, &small_pages[0]) as usize, small_base);
        let small_section = physical().placed(small_pages[0]).expect("placed small page").section;
        assert_eq!(small_section.1[0].load(Ordering::Acquire), u64::MAX);
        // SAFETY: temporary whole-section probe view of our own section handle.
        unsafe {
            let probe = MapViewOfFile3(
                small_section.0,
                GetCurrentProcess(),
                std::ptr::null(),
                0,
                4 * PAGE,
                0,
                PAGE_READWRITE,
                std::ptr::null_mut(),
                0,
            );
            assert!(!probe.Value.is_null());
            let info = query_region(probe.Value as usize + 2 * PAGE).expect("small unmapped page query");
            assert_eq!((info.State, info.Type), (MEM_COMMIT, MEM_MAPPED));
            assert_ne!(UnmapViewOfFile2(GetCurrentProcess(), probe, 0), 0);
        }
        drop(small_section);
        assert_eq!(XMemMapPhysicalPages(small_base as *mut c_void, 4, std::ptr::null()) as usize, small_base);
        release_placeholder_span(small_base, 4 * PAGE);
        assert_eq!(XMemFreePhysicalPages(small_pages.len(), small_pages.as_ptr()), 1);

        // Large section (== 64 MiB): SEC_RESERVE + lazy commit on map on native Windows.
        const LARGE_PAGES: usize = LAZY_SECTION_MIN_BYTES / PAGE;
        let mut large_count = LARGE_PAGES;
        let mut large_pages = vec![0usize; LARGE_PAGES];
        assert_eq!(XMemAllocatePhysicalPages(0, &mut large_count, large_pages.as_mut_ptr()), 1);
        assert_eq!(large_count, LARGE_PAGES);

        let base = reserve_pages(16) as usize;
        // Contiguous 8-page map commits cleanly in one run.
        assert_eq!(XMemMapPhysicalPages(base as *mut c_void, 8, large_pages.as_ptr()) as usize, base);
        let mapped_info = query_region(base).expect("mapped 8-page view query");
        assert_eq!((mapped_info.State, mapped_info.Protect, mapped_info.RegionSize), (MEM_COMMIT, PAGE_READWRITE, 8 * PAGE));

        const MARK_0: u64 = 0x1122_3344_5566_7788;
        const MARK_7: u64 = 0x8877_6655_4433_2211;
        const MARK_8: u64 = 0xCAFE_BABE_1234_5678;
        // SAFETY: pages 0..8 were mapped read-write above.
        unsafe {
            (base as *mut u64).write_volatile(MARK_0);
            ((base + 7 * PAGE) as *mut u64).write_volatile(MARK_7);
        }

        // Grow view via `map_joined` with a 9th contiguous page.
        assert_eq!(
            XMemMapPhysicalPages((base + 8 * PAGE) as *mut c_void, 1, &large_pages[8]) as usize,
            base + 8 * PAGE
        );
        let grown_info = query_region(base).expect("grown 9-page view query");
        assert_eq!((grown_info.State, grown_info.Protect, grown_info.RegionSize), (MEM_COMMIT, PAGE_READWRITE, 9 * PAGE));
        // SAFETY: page 8 was mapped read-write above.
        unsafe {
            ((base + 8 * PAGE) as *mut u64).write_volatile(MARK_8);
            assert_eq!((base as *const u64).read_volatile(), MARK_0);
            assert_eq!(((base + 7 * PAGE) as *const u64).read_volatile(), MARK_7);
            assert_eq!(((base + 8 * PAGE) as *const u64).read_volatile(), MARK_8);
        }

        // Alias of already-committed page 0 stays MEM_COMMIT without re-committing.
        let alias = base + 12 * PAGE;
        assert_eq!(XMemMapPhysicalPages(alias as *mut c_void, 1, &large_pages[0]) as usize, alias);
        let alias_info = query_region(alias).expect("alias view query");
        assert_eq!((alias_info.State, alias_info.Type), (MEM_COMMIT, MEM_MAPPED));
        // SAFETY: alias shows page 0.
        unsafe { assert_eq!((alias as *const u64).read_volatile(), MARK_0) };

        let large_section = physical().placed(large_pages[0]).expect("placed large page").section;
        // Verify bitmap and raw OS state across the full 64 MiB section.
        // SAFETY: temporary whole-section probe view of our own section handle.
        unsafe {
            let probe = MapViewOfFile3(
                large_section.0,
                GetCurrentProcess(),
                std::ptr::null(),
                0,
                LAZY_SECTION_MIN_BYTES,
                0,
                PAGE_READWRITE,
                std::ptr::null_mut(),
                0,
            );
            assert!(!probe.Value.is_null());
            let committed_head = query_region(probe.Value as usize).expect("probe head query");
            let unmapped_tail = query_region(probe.Value as usize + 9 * PAGE).expect("probe tail query");
            if larp_core::wine::on_wine() {
                assert_eq!(committed_head.State, MEM_COMMIT);
                assert_eq!(unmapped_tail.State, MEM_COMMIT);
            } else {
                assert_eq!(large_section.1[0].load(Ordering::Acquire), (1u64 << 9) - 1);
                assert!(large_section.1[1..].iter().all(|w| w.load(Ordering::Acquire) == 0));
                assert_eq!(
                    (committed_head.State, committed_head.Type, committed_head.RegionSize),
                    (MEM_COMMIT, MEM_MAPPED, 9 * PAGE)
                );
                assert_eq!(
                    (unmapped_tail.State, unmapped_tail.Type, unmapped_tail.RegionSize),
                    (MEM_RESERVE, MEM_MAPPED, LAZY_SECTION_MIN_BYTES - 9 * PAGE)
                );
            }
            assert_ne!(UnmapViewOfFile2(GetCurrentProcess(), probe, 0), 0);
        }
        drop(large_section);

        // Unmap and remap page 0 at a new address: section retains its committed bytes.
        assert_eq!(XMemMapPhysicalPages(base as *mut c_void, 16, std::ptr::null()) as usize, base);
        let remapped = base + 14 * PAGE;
        assert_eq!(XMemMapPhysicalPages(remapped as *mut c_void, 1, &large_pages[0]) as usize, remapped);
        let remapped_info = query_region(remapped).expect("remapped view query");
        assert_eq!((remapped_info.State, remapped_info.Type), (MEM_COMMIT, MEM_MAPPED));
        // SAFETY: page 0 is mapped read-write at `remapped`.
        unsafe { assert_eq!((remapped as *const u64).read_volatile(), MARK_0) };

        assert_eq!(XMemMapPhysicalPages(base as *mut c_void, 16, std::ptr::null()) as usize, base);
        release_placeholder_span(base, 16 * PAGE);
        assert_eq!(XMemFreePhysicalPages(large_pages.len(), large_pages.as_ptr()), 1);
        assert_eq!(PHYSICAL_BYTES.load(Ordering::Relaxed), before_bytes);
    }

    #[test]
    fn commit_coalesces_uncommitted_runs_and_skips_already_committed_pages() {
        const TOTAL_PAGES: usize = 130;
        const FAKE_BASE: usize = 0x40_0000_0000;
        let make_section = |pool: bool| {
            // SAFETY: small valid section handle closed when `Section` drops;
            // `commit_with` uses the injected closure and never calls Win32 on it.
            let handle = unsafe {
                CreateFileMappingW(
                    INVALID_HANDLE_VALUE,
                    std::ptr::null(),
                    PAGE_READWRITE | SEC_RESERVE,
                    0,
                    PAGE as u32,
                    std::ptr::null(),
                )
            };
            assert!(!handle.is_null());
            let bitmap: Box<[std::sync::atomic::AtomicU64]> =
                (0..TOTAL_PAGES.div_ceil(64)).map(|_| std::sync::atomic::AtomicU64::new(0)).collect();
            Arc::new(Section(handle, bitmap, TOTAL_PAGES * PAGE, Mutex::default(), pool))
        };

        // 1. Contiguous 70-page span across word boundary commits in a single call.
        let section = make_section(false);
        let mut calls = Vec::new();
        assert!(commit_with(FAKE_BASE, 70 * PAGE, &Slice { section: section.clone(), index: 0 }, |at, len| {
            calls.push((at, len));
            Ok(())
        }));
        assert_eq!(calls, vec![(FAKE_BASE, 70 * PAGE)]);
        assert_eq!(section.1[0].load(Ordering::Acquire), u64::MAX);
        assert_eq!(section.1[1].load(Ordering::Acquire), (1u64 << 6) - 1);
        assert_eq!(section.1[2].load(Ordering::Acquire), 0);

        // 2. Re-committing already-committed range issues zero host calls.
        calls.clear();
        assert!(commit_with(FAKE_BASE, 70 * PAGE, &Slice { section: section.clone(), index: 0 }, |at, len| {
            calls.push((at, len));
            Ok(())
        }));
        assert!(calls.is_empty());

        // 3. Coalesced `map_joined`-style view growth commits only the 2 new pages.
        assert!(commit_with(FAKE_BASE, 72 * PAGE, &Slice { section: section.clone(), index: 0 }, |at, len| {
            calls.push((at, len));
            Ok(())
        }));
        assert_eq!(calls, vec![(FAKE_BASE + 70 * PAGE, 2 * PAGE)]);

        // 4. Disjoint uncommitted runs skip the committed middle and coalesce each run.
        mark_committed(&section.1, 80..85);
        calls.clear();
        assert!(commit_with(FAKE_BASE, 20 * PAGE, &Slice { section: section.clone(), index: 75 }, |at, len| {
            calls.push((at, len));
            Ok(())
        }));
        assert_eq!(calls, vec![(FAKE_BASE, 5 * PAGE), (FAKE_BASE + 10 * PAGE, 10 * PAGE)]);

        // 5. Alias pool sections never commit on map.
        let pool_section = make_section(true);
        calls.clear();
        assert!(commit_with(FAKE_BASE, 10 * PAGE, &Slice { section: pool_section.clone(), index: 0 }, |at, len| {
            calls.push((at, len));
            Ok(())
        }));
        assert!(calls.is_empty());
        assert_eq!(pool_section.1[0].load(Ordering::Acquire), 0);
    }

    #[test]
    fn commit_reports_commitment_limit_telemetry_and_preserves_partial_progress() {
        let _guard = physical_bytes_guard();
        const FAKE_BASE: usize = 0x41_0000_0000;
        // SAFETY: valid section handle closed when `Section` drops.
        let handle = unsafe {
            CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE | SEC_RESERVE,
                0,
                (4 * PAGE) as u32,
                std::ptr::null(),
            )
        };
        assert!(!handle.is_null());
        let section = Arc::new(Section(handle, Box::new([0.into()]), 4 * PAGE, Mutex::default(), false));
        // Pre-commit page 1 so committing 0..4 yields two runs: [0..1) and [2..4).
        mark_committed(&section.1, 1..2);

        let hits_before = PHYS_COMMIT_LIMIT.load(Ordering::Relaxed);
        let mut calls = Vec::new();
        let ok = commit_with(FAKE_BASE, 4 * PAGE, &Slice { section: section.clone(), index: 0 }, |at, len| {
            calls.push((at, len));
            if at == FAKE_BASE {
                Ok(())
            } else {
                Err(ERROR_COMMITMENT_LIMIT)
            }
        });
        // SAFETY: read the calling thread's error immediately after failure.
        let last_err = unsafe { GetLastError() };

        assert!(!ok);
        assert_eq!(last_err, ERROR_COMMITMENT_LIMIT);
        assert_eq!(calls, vec![(FAKE_BASE, PAGE), (FAKE_BASE + 2 * PAGE, 2 * PAGE)]);
        assert_eq!(PHYS_COMMIT_LIMIT.load(Ordering::Relaxed), hits_before + 1);
        let failure = larp_core::commit::last_failure().expect("recorded commit limit failure");
        assert_eq!(failure.subsystem, larp_core::commit::Subsystem::PhysicalPages);
        assert_eq!(failure.at, FAKE_BASE + 2 * PAGE);
        assert_eq!(failure.len, 2 * PAGE);
        assert_eq!(failure.os_error, larp_core::commit::ERROR_COMMITMENT_LIMIT);
        // Page 0 committed before run 2 failed; pages 2..4 remain uncommitted for retry.
        assert_eq!(section.1[0].load(Ordering::Acquire), 0b0011);
    }
}
