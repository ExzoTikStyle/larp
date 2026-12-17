//! The title's alias pool on the host: its resources' host copies share
//! memory where the title has them share physical pages.
//!
//! The title's render targets, the other textures its passes write and its
//! pass-lifetime buffers lie in one reservation, the alias pool, whose
//! address pages show few physical pages: resources whose passes do not
//! overlap are given the same pages.
//! A drive as a Series S had 1,739 MiB of addresses over 360 MiB of pages.
//! A host copy of memory of its own for each resource holds what the
//! addresses come to, not what the pages do: 1,072 MiB for the 530
//! resources used in one run, 1,645 for all 644.
//!
//! Here the pool's resources are placed in one heap, and two of them
//! overlap in it only if the title has them share a physical page. That
//! restriction is what makes the title's own records enough: the title
//! takes a resource into use by a barrier from the undefined layout, with
//! the discard flag or a clear behind it for a texture, and at that barrier
//! puts every resource that shares a page with it back to undefined
//! (`crate::barriers` passes them unchanged), which is what D3D12 asks of
//! resources that share memory. Two resources the title does not have
//! share get no such barriers between them, however far apart their passes
//! are, so they never overlap here. The title's pages cannot be followed
//! page by page: it gives a resource pages that are not next to each
//! other, and a placed resource is one range of its heap. So the layer
//! packs them itself under the restriction, which came to 387 MiB for
//! those 530 resources and 476 for the 644.
//!
//! **The members** are the title's objects at addresses in the pool
//! ([`member`], at `crate::resource` `create_at_address`; [`gone`] at their
//! end). The title places the pool and creates every object of it before
//! any is used, at start-up and again at a frame reset, where it frees the
//! reservation and takes a new one.
//!
//! **The layout** of a reservation is made at the first host copy asked
//! for in it ([`texture`], [`buffer`]): each member's size and alignment
//! from the device, the physical pages under it from `larp_hle`
//! (`crate::regions::pool_pages`), the members packed largest first at the
//! lowest offset where everything they would overlap shares a page with
//! them, and a heap of what that comes to. A host whose heaps hold one kind
//! of resource gets a heap for targets, one for other textures and one for
//! buffers. A member made after the layout, or whose description is not
//! the one laid out, gets memory of its own as before (counted).
//!
//! A placed resource holds its heap (private data), so the heap of a layout
//! the title has replaced goes with the last resource in it. The title
//! normally releases its members before it places the pool again, but a view slot
//! keeps what it shows until something looks at the slot, and the title need
//! not write it again: so a replaced layout is kept here ([`Replaced`]) while
//! a submission has the slots that still show a resource in its heaps made
//! again from their records (`crate::host` `let_replaced_pools_go`), and
//! until nothing is placed in them. A recorded list can keep a host copy
//! long after the title released every member. Give back residency then,
//! after outstanding submissions finish, even if the heap itself lives on.
//!
//! Sharing is for a card that has no room for a host copy each
//! (`crate::cardmem::share_pool`). Where that hangs on what the members
//! come to (`crate::cardmem::share_pool_of`), it is decided for a whole
//! placement at the first host copy asked for in it, so no member of it is
//! made one way and the next another; with room, nothing else here is used.
//!
//! The memory of a texture taken into use holds what the member before it
//! left: `crate::barriers` gives it zeros where the title's shaders may read
//! it unwritten.
//!
//! Lock order: [`STATE`] is taken under a texture's own lock
//! (`crate::resource` `hosted`); a buffer's copy asks for its place with no
//! lock of `crate::shadow`'s held. Under it only the reservations' lock
//! (`crate::regions`) and the card's figures' (`crate::cardmem`) are taken,
//! and `larp_hle`'s table of pages is asked without waiting for it. A place
//! is fixed per member and nothing is reserved by asking: a copy made and
//! let go unused (another thread's was stored first) leaves nothing behind.
//! A submission takes it for its look at the replaced layouts with only its
//! own lock held, and never while it looks at or makes slots.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::{Arc, Mutex, OnceLock};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_FEATURE_D3D12_OPTIONS, D3D12_FEATURE_DATA_D3D12_OPTIONS, D3D12_HEAP_DESC, D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
    D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES, D3D12_HEAP_FLAG_ALLOW_ONLY_RT_DS_TEXTURES, D3D12_HEAP_FLAG_NONE,
    D3D12_HEAP_FLAGS, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_BUFFER,
    D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_HEAP_TIER_2, ID3D12Heap,
    ID3D12Pageable, ID3D12Resource,
};

const PAGE: usize = 64 << 10;

/// A title object at an address of the pool.
struct Member {
    /// The object (several may be made at one address; the last is the
    /// member).
    object: usize,
    /// The end of its title memory.
    end: usize,
    /// Its host copy's description (a buffer's: its bytes on 64 KiB), and
    /// the formats a texture's host copy is made castable to
    /// (`crate::formatviews::casts_for`).
    desc: D3D12_RESOURCE_DESC,
    casts: Box<[u32]>,
}

/// Where a member's host copy lies.
struct Place {
    heap: usize,
    offset: u64,
    desc: D3D12_RESOURCE_DESC,
}

/// A reservation's layout.
struct Layout {
    range: (usize, usize),
    /// Which placement of the pool it is of
    /// (`crate::regions::pool_placements`).
    placement: u64,
    heaps: Vec<ID3D12Heap>,
    places: HashMap<usize, Place>,
}

/// Share the layout's one COM reference with retirement so that [`left`]
/// does not count the retirement itself as a placed resource.
type Heaps = Arc<[ID3D12Heap]>;

/// A layout the title replaced: it placed the pool again, or freed the
/// reservation. Nothing is placed in its heaps any more.
struct Replaced {
    placement: u64,
    /// Held here so that a resource placed in one is known by it
    /// ([`heap_of`]): no other heap has its address meanwhile.
    heaps: Heaps,
    /// The view slots that let go of a resource in them, the looks made
    /// for such slots, and when the next is due (`crate::host::now_ms`).
    slots: usize,
    looks: u64,
    due: u64,
}

/// An old title object can survive both address reuse and the last look
/// for stale slots. Its release, not the slot scan, permits eviction.
struct Waiting {
    heaps: Heaps,
    owners: HashSet<usize>,
}

/// A replaced layout's end here ([`State::ended`], [`State::looked`]).
struct Ended {
    layout: Replaced,
    /// How many resources are still placed in its heaps.
    left: usize,
}

/// The looks made for the slots of a replaced layout, the second this long
/// after the first and each later one that much longer after the one before:
/// the last is 45 seconds after the first.
const LOOKS: u64 = 10;
const LOOK_AGAIN_MS: u64 = 1000;

#[derive(Default)]
struct State {
    /// By address.
    members: BTreeMap<usize, Member>,
    /// Unlike `members`, retain every object at an address until its own
    /// release, with the placement in which it was registered.
    objects: HashMap<usize, (usize, u64)>,
    layouts: Vec<Layout>,
    replaced: Vec<Replaced>,
    waiting: Vec<Waiting>,
    /// Reservations (with their placement) whose members each have memory
    /// of their own: no heap could be made, or the card has room. Not tried
    /// again.
    refused: Vec<(usize, usize, u64)>,
}
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for State {}

impl State {
    /// The layouts of placements before `placement`, and of reservations
    /// not in `live`, are replaced. Return heaps ready for retirement.
    fn replace(&mut self, placement: u64, live: &[(usize, usize)]) -> Vec<Heaps> {
        let mut due = Vec::new();
        for l in self.layouts.extract_if(.., |l| l.placement < placement || !live.contains(&l.range)) {
            let owners: HashSet<_> = self
                .objects
                .iter()
                .filter_map(|(&object, &(address, since))| {
                    (since <= l.placement && l.places.contains_key(&address)).then_some(object)
                })
                .collect();
            let heaps: Heaps = l.heaps.into();
            if owners.is_empty() {
                due.push(heaps.clone());
            } else {
                self.waiting.push(Waiting { heaps: heaps.clone(), owners });
            }
            self.replaced.push(Replaced { placement: l.placement, heaps, slots: 0, looks: 0, due: 0 });
        }
        due
    }

    fn gone(&mut self, object: usize, address: usize) -> Vec<Heaps> {
        if self.members.get(&address).is_some_and(|m| m.object == object) {
            self.members.remove(&address);
        }
        if self.objects.remove(&object).is_none() {
            return Vec::new();
        }
        self.waiting
            .extract_if(.., |w| w.owners.remove(&object) && w.owners.is_empty())
            .map(|w| w.heaps)
            .collect()
    }

    /// Takes the replaced layouts with nothing placed in their heaps
    /// (`left`: how many resources are).
    fn ended(&mut self, left: impl Fn(&Replaced) -> usize) -> Vec<Ended> {
        self.replaced
            .extract_if(.., |r| left(r) == 0)
            .map(|layout| {
                // A member need not have made a host copy. Do not retain
                // empty heaps on its behalf.
                self.waiting.retain(|w| !Arc::ptr_eq(&w.heaps, &layout.heaps));
                Ended { layout, left: 0 }
            })
            .collect()
    }

    /// The slots of replaced layouts were looked for at time `now`, and
    /// `slots` of them let go of resources in a layout's heaps (`None`: that
    /// layout was not looked for). Takes the ones with nothing placed in
    /// their heaps now, and those looked for [`LOOKS`] times.
    fn looked(
        &mut self,
        now: u64,
        slots: impl Fn(&Replaced) -> Option<usize>,
        left: impl Fn(&Replaced) -> usize,
    ) -> Vec<Ended> {
        for r in &mut self.replaced {
            if let Some(slots) = slots(r) {
                r.slots += slots;
                r.looks += 1;
                r.due = now + LOOK_AGAIN_MS * r.looks;
            }
        }
        let mut ended = self.ended(&left);
        ended.extend(self.replaced.extract_if(.., |r| r.looks >= LOOKS).map(|layout| Ended { left: left(&layout), layout }));
        ended
    }

    /// Tells [`replaced_due`] what there is to look at.
    fn publish(&self) {
        OLDEST.store(self.layouts.iter().map(|l| l.placement).min().unwrap_or(u64::MAX), Relaxed);
        DUE.store(self.replaced.iter().map(|r| r.due).min().unwrap_or(u64::MAX), Relaxed);
    }
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

/// The earliest placement a layout stands for, and when the next look for
/// the slots of a replaced one is due (`u64::MAX`: none): what
/// [`replaced_due`] goes by without the lock.
static OLDEST: AtomicU64 = AtomicU64::new(u64::MAX);
static DUE: AtomicU64 = AtomicU64::new(u64::MAX);

fn state() -> std::sync::MutexGuard<'static, Option<State>> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

// Since the start.
const LAID_OUT: usize = 0;
const PLACED_TEXTURES: usize = 1;
const PLACED_BUFFERS: usize = 2;
/// A host copy asked for at a pool address that the layout does not have
/// (made after it), and one whose description is not the one laid out.
const LATE: usize = 3;
const UNLIKE: usize = 4;
/// The pages could not be asked without waiting; a heap was refused; a
/// placement was refused (the caller then makes the copy on its own).
const BUSY: usize = 5;
const NO_HEAP: usize = 6;
const REFUSED: usize = 7;
const EVICTED: usize = 8;
const NOT_EVICTED: usize = 9;
const COUNTS: usize = 10;
static COUNT: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];
/// Of the layout made last: members, the bytes of a host copy each, the
/// heaps' bytes.
static LAST: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// The title made `object`, of host description `desc`, at `[address,
/// end)` (a buffer's: its bytes on 64 KiB): a member, if the address is in
/// the pool.
/// `casts`: the formats a texture's host copy is made castable to.
pub(crate) fn member(object: usize, address: usize, end: usize, desc: D3D12_RESOURCE_DESC, casts: Box<[u32]>) {
    if crate::regions::pool_range_of(address).is_none() {
        return;
    }
    let mut g = state();
    let s = g.get_or_insert_with(State::default);
    s.objects.insert(object, (address, crate::regions::pool_placements()));
    s.members.insert(address, Member { object, end, desc, casts });
}

/// `object` at `address` ended.
pub(crate) fn gone(object: usize, address: usize) {
    let mut g = state();
    let Some(s) = g.as_mut() else { return };
    let due = s.gone(object, address);
    drop(g);
    retire(due);
}

/// Where the host copy of the texture at `address`, of host description
/// `desc`, is placed: the heap and the offset. `None`: it is made with
/// memory of its own.
pub(crate) fn texture(address: usize, desc: &D3D12_RESOURCE_DESC) -> Option<(ID3D12Heap, u64)> {
    let found = place(address, desc);
    if found.is_some() {
        COUNT[PLACED_TEXTURES].fetch_add(1, Relaxed);
    }
    found
}

/// As [`texture`], for the host copy of the buffer at `address` of `size`
/// bytes (on 64 KiB).
pub(crate) fn buffer(address: usize, size: u64) -> Option<(ID3D12Heap, u64)> {
    let found = place(address, &buffer_desc(size));
    if found.is_some() {
        COUNT[PLACED_BUFFERS].fetch_add(1, Relaxed);
    }
    found
}

/// A placement the host refused: the caller made the copy on its own.
pub(crate) fn refused() {
    COUNT[REFUSED].fetch_add(1, Relaxed);
}

/// The private data under which a placed resource holds its heap ([`hold`]).
// {8E0B2F64-6C1D-4E57-9A33-51D0C7A4E2B9}
const KEY: windows::core::GUID = windows::core::GUID::from_u128(0x8e0b2f64_6c1d_4e57_9a33_51d0c7a4e2b9);
const HEAP_PTR_SIZE: u32 = size_of::<*mut std::ffi::c_void>() as u32;

/// Whether host resource `resource` was placed in a pool's heap ([`hold`]):
/// its memory is other members' too, so what it held before the title took
/// it into use again is not what it was left with.
pub(crate) fn pooled(resource: &ID3D12Resource) -> bool {
    pooled_with(
        |size, data| {
            // SAFETY: a plain query on a live object; `data` is either `None`
            // for a size-only probe or points to a `HEAP_PTR_SIZE`-byte slot
            // matching `*size`.
            unsafe { resource.GetPrivateData(&KEY, size, data) }
        },
        |raw| {
            // SAFETY: `heap_of_with` only invokes `release` when `GetPrivateData`
            // succeeded with `size == HEAP_PTR_SIZE` and a non-null interface
            // pointer from `hold`, so the host added a reference that ends here.
            drop(unsafe { <ID3D12Heap as windows::core::Interface>::from_raw(raw) });
        },
    )
}

/// The address of the heap `resource` was made to hold ([`hold`]), if any:
/// to compare with heaps held meanwhile ([`replaced_due`]).
pub(crate) fn heap_of(resource: &ID3D12Resource) -> Option<usize> {
    heap_of_with(
        |size, data| {
            // SAFETY: a plain query on a live object, into a place of the size
            // given for the one pointer `hold` keeps there.
            unsafe { resource.GetPrivateData(&KEY, size, data) }
        },
        |raw| {
            // SAFETY: `heap_of_with` only invokes `release` when `GetPrivateData`
            // succeeded with `size == HEAP_PTR_SIZE` and a non-null interface
            // pointer from `hold`, so the host added a reference that ends here.
            drop(unsafe { <ID3D12Heap as windows::core::Interface>::from_raw(raw) });
        },
    )
}

fn pooled_with(
    mut query: impl FnMut(&mut u32, Option<*mut std::ffi::c_void>) -> windows::core::Result<()>,
    release: impl FnOnce(*mut std::ffi::c_void),
) -> bool {
    let mut size = 0u32;
    let asked = query(&mut size, None);
    match size_probe(&asked, size) {
        SizeProbe::Found => true,
        SizeProbe::Missing => false,
        SizeProbe::RetryBuffered => heap_of_with(query, release).is_some(),
    }
}

fn heap_of_with(
    mut query: impl FnMut(&mut u32, Option<*mut std::ffi::c_void>) -> windows::core::Result<()>,
    release: impl FnOnce(*mut std::ffi::c_void),
) -> Option<usize> {
    let mut raw: *mut std::ffi::c_void = std::ptr::null_mut();
    let mut size = HEAP_PTR_SIZE;
    query(&mut size, Some((&raw mut raw).cast())).ok()?;
    if size != HEAP_PTR_SIZE || raw.is_null() {
        return None;
    }
    release(raw);
    Some(raw as usize)
}

/// The heaps, by address, of the layouts the title has replaced whose slots
/// are to be looked for at time `now` ([`Replaced`]); `None`, at the cost of
/// three loads, while there are none. They stay until [`replaced_looked`]:
/// both are called under the submission lock alone.
pub(crate) fn replaced_due(now: u64) -> Option<Vec<usize>> {
    // A placement of the pool is seen here before anything is placed in it:
    // the old heaps can go before the new ones are made.
    let placement = crate::regions::pool_placements();
    if OLDEST.load(Relaxed) >= placement && DUE.load(Relaxed) > now {
        return None;
    }
    let (due, ended, heaps) = {
        let mut g = state();
        let s = g.as_mut()?;
        let due = s.replace(placement, &crate::regions::pool_ranges());
        let ended = s.ended(left);
        s.publish();
        (due, ended, s.replaced.iter().filter(|r| r.due <= now).flat_map(|r| r.heaps.iter().map(raw)).collect::<Vec<_>>())
    };
    retire(due);
    ended.into_iter().for_each(Ended::say);
    (!heaps.is_empty()).then_some(heaps)
}

/// The slots that showed resources in `heaps` ([`replaced_due`]'s at `now`)
/// were looked for, and as many as `slots` has for each let go of them. A
/// layout's heaps are let go here with the last resource in them, or after
/// [`LOOKS`] looks: what is placed in them then holds them, as before.
pub(crate) fn replaced_looked(now: u64, heaps: &[usize], slots: &[usize]) {
    let of = |r: &Replaced| {
        let theirs = |heap: usize| r.heaps.iter().any(|own| raw(own) == heap);
        heaps.iter().zip(slots).filter(|&(&heap, _)| theirs(heap)).map(|(_, &n)| n).reduce(|a, b| a + b)
    };
    let ended = {
        let mut g = state();
        let Some(s) = g.as_mut() else { return };
        let ended = s.looked(now, of, left);
        s.publish();
        ended
    };
    ended.into_iter().for_each(Ended::say);
}

fn raw(heap: &ID3D12Heap) -> usize {
    windows::core::Interface::as_raw(heap) as usize
}

fn retire(due: Vec<Heaps>) {
    for heaps in due {
        crate::host::retire(Evicted(heaps));
    }
}

/// Dropped after the last submission that could use these heaps. An idle
/// retire can drop inline under a texture lock, and synchronous completion
/// under the submission lock. Only the worker makes the driver call.
struct Evicted(Heaps);

impl Drop for Evicted {
    fn drop(&mut self) {
        if self.0.is_empty() {
            return;
        }
        static WORKER: OnceLock<Option<Arc<crate::work_queue::WorkQueue<Heaps>>>> = OnceLock::new();
        let worker = WORKER.get_or_init(|| {
            crate::work_queue::spawn_pool("larp-pool-evict", 1, None, 0, || {}, |heaps: Heaps| {
                let Some(host) = crate::host::host_if_initialized() else { return };
                if evict(&heaps, |heaps| {
                    let pageables: Vec<_> = heaps.iter().cloned().map(|h| Some(ID3D12Pageable::from(h))).collect();
                    // SAFETY: the host created these heaps, held through the call.
                    // The layout is retired, its title objects are gone and
                    // host::retire has waited out all outstanding submissions.
                    unsafe { host.device.Evict(&pageables) }
                }) {
                    COUNT[EVICTED].fetch_add(1, Relaxed);
                }
            })
        });
        if !worker.as_ref().is_some_and(|q| q.push(self.0.clone())) {
            COUNT[NOT_EVICTED].fetch_add(1, Relaxed);
        }
    }
}

fn evict<T>(heaps: &[T], driver: impl FnOnce(&[T]) -> windows::core::Result<()>) -> bool {
    if heaps.is_empty() {
        return false;
    }
    if let Err(e) = driver(heaps) {
        COUNT[NOT_EVICTED].fetch_add(1, Relaxed);
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| tracing::warn!(error = %e, "alias pool: Evict failed, leaving the heaps to their last resource (said once)"));
        return false;
    }
    true
}

/// How many resources are placed in the heaps of `layout`: each holds its
/// heap once ([`hold`]), beside the reference the layout has. (A heap
/// [`place`] gave for a resource not made yet counts as one too.)
fn left(layout: &Replaced) -> usize {
    layout.heaps.iter().map(|heap| crate::host::references(heap).saturating_sub(1) as usize).sum()
}

impl Ended {
    /// Lets the layout's heaps go and says so: the line that tells whether
    /// view slots were what kept them.
    fn say(self) {
        let Replaced { placement, heaps, slots, looks, .. } = self.layout;
        // SAFETY: plain queries of live heaps.
        let bytes: u64 = heaps.iter().map(|heap| unsafe { heap.GetDesc() }.SizeInBytes).sum();
        drop(heaps);
        tracing::info!(
            "alias pool: the title replaced its placement {placement}, {} MB shared: {slots} view slots let go of what they \
             showed there in {looks} look(s), {} resources are still placed in it: {}",
            bytes >> 20,
            self.left,
            if self.left == 0 { "no resources left" } else { "still held, not looked at again" },
        );
    }
}

/// Outcome of a null-buffer `GetPrivateData` size query in [`pooled`]:
/// runtimes may answer with `S_OK` or `DXGI_ERROR_MORE_DATA` and the pointer
/// size; runtimes that reject a null `pData` with `E_INVALIDARG` or return
/// `DXGI_ERROR_MORE_DATA` without writing a size are retried with a buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SizeProbe {
    /// Entry exists with a pointer-sized payload (`S_OK` or `DXGI_ERROR_MORE_DATA`).
    Found,
    /// No pooled heap entry (`DXGI_ERROR_NOT_FOUND`, zero/mismatched size, or other error).
    Missing,
    /// The runtime rejected the null-buffer probe (`E_INVALIDARG`) or reported
    /// `DXGI_ERROR_MORE_DATA` without writing the required size; confirm with a
    /// pointer-sized buffer via [`heap_of_with`].
    RetryBuffered,
}

fn size_probe(asked: &windows::core::Result<()>, size: u32) -> SizeProbe {
    use windows::Win32::Foundation::E_INVALIDARG;
    use windows::Win32::Graphics::Dxgi::DXGI_ERROR_MORE_DATA;
    match asked {
        Ok(()) if size == HEAP_PTR_SIZE => SizeProbe::Found,
        Ok(()) => SizeProbe::Missing,
        Err(e) if e.code() == DXGI_ERROR_MORE_DATA => {
            if size == HEAP_PTR_SIZE {
                SizeProbe::Found
            } else if size == 0 {
                SizeProbe::RetryBuffered
            } else {
                SizeProbe::Missing
            }
        }
        Err(e) if e.code() == E_INVALIDARG => SizeProbe::RetryBuffered,
        Err(_) => SizeProbe::Missing,
    }
}

#[cfg(test)]
mod held_tests {
    use super::{HEAP_PTR_SIZE, heap_of_with, pooled_with};
    use std::ffi::c_void;
    use windows::Win32::Foundation::E_INVALIDARG;
    use windows::Win32::Graphics::Dxgi::{DXGI_ERROR_MORE_DATA, DXGI_ERROR_NOT_FOUND};

    fn held(asked: &windows::core::Result<()>, size: u32) -> bool {
        matches!(super::size_probe(asked, size), super::SizeProbe::Found)
    }

    /// A size query that found data says so by either answer, with a size; none
    /// found (DXGI_ERROR_NOT_FOUND, or no size) is not held.
    #[test]
    fn found_by_either_answer_with_a_size() {
        assert!(held(&Ok(()), 8));
        assert!(held(&Err(DXGI_ERROR_MORE_DATA.into()), 8));
        assert!(!held(&Ok(()), 0));
        assert!(!held(&Err(DXGI_ERROR_MORE_DATA.into()), 0));
        assert!(!held(&Err(DXGI_ERROR_NOT_FOUND.into()), 0));
        assert!(!held(&Err(DXGI_ERROR_NOT_FOUND.into()), 8));
        assert!(!held(&Err(E_INVALIDARG.into()), 0));
        assert!(!held(&Ok(()), 4));
        assert!(!held(&Err(DXGI_ERROR_MORE_DATA.into()), 16));
    }

    #[test]
    fn pooled_falls_back_to_buffered_query_on_e_invalidarg() {
        let fake_ptr = std::ptr::without_provenance_mut::<c_void>(0x1234_5678);

        // Pooled case: null-buffer probe rejected with E_INVALIDARG, buffered retry succeeds.
        let mut calls = 0usize;
        let mut released = Vec::new();
        let is_pooled = pooled_with(
            |size, data| {
                calls += 1;
                match data {
                    None => Err(E_INVALIDARG.into()),
                    Some(ptr) => {
                        assert!(*size >= HEAP_PTR_SIZE);
                        *size = HEAP_PTR_SIZE;
                        // SAFETY: caller provides a slot of at least `HEAP_PTR_SIZE` bytes matching `*size`.
                        unsafe { ptr.cast::<*mut c_void>().write(fake_ptr) };
                        Ok(())
                    }
                }
            },
            |raw| released.push(raw),
        );
        assert!(is_pooled);
        assert_eq!(calls, 2);
        assert_eq!(released, vec![fake_ptr]);

        // Unpooled case: null-buffer probe rejected with E_INVALIDARG, buffered retry returns NOT_FOUND.
        let mut calls = 0usize;
        let mut released = Vec::new();
        let is_pooled = pooled_with(
            |size, data| {
                calls += 1;
                match data {
                    None => Err(E_INVALIDARG.into()),
                    Some(_) => {
                        *size = 0;
                        Err(DXGI_ERROR_NOT_FOUND.into())
                    }
                }
            },
            |raw| released.push(raw),
        );
        assert!(!is_pooled);
        assert_eq!(calls, 2);
        assert!(released.is_empty());

        // Always-invalid case: E_INVALIDARG on both null and buffered calls.
        let mut calls = 0usize;
        let mut released = Vec::new();
        let is_pooled = pooled_with(
            |_size, _data| {
                calls += 1;
                Err(E_INVALIDARG.into())
            },
            |raw| released.push(raw),
        );
        assert!(!is_pooled);
        assert_eq!(calls, 2);
        assert!(released.is_empty());
    }

    #[test]
    fn pooled_falls_back_when_more_data_omits_required_size() {
        let fake_ptr = std::ptr::without_provenance_mut::<c_void>(0x8765_4321);

        // Pooled case: null-buffer probe returns DXGI_ERROR_MORE_DATA without writing *size.
        let mut calls = 0usize;
        let mut released = Vec::new();
        let is_pooled = pooled_with(
            |size, data| {
                calls += 1;
                match data {
                    None => {
                        *size = 0;
                        Err(DXGI_ERROR_MORE_DATA.into())
                    }
                    Some(ptr) => {
                        assert!(*size >= HEAP_PTR_SIZE);
                        *size = HEAP_PTR_SIZE;
                        // SAFETY: caller provides a slot of at least `HEAP_PTR_SIZE` bytes matching `*size`.
                        unsafe { ptr.cast::<*mut c_void>().write(fake_ptr) };
                        Ok(())
                    }
                }
            },
            |raw| released.push(raw),
        );
        assert!(is_pooled);
        assert_eq!(calls, 2);
        assert_eq!(released, vec![fake_ptr]);

        // Negative control: null-buffer probe returns DXGI_ERROR_MORE_DATA with size 0, retry returns NOT_FOUND.
        let mut calls = 0usize;
        let mut released = Vec::new();
        let is_pooled = pooled_with(
            |size, data| {
                calls += 1;
                match data {
                    None => {
                        *size = 0;
                        Err(DXGI_ERROR_MORE_DATA.into())
                    }
                    Some(_) => Err(DXGI_ERROR_NOT_FOUND.into()),
                }
            },
            |raw| released.push(raw),
        );
        assert!(!is_pooled);
        assert_eq!(calls, 2);
        assert!(released.is_empty());
    }

    #[test]
    fn pooled_skips_buffered_retry_on_direct_answers() {
        for (res, out_size, expected) in [
            (Ok(()), HEAP_PTR_SIZE, true),
            (Err(DXGI_ERROR_MORE_DATA.into()), HEAP_PTR_SIZE, true),
            (Err(DXGI_ERROR_NOT_FOUND.into()), 0, false),
            (Ok(()), 0, false),
            (Ok(()), HEAP_PTR_SIZE / 2, false),
            (Err(DXGI_ERROR_MORE_DATA.into()), HEAP_PTR_SIZE * 2, false),
        ] {
            let mut calls = 0usize;
            let mut released = Vec::new();
            let got = pooled_with(
                |size, data| {
                    calls += 1;
                    assert!(data.is_none(), "unexpected buffered retry");
                    *size = out_size;
                    res.clone()
                },
                |raw| released.push(raw),
            );
            assert_eq!(got, expected);
            assert_eq!(calls, 1);
            assert!(released.is_empty());
        }
    }

    #[test]
    fn heap_of_rejects_mismatched_and_zero_sizes_without_releasing() {
        let valid_ptr = std::ptr::without_provenance_mut::<c_void>(0x0000_0010_0000_1000);
        let sentinel_ptr = std::ptr::without_provenance_mut::<c_void>(0xDEAD_BEEF_CAFE_BABE);

        // Positive control: Ok(()) with exact HEAP_PTR_SIZE and non-null pointer.
        let mut released = Vec::new();
        let got = heap_of_with(
            |size, data| {
                assert_eq!(*size, HEAP_PTR_SIZE);
                let ptr = data.expect("buffered query expected");
                *size = HEAP_PTR_SIZE;
                // SAFETY: caller provides a `HEAP_PTR_SIZE`-byte slot.
                unsafe { ptr.cast::<*mut c_void>().write(valid_ptr) };
                Ok(())
            },
            |raw| released.push(raw),
        );
        assert_eq!(got, Some(valid_ptr as usize));
        assert_eq!(released, vec![valid_ptr]);

        // Truncated Ok(()): writes 4 bytes making raw non-null, reports size = HEAP_PTR_SIZE / 2.
        let mut released = Vec::new();
        let got = heap_of_with(
            |size, data| {
                let ptr = data.expect("buffered query expected");
                assert!(*size >= HEAP_PTR_SIZE / 2);
                *size = HEAP_PTR_SIZE / 2;
                // SAFETY: caller provides a `HEAP_PTR_SIZE`-byte slot; writing 4 bytes fits.
                unsafe { ptr.cast::<u32>().write(0x1234_5678) };
                Ok(())
            },
            |raw| released.push(raw),
        );
        assert_eq!(got, None);
        assert!(released.is_empty());

        // Zero-byte Ok(()): leaves non-null sentinel written while reporting size = 0.
        let mut released = Vec::new();
        let got = heap_of_with(
            |size, data| {
                let ptr = data.expect("buffered query expected");
                *size = 0;
                // SAFETY: caller provides a `HEAP_PTR_SIZE`-byte slot.
                unsafe { ptr.cast::<*mut c_void>().write(sentinel_ptr) };
                Ok(())
            },
            |raw| released.push(raw),
        );
        assert_eq!(got, None);
        assert!(released.is_empty());

        // Oversized Ok(()): reports size = HEAP_PTR_SIZE * 2 with non-null sentinel.
        let mut released = Vec::new();
        let got = heap_of_with(
            |size, data| {
                let ptr = data.expect("buffered query expected");
                *size = HEAP_PTR_SIZE * 2;
                // SAFETY: caller provides a `HEAP_PTR_SIZE`-byte slot.
                unsafe { ptr.cast::<*mut c_void>().write(sentinel_ptr) };
                Ok(())
            },
            |raw| released.push(raw),
        );
        assert_eq!(got, None);
        assert!(released.is_empty());

        // Null pointer with Ok(()) and exact size.
        let mut released = Vec::new();
        let got = heap_of_with(
            |size, data| {
                let _ = data.expect("buffered query expected");
                *size = HEAP_PTR_SIZE;
                Ok(())
            },
            |raw| released.push(raw),
        );
        assert_eq!(got, None);
        assert!(released.is_empty());

        // Error results (DXGI_ERROR_MORE_DATA, E_INVALIDARG, DXGI_ERROR_NOT_FOUND), even if buffer dirtied.
        for (err, out_size) in [
            (DXGI_ERROR_MORE_DATA, HEAP_PTR_SIZE * 2),
            (E_INVALIDARG, 0),
            (DXGI_ERROR_NOT_FOUND, 0),
        ] {
            let mut released = Vec::new();
            let got = heap_of_with(
                |size, data| {
                    let ptr = data.expect("buffered query expected");
                    *size = out_size;
                    // SAFETY: caller provides a `HEAP_PTR_SIZE`-byte slot.
                    unsafe { ptr.cast::<*mut c_void>().write(sentinel_ptr) };
                    Err(err.into())
                },
                |raw| released.push(raw),
            );
            assert_eq!(got, None);
            assert!(released.is_empty());
        }
    }
}

#[cfg(test)]
mod replaced_tests {
    use super::*;

    const POOL: (usize, usize) = (0x1000_0000, 0x2000_0000);
    const ELSEWHERE: (usize, usize) = (0x5000_0000, 0x6000_0000);

    /// A state with a layout per (range, placement); no heaps.
    fn laid_out(layouts: &[((usize, usize), u64)]) -> State {
        let layout = |&(range, placement): &_| Layout { range, placement, heaps: Vec::new(), places: HashMap::new() };
        State { layouts: layouts.iter().map(layout).collect(), ..Default::default() }
    }

    fn placements(s: &State) -> (Vec<u64>, Vec<u64>) {
        (s.layouts.iter().map(|l| l.placement).collect(), s.replaced.iter().map(|r| r.placement).collect())
    }

    fn with_owner() -> State {
        let mut s = laid_out(&[(POOL, 1)]);
        s.layouts[0].places.insert(POOL.0, Place { heap: 0, offset: 0, desc: buffer_desc(1) });
        s.objects.insert(10, (POOL.0, 1));
        s
    }

    #[test]
    fn only_freed_and_older_layouts_are_scheduled_once() {
        let mut s = laid_out(&[(POOL, 1), (ELSEWHERE, 2), (POOL, 2), (POOL, 3)]);
        let due = s.replace(2, &[POOL]);
        assert_eq!(placements(&s), (vec![2, 3], vec![1, 2]));
        assert_eq!(due.len(), 2);
        assert!(Arc::ptr_eq(&due[0], &s.replaced[0].heaps));
        assert!(Arc::ptr_eq(&due[1], &s.replaced[1].heaps));
        assert!(s.replace(2, &[POOL]).is_empty());
    }

    #[test]
    fn a_live_object_keeps_its_old_heap_resident_across_address_reuse() {
        let mut s = with_owner();
        s.layouts.extend(laid_out(&[(POOL, 2)]).layouts);
        s.objects.insert(11, (POOL.0, 1));
        s.objects.insert(12, (POOL.0, 2));
        assert!(s.replace(2, &[POOL]).is_empty());
        assert!(s.gone(10, POOL.0).is_empty());
        let due = s.gone(11, POOL.0);
        assert_eq!(due.len(), 1);
        assert!(Arc::ptr_eq(&due[0], &s.replaced[0].heaps));
        assert!(s.gone(12, POOL.0).is_empty());
        assert_eq!(placements(&s), (vec![2], vec![1]));
    }

    #[test]
    fn a_member_without_a_host_copy_does_not_pin_unused_heaps() {
        let mut s = with_owner();
        assert!(s.replace(2, &[POOL]).is_empty());
        assert_eq!(s.waiting.len(), 1);
        assert_eq!(s.ended(|_| 0).len(), 1);
        assert!(s.waiting.is_empty());
        assert!(s.gone(10, POOL.0).is_empty());
    }

    #[test]
    fn eviction_still_follows_the_last_release_after_slot_checks_stop() {
        let mut s = with_owner();
        assert!(s.replace(2, &[POOL]).is_empty());
        for _ in 0..LOOKS {
            let now = s.replaced[0].due;
            s.looked(now, |_| Some(0), |_| 1);
        }
        assert!(s.replaced.is_empty());
        assert_eq!(s.gone(10, POOL.0).len(), 1);
    }

    #[test]
    fn eviction_skips_empty_batches_and_tolerates_driver_failure() {
        use windows::Win32::Foundation::E_NOTIMPL;
        let mut calls = Vec::new();
        let mut driver = |heaps: &[u32]| {
            calls.push(heaps.to_vec());
            if heaps == [1, 2] { Err(E_NOTIMPL.into()) } else { Ok(()) }
        };
        assert!(!evict(&[], &mut driver));
        assert!(!evict(&[1, 2], &mut driver));
        assert!(evict(&[3], &mut driver));
        assert_eq!(calls, [vec![1, 2], vec![3]]);
    }

    /// The same range placed again replaces the layout it had; a thread
    /// that comes late with the placement before does not replace the new one.
    #[test]
    fn a_placement_of_the_same_range_replaces_the_layout_before_it() {
        let mut s = laid_out(&[(POOL, 1)]);
        s.replace(1, &[POOL]);
        assert_eq!(placements(&s), (vec![1], vec![]));
        s.replace(2, &[POOL]);
        assert_eq!(placements(&s), (vec![], vec![1]));

        let mut s = laid_out(&[(POOL, 2)]);
        s.replace(1, &[POOL]);
        assert_eq!(placements(&s), (vec![2], vec![]));
        // A reservation the title freed.
        s.replace(2, &[ELSEWHERE]);
        assert_eq!(placements(&s), (vec![], vec![2]));
    }

    /// A replaced layout stays until nothing is placed in its heaps,
    /// whatever becomes of another.
    #[test]
    fn a_replaced_layout_stays_until_nothing_is_placed_in_it() {
        let mut s = laid_out(&[(POOL, 1), (POOL, 2)]);
        s.replace(3, &[POOL]);
        let held = |r: &Replaced| if r.placement == 1 { 3 } else { 0 };
        let ended = s.ended(held);
        assert_eq!(ended.iter().map(|e| (e.layout.placement, e.left)).collect::<Vec<_>>(), [(2, 0)]);
        assert_eq!(placements(&s).1, [1]);

        // Its slots let go of two resources; the third is still there.
        assert!(s.looked(500, |_| Some(2), |_| 1).is_empty());
        assert_eq!((s.replaced[0].slots, s.replaced[0].looks, s.replaced[0].due), (2, 1, 500 + LOOK_AGAIN_MS));
        let ended = s.looked(1500, |_| Some(1), |_| 0);
        assert_eq!(ended.iter().map(|e| (e.left, e.layout.slots, e.layout.looks)).collect::<Vec<_>>(), [(0, 3, 2)]);
        assert_eq!(placements(&s).1, []);
    }

    /// What goes on holding a heap is looked for a number of times, ever
    /// further apart, and the layout is then let go with it; a look for
    /// another layout's slots does not count.
    #[test]
    fn looks_for_a_layout_still_in_use_end() {
        let mut s = laid_out(&[(POOL, 1), (POOL, 2)]);
        s.replace(3, &[POOL]);
        let of_first = |r: &Replaced| (r.placement == 1).then_some(0);
        let mut now = 0;
        for look in 1..LOOKS {
            assert!(s.looked(now, of_first, |_| 1).is_empty(), "look {look}");
            assert_eq!(s.replaced[0].due, now + look * LOOK_AGAIN_MS);
            now = s.replaced[0].due;
        }
        assert_eq!(now, 45_000);
        let ended = s.looked(now, of_first, |_| 1);
        assert_eq!(ended.iter().map(|e| (e.layout.placement, e.layout.looks, e.left)).collect::<Vec<_>>(), [(1, LOOKS, 1)]);
        assert_eq!(placements(&s).1, [2]);
        assert_eq!((s.replaced[0].looks, s.replaced[0].due), (0, 0));
    }
}

/// `resource`, placed in `heap`, holds it until the host destroys it.
/// `false` where it cannot be made to (said once): the caller lets the
/// resource go and makes the copy on its own.
pub(crate) fn hold(resource: &ID3D12Resource, heap: &ID3D12Heap) -> bool {
    // SAFETY: a plain call on a live object; the host takes a reference of
    // its own to the heap and releases it when it destroys the resource.
    match unsafe { resource.SetPrivateDataInterface(&KEY, heap) } {
        Ok(()) => true,
        Err(e) => {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| tracing::warn!(error = %e, "alias pool: a resource placed in its heap could not be made to hold the heap: made on its own (said once)"));
            false
        }
    }
}

/// The description of a host buffer of `size` bytes, as
/// `Host::uav_buffer_from` makes it.
pub(crate) fn buffer_desc(size: u64) -> D3D12_RESOURCE_DESC {
    use windows::Win32::Graphics::Direct3D12::{D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_TEXTURE_LAYOUT_ROW_MAJOR};
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size.max(1),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    }
}

fn same(a: &D3D12_RESOURCE_DESC, b: &D3D12_RESOURCE_DESC) -> bool {
    (a.Dimension, a.Width, a.Height, a.DepthOrArraySize, a.MipLevels, a.Format, a.SampleDesc.Count, a.SampleDesc.Quality, a.Flags)
        == (b.Dimension, b.Width, b.Height, b.DepthOrArraySize, b.MipLevels, b.Format, b.SampleDesc.Count, b.SampleDesc.Quality, b.Flags)
}

fn place(address: usize, desc: &D3D12_RESOURCE_DESC) -> Option<(ID3D12Heap, u64)> {
    let range = crate::regions::pool_range_of(address)?;
    if !crate::cardmem::share_pool()
        && !crate::cardmem::may_share_by_need()
        && !crate::cardmem::may_share_by_commit()
    {
        return None;
    }
    let placement = crate::regions::pool_placements();
    let mut g = state();
    let s = g.as_mut()?;
    let mut due = Vec::new();
    let placed = place_in(s, address, desc, range, placement, &mut due);
    drop(g);
    retire(due);
    placed
}

fn place_in(
    s: &mut State,
    address: usize,
    desc: &D3D12_RESOURCE_DESC,
    range: (usize, usize),
    placement: u64,
    due: &mut Vec<Heaps>,
) -> Option<(ID3D12Heap, u64)> {
    if !s.layouts.iter().any(|l| l.range == range && l.placement == placement) {
        // The layouts of placements before this one, and of reservations the
        // title freed, are replaced: a submission has their heaps let go.
        let live = crate::regions::pool_ranges();
        *due = s.replace(placement, &live);
        s.publish();
        s.refused.retain(|r| r.2 == placement && live.contains(&(r.0, r.1)));
        if s.refused.contains(&(range.0, range.1, placement)) {
            return None;
        }
        match lay_out(&s.members, range, placement) {
            Ok(layout) => {
                s.layouts.push(layout);
                s.publish();
            }
            Err(Why::Busy) => {
                COUNT[BUSY].fetch_add(1, Relaxed);
                return None;
            }
            Err(why @ (Why::NoHeap | Why::Room)) => {
                COUNT[NO_HEAP].fetch_add(u64::from(matches!(why, Why::NoHeap)), Relaxed);
                s.refused.push((range.0, range.1, placement));
                return None;
            }
        }
    }
    let layout = s.layouts.iter().find(|l| l.range == range && l.placement == placement)?;
    let Some(place) = layout.places.get(&address) else {
        COUNT[LATE].fetch_add(1, Relaxed);
        return None;
    };
    if !same(&place.desc, desc) {
        COUNT[UNLIKE].fetch_add(1, Relaxed);
        return None;
    }
    Some((layout.heaps[place.heap].clone(), place.offset))
}

enum Why {
    Busy,
    NoHeap,
    /// The card has room for a host copy each.
    Room,
}

/// Which heap a resource of `desc` goes in on a host whose heaps hold one
/// kind: targets, other textures, buffers.
fn kind(desc: &D3D12_RESOURCE_DESC) -> usize {
    if desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
        2
    } else if (desc.Flags & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL)).0 != 0 {
        0
    } else {
        1
    }
}

/// The layout of reservation `range`, the pool's `placement`th, for
/// `members` (module comment).
fn lay_out(members: &BTreeMap<usize, Member>, range: (usize, usize), placement: u64) -> Result<Layout, Why> {
    let host = crate::host::host().ok_or(Why::NoHeap)?;
    let pages = crate::regions::pool_pages(range.0, range.1).ok_or(Why::Busy)?;
    // (The pages come in address order.)
    let under = |from: usize, to: usize| {
        let first = pages.partition_point(|p| p.0 < from & !(PAGE - 1));
        pages[first..].iter().take_while(move |p| p.0 < to).map(|p| p.1)
    };
    struct One {
        address: usize,
        desc: D3D12_RESOURCE_DESC,
        size: u64,
        alignment: u64,
        heap: usize,
    }
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
    // SAFETY: a plain query into a structure of the size given.
    let one_heap = unsafe {
        host.device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS,
            (&raw mut options).cast(),
            size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS>() as u32,
        )
    }
    .is_ok()
        && options.ResourceHeapTier.0 >= D3D12_RESOURCE_HEAP_TIER_2.0;
    let mut ones: Vec<One> = Vec::new();
    let mut by_page: HashMap<[usize; 2], Vec<usize>> = HashMap::new();
    for (&address, m) in members.range(range.0..range.1) {
        // One the title gave no pages has no memory of the pool's.
        let mut any = false;
        for page in under(address, m.end) {
            by_page.entry(page).or_default().push(ones.len());
            any = true;
        }
        if !any {
            continue;
        }
        let (size, alignment) = if m.desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
            (m.desc.Width.next_multiple_of(PAGE as u64), PAGE as u64)
        } else {
            // SAFETY: a plain query on a live device.
            let info = unsafe { host.device.GetResourceAllocationInfo(0, &[m.desc]) };
            if info.SizeInBytes == u64::MAX || info.Alignment == 0 {
                by_page.values_mut().for_each(|v| v.retain(|&i| i != ones.len()));
                continue;
            }
            // What it takes made castable, where the host says: no less
            // than that.
            let castable = castable_info(host, &m.desc, &m.casts);
            (
                info.SizeInBytes.max(castable.map_or(0, |c| c.0)),
                info.Alignment.max(castable.map_or(0, |c| c.1)).max(PAGE as u64),
            )
        };
        ones.push(One { address, desc: m.desc, size, alignment, heap: if one_heap { 0 } else { kind(&m.desc) } });
    }
    let own: u64 = ones.iter().map(|o| o.size).sum();
    // The figure [`crate::cardmem::share_pool_of`] goes by, for every run:
    // read once, so the line states the budget the decision was made on.
    let budget = crate::cardmem::figures().map(|f| f.budget);
    let said = format!(
        "alias pool: {} members, {} MiB with separate allocations ({}% of the card's budget of {} MiB)",
        ones.len(),
        own >> 20,
        (u128::from(own) * 100).checked_div(u128::from(budget.unwrap_or(0))).unwrap_or(0),
        budget.unwrap_or(0) >> 20,
    );
    let Some(why) = crate::cardmem::share_pool_of(own, budget) else {
        tracing::info!("{said}: not shared, neither card budget nor live commit headroom triggered sharing");
        return Err(Why::Room);
    };
    let mut shares: Vec<Vec<bool>> = vec![vec![false; ones.len()]; ones.len()];
    for there in by_page.values() {
        for &i in there {
            for &j in there {
                shares[i][j] = i != j;
            }
        }
    }
    // Largest first, each at the lowest offset (0, or the end of one
    // placed) where everything placed that it would overlap shares a page
    // with it.
    let mut order: Vec<usize> = (0..ones.len()).collect();
    order.sort_by_key(|&i| (std::cmp::Reverse(ones[i].size), ones[i].address));
    let heaps_n = if one_heap { 1 } else { 3 };
    let mut placed: Vec<Vec<(u64, u64, usize)>> = vec![Vec::new(); heaps_n];
    let mut ends: Vec<Vec<u64>> = vec![vec![0]; heaps_n];
    let mut offsets = vec![0u64; ones.len()];
    for &i in &order {
        let one = &ones[i];
        let there = &mut placed[one.heap];
        let at = ends[one.heap]
            .iter()
            .map(|&end| end.next_multiple_of(one.alignment))
            .find(|&at| there.iter().all(|&(from, to, j)| to <= at || from >= at + one.size || shares[i][j]))
            .unwrap_or(0);
        offsets[i] = at;
        there.push((at, at + one.size, i));
        let end = at + one.size;
        let ends = &mut ends[one.heap];
        if let Err(spot) = ends.binary_search(&end) {
            ends.insert(spot, end);
        }
    }
    let flags: [D3D12_HEAP_FLAGS; 3] = if one_heap {
        [D3D12_HEAP_FLAG_NONE; 3]
    } else {
        [D3D12_HEAP_FLAG_ALLOW_ONLY_RT_DS_TEXTURES, D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES, D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS]
    };
    let mut heaps: Vec<ID3D12Heap> = Vec::new();
    let mut held = 0u64;
    for (n, there) in placed.iter().enumerate() {
        let top = there.iter().map(|p| p.1).max().unwrap_or(0).max(PAGE as u64).next_multiple_of(PAGE as u64);
        let alignment = there.iter().map(|p| ones[p.2].alignment).max().unwrap_or(PAGE as u64);
        let desc = D3D12_HEAP_DESC {
            SizeInBytes: top.next_multiple_of(alignment),
            Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            Alignment: alignment,
            Flags: flags[n],
        };
        let mut heap: Option<ID3D12Heap> = None;
        // SAFETY: plain creation.
        let made = unsafe { host.device.CreateHeap(&desc, &mut heap) };
        let Some(heap) = made.as_ref().ok().and(heap) else {
            tracing::warn!(
                error = ?made.err(),
                bytes = desc.SizeInBytes,
                "alias pool: no heap for its host copies: each gets memory of its own"
            );
            return Err(Why::NoHeap);
        };
        crate::hostmem::heap(crate::hostmem::Pool::AliasPool, &heap);
        // The pool's members are the title's render targets and depth
        // buffers; with a host copy each they are committed and tagged by
        // `crate::resource` (`residency::for_texture_flags`), placed here
        // they take their heap's priority, which is theirs (high) unless
        // turned off (`residency::alias_pool`, LARP_RESIDENCY_ALIAS_POOL=0).
        if crate::residency::alias_pool() {
            crate::residency::set_heap(&host.device, &heap, crate::residency::Priority::Critical);
        }
        crate::host::name(&heap, || format!("the alias pool {:#x}+{:#x}, heap {n}", range.0, range.1 - range.0));
        held += desc.SizeInBytes;
        heaps.push(heap);
    }
    COUNT[LAID_OUT].fetch_add(1, Relaxed);
    LAST[0].store(ones.len() as u64, Relaxed);
    LAST[1].store(own, Relaxed);
    LAST[2].store(held, Relaxed);
    tracing::info!("{said}: shared in {} MiB of {} heap(s), {why}", held >> 20, heaps.len());
    let places = ones
        .iter()
        .enumerate()
        .map(|(i, o)| (o.address, Place { heap: o.heap, offset: offsets[i], desc: o.desc }))
        .collect();
    Ok(Layout { range, placement, heaps, places })
}

/// The size and alignment of a texture of `desc` made castable to `casts`,
/// where there are any and the host has the call that says.
pub(crate) fn castable_info(host: &crate::host::Host, desc: &D3D12_RESOURCE_DESC, casts: &[u32]) -> Option<(u64, u64)> {
    use windows::Win32::Graphics::Direct3D12::{D3D12_MIP_REGION, D3D12_RESOURCE_DESC1, ID3D12Device12};
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
    use windows::core::Interface;
    if casts.is_empty() {
        return None;
    }
    let device: ID3D12Device12 = host.device.cast().ok()?;
    let desc1 = D3D12_RESOURCE_DESC1 {
        Dimension: desc.Dimension,
        Alignment: desc.Alignment,
        Width: desc.Width,
        Height: desc.Height,
        DepthOrArraySize: desc.DepthOrArraySize,
        MipLevels: desc.MipLevels,
        Format: desc.Format,
        SampleDesc: desc.SampleDesc,
        Layout: desc.Layout,
        Flags: desc.Flags,
        SamplerFeedbackMipRegion: D3D12_MIP_REGION::default(),
    };
    let formats: Vec<DXGI_FORMAT> = casts.iter().map(|&f| DXGI_FORMAT(f as i32)).collect();
    let (count, list) = (formats.len() as u32, formats.as_ptr());
    // SAFETY: one description, its one list of `count` formats.
    let info = unsafe { device.GetResourceAllocationInfo3(0, 1, &desc1, Some(&count), Some(&list), None) };
    (info.SizeInBytes != u64::MAX && info.Alignment != 0).then_some((info.SizeInBytes, info.Alignment))
}

/// The diagnostics report's line.
#[cfg(feature = "diagnostics")]
pub(crate) fn report() {
    let c: [u64; COUNTS] = std::array::from_fn(|i| COUNT[i].load(Relaxed));
    let members = state().as_ref().map_or(0, |s| s.members.len());
    tracing::debug!(
        "memory of the alias pool, shared on the host (on: {}): {members} title objects in it now; layouts made {}, the last \
         of {} members, {} MB with memory of its own each, {} MB in its heaps; host copies placed in a heap since the start: \
         {} textures, {} buffers; made with memory of their own: {} not in the layout (made after it), {} of another \
         description than laid out, {} whose placement the host refused (each expected 0); layouts put off because the \
         pages' table was busy {}, heaps refused {}, replaced layouts evicted {}, evictions skipped or failed {}",
        u8::from(crate::cardmem::share_pool()),
        c[LAID_OUT],
        LAST[0].load(Relaxed),
        LAST[1].load(Relaxed) >> 20,
        LAST[2].load(Relaxed) >> 20,
        c[PLACED_TEXTURES],
        c[PLACED_BUFFERS],
        c[LATE],
        c[UNLIKE],
        c[REFUSED],
        c[BUSY],
        c[NO_HEAP],
        c[EVICTED],
        c[NOT_EVICTED],
    );
}

#[cfg(test)]
mod kind_tests {
    use super::*;
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_FLAGS,
    };

    fn texture(flags: D3D12_RESOURCE_FLAGS) -> D3D12_RESOURCE_DESC {
        D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Flags: flags, ..Default::default() }
    }

    /// On a host whose heaps hold one kind, a member with the render target
    /// flag added to its unordered access goes to the targets' heap.
    #[test]
    fn a_member_with_the_render_target_flag_goes_to_the_targets_heap() {
        let unordered = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        assert_eq!(kind(&texture(unordered)), 1);
        assert_eq!(kind(&texture(D3D12_RESOURCE_FLAGS(unordered.0 | D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET.0))), 0);
        assert_eq!(kind(&buffer_desc(1 << 16)), 2);
    }

    /// The pool places a copy only where the description it is asked for has
    /// the flags of the member's, so the flag added to one must be added to
    /// the other.
    #[test]
    fn the_flags_of_a_description_tell_two_members_apart() {
        let unordered = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        let flagged = texture(D3D12_RESOURCE_FLAGS(unordered.0 | D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET.0));
        assert!(same(&flagged, &flagged));
        assert!(!same(&flagged, &texture(unordered)));
    }
}
