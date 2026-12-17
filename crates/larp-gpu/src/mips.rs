//! Streamed mip levels held on the card only, under handles.
//!
//! The title's mip streaming kept the address of a range of its memory in a
//! texture's memory field (+0x18) and in a job entry, read the levels' bytes
//! into that range and made its views at the address. Its functions that did
//! so are replaced whole (`apps/larp` `mips.rs`) and ask this module for a
//! handle where they asked the pager for a range: the levels' bytes pass
//! through a buffer of this module's for the time of their read, are detiled
//! into upload memory and copied into a host texture, and the title's views
//! of the texture are host views of the handle's texture.
//!
//! A mip handle is one range of the title's: a level set the title loads whole
//! into a range of its own ([`Kind::Whole`]: one handle per load), or a
//! texture's in-place memory from its first in-place residency to its
//! release ([`Kind::InPlace`]: the handle stays while the level set changes
//! under it, [`set_levels`]). A piece of a range is named by its offset from
//! the value the title's memory field held for the range; nothing is added
//! to a handle.
//!
//! Every function here may be called on any thread and takes no lock of the
//! title's; none calls into the title. The title's mip functions call them
//! on the stream tick's thread under `g_tex_mip_lock`, the view writers on
//! whatever thread makes or views a texture.
//!
//! **Handles.** Bit 62 ([`HANDLE`]), a generation of 16 bits and an index of
//! 24 bits (bits 24-39 and 0-23); the bits between are 0, as a view's
//! record carries the 40 below them where a placed view has its address
//! (`crate::descriptor` `MIP`). An index goes back to the end of a queue at
//! its handle's release and its generation moves on (never to 0), so a
//! handle used after its release names no record (counted), and generation
//! 0 names none ever: a value of another shape is recorded so.
//!
//! **Changes.** A handle's level set changes only through a change: the
//! hand-out's (the levels from `first`), or one [`set_levels`] opens. Each
//! has a host texture of its own (`crate::texevents::Hosted`, made by the
//! first that needs it) of the levels from its first on, and the new levels
//! (those the handle did not hold before it: all of a hand-out's). A read
//! of the change ([`read_into`]) gets a buffer of the read's size; when all
//! its bytes have landed, the levels of the change whose bytes lie whole in
//! it (by the class layout's offsets, slice after slice) are detiled into
//! upload memory and their uploads into the change's texture queued, on the
//! thread that landed the last bytes. A change is complete when it was
//! [`issued`] and all its buffers are detiled, and the changes of a handle
//! complete in the order they were opened (the first waits for none; a
//! later one for the one before): at completion the levels it keeps are
//! copied on the card from the texture the handle shows (the one before
//! it), its texture becomes the handle's (the registry's entry at the
//! handle, `crate::texevents::handle_shows`), and the slots showing the
//! handle are made again at the next drain, after its copies.
//!
//! A texture per change, where the console mapped pages into one range: a
//! host texture whose levels come and go in place would be a reserved
//! (tiled) one, which Direct3D 12 guarantees at this layer's floor only for
//! a single 2D texture (an array or cube with a full chain needs tier 4, a
//! volume tier 3; vkd3d-proton refuses the same). One path serves every
//! kind. The bytes are detiled on the CPU: detiling on the card would save
//! the CPU's second pass over them, not the buffer.
//!
//! **Completion.** A buffer's bytes land in pieces (a read is cut into
//! requests that finish on several workers in any order): each request
//! that names memory in a buffer says so when it ends ([`landed`], with the
//! bytes of its destination), and the buffer is complete when every byte of
//! it has landed. A byte two requests bring (requests that overlap, or one
//! said twice) counts once, and is said: the sizes said adding up to the
//! buffer's is no completion, as bytes no request has written yet would be
//! detiled. The storage queue writes a request's status entry after that
//! call, so a change is complete, and its copies queued, before the title's
//! poll can see its reads done.
//!
//! **Order.** The uploads, card copies and exchanges are one list in the
//! order they were queued (`Host::texture_send`, ahead of the submission's
//! lists): a change's uploads come before its completion, which comes after
//! the completion of the change before it, so a card copy follows its
//! source's uploads. Until the drain that sends a new texture's copies, a
//! making of a slot showing the handle finds the texture before it
//! (`crate::texevents::handle_shows`), whose copies are ahead of every list
//! sent since; a slot made again is held on its old texture until the
//! new one's copies run before every list that can read it
//! (`crate::texevents::hold`).
//!
//! **Locks.** One lock over the handles and their buffers, taken before the
//! registry's and the upload queue's, never under either. The detiling runs
//! with no lock; what it made is queued under the handles' lock, with the
//! completion that may follow.
//!
//! **Release.** The record goes, and the entry with it
//! (`crate::texevents::handle_released`): the slots showing its texture keep
//! it until their lists have finished (`crate::texevents::linger`), and the
//! texture is retired when no list, slot or queued copy holds it
//! (`crate::host::retire`). Buffers of a released handle are kept until
//! their bytes have landed, and dropped then.
//!
//! A buffer's memory is not dropped with the buffer: what holds it is the
//! buffer (until every byte has landed) and each storage request that names
//! memory in it, from the request's enqueue, where its destination is asked
//! ([`destination`], a [`Hold`]), to its end ([`landed`], or the request
//! dropped unrun). It is freed with the last of them, so a request still to
//! start or still writing never writes memory that is gone, whatever the
//! bytes said landed; and while a request holds it no other buffer is made
//! at its address, so a request's end names its own buffer.
//!
//! **Kept textures.** A mip handle's texture is named by its content
//! ([`Name`]): the hash of its mip file's path (the file record's +36), the
//! texinfo's index in that file, and the first title level it holds; what
//! names the bytes of a level set for the whole run.
//! Not the file's index or the texinfo's address (reused
//! after an unregister), not the texture's key alone (two files may hold
//! it). The name has no kind: a level's texels on the card are the same
//! whichever read brought them, whole or in place, shifted or not (the
//! host texture of a description and first level is one shape,
//! `crate::texevents::handle_shape`; the kind and `shifted` change only
//! where the read's bytes lie, which the detiling undoes). That is a
//! premise, checked by `LARP_KEPT_CHECK` ([`kept_check`]).
//!
//! The store ([`Store`], under the handles' lock) indexes every complete
//! such texture on the card by its name, with its users: the handles that
//! show it and the open changes that took it. A texture enters it when a
//! change that made it completes with every piece of its levels in it (its
//! own reads and the card copies of the levels it keeps, from a texture
//! that was whole too); one of a name whose texture a handle shows already
//! is shown, not indexed, and retired as before. A texture whose users are
//! gone is kept (the kept side): where it was retired before, at its
//! handle's release and when a completed change puts another texture in
//! its place. One the host never made is not kept; one the title's CPU
//! reads (`cpu_read`) is never named. Loaded handles have no name.
//!
//! Where a change is opened ([`hand_out`], [`set_levels`]) the store is
//! asked for the name at the change's first level. Found (shown, or kept:
//! the kept one goes back to the shown side), the change takes that
//! texture as a user: no buffer, no read, no detiling, no upload, no card
//! copy, and it is complete when it is [`issued`] (in its turn among the
//! handle's changes, as a drop in place is). The front end asks
//! ([`wants_reads`]) and makes no storage read for such a change; the
//! job's stamp, lists and the pool's count stay the title's. Not found, the
//! change is as before.
//!
//! The order that makes a found texture safe to show: a texture is in the
//! store only once the change that made it completed, and that change
//! queued every op that writes the texture (its uploads, the card copies
//! into it) before its own exchange, under the queue's lock; nothing writes
//! a texture after that. The found change's exchange is queued after them,
//! so the drain sends the texture's copies (if they are still queued: a
//! texture shown, or kept, before its first drain) ahead of the exchange
//! and of the slots it makes again; the texture's `sent` is its first
//! drain's, kept (`crate::texevents::Hosted::set_sent`), so a slot made
//! to show a texture drained long ago is not held, and one drained in the
//! same submission is held until that submission's lists are behind it, as
//! any new texture. A texture shown by two handles is two registry entries
//! of one `Hosted` (`crate::texevents::handle_shows`): the `Arc` is the
//! card resource and its drain state, shared; what is per entry (its
//! slots, their holds and lingers) is the registry's, by handle.
//!
//! **The limit.** The kept textures are a cache of the card's budget
//! (`crate::cardmem`): they may hold what the target leaves, up to
//! `kept_limit`. Far below the target only this ceiling applies, and the
//! host textures' heaps grow as they fill (`crate::texheap`). Near it they stop
//! growing. Above budget the sweep first tries to empty the thinnest heaps
//! held entirely by the cache. The rest goes least recently kept first until
//! the heaps' free space is the budget's reserve and what the use is past
//! the target less the reserve: `free >= use + reserve - target`, so that
//! what is in use and not free space fits under the target with the
//! reserve, which the next textures take. With the use past the target
//! from other pools that asks for more free space than the reserve, down
//! to nothing kept: a heap all of whose textures went is given back to the
//! system by the allocator. The measure is the heaps' free space and not
//! the system's figure alone, because a dropped texture's piece goes back
//! to its heap and the heap stays while a texture is in it: the memory in
//! use does not fall at once, and dropping while it is above a limit
//! emptied the store (in a driven run with a limit of 15 GB, 3.4 GB of kept
//! textures went in six seconds with the use unchanged, and nothing was
//! kept after). The store checks the budget once a frame when a texture is
//! kept or a submission is sent, and when [`submission`] sees a newer card
//! reading or resamples host memory. The bytes dropped count as free until
//! their textures can have gone. Nothing a user holds is dropped. The title's
//! pool count never holds a kept texture: the release counts as before.
//!
//! **Loaded handles.** A third kind beside the two above: a loaded
//! texture's (one whose place constructor is `tex_init_loaded_q`, replaced
//! whole in the front end), from its place to its release. Its bytes come
//! with its resource's physical chunk, read into the arena before the place,
//! so the handle is handed out with them ([`hand_out_loaded`]): they are
//! detiled there, on the placing thread, by the full layout of the
//! description, its upload queued with the handle's exchange, and the handle
//! is complete at once and never changes its level set (the mip handles'
//! calls refuse it, counted). Its views are the handle's as for the other
//! kinds. Its texture rests in the shader-read and copy-source states
//! (`crate::texevents::Hosted::for_loaded`): a view and a copy out of it
//! both read it there with no move.
//!
//! The handle lives while the texture's memory field or a resource object
//! of the layer's names it: the field by the front end's word
//! ([`field_names`]: once `tex_create_d3d_resource` returned, and at the
//! replaced `tex_release`), an object from its making at the handle
//! ([`object_asked`], `crate::resource` `at_handle`: its texture is the
//! handle's, which a list moves for a use its resting state does not hold
//! and back before it closes, `HostList::own_use`) to its last Release
//! ([`object_gone`]). One that nothing names when the field is first said
//! is released there, counted.
//!
//! A CPU reader's image of a level ([`level_image`]) is made when it
//! asks, since which textures are read is known only then: from the
//! upload memory while the upload has not gone to the queue, else by a copy
//! on the card into a read-back buffer that the asking thread waits for. A
//! texture with an object is refused there (said): its state between lists
//! is the title's lists' to change.
//!
//! The arena pages that hold nothing but loaded textures' bytes are given
//! up at the end of the place ([`placed_pages`], `crate::streamed::placed`):
//! the ranges handed out on the placing thread are noted until then.
//!
//! **Premises.** What the design takes from the title and could be wrong is
//! counted and said once per kind in every build, with the counts in the
//! periodic line ([`line`]): a handle not known, or used after its release;
//! a view or object of another description than the handle's; bytes
//! landing past a buffer, at a handle, or twice in a buffer (requests that
//! overlap); a buffer never completed (a view naming levels whose
//! reads have not landed, a release with reads still to land, a read that
//! failed); a level's place in the layout disagreeing with a read's or a
//! loaded texture's bytes or size; a read with no change open; a handle of
//! one kind used as the other; an object at a loaded handle in a layout
//! that writes, or mapped; a texture view or object in a resource's chunk
//! of the streaming arena;
//! a CPU reader's texture with an object; a level not read back; pages the
//! system would not take back; of the kept textures: a mip texture with no
//! name; a name found with another description than the change's (the name
//! does not name one texture); a read made for a change answered from the
//! store; levels detiled again that differ from what filled the found
//! texture (`LARP_KEPT_CHECK`); no budget reported for the card.

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use windows::Win32::Graphics::Direct3D12::*;

use crate::descriptor::View;
use crate::texevents::{Hosted, Shape, TextureLock};

/// The bit every handle has set and no address has.
pub const HANDLE: u64 = 1 << 62;

/// Whether `value`, read where the title keeps a texture's memory, is a
/// handle (of this module's making or not: [`view`] and the others count one
/// they do not know).
pub const fn is_handle(value: u64) -> bool {
    value & HANDLE != 0
}

/// Bits of a handle's index, and of its generation above it.
const INDEX_BITS: u32 = 24;
const GENERATION_BITS: u32 = 16;
/// The bits of a handle a view's record carries (`crate::descriptor`).
pub(crate) const RECORD_BITS: u32 = INDEX_BITS + GENERATION_BITS;
const RECORD_MASK: u64 = (1 << RECORD_BITS) - 1;

fn handle_of(index: u32, generation: u16) -> u64 {
    HANDLE | u64::from(generation) << INDEX_BITS | u64::from(index)
}

/// The index and generation of `value`, if it has a handle's shape.
fn parts(value: u64) -> Option<(u32, u16)> {
    if !is_handle(value) || value & !(HANDLE | RECORD_MASK) != 0 {
        return None;
    }
    Some(((value & ((1 << INDEX_BITS) - 1)) as u32, (value >> INDEX_BITS) as u16))
}

/// The bits a view's record carries for `value` (a handle where a view's
/// address was): a value of another shape is recorded with generation 0,
/// which no handle has.
pub(crate) fn to_record(value: u64) -> u64 {
    match parts(value) {
        Some(_) => value & RECORD_MASK,
        None => value & ((1 << INDEX_BITS) - 1),
    }
}

/// The handle a view's record names by [`to_record`]'s bits.
pub(crate) fn from_record(bits: u64) -> u64 {
    HANDLE | bits & RECORD_MASK
}

/// What a handle stands for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// A level set read whole into a range of its own (the title's fresh
    /// range): the levels from `first` on, laid out from offset 0.
    Whole,
    /// A texture's in-place memory: every level at its place in the full
    /// layout, per slice, of which the levels from `first` on are resident.
    InPlace,
}

/// A range the title asks for.
#[derive(Clone, Copy, Debug)]
pub struct Range {
    pub kind: Kind,
    /// The title's texinfo (its address: a name for the diagnostics).
    pub texinfo: usize,
    /// The class's key (the class table entry's first qword).
    pub class: u64,
    /// The console description of the class's full texture, as the title's
    /// `tex_desc_to_d3d_desc_thunk(class + 8, bind 8, allow_swizzle 1)`
    /// writes it and as the title's views of the texture carry it.
    pub desc: [u32; 14],
    /// The first title level (of `desc`'s levels) the range will hold when
    /// its reads have landed.
    pub first: u32,
    /// The bytes the title asked its allocator for.
    pub size: u64,
    /// The title's CPU reads this texture's finest level
    /// ([`cpu_image`]): a plain image of level 0 is kept when it is detiled.
    pub cpu_read: bool,
    /// A whole range whose bytes are the image of the description shifted
    /// to start at `first` (width and height halved `first` times, `first`
    /// levels fewer), not a prefix of the full description's image: the
    /// title's cube view of a whole range (`desc_rewrite_texture_srv_mip_range`
    /// 0x144ECC6C6), whose faces lie one such image apart.
    pub shifted: bool,
    /// What names its content but the first level ([`Name`]); none where
    /// the front end found no file record for the texinfo.
    pub content: Option<Content>,
}

/// A mip texture's content but its first level: the hash of its mip file's
/// path (the file record's +36) and the texinfo's index in that file.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Content {
    pub path: u32,
    pub index: u32,
}

/// What names a mip handle's texture: its content and the first title level
/// it holds (module comment, "Kept textures").
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Name {
    path: u32,
    index: u32,
    first: u32,
}

/// With [`kept_check`]: a hash of the detiled bytes of each (level, slice)
/// piece of a texture, with the kind and `shifted` of the handle whose read
/// brought it.
type Hashes = BTreeMap<(u32, u32), (u64, Kind, bool)>;

/// A change of a handle's level set ([`hand_out`], [`set_levels`]).
struct Change {
    /// Its number in the handle's changes.
    id: u64,
    /// The first title level the handle holds once it is complete.
    first: u32,
    /// The title levels it brings, `[from, to)`: those the handle did not
    /// hold before it (none for a drop).
    new: (u32, u32),
    /// The texture of its levels; none where the layout library does not
    /// know the description, or the host makes no such texture.
    shape: Option<Arc<Shape>>,
    hosted: Option<Arc<Hosted>>,
    /// Its buffers not yet landed and detiled.
    open: u32,
    issued: bool,
    /// The new levels' pieces detiled from its buffers, (level, slice).
    done: BTreeSet<(u32, u32)>,
    /// The name of its texture, if the handle's content has one.
    name: Option<Name>,
    /// Its texture was found in the store ([`Store::find`]): the change is
    /// one of its users and reads nothing (but with [`kept_check`]); with
    /// the texture's hashes.
    found: bool,
    found_hashes: Option<Arc<Hashes>>,
    /// With [`kept_check`]: the hashes of the pieces its reads brought.
    hashes: Hashes,
}

/// A handle's record.
struct Record {
    range: Range,
    /// `range.desc` as the views' descriptions are compared
    /// (`crate::resource::placed_desc_key`).
    key: [u32; 14],
    /// The texture the handle shows (the registry's entry at the handle):
    /// its first title level, shape and texture. None before the first
    /// change is complete.
    shown: Option<(u32, Arc<Shape>, Arc<Hosted>)>,
    /// The name under which the store has the texture shown, if it is the
    /// store's (the handle is one of its users); whether it holds every
    /// piece of its levels; with [`kept_check`], its pieces' hashes.
    shown_name: Option<Name>,
    shown_whole: bool,
    shown_hashes: Option<Arc<Hashes>>,
    /// The first level of the last change opened.
    target: u32,
    /// Changes not complete, oldest first.
    changes: VecDeque<Change>,
    next_change: u64,
    /// With `range.cpu_read`: level 0's slices detiled so far, and the
    /// image once they all are.
    cpu_slices: BTreeMap<u32, Vec<u8>>,
    cpu_image: Option<CpuImage>,
    /// A loaded handle's own ([`hand_out_loaded`]); none for a mip handle.
    /// A loaded handle's `range` is its texture as one load: the texture
    /// object for the texinfo, no class, kind [`Kind::Whole`] from level 0,
    /// its bytes' size; it has no changes, and shows its one texture from
    /// its hand-out on.
    loaded: Option<Box<Loading>>,
}

/// A transient buffer: the destination of one read of a handle.
struct Buffer {
    handle: u64,
    /// The change it was asked for; none: its bytes are dropped (a handle
    /// not known, or with no change open).
    change: Option<u64>,
    /// Its place in the range's image (from the value of the memory field).
    offset: u64,
    /// Its bytes: the map's reference, given up when every byte has landed
    /// (module comment, "Release").
    memory: Arc<Memory>,
    /// The pieces said landed ([`landed`]): disjoint ranges from its start,
    /// start to end, those that meet or touch joined; the bytes they cover;
    /// whether a request into it failed.
    landed: BTreeMap<usize, usize>,
    covered: usize,
    failed: bool,
    /// With [`kept_check`], a read of a change answered from the store:
    /// what its bytes are compared with.
    check: Option<Box<Check>>,
}

/// A transient buffer's bytes, freed with the last reference to them: the
/// map's, and one per storage request that names memory in them, from the
/// request's enqueue to its end ([`Hold`]).
struct Memory {
    at: *mut u8,
    len: usize,
}

// SAFETY: plain heap memory, written by the storage workers through their
// requests' destinations (each request its own bytes) and read by the
// detiling once every byte has landed.
unsafe impl Send for Memory {}
unsafe impl Sync for Memory {}

impl Memory {
    /// `len` zeroed bytes.
    fn zeroed(len: usize) -> Arc<Memory> {
        let at = Box::into_raw(vec![0u8; len].into_boxed_slice()).cast::<u8>();
        Arc::new(Memory { at, len })
    }

    /// The bytes, to read.
    ///
    /// # Safety
    /// Every byte has landed: no request writes them but one that brings
    /// bytes already landed again (said, [`OUTSIDE`]).
    unsafe fn bytes(&self) -> &[u8] {
        // SAFETY: `zeroed`'s allocation, live while `self` is; the caller's.
        unsafe { std::slice::from_raw_parts(self.at, self.len) }
    }
}

impl Drop for Memory {
    fn drop(&mut self) {
        // SAFETY: the box `zeroed` made, freed only here.
        drop(unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(self.at, self.len)) });
    }
}

/// What a storage request whose destination lies in a transient buffer
/// holds, from its enqueue ([`destination`]) to its end ([`landed`], or the
/// request dropped unrun): the buffer's memory, and the bytes of it the
/// request writes, `[from, from + len)` from its start.
pub struct Hold {
    memory: Arc<Memory>,
    from: usize,
    len: usize,
}

/// A read made only for [`kept_check`]: the found texture and what filled
/// it, and what the read brings had the change not been found.
struct Check {
    name: Name,
    key: [u32; 14],
    kind: Kind,
    shifted: bool,
    first: u32,
    new: (u32, u32),
    shape: Arc<Shape>,
    hosted: Arc<Hosted>,
    expected: Option<Arc<Hashes>>,
}

/// An index of handles: its next handle's generation and its record.
struct Slot {
    generation: u16,
    record: Option<Record>,
}

#[derive(Default)]
struct Mips {
    slots: Vec<Slot>,
    free: VecDeque<u32>,
    /// By the address of their bytes.
    buffers: BTreeMap<usize, Buffer>,
    store: Store,
}

static MIPS: Mutex<Option<Mips>> = Mutex::new(None);

fn with_mips<R>(f: impl FnOnce(&mut Mips) -> R) -> R {
    // Before the lock: the worker pool that makes textures ahead is started by
    // the run's first call here, not under the locks at its first texture.
    ahead_thread();
    with_locked_mips(MIPS.lock().unwrap_or_else(|e| e.into_inner()), f)
}

// Both handle changes and submissions can evict the last owner of a texture.
// Hosted::drop can enter host retirement and release COM objects.
fn with_locked_mips<R>(guard: std::sync::MutexGuard<'_, Option<Mips>>, f: impl FnOnce(&mut Mips) -> R) -> R {
    let mut guard = TextureLock::new(guard);
    let mips = guard.get_or_insert_with(Mips::default);
    let result = f(mips);
    let deferred = std::mem::take(&mut mips.store.deferred);
    drop(guard);
    drop(deferred);
    result
}

/// Buffers registered and not landed: with none, a request's destination
/// is title memory, with no look at the map ([`destination`]).
static BUFFERS: AtomicU64 = AtomicU64::new(0);

/// What a drain puts on the queue for the handles (`Host::texture_send`),
/// in the order queued.
pub(crate) enum Op {
    /// Detiled levels into a change's texture: per subresource, the
    /// footprint of its bytes in `buffer`, plus upload ring arena & pin.
    Upload {
        into: Arc<Hosted>,
        buffer: ID3D12Resource,
        copies: Vec<(u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)>,
        arena: Option<usize>,
        pin: Option<crate::staging::Pin>,
    },
    /// Levels a change keeps, from the texture the handle showed into the
    /// change's: (source subresource, destination subresource).
    Copy { from: Arc<Hosted>, into: Arc<Hosted>, subresources: Vec<(u32, u32)> },
    /// `hosted` is the handle's texture from now on: the copies before
    /// this go ahead of the submission whose drain has it, and the slots
    /// showing the handle are made again after them.
    Shows { handle: u64, hosted: Arc<Hosted> },
}
// SAFETY: D3D12 resources are free-threaded, and `Pin` is Send.
unsafe impl Send for Op {}

static OPS: Mutex<Vec<Op>> = Mutex::new(Vec::new());

fn queue(ops: impl IntoIterator<Item = Op>) {
    put(&mut OPS.lock().unwrap_or_else(|e| e.into_inner()), ops);
}

/// Puts `ops` on the queue `queued` (under its lock) and hands the
/// textures they copy into or show to the worker pool that makes them ahead
/// of the drain ([`ahead`]).
fn put(queued: &mut Vec<Op>, ops: impl IntoIterator<Item = Op>) {
    let from = queued.len();
    queued.extend(ops);
    if from == queued.len() {
        return;
    }
    let pressure = crate::commit_pressure::current();
    let mut last: Option<&Arc<Hosted>> = None;
    for op in &queued[from..] {
        let hosted = match op {
            Op::Upload { into, .. } | Op::Copy { into, .. } => into,
            Op::Shows { hosted, .. } => hosted,
        };
        // (A change's upload or copies and its showing name one texture.)
        if last.is_none_or(|l| !Arc::ptr_eq(l, hosted)) {
            ahead(hosted, pressure);
        }
        last = Some(hosted);
    }
}

/// Maximum workers in the [`ahead`] mip texture pre-creation pool.
const AHEAD_MAX_WORKERS: usize = 4;
/// Places held in the queue of the workers that make textures ahead.
const AHEAD_PLACES: usize = 16384;
/// Textures each of the pool's workers awake is left with before another is
/// woken: a change queues a handful, which one worker that is still warm makes
/// sooner than several woken for one each.
const AHEAD_BACKLOG: usize = 16;

/// Outcome of handing one texture to the `larp-mips-ahead` worker pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AheadEnqueue {
    /// Queued for a worker (or no worker pool is running).
    Queued,
    /// Already settled before hand-over; no worker needed.
    Settled,
    /// Skipped before queuing because commit pressure is critical.
    CriticalPressure,
    /// Worker queue had no free slot; left to the drain (`AHEAD_NO_PLACE`).
    NoPlace,
}

/// Reason a speculative mip-ahead job was skipped by a worker instead of
/// making its texture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AheadSkip {
    CriticalPressure,
    Dropped,
    Settled,
}

/// Counts of speculative mip-ahead jobs skipped instead of making a texture,
/// since the last periodic [`line`].
struct AheadSkipCounters {
    critical_enqueue: AtomicU64,
    critical_worker: AtomicU64,
    dropped: AtomicU64,
    settled: AtomicU64,
}

/// Snapshot of [`AheadSkipCounters`] taken for one periodic report window.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct AheadSkips {
    critical_enqueue: u64,
    critical_worker: u64,
    dropped: u64,
    settled: u64,
}

impl AheadSkips {
    fn critical_total(self) -> u64 {
        self.critical_enqueue.saturating_add(self.critical_worker)
    }

    fn any(self) -> bool {
        self.critical_enqueue > 0
            || self.critical_worker > 0
            || self.dropped > 0
            || self.settled > 0
    }
}

impl AheadSkipCounters {
    const fn new() -> Self {
        Self {
            critical_enqueue: AtomicU64::new(0),
            critical_worker: AtomicU64::new(0),
            dropped: AtomicU64::new(0),
            settled: AtomicU64::new(0),
        }
    }

    fn record_enqueue_critical(&self) {
        self.critical_enqueue.fetch_add(1, Relaxed);
    }

    fn record_worker_skip(&self, skip: AheadSkip) {
        match skip {
            AheadSkip::CriticalPressure => self.critical_worker.fetch_add(1, Relaxed),
            AheadSkip::Dropped => self.dropped.fetch_add(1, Relaxed),
            AheadSkip::Settled => self.settled.fetch_add(1, Relaxed),
        };
    }

    fn take(&self) -> AheadSkips {
        AheadSkips {
            critical_enqueue: self.critical_enqueue.swap(0, Relaxed),
            critical_worker: self.critical_worker.swap(0, Relaxed),
            dropped: self.dropped.swap(0, Relaxed),
            settled: self.settled.swap(0, Relaxed),
        }
    }
}

static AHEAD_SKIPS: AheadSkipCounters = AheadSkipCounters::new();

fn ahead_allowed_under(pressure: crate::commit_pressure::CommitPressure) -> bool {
    pressure != crate::commit_pressure::CommitPressure::Critical
}

fn enqueue_ahead<T>(
    item: &Arc<T>,
    settled: bool,
    pressure: crate::commit_pressure::CommitPressure,
    push: impl FnOnce(Weak<T>) -> bool,
) -> AheadEnqueue {
    if settled {
        return AheadEnqueue::Settled;
    }
    if !ahead_allowed_under(pressure) {
        return AheadEnqueue::CriticalPressure;
    }
    if push(Arc::downgrade(item)) {
        AheadEnqueue::Queued
    } else {
        AheadEnqueue::NoPlace
    }
}

fn record_ahead_enqueue(outcome: AheadEnqueue, skips: &AheadSkipCounters, no_place: Option<&AtomicU64>) {
    match outcome {
        AheadEnqueue::Queued | AheadEnqueue::Settled => {}
        AheadEnqueue::CriticalPressure => skips.record_enqueue_critical(),
        AheadEnqueue::NoPlace => {
            if let Some(counter) = no_place {
                counter.fetch_add(1, Relaxed);
            }
        }
    }
}

/// Has the `larp-mips-ahead` worker pool make `hosted`'s texture before the
/// drain that sends its copies needs it, so the submitting thread finds it
/// made (`Host::mips_send`). Does not wait for a place in the workers'
/// queue, nor for a worker to make anything: with no place left
/// (diagnostics builds count the missed queue slot), under critical commit
/// pressure (counted without bumping `AHEAD_NO_PLACE`), or with no pool, the
/// drain makes it as before. The hand-over itself pushes onto a shared queue:
/// it shares the queue mutex with workers' pops and wakes the pool's lead
/// worker if that sleeps, or another past [`AHEAD_BACKLOG`], so it is short,
/// not free. It is sent as a `Weak`, so a texture let go before a worker
/// reaches it is not made and lives no longer.
///
/// Lock order: called under the handles' lock and the queue's ([`OPS`]);
/// the work queue mutex is leaf-only and used only for the hand-over. The
/// workers take neither the handles' lock nor `OPS`: they hold no lock of
/// this module while making a texture.
fn ahead(hosted: &Arc<Hosted>, pressure: crate::commit_pressure::CommitPressure) {
    #[cfg(feature = "diagnostics")]
    let no_place = Some(&AHEAD_NO_PLACE);
    #[cfg(not(feature = "diagnostics"))]
    let no_place = None;
    let outcome = enqueue_ahead(hosted, hosted.settled(), pressure, |weak| {
        ahead_thread().is_none_or(|queue| queue.push(weak))
    });
    record_ahead_enqueue(outcome, &AHEAD_SKIPS, no_place);
}

type AheadQueue = std::sync::Arc<crate::work_queue::WorkQueue<Weak<Hosted>>>;

fn ahead_pool_workers(logical_cpus: usize) -> usize {
    crate::work_queue::pool_workers(logical_cpus, AHEAD_MAX_WORKERS)
}

/// The hand-over to the `larp-mips-ahead` worker pool ([`ahead`]), which the
/// first call starts: `None` when it could not be started. [`with_mips`]
/// calls it ahead of the handles' lock, so the start (once a run) is paid
/// by the run's first call into this module, with no lock of it held, and
/// [`ahead`] finds the pool there.
fn ahead_thread() -> Option<&'static AheadQueue> {
    static POOL: OnceLock<Option<AheadQueue>> = OnceLock::new();
    POOL.get_or_init(|| {
        let workers = ahead_pool_workers(crate::work_queue::available_parallelism());
        crate::work_queue::spawn_pool(
            "larp-mips-ahead",
            workers,
            Some(AHEAD_PLACES),
            AHEAD_BACKLOG,
            crate::host::frame_thread,
            |hosted: Weak<Hosted>| {
                if let Err(skip) = make_ahead_of(
                    hosted,
                    crate::commit_pressure::current(),
                    Hosted::settled,
                    Hosted::make_ahead,
                ) {
                    AHEAD_SKIPS.record_worker_skip(skip);
                }
            },
        )
    })
    .as_ref()
}

/// Textures left to the drain because the queue of the worker pool that makes
/// them ahead had no place ([`ahead`]). Written under the queue's lock
/// ([`OPS`]), so by one thread at a time; in diagnostics builds, for the drain
/// line (`crate::texevents::DrainStats`).
#[cfg(feature = "diagnostics")]
static AHEAD_NO_PLACE: AtomicU64 = AtomicU64::new(0);

/// [`AHEAD_NO_PLACE`] since the start.
#[cfg(feature = "diagnostics")]
pub(crate) fn ahead_no_place() -> u64 {
    AHEAD_NO_PLACE.load(Relaxed)
}

/// One texture for the worker pool that makes textures ahead: made with `make`
/// if commit pressure is not critical, it still lives, and `settled` says none
/// made it yet.
fn make_ahead_of<T>(
    item: Weak<T>,
    pressure: crate::commit_pressure::CommitPressure,
    settled: impl FnOnce(&T) -> bool,
    make: impl FnOnce(&T),
) -> Result<(), AheadSkip> {
    if !ahead_allowed_under(pressure) {
        return Err(AheadSkip::CriticalPressure);
    }
    let Some(item) = item.upgrade() else { return Err(AheadSkip::Dropped) };
    if settled(&item) {
        return Err(AheadSkip::Settled);
    }
    make(&item);
    Ok(())
}

/// What waits for the submission about to start, in order.
pub(crate) fn take() -> Vec<Op> {
    let _zone = larp_tracy::zone_fine!("mips: take queued operations");
    std::mem::take(&mut *OPS.lock().unwrap_or_else(|e| e.into_inner()))
}

/// The record of `handle`, or the premise its use breaks: not of a
/// handle's shape or never handed out ([`UNKNOWN`]), released ([`STALE`]).
fn record(m: &mut Mips, handle: u64) -> Result<&mut Record, usize> {
    record_in(&mut m.slots, handle)
}

/// [`record`], in the handles' slots alone (beside the store).
fn record_in(slots: &mut [Slot], handle: u64) -> Result<&mut Record, usize> {
    let (index, generation) = parts(handle).ok_or(UNKNOWN)?;
    let slot = slots.get_mut(index as usize).ok_or(UNKNOWN)?;
    if generation == 0 {
        return Err(UNKNOWN);
    }
    if slot.generation != generation {
        return Err(STALE);
    }
    slot.record.as_mut().ok_or(STALE)
}

/// Opens a change of `r` to the levels from `first` on, bringing `new`:
/// with the store's texture of its name if it has one (no read), else a
/// texture of its own.
fn open_change(store: &mut Store, r: &mut Record, first: u32, new: (u32, u32)) {
    let shape = crate::texevents::handle_shape(&r.key, first);
    let name = r.range.content.filter(|_| !r.range.cpu_read).map(|c| Name { path: c.path, index: c.index, first });
    let found = match (&shape, name) {
        (Some(_), Some(name)) => store.find(name, &r.key, r.range.texinfo),
        _ => None,
    };
    let (hosted, found, found_hashes) = match found {
        Some((hosted, hashes)) => (Some(hosted), true, hashes),
        None => (shape.as_deref().and_then(Hosted::for_handle), false, None),
    };
    if shape.is_none() {
        premise(PLACE, || {
            format!(
                "the layout library knows no console layout of texinfo {:#x}'s description (class {:#x}): its levels \
                 are not uploaded",
                r.range.texinfo, r.range.class
            )
        });
    }
    let id = r.next_change;
    r.next_change += 1;
    r.target = first;
    r.changes.push_back(Change {
        id,
        first,
        new,
        shape,
        hosted,
        open: 0,
        issued: false,
        done: BTreeSet::new(),
        name,
        found,
        found_hashes,
        hashes: Hashes::new(),
    });
}

/// The levels of `r`'s description.
fn levels_of(r: &Record) -> u32 {
    crate::texevents::handle_shape(&r.key, 0).map_or(0, |s| s.layout().desc.mips)
}

/// A handle for `range`, with a host texture of its levels being filled: the
/// change is open until [`issued`]. Never 0.
pub fn hand_out(range: &Range) -> u64 {
    add(if range.kind == Kind::Whole { HANDED_WHOLE } else { HANDED_IN_PLACE }, 1);
    let key = crate::resource::placed_desc_key(&range.desc);
    if range.content.is_none() && !range.cpu_read {
        let texinfo = range.texinfo;
        premise(KEPT_UNNAMED, || format!("texinfo {texinfo:#x} handed out with no name: its textures are not kept"));
    }
    let mut record = Record {
        range: *range,
        key,
        shown: None,
        shown_name: None,
        shown_whole: false,
        shown_hashes: None,
        target: range.first,
        changes: VecDeque::new(),
        next_change: 0,
        cpu_slices: BTreeMap::new(),
        cpu_image: None,
        loaded: None,
    };
    let mips = levels_of(&record);
    with_mips(|m| {
        open_change(&mut m.store, &mut record, range.first, (range.first, mips.max(range.first)));
        insert(m, record)
    })
}

/// `record` under a handle of its own: [`HANDLE`] (no record's) when every
/// index is in use.
fn insert(m: &mut Mips, record: Record) -> u64 {
    let index = match m.free.pop_front() {
        Some(i) => i,
        None if m.slots.len() < 1 << INDEX_BITS => {
            m.slots.push(Slot { generation: 1, record: None });
            m.slots.len() as u32 - 1
        }
        None => {
            premise(UNKNOWN, || "every handle index is in use: a handle of no record is handed out".into());
            let_go(&mut m.store, &record);
            return HANDLE;
        }
    };
    let slot = &mut m.slots[index as usize];
    slot.record = Some(record);
    handle_of(index, slot.generation)
}

/// The record of a mip handle, or the premise its use breaks ([`record`]'s,
/// or [`OTHER_KIND`] for a loaded handle).
fn mip_record(m: &mut Mips, handle: u64) -> Result<&mut Record, usize> {
    record(m, handle).and_then(|r| if r.loaded.is_some() { Err(OTHER_KIND) } else { Ok(r) })
}

/// `handle`'s record goes and its index is free: a handle used from now on
/// names no record. Its registry entry leaves with it
/// (`crate::texevents::handle_released`, under the handles' lock: a change
/// that completes on a worker finds the record gone, and shows nothing at
/// the handle again).
fn free(m: &mut Mips, handle: u64) {
    let Some((index, _)) = parts(handle) else { return };
    let Some(slot) = m.slots.get_mut(index as usize) else { return };
    slot.record = None;
    slot.generation = slot.generation.wrapping_add(1).max(1);
    m.free.push_back(index);
    crate::texevents::handle_released(handle);
}

/// The in-place handle's level set becomes the levels from `first` on
/// (fewer than it holds: a growth, whose new levels' reads follow; more: a
/// drop, with no read). The change is open until [`issued`]; the handle
/// shows its levels as before until the change is complete. A change may be
/// opened while an earlier one of the handle still waits for its reads: they
/// complete in the order they were opened.
pub fn set_levels(handle: u64, first: u32) {
    with_mips(|m| {
        if let Err(kind) = mip_record(m, handle).map(|_| ()) {
            return premise(kind, || format!("set_levels({handle:#x}, {first})"));
        }
        let Ok(r) = record_in(&mut m.slots, handle) else { return };
        let before = r.target;
        add(if first < before { GROWN } else { SHRUNK }, 1);
        open_change(&mut m.store, r, first, (first, before.max(first)));
    });
}

/// Whether the front end makes the storage reads of the handle's open
/// change: not for one whose texture was found in the store (but with
/// [`kept_check`], which reads it to compare). A handle not known reads, as
/// before ([`read_into`] counts it).
pub fn wants_reads(handle: u64) -> bool {
    with_mips(|m| match mip_record(m, handle) {
        Ok(r) => kept_check() || !r.changes.back().is_some_and(|c| !c.issued && c.found),
        Err(_) => true,
    })
}

/// The front end made no read of `len` bytes for a change answered from
/// the store (counted).
pub fn not_read(len: u64) {
    add(READS_SAVED, 1);
    add(READ_BYTES_SAVED, len);
}

/// The destination of one read of the handle's open change: real memory of
/// `len` bytes, for the bytes the title's memory held from `offset` (from
/// the value of the memory field) on. The title's read is issued with this
/// address; the bytes that land in it are this module's. Never null: for a
/// handle not known, or with no open change, the bytes are dropped when they
/// have landed (counted, said once).
pub fn read_into(handle: u64, offset: u64, len: u64) -> *mut u8 {
    if len == 0 {
        return std::ptr::NonNull::<u8>::dangling().as_ptr();
    }
    add(READS, 1);
    add(READ_BYTES, len);
    // Made (and zeroed) before the lock: every way through below keeps it,
    // and zeroing megabytes under `MIPS` held up the other threads.
    let memory = Memory::zeroed(len as usize);
    with_mips(move |m| {
        let mut check = None;
        let change = match mip_record(m, handle) {
            Err(kind) => {
                premise(kind, || format!("read_into({handle:#x}, {offset:#x}, {len:#x})"));
                None
            }
            Ok(r) => {
                if offset.saturating_add(len) > r.range.size {
                    let size = r.range.size;
                    premise(PLACE, || {
                        format!("a read {offset:#x}+{len:#x} of handle {handle:#x} runs past its range of {size:#x} bytes")
                    });
                }
                let (key, kind, shifted) = (r.key, r.range.kind, r.range.shifted);
                match r.changes.back_mut().filter(|c| !c.issued) {
                    // A change answered from the store: read only for the
                    // check, which the change does not wait for.
                    Some(c) if c.found => {
                        if let (true, Some(name), Some(shape), Some(hosted)) =
                            (kept_check(), c.name, c.shape.clone(), c.hosted.clone())
                        {
                            check = Some(Box::new(Check {
                                name,
                                key,
                                kind,
                                shifted,
                                first: c.first,
                                new: c.new,
                                shape,
                                hosted,
                                expected: c.found_hashes.clone(),
                            }));
                        } else {
                            premise(KEPT_READ, || {
                                format!("read_into({handle:#x}, {offset:#x}, {len:#x}) of a change answered from the store")
                            });
                        }
                        None
                    }
                    Some(c) => {
                        c.open += 1;
                        Some(c.id)
                    }
                    None => {
                        premise(NO_CHANGE, || format!("read_into({handle:#x}, {offset:#x}, {len:#x}) with no change open"));
                        None
                    }
                }
            }
        };
        let at = memory.at;
        m.buffers.insert(
            at as usize,
            Buffer { handle, change, offset, memory, landed: BTreeMap::new(), covered: 0, failed: false, check },
        );
        BUFFERS.fetch_add(1, Relaxed);
        at
    })
}

/// Every read of the handle's open change has been asked for
/// ([`read_into`]): the change is complete when they have all landed, at
/// once if there is none.
pub fn issued(handle: u64) {
    with_mips(|m| {
        if let Err(kind) = mip_record(m, handle).map(|_| ()) {
            return premise(kind, || format!("issued({handle:#x})"));
        }
        let Ok(r) = record_in(&mut m.slots, handle) else { return };
        match r.changes.iter_mut().rev().find(|c| !c.issued) {
            Some(c) => c.issued = true,
            None => return premise(NO_CHANGE, || format!("issued({handle:#x}) with no change open")),
        }
        advance(&mut m.store, handle, r);
    });
}

/// Whether a read into the handle is still to land (the title's question
/// before it releases or drops: `tex_mip_release_ready_q`,
/// `tex_mip_drop_ready_q` are true when this is false).
pub fn reads_pending(handle: u64) -> bool {
    with_mips(|m| match mip_record(m, handle) {
        Ok(r) => r.changes.iter().any(|c| c.open > 0),
        Err(kind) => {
            premise(kind, || format!("reads_pending({handle:#x})"));
            false
        }
    })
}

/// The handle is the title's no longer. Its texture is freed when no
/// submission in flight can read it and no slot shows it.
pub fn release(handle: u64) {
    with_mips(|m| {
        let pending = match mip_record(m, handle) {
            Ok(r) => r.changes.iter().any(|c| c.open > 0),
            Err(kind) => return premise(kind, || format!("release({handle:#x})")),
        };
        if pending {
            premise(UNLANDED, || format!("handle {handle:#x} released with reads still to land (dropped as they land)"));
        }
        add(RELEASED, 1);
        if let Ok(r) = record_in(&mut m.slots, handle) {
            let_go(&mut m.store, r);
        }
        free(m, handle);
    });
}

/// The store's textures `r` uses (its found changes', the one it shows) are
/// let go: those no other user holds are kept ([`Store::release`]).
fn let_go(store: &mut Store, r: &Record) {
    for c in r.changes.iter().filter(|c| c.found) {
        if let (Some(name), Some(hosted)) = (c.name, &c.hosted) {
            store.release(name, hosted);
        }
    }
    if let (Some(name), Some((_, _, hosted))) = (r.shown_name, &r.shown) {
        store.release(name, hosted);
    }
}

/// The title's view write for a texture whose memory field is a handle: the
/// arguments of the console's device method 0x230 as the title's view writer
/// built them (`resource` the texture's description, `desc` the view's, with
/// the handle where the address was: words 10 and 11), and the slot. The
/// slot is made at the next submission after the texture's copies; a handle
/// with no texture yet, or not known, gets a null slot.
///
/// # Safety
/// `resource` and `desc` are readable for the call; `slot` is a descriptor
/// slot the title owns, or 0.
pub unsafe extern "system" fn view(resource: *const [u32; 14], desc: *const [u32; 16], slot: u64) {
    if resource.is_null() || desc.is_null() {
        premise(UNKNOWN, || "a view of a handle with no description".into());
        return;
    }
    // SAFETY: the caller's descriptions.
    let (resource, desc) = unsafe { (resource.read_unaligned(), desc.read_unaligned()) };
    view_of(&resource, &desc, slot, false);
}

/// [`view`], also for device method 0x230 called with a handle
/// (`via_device`: a view writer the front end does not replace; counted).
pub(crate) fn view_of(resource: &[u32; 14], desc: &[u32; 16], slot: u64, via_device: bool) {
    let _zone = larp_tracy::zone_fine!("mips: a view of a handle");
    let handle = u64::from(desc[10]) | u64::from(desc[11]) << 32;
    add(if via_device { VIEWS_DEVICE } else { VIEWS }, 1);
    let first = crate::resource::first_mip(desc);
    with_mips(|m| match record(m, handle) {
        Err(kind) => premise(kind, || format!("a view of {handle:#x} at slot {slot:#x}")),
        Ok(r) => {
            if crate::resource::placed_desc_key(resource) != r.key {
                let (texinfo, class) = (r.range.texinfo, r.range.class);
                premise(OTHER_DESC, || {
                    format!(
                        "a view of handle {handle:#x} (texinfo {texinfo:#x}, class {class:#x}) with description \
                         {resource:x?}, not the handle's {:x?}",
                        r.key
                    )
                });
            }
            // Levels below those shown that a change still on its way
            // brings: the title swapped them in before their reads landed.
            if let Some((shown, ..)) = r.shown
                && first < shown
                && r.changes.iter().any(|c| c.first <= first)
            {
                premise(UNLANDED, || {
                    format!("a view of handle {handle:#x} from level {first}, whose reads have not all landed (shown from {shown})")
                });
            }
        }
    });
    if slot != 0 {
        crate::descriptor::write_mip_view(slot, View::Placed(false, *resource, *desc));
    }
}


/// Where a storage request's destination `[at, at + len)` lies.
pub enum Destination {
    /// In title memory (none of this module's).
    Title,
    /// Inside a transient buffer ([`read_into`]): written there, in the
    /// memory the hold keeps until the request has ended ([`landed`]).
    Buffer(Hold),
    /// At a handle, or partly inside a buffer: no memory to write (counted,
    /// said once).
    Refused,
}

/// Where the storage queue writes a request's bytes, asked when the request
/// is enqueued and kept with it to its end (`larp_hle` dstorage
/// `enqueue_request`, `into_destination`, [`landed`]): from then on the
/// request names the memory, so a buffer's memory is held from then on.
pub fn destination(at: usize, len: usize) -> Destination {
    if is_handle(at as u64) {
        premise(OUTSIDE, || format!("a read names {at:#x}+{len:#x}: a handle, as its destination"));
        return Destination::Refused;
    }
    if BUFFERS.load(Relaxed) == 0 {
        return Destination::Title;
    }
    let end = at.saturating_add(len);
    let found = with_mips(|m| {
        let before = m.buffers.range(..=at).next_back().filter(|&(&a, b)| a + b.memory.len > at);
        let after = m.buffers.range(at..end).next().filter(|&(&a, _)| a > at);
        match (before, after) {
            (Some((&a, b)), None) if end <= a + b.memory.len => {
                Some(Destination::Buffer(Hold { memory: b.memory.clone(), from: at - a, len }))
            }
            (None, None) => Some(Destination::Title),
            _ => None,
        }
    });
    found.unwrap_or_else(|| {
        premise(OUTSIDE, || format!("a read into {at:#x}+{len:#x} runs past a mip handle's buffer"));
        Destination::Refused
    })
}

/// Adds `[from, to)` to `landed` (a buffer's pieces landed: disjoint ranges,
/// start to end), joined with those it meets or touches: the bytes it adds
/// to those covered, and whether it meets bytes already landed.
fn cover(landed: &mut BTreeMap<usize, usize>, from: usize, to: usize) -> (usize, bool) {
    let joined: Vec<(usize, usize)> =
        landed.range(..=to).rev().take_while(|&(_, &end)| end >= from).map(|(&s, &e)| (s, e)).collect();
    let (mut start, mut end, mut before, mut twice) = (from, to, 0, false);
    for (s, e) in joined {
        landed.remove(&s);
        twice |= s < to && e > from;
        before += e - s;
        start = start.min(s);
        end = end.max(e);
    }
    landed.insert(start, end);
    (end - start - before, twice)
}

/// A storage request into `into` ended, `ok` or failed (`larp_hle`
/// dstorage, on the worker, before the status entry after it is written).
/// If that lies in a transient buffer, the bytes it names are landed; the
/// buffer whose every byte has then landed is detiled here and its uploads
/// queued, and the changes this completes are completed here. The request's
/// hold on the buffer's memory goes at the end.
pub fn landed(into: Destination, ok: bool) {
    let Destination::Buffer(hold) = into else { return };
    if hold.len == 0 {
        return;
    }
    // The buffer, once all its bytes have landed, with what its change
    // needs for the detiling (or, a read for the check, the found texture).
    enum Work {
        Change { id: u64, shape: Arc<Shape>, hosted: Arc<Hosted>, new: (u32, u32), cpu: bool, image: Image, origin: (Kind, bool) },
        Check(Box<Check>, Image),
    }
    type Image = Option<(Option<larp_formats::texture::Layout>, u32)>;
    let complete = with_mips(|m| {
        // The hold keeps the memory, so no other buffer starts at its
        // address: the entry there, if any, is the hold's buffer. None: every
        // byte of it had landed before, all this request's among them.
        let start = hold.memory.at as usize;
        let (from, len) = (hold.from, hold.len);
        let Some(b) = m.buffers.get_mut(&start) else {
            premise(OUTSIDE, || {
                format!("a request of {len:#x} bytes at {from:#x} of a buffer at {start:#x} landed after all its bytes had")
            });
            return None;
        };
        let size = b.memory.len;
        if from + len > size {
            // (Not by `destination`, which refuses it: its bytes are not
            // counted.)
            let handle = b.handle;
            premise(OUTSIDE, || {
                format!("a request of {len:#x} bytes at {from:#x} of handle {handle:#x}'s buffer of {size:#x} runs past it")
            });
            return None;
        }
        let (added, twice) = cover(&mut b.landed, from, from + len);
        b.covered += added;
        b.failed |= !ok;
        if twice {
            let handle = b.handle;
            premise(OUTSIDE, || {
                format!(
                    "a request of {len:#x} bytes at {from:#x} of handle {handle:#x}'s buffer of {size:#x} brings bytes \
                     that had landed (requests that overlap): counted once"
                )
            });
        }
        if b.covered < size {
            return None;
        }
        let mut b = m.buffers.remove(&start)?;
        BUFFERS.fetch_sub(1, Relaxed);
        let handle = b.handle;
        if b.failed {
            premise(UNLANDED, || format!("a read into handle {handle:#x}'s buffer failed: its levels are not uploaded"));
        }
        // A read for the check alone: compared whether the handle lives or
        // not, with no change to wait for it.
        if let Some(check) = b.check.take() {
            if b.failed {
                return None;
            }
            let image = (check.shifted && check.first > 0).then(|| (shifted_layout(&check.key, check.first), check.first));
            return Some((b, Work::Check(check, image)));
        }
        let Ok(r) = record_in(&mut m.slots, handle) else { return None };
        let id = b.change?;
        let cpu = r.range.cpu_read;
        let origin = (r.range.kind, r.range.shifted);
        let c = r.changes.iter_mut().find(|c| c.id == id)?;
        if let (Some(shape), Some(hosted), false) = (c.shape.clone(), c.hosted.clone(), b.failed) {
            let image = (r.range.shifted && c.first > 0).then(|| (shifted_layout(&r.key, c.first), c.first));
            return Some((b, Work::Change { id, shape, hosted, new: c.new, cpu, image, origin }));
        }
        // (Nothing to detile: the change goes on without it.)
        c.open -= 1;
        advance(&mut m.store, handle, r);
        None
    });
    let Some((b, work)) = complete else { return };
    let handle = b.handle;
    let shifted_image = |image: Image| match image {
        Some((Some(layout), first)) => Some((layout, first)),
        Some((None, first)) => {
            premise(PLACE, || {
                format!(
                    "the layout library knows no console layout of handle {handle:#x}'s description shifted to level \
                     {first}: its read is detiled by the full one"
                )
            });
            None
        }
        None => None,
    };
    // SAFETY: every byte of it has landed.
    let bytes = unsafe { b.memory.bytes() };
    let (id, d, shape, new, origin) = match work {
        Work::Check(check, image) => {
            let image = shifted_image(image);
            let d = detile(&check.shape, &check.hosted, check.new, b.offset, bytes, false, image.as_ref(), DETILED_BYTES, true);
            // (Its upload is not queued: the found texture stays as it is.)
            compare(&check, handle, &d.hashes);
            return;
        }
        Work::Change { id, shape, hosted, new, cpu, image, origin } => {
            let image = shifted_image(image);
            let d = detile(&shape, &hosted, new, b.offset, bytes, cpu, image.as_ref(), DETILED_BYTES, kept_check());
            (id, d, shape, new, origin)
        }
    };
    if d.misplaced {
        let (offset, size) = (b.offset, b.memory.len);
        premise(PLACE, || {
            format!(
                "a read {offset:#x}+{size:#x} of handle {handle:#x} does not hold whole the levels {}..{} it brings where \
                 the layout puts them (size {:#x}, slice size {:#x}, {} slices, {:?}, thick {}, {} samples): what it \
                 does not hold whole is not uploaded",
                new.0,
                new.1,
                shape.layout().size,
                shape.layout().slice_size,
                shape.layout().slices,
                shape.layout().desc.dimension,
                shape.layout().thick,
                shape.layout().desc.samples,
            )
        });
    }
    // The buffer goes here, its bytes in upload memory: the map's reference
    // to its memory with it, which the memory outlives while a request still
    // holds it.
    drop(b);
    with_mips(|m| {
        let Ok(r) = record_in(&mut m.slots, handle) else { return };
        // Queued under the handles' lock, before a completion it allows.
        if let Some(upload) = d.upload {
            queue([upload]);
        }
        for (slice, image) in d.cpu {
            r.cpu_slices.insert(slice, image);
        }
        if r.range.cpu_read && r.cpu_image.is_none() {
            r.cpu_image = cpu_image_of(r, &shape);
        }
        let Some(c) = r.changes.iter_mut().find(|c| c.id == id) else { return };
        c.done.extend(d.done);
        c.hashes.extend(d.hashes.into_iter().map(|(piece, hash)| (piece, (hash, origin.0, origin.1))));
        c.open -= 1;
        advance(&mut m.store, handle, r);
    });
}

/// `D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT`.
const PLACEMENT: u64 = 512;

/// What a buffer's detiling made.
struct Detiled {
    upload: Option<Op>,
    /// The upload memory's mapping, from the start of its buffer (the
    /// footprints' offsets are from there): null with no upload.
    base: *const u8,
    /// The pieces detiled, (level, slice).
    done: Vec<(u32, u32)>,
    /// A level the change brings lies partly in the buffer, or none whole.
    misplaced: bool,
    /// Level 0's slices as plain images, for [`cpu_image`].
    cpu: Vec<(u32, Vec<u8>)>,
    /// Asked for ([`kept_check`]): a hash of each piece detiled, (level,
    /// slice).
    hashes: Vec<((u32, u32), u64)>,
}

/// A hash of a piece detiled into upload memory at `data` (its footprint's
/// offset from there): the bytes of its rows, not the rows' padding.
///
/// # Safety
/// `data` holds the footprint.
unsafe fn piece_hash(data: *const u8, f: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT, rows: u32, row_bytes: u64) -> u64 {
    let mut h = blake3::Hasher::new();
    let (rows, pitch) = (rows as usize, f.Footprint.RowPitch as usize);
    for row in 0..f.Footprint.Depth as usize * rows {
        // SAFETY: the caller's.
        h.update(unsafe { std::slice::from_raw_parts(data.add(f.Offset as usize + row * pitch), row_bytes as usize) });
    }
    let bytes = h.finalize();
    u64::from_le_bytes(bytes.as_bytes()[..8].try_into().expect("eight bytes"))
}

/// The console layout of the description `key` shifted to start at level
/// `first`, as the title shifts it (`desc_rewrite_texture_srv_mip_range`
/// 0x144ECC6C6: the width and the height shifted right by `first`, `first`
/// levels fewer).
fn shifted_layout(key: &[u32; 14], first: u32) -> Option<larp_formats::texture::Layout> {
    let mut k = *key;
    let width = ((u64::from(k[5]) << 32) | u64::from(k[4])) >> (first & 0x3F);
    k[4] = width as u32;
    k[5] = (width >> 32) as u32;
    k[6] >>= first & 0x1F;
    let levels = ((k[7] >> 16) as u16).wrapping_sub(first as u16);
    k[7] = (k[7] & 0xFFFF) | (u32::from(levels) << 16);
    crate::resource::placed_layout(&k)
}

/// Where the layout puts level `level` of slice `slice` in the range's
/// image: `[start, end)`.
fn place(layout: &larp_formats::texture::Layout, level: u32, slice: u32) -> (u64, u64) {
    let m = &layout.mips[level as usize];
    let start = u64::from(slice) * layout.slice_size + m.offset;
    let extent = match m.tail {
        Some(_) => layout.alignment,
        None => u64::from(m.pitch) * u64::from(m.rows) * u64::from(layout.desc.element_bytes),
    };
    (start, start + extent)
}

/// The subresource of `hosted` (of `shape`) that holds title level `level`
/// of slice `slice`, if it holds it.
fn subresource(shape: &Shape, hosted: &Hosted, level: u32, slice: u32) -> Option<u32> {
    let (base, held) = shape.levels();
    if level < held.max(base) {
        return None;
    }
    let d = hosted.desc();
    let mips = u32::from(d.MipLevels).max(1);
    let slices = if d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D { 1 } else { u32::from(d.DepthOrArraySize).max(1) };
    (level - base < mips && slice < slices).then_some(slice * mips + level - base)
}

/// The footprint of subresource `sub` of a texture of description `d`, its
/// rows, the bytes of a row with no padding, and its bytes.
fn footprint(d: &D3D12_RESOURCE_DESC, sub: u32) -> Option<(D3D12_PLACED_SUBRESOURCE_FOOTPRINT, u32, u64, u64)> {
    let host = crate::host::host()?;
    let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
    let (mut rows, mut row_bytes, mut bytes) = (0u32, 0u64, 0u64);
    // SAFETY: outputs for one subresource.
    unsafe {
        host.device.GetCopyableFootprints(
            d,
            sub,
            1,
            0,
            Some(&mut footprint),
            Some(&mut rows),
            Some(&mut row_bytes),
            Some(&mut bytes),
        );
    }
    (bytes != u64::MAX && bytes > 0).then_some((footprint, rows, row_bytes, bytes))
}

/// `layout` with the levels `pieces` names of slice `slice` placed where they
/// lie in a buffer that holds the range's image from `offset`, `len` bytes:
/// one slice of the buffer's size, those levels at their offsets in it (the
/// others at 0, never detiled from it). Its detiling of a level reads the
/// level's bytes where the full layout's would read them in the image.
fn relocated(
    layout: &larp_formats::texture::Layout,
    slice: u32,
    offset: u64,
    len: u64,
    pieces: &[(u32, u32)],
    shift: u32,
) -> larp_formats::texture::Layout {
    let mut r = layout.clone();
    r.slices = 1;
    r.slice_size = len;
    r.size = len;
    for (level, m) in r.mips.iter_mut().enumerate() {
        m.offset = if pieces.contains(&(level as u32 + shift, slice)) { place(layout, level as u32, slice).0 - offset } else { 0 };
    }
    r
}

/// Places `footprint` at `total` aligned to [`PLACEMENT`] and returns the new
/// upload end covering both `min_bytes` and `part_slice_bytes`.
fn place_detile_part(
    total: u64,
    footprint: &mut D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    rows: u32,
    min_bytes: u64,
) -> Option<u64> {
    let aligned = total.checked_next_multiple_of(PLACEMENT)?;
    let part_bytes = crate::texture::part_slice_bytes(footprint, rows)?.max(min_bytes);
    let end = aligned.checked_add(part_bytes)?;
    footprint.Offset = aligned;
    Some(end)
}

/// Detiles the levels of `new` whose bytes lie whole in a buffer holding the
/// range's image from `offset` (`bytes`) into upload memory, as uploads into
/// `hosted`, of `shape`. A buffer that holds the whole image is detiled by
/// the layout as it is, whatever its kind (a volume's one level set, read
/// whole). A buffer that holds a part of it is cut by the levels' places,
/// for which the layout's slices must be the title's: one after the other,
/// every level of a slice in it (not 3D, thick or several samples).
///
/// `image`: the layout the range's bytes are in and the title level its
/// level 0 is, where that is not the texture's own ([`Range::shifted`]).
/// The bytes detiled are counted in `count`. With `hashes`, each piece
/// detiled is hashed ([`Detiled::hashes`]).
#[allow(clippy::too_many_arguments)]
fn detile(
    shape: &Shape,
    hosted: &Arc<Hosted>,
    new: (u32, u32),
    offset: u64,
    bytes: &[u8],
    cpu: bool,
    image: Option<&(larp_formats::texture::Layout, u32)>,
    count: usize,
    hashes: bool,
) -> Detiled {
    let _zone = larp_tracy::zone!("mips: detile a read");
    let mut d = Detiled {
        upload: None,
        base: std::ptr::null(),
        done: Vec::new(),
        misplaced: false,
        cpu: Vec::new(),
        hashes: Vec::new(),
    };
    let (layout, shift) = match image {
        Some((layout, shift)) => (layout, *shift),
        None => (shape.layout(), 0),
    };
    let three_d = layout.desc.dimension == larp_formats::texture::Dimension::Tex3d;
    let len = bytes.len() as u64;
    let end = offset + len;
    let whole = offset == 0 && len >= layout.size;
    if !whole && (layout.thick || three_d || layout.desc.samples != 1) {
        d.misplaced = true;
        return d;
    }
    let slices = if three_d { 1 } else { layout.slices };
    let mut pieces = Vec::new();
    for level in new.0.max(shift)..new.1.min(layout.desc.mips + shift) {
        for slice in 0..slices {
            if whole {
                pieces.push((level, slice));
                continue;
            }
            let (a, b) = place(layout, level - shift, slice);
            if a >= offset && b <= end {
                pieces.push((level, slice));
            } else if a < end && b > offset {
                d.misplaced = true;
            }
        }
    }
    if pieces.is_empty() {
        d.misplaced = true;
        return d;
    }
    // Each piece's footprint in the upload memory, from its start.
    let mut parts = Vec::with_capacity(pieces.len());
    let mut total = 0u64;
    for &(level, slice) in &pieces {
        let Some(sub) = subresource(shape, hosted, level, slice) else {
            d.misplaced = true;
            continue;
        };
        let Some((mut f, rows, row_bytes, n)) = footprint(hosted.desc(), sub) else {
            d.misplaced = true;
            continue;
        };
        let Some(next_total) = place_detile_part(total, &mut f, rows, n) else {
            d.misplaced = true;
            continue;
        };
        total = next_total;
        parts.push((level, slice, sub, f, rows, row_bytes));
    }
    if parts.is_empty() {
        return d;
    }
    let Some(cut) = crate::texevents::upload_memory(total) else {
        add(NO_UPLOAD, 1);
        return d;
    };
    let mut copies = Vec::with_capacity(parts.len());
    let slices: BTreeSet<u32> = parts.iter().map(|p| p.1).collect();
    for slice in slices {
        // (The title's slice in the layout as it is; the one slice of a
        // relocated one.)
        // Whole reads already use the full layout. Borrow it instead of
        // cloning its mip metadata once per array/cube slice.
        let relocated_layout;
        let (r, in_layout) = if whole {
            (layout, slice)
        } else {
            relocated_layout = relocated(layout, slice, offset, len, &pieces, shift);
            (&relocated_layout, 0)
        };
        let these: Vec<&(u32, u32, u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT, u32, u64)> =
            parts.iter().filter(|p| p.1 == slice).collect();
        let detile_parts: Vec<crate::texture::Part> = these
            .iter()
            .map(|&&(mip, _, _, footprint, rows, _)| crate::texture::Part { mip: mip - shift, slice: in_layout, footprint, rows })
            .collect();
        if !crate::texture::detile_into(r, bytes, cut.data, &detile_parts) {
            add(NOT_DETILED, 1);
            continue;
        }
        for &&(level, slice, sub, f, rows, row_bytes) in &these {
            d.done.push((level, slice));
            if hashes {
                // SAFETY: the upload memory holds the footprint, written by
                // the detiling just now.
                let hash = unsafe { piece_hash(cut.data, &f, rows, row_bytes) };
                d.hashes.push(((level, slice), hash));
            }
            add(count, u64::from(f.Footprint.RowPitch) * u64::from(rows) * u64::from(f.Footprint.Depth));
            let mut f = f;
            f.Offset += cut.offset;
            copies.push((sub, f));
        }
        // The title's CPU reads level 0: a plain image of it, tight rows.
        if cpu && these.iter().any(|p| p.0 == 0) {
            let m = &layout.mips[0];
            let row_bytes = m.width as usize * layout.desc.element_bytes as usize;
            let mut image = vec![0u8; row_bytes * m.height as usize];
            let slice_bytes = image.len();
            if r.detile(bytes, 0, in_layout, &mut image, row_bytes, slice_bytes).is_ok() {
                d.cpu.push((slice, image));
            }
        }
    }
    if !copies.is_empty() {
        d.base = cut.data.wrapping_sub(cut.offset as usize).cast_const();
        d.upload = Some(Op::Upload {
            into: hosted.clone(),
            buffer: cut.buffer,
            copies,
            arena: cut.arena,
            pin: cut.pin,
        });
    }
    d
}

/// The plain image of level 0 of `r` (of `shape`'s layout), once each of its
/// slices was detiled.
fn cpu_image_of(r: &mut Record, shape: &Shape) -> Option<CpuImage> {
    let layout = shape.layout();
    if (r.cpu_slices.len() as u32) < layout.slices {
        return None;
    }
    let m = layout.mips.first()?;
    let slices = std::mem::take(&mut r.cpu_slices);
    let bytes: Vec<u8> = slices.into_values().flatten().collect();
    Some(CpuImage {
        bytes: bytes.into(),
        width: layout.desc.width,
        height: layout.desc.height,
        depth: layout.slices,
        row_bytes: m.width * layout.desc.element_bytes,
        rows: m.height,
    })
}

/// Completes `r`'s changes that are complete, oldest first: each only once
/// the one before it is.
fn advance(store: &mut Store, handle: u64, r: &mut Record) {
    while r.changes.front().is_some_and(|c| c.issued && c.open == 0) {
        let Some(c) = r.changes.pop_front() else { break };
        complete(store, handle, r, c);
    }
}

/// The change `c` of `handle` is complete: the levels it keeps are copied on
/// the card from the texture the handle shows into its own, which the
/// handle shows from now on, and the drain makes the slots showing the
/// handle again after those copies. Its texture enters the store if it
/// holds every piece of its levels; the texture shown before is let go
/// ([`Store::release`]). A change found in the store shows its texture with
/// no copy (module comment, "Kept textures": the order).
fn complete(store: &mut Store, handle: u64, r: &mut Record, c: Change) {
    let (Some(shape), Some(hosted)) = (c.shape, c.hosted) else { return };
    if c.found {
        let Some(name) = c.name else { return };
        // The texture it shows already: the change's hold is let go.
        if r.shown.as_ref().is_some_and(|(_, _, h)| Arc::ptr_eq(h, &hosted)) {
            store.release(name, &hosted);
            return;
        }
        exchange(handle, r, c.first, shape.clone(), hosted.clone(), Vec::new());
        if let (Some(old_name), Some((_, _, old))) = (r.shown_name, &r.shown) {
            store.release(old_name, old);
        }
        r.shown = Some((c.first, shape, hosted));
        (r.shown_name, r.shown_whole, r.shown_hashes) = (Some(name), true, c.found_hashes);
        return;
    }
    let layout = shape.layout();
    let slices = if layout.desc.dimension == larp_formats::texture::Dimension::Tex3d { 1 } else { layout.slices };
    let missing = (c.new.0..c.new.1.min(layout.desc.mips))
        .flat_map(|level| (0..slices).map(move |slice| (level, slice)))
        .filter(|p| !c.done.contains(p))
        .count();
    if missing > 0 {
        premise(PLACE, || {
            format!(
                "handle {handle:#x}: {missing} of the (level, slice) pieces of levels {}..{} it brings were in no read \
                 whole: not uploaded",
                c.new.0, c.new.1
            )
        });
    }
    // The levels it holds already, with nothing brought: no change.
    if c.new.0 == c.new.1 && r.shown.as_ref().is_some_and(|(first, ..)| *first == c.first) {
        return;
    }
    // Whether it will hold every piece of its levels, and their hashes.
    let mut whole = missing == 0;
    let mut hashes = c.hashes;
    let mut ops = Vec::new();
    let kept: Vec<u32> = (c.first..layout.desc.mips).filter(|l| !(c.new.0..c.new.1).contains(l)).collect();
    if !kept.is_empty() {
        match &r.shown {
            Some((_, old_shape, old)) => {
                whole &= r.shown_whole;
                let mut subresources = Vec::new();
                let mut lacking = 0;
                let mut bytes = 0;
                for &level in &kept {
                    for slice in 0..slices {
                        match (subresource(old_shape, old, level, slice), subresource(&shape, &hosted, level, slice)) {
                            (Some(from), Some(to)) => {
                                subresources.push((from, to));
                                bytes += footprint(hosted.desc(), to).map_or(0, |f| f.3);
                                if let Some(&h) = r.shown_hashes.as_ref().and_then(|h| h.get(&(level, slice))) {
                                    hashes.insert((level, slice), h);
                                }
                            }
                            _ => lacking += 1,
                        }
                    }
                }
                if lacking > 0 {
                    whole = false;
                    premise(PLACE, || format!("handle {handle:#x}: {lacking} pieces of the levels it keeps are not in its texture"));
                }
                add(CARD_COPIES, subresources.len() as u64);
                add(CARD_BYTES, bytes);
                if !subresources.is_empty() {
                    ops.push(Op::Copy { from: old.clone(), into: hosted.clone(), subresources });
                }
            }
            None => {
                whole = false;
                premise(PLACE, || {
                    format!("handle {handle:#x} keeps levels {kept:?} it never held (its first change brought none): not uploaded")
                });
            }
        }
    }
    exchange(handle, r, c.first, shape.clone(), hosted.clone(), ops);
    let hashes = kept_check().then(|| Arc::new(hashes));
    let indexed = match c.name {
        Some(name) if whole => store.enter(name, r.key, &hosted, hashes.clone()).then_some(name),
        _ => None,
    };
    if let (Some(old_name), Some((_, _, old))) = (r.shown_name, &r.shown) {
        store.release(old_name, old);
    }
    r.shown = Some((c.first, shape, hosted));
    (r.shown_name, r.shown_whole, r.shown_hashes) = (indexed, whole, hashes);
}

/// `hosted` (of `shape`, from title level `first`) is `handle`'s texture
/// from now on, after `ops`: the registry's entry and the ops under the
/// queue's lock, so a drain takes both or neither (its making of the
/// handle's slots finds the new entry). A texture no drain has sent waits
/// behind the handle's entry until the drain that takes these ops has
/// sent them (`crate::texevents::handle_shows`, `handle_sent`): that drain
/// finds it waiting, as the registry has it before the ops are queued.
fn exchange(handle: u64, r: &Record, first: u32, shape: Arc<Shape>, hosted: Arc<Hosted>, mut ops: Vec<Op>) {
    ops.push(Op::Shows { handle, hosted: hosted.clone() });
    add(EXCHANGED, 1);
    let mut queued = OPS.lock().unwrap_or_else(|e| e.into_inner());
    crate::texevents::handle_shows(handle, r.key, first, shape, hosted);
    put(&mut queued, ops);
}

/// A plain image of a texture's level ([`cpu_image`]: level 0;
/// [`level_image`]: the level asked for): tight rows (of blocks for a
/// block-compressed format), slices in order.
#[derive(Clone, Debug)]
pub struct CpuImage {
    pub bytes: std::sync::Arc<[u8]>,
    /// The level's width and height in texels, and its depth (a volume's)
    /// or slices.
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    /// The bytes of one row (of blocks) in `bytes`, and the rows of a slice.
    pub row_bytes: u32,
    pub rows: u32,
}

/// The plain image of level 0 kept for a handle handed out with
/// [`Range::cpu_read`]; none while level 0 has not been detiled for it.
pub fn cpu_image(handle: u64) -> Option<CpuImage> {
    with_mips(|m| match mip_record(m, handle) {
        Ok(r) => r.cpu_image.clone(),
        Err(kind) => {
            premise(kind, || format!("cpu_image({handle:#x})"));
            None
        }
    })
}

// ---------------------------------------------------------------------------
// Kept textures (module comment).

/// Fallback for untracked pieces. Frames until the allocator is assumed
/// to count the drop as free. A slot can keep the texture for up to
/// `crate::texevents`' two frames of linger, and its memory goes when the
/// submissions running at the drop have finished (`crate::host::retire`).
const GOING_FRAMES: u64 = 3;

mod maintenance;

/// A texture of the store.
struct Stored {
    hosted: Arc<Hosted>,
    /// The description it is of: a name found with another is not taken.
    key: [u32; 14],
    /// The handles that show it and the open changes that took it; none:
    /// kept, at `since` in [`Store::kept`], of `bytes`.
    users: u32,
    since: u64,
    bytes: u64,
    /// With [`kept_check`]: its pieces' hashes.
    hashes: Option<Arc<Hashes>>,
}

/// Every complete mip texture on the card by its name (module comment,
/// "Kept textures"). Under the handles' lock.
#[derive(Default)]
struct Store {
    by_name: HashMap<Name, Stored>,
    /// Keep removed textures alive until `with_locked_mips` releases MIPS.
    deferred: Vec<Arc<Hosted>>,
    /// The kept side, least recently kept first: by when, the name.
    kept: BTreeMap<u64, Name>,
    tick: u64,
    kept_bytes: u64,
    sweep: maintenance::Sweep,
    /// Fallback for non-pooled drops. Pooled pieces are counted by the
    /// allocator through actual destruction, never in both places.
    going: VecDeque<(u64, u64, u64)>,
    /// The frame of the last look at the card's memory ([`Store::trim`]).
    looked: Option<u64>,
    /// The count from [`crate::cardmem::room`] that supplied this limit.
    card_look: u64,
    /// The kept-side ceiling at that look (zero without a budget or override),
    /// at the system's commit pressure then ([`kept_limit_under`]).
    limit: u64,
    /// The same ceiling at no commit pressure ([`kept_limit`]): what a rise
    /// of the pressure before the next look holds the kept side to
    /// ([`Store::trim_for_commit_pressure`]).
    ceiling: u64,
    /// Bytes still needed from later releases to satisfy that look's reserve.
    pressure_need: u64,
    /// Whether the higher automatic ceiling is still active.
    high_tier: bool,
    /// Last system reading from a submission, shared with releases under MIPS.
    headroom: Option<MemoryHeadroom>,
}

impl Store {
    /// The texture of `name` for a change of a handle of description `key`
    /// (texinfo `texinfo`, for the premise), now one of its users, with its
    /// hashes; none: not on the card (counted).
    fn find(&mut self, name: Name, key: &[u32; 14], texinfo: usize) -> Option<(Arc<Hosted>, Option<Arc<Hashes>>)> {
        let Some(s) = self.by_name.get_mut(&name) else {
            add(NOT_FOUND, 1);
            return None;
        };
        if s.key != *key {
            let other = s.key;
            premise(KEPT_OTHER_DESC, || {
                format!("{name:?} (texinfo {texinfo:#x}) asked for with description {key:x?}; the store's is of {other:x?}")
            });
            add(NOT_FOUND, 1);
            return None;
        }
        if s.hosted.unmade() {
            add(NOT_FOUND, 1);
            return None;
        }
        if s.users == 0 {
            self.kept.remove(&s.since);
            self.kept_bytes = self.kept_bytes.saturating_sub(s.bytes);
            add(FROM_KEPT, 1);
        } else {
            add(FROM_SHOWN, 1);
        }
        s.users += 1;
        Some((s.hosted.clone(), s.hashes.clone()))
    }

    /// `hosted`, a complete texture of `name` that a handle shows from now
    /// on, made by a change that was not found: the store's, with that
    /// handle its user, unless a texture of the name has users already (it
    /// was read again while another was on its way: shown, not indexed). A
    /// kept one of the name is dropped for it.
    fn enter(&mut self, name: Name, key: [u32; 14], hosted: &Arc<Hosted>, hashes: Option<Arc<Hashes>>) -> bool {
        if let Some(s) = self.by_name.get(&name) {
            if s.users > 0 {
                add(NOT_INDEXED, 1);
                return false;
            }
            self.kept.remove(&s.since);
            self.kept_bytes = self.kept_bytes.saturating_sub(s.bytes);
            add(SUPERSEDED, 1);
        }
        let entry = Stored { hosted: hosted.clone(), key, users: 1, since: 0, bytes: 0, hashes };
        if let Some(replaced) = self.by_name.insert(name, entry) {
            self.deferred.push(replaced.hosted);
        }
        true
    }

    /// One user of `name`'s texture `hosted` lets it go (a handle released,
    /// another texture shown in its place, a found change discarded). With
    /// none left it is kept, if the host made it; else it leaves the store.
    fn release(&mut self, name: Name, hosted: &Arc<Hosted>) {
        let Some(s) = self.by_name.get_mut(&name).filter(|s| Arc::ptr_eq(&s.hosted, hosted)) else { return };
        s.users = s.users.saturating_sub(1);
        if s.users > 0 {
            return;
        }
        let Some(bytes) = s.hosted.bytes() else {
            if let Some(removed) = self.by_name.remove(&name) {
                self.deferred.push(removed.hosted);
            }
            return;
        };
        self.tick += 1;
        (s.since, s.bytes) = (self.tick, bytes);
        self.kept.insert(self.tick, name);
        self.kept_bytes += bytes;
        add(KEPT_ENTERED, 1);
        self.trim();
    }

    fn update_headroom(&mut self, sample: Option<MemoryHeadroom>) {
        self.headroom = sample;
        // A release may already have checked the budget this frame.
        self.looked = None;
        self.pressure_need = 0;
    }

    /// Drops kept textures, least recently kept first, until the host
    /// textures' heaps have the free space the card's budget asks for
    /// (module comment, "The limit"; the bytes dropped whose textures may
    /// not have gone yet count as free). With no budget reported, only an
    /// explicit cap keeps anything. The ceiling is checked every time a
    /// texture is kept because a frame can release tens of textures.
    fn trim(&mut self) {
        let frame = crate::frame::current();
        let budget = || {
            let _zone = larp_tracy::zone_fine!("mips: check card memory budget");
            let (figures, look) = crate::cardmem::figures_with_room_look();
            (figures, kept_cap(), look)
        };
        let heap_bytes = || {
            let _zone = larp_tracy::zone_fine!("mips: check texture heap usage");
            crate::texheap::sweep_bytes()
        };
        self.trim_with_pressure(
            frame,
            crate::commit_pressure::current(),
            budget,
            crate::host::finished,
            heap_bytes,
            |store, why| store.drop_oldest(frame, why),
        );
    }

    #[cfg(test)]
    fn trim_with(
        &mut self,
        frame: u64,
        budget: impl FnOnce() -> (Option<crate::cardmem::Figures>, Option<u64>, u64),
        finished: impl FnOnce() -> u64,
        heap_bytes: impl FnOnce() -> Option<[u64; 2]>,
        drop_oldest: impl FnMut(&mut Self, crate::cardmem::KeptDrop) -> Option<u64>,
    ) {
        self.trim_with_pressure(
            frame,
            crate::commit_pressure::CommitPressure::Normal,
            budget,
            finished,
            heap_bytes,
            drop_oldest,
        );
    }

    fn trim_with_pressure(
        &mut self,
        frame: u64,
        pressure: crate::commit_pressure::CommitPressure,
        budget: impl FnOnce() -> (Option<crate::cardmem::Figures>, Option<u64>, u64),
        finished: impl FnOnce() -> u64,
        heap_bytes: impl FnOnce() -> Option<[u64; 2]>,
        mut drop_oldest: impl FnMut(&mut Self, crate::cardmem::KeptDrop) -> Option<u64>,
    ) {
        if self.looked == Some(frame) {
            if !self.kept.is_empty() {
                self.trim_to_limit(&mut drop_oldest);
                if self.pressure_need > 0 {
                    // The last look already credited all free and pending bytes.
                    self.trim_for_pressure(Room { free: 0, asked: self.pressure_need }, drop_oldest);
                }
            }
            return;
        }
        // Even an empty submission must cache the ceiling and any deficit
        // so later releases don't have to query the card on a worker.
        let (figures, cap, look) = budget();
        self.card_look = look;
        (self.ceiling, self.high_tier) =
            kept_limit(figures.map(|f| f.target()), self.headroom, self.high_tier, cap);
        self.limit = kept_limit_under(self.ceiling, pressure);
        self.looked = Some(frame);
        self.pressure_need = 0;
        // With a zero ceiling every release adds a drop and leaves kept empty.
        if !self.going.is_empty() {
            let finished = finished();
            self.going.retain(|&(started, at, _)| finished < started || frame < at + GOING_FRAMES);
        }
        let had_kept = !self.kept.is_empty();
        if had_kept {
            self.trim_to_limit(&mut drop_oldest);
        }
        let Some(f) = figures else {
            if had_kept {
                premise(KEPT_NO_BUDGET, || {
                    "the system reports no budget for the card's memory: nothing is kept, or up to LARP_KEPT_MIPS_MB if set"
                        .into()
                });
            }
            return;
        };
        let asked = f.used.saturating_add(f.reserve()).saturating_sub(f.target());
        if asked == 0 {
            return;
        }
        // Snapshot before the block pass. Each new drop is credited once
        // here, even if its whole heap disappears before the next DXGI look.
        let [heaps, taken] = heap_bytes().unwrap_or_default();
        let asked = self.going.iter().fold(asked, |left, g| left.saturating_sub(g.2));
        let dropped = self.compact(frame, f);
        let free = heaps.saturating_sub(taken).saturating_add(dropped);
        self.trim_for_pressure(Room { free, asked }, drop_oldest);
    }

    /// Holds the kept side at once to the last look's ceiling at the
    /// commit `pressure` now ([`kept_limit_under`]), with no new look at the
    /// card: [`Store::trim`] looks once a frame and would keep the limit of
    /// its look until the next. Never raises the limit; the next look sets
    /// it anew. Lowered with nothing kept too: a texture kept later in this
    /// frame is held to it. A texture dropped leaves as at any trim
    /// ([`Store::drop_oldest`]), reducing any cached card-pressure deficit too.
    fn trim_for_commit_pressure(&mut self, pressure: crate::commit_pressure::CommitPressure, frame: u64) {
        self.limit = self.limit.min(kept_limit_under(self.ceiling, pressure));
        if !self.kept.is_empty() {
            self.trim_to_limit(|store, why| store.drop_oldest(frame, why));
        }
    }

    fn trim_to_limit(&mut self, mut drop_oldest: impl FnMut(&mut Self, crate::cardmem::KeptDrop) -> Option<u64>) {
        while let Some(why) = drop_reason(self.limit, self.kept_bytes, None) {
            let Some(bytes) = drop_oldest(self, why) else { break };
            // A fresh look counts pending drops in the pools or going. Between looks
            // they reduce the cached deficit directly.
            self.pressure_need = self.pressure_need.saturating_sub(bytes);
        }
    }

    fn trim_for_pressure(
        &mut self,
        mut room: Room,
        mut drop_oldest: impl FnMut(&mut Self, crate::cardmem::KeptDrop) -> Option<u64>,
    ) {
        while !self.kept.is_empty() {
            let Some(why) = drop_reason(self.limit, self.kept_bytes, Some(room)) else { break };
            let Some(bytes) = drop_oldest(self, why) else { break };
            room.free = room.free.saturating_add(bytes);
        }
        self.pressure_need = room.asked.saturating_sub(room.free);
    }

    /// The least recently kept texture leaves the store (counted, for
    /// `why`): its bytes, none with nothing kept.
    fn drop_oldest(&mut self, frame: u64, why: crate::cardmem::KeptDrop) -> Option<u64> {
        let (&since, _) = self.kept.first_key_value()?;
        self.drop_kept(frame, since, why)
    }

    fn drop_kept(&mut self, frame: u64, since: u64, why: crate::cardmem::KeptDrop) -> Option<u64> {
        let name = self.kept.remove(&since)?;
        let s = self.by_name.remove(&name)?;
        self.kept_bytes = self.kept_bytes.saturating_sub(s.bytes);
        if !s.hosted.placement().is_some_and(crate::texheap::Placement::leaving) {
            self.going.push_back((crate::host::started(), frame, s.bytes));
        }
        add(DROPPED, 1);
        add(DROPPED_BYTES, s.bytes);
        crate::cardmem::kept_dropped(why, s.bytes);
        self.deferred.push(s.hosted);
        Some(s.bytes)
    }
}

/// The heaps' room at a look at the card ([`Store::trim`]): their free
/// bytes (with those dropped that may not have gone yet) and the free bytes
/// the card's target asks for.
#[derive(Clone, Copy)]
struct Room {
    free: u64,
    asked: u64,
}

/// Why the least recently kept texture leaves the store now, with the
/// kept side's ceiling `limit` (zero: nothing is kept) and `kept` bytes
/// kept, and the heaps' `room` at a look at the card; none: it stays. The
/// ceiling is checked first, then any shortfall from the last look.
fn drop_reason(limit: u64, kept: u64, room: Option<Room>) -> Option<crate::cardmem::KeptDrop> {
    use crate::cardmem::KeptDrop;
    if limit == 0 || kept > limit {
        return Some(KeptDrop::Ceiling);
    }
    room.filter(|r| r.free < r.asked).map(|_| KeptDrop::Target)
}

const MIN_RAM: u64 = 30 << 30;

// Only Windows supplies host readings outside tests.
#[cfg_attr(not(windows), allow(dead_code))]
#[derive(Clone, Copy)]
struct MemoryHeadroom {
    total_ram: u64,
    avail_ram: u64,
    commit_headroom: Option<u64>,
}

#[cfg(any(windows, test))]
fn claim_headroom_sample(next: &AtomicU64, now_ms: u64) -> bool {
    const INTERVAL_MS: u64 = 250;
    // The deadline only elects a sampler. MIPS publishes the reading.
    let due = next.load(Relaxed);
    now_ms >= due && next.compare_exchange(due, now_ms + INTERVAL_MS, Relaxed, Relaxed).is_ok()
}

/// Before taking MIPS, skip an unchanged interval (None) or return a new
/// reading, including a failed query (Some(None)) that revokes the higher tier.
#[cfg(windows)]
fn sample_headroom() -> Option<Option<MemoryHeadroom>> {
    use std::sync::atomic::AtomicBool;
    use std::time::Instant;

    static BELOW_MIN_RAM: AtomicBool = AtomicBool::new(false);
    static EPOCH: OnceLock<Instant> = OnceLock::new();
    static NEXT_SAMPLE_MS: AtomicU64 = AtomicU64::new(0);

    sample_headroom_with(
        kept_cap(),
        &BELOW_MIN_RAM,
        &NEXT_SAMPLE_MS,
        || EPOCH.get_or_init(Instant::now).elapsed().as_millis() as u64,
        crate::host::physical_memory,
        crate::host::system_commit,
    )
}

#[cfg(any(windows, test))]
fn sample_headroom_with(
    cap: Option<u64>,
    below_min_ram: &std::sync::atomic::AtomicBool,
    next: &AtomicU64,
    now_ms: impl FnOnce() -> u64,
    physical_memory: impl FnOnce() -> Option<crate::host::PhysicalMemory>,
    system_commit: impl FnOnce() -> Option<(u64, u64)>,
) -> Option<Option<MemoryHeadroom>> {
    if cap.is_some() || below_min_ram.load(Relaxed) || !claim_headroom_sample(next, now_ms()) {
        return None;
    }
    let Some(ram) = physical_memory() else { return Some(None) };
    if ram.total_bytes < MIN_RAM {
        below_min_ram.store(true, Relaxed);
        return Some(None);
    }
    Some(Some(MemoryHeadroom {
        total_ram: ram.total_bytes,
        avail_ram: ram.available_bytes,
        commit_headroom: system_commit().map(|(used, limit)| limit.saturating_sub(used)),
    }))
}

#[cfg(not(windows))]
fn sample_headroom() -> Option<Option<MemoryHeadroom>> {
    None
}

fn allows_high_tier(headroom: Option<MemoryHeadroom>, prev_high_tier: bool) -> bool {
    const ENTER_AVAIL: u64 = 8 << 30;
    const STAY_AVAIL: u64 = 6 << 30;
    const ENTER_COMMIT: u64 = 512 << 20;
    const STAY_COMMIT: u64 = 256 << 20;

    // Windows can grow the page file in small steps even with ample free
    // RAM. Use lower exit thresholds so each step need not flush the cache.
    let (min_avail, min_commit) = if prev_high_tier {
        (STAY_AVAIL, STAY_COMMIT)
    } else {
        (ENTER_AVAIL, ENTER_COMMIT)
    };
    headroom.is_some_and(|m| {
        m.total_ram >= MIN_RAM && m.avail_ram >= min_avail && m.commit_headroom.is_some_and(|h| h >= min_commit)
    })
}

/// The ceiling and whether the higher automatic tier is active. An explicit
/// cap wins even without a budget. Card pressure can still evict earlier in
/// [`Store::trim`], regardless of the ceiling.
fn kept_limit(
    target: Option<u64>,
    headroom: Option<MemoryHeadroom>,
    prev_high_tier: bool,
    cap: Option<u64>,
) -> (u64, bool) {
    const SMALL_TARGET: u64 = 12 << 30;
    const SMALL_CEILING: u64 = 512 << 20;
    const MAX_CEILING: u64 = 2048 << 20;

    if let Some(cap) = cap {
        return (cap, false);
    }
    let Some(target) = target else { return (0, false) };
    if target <= SMALL_TARGET || !allows_high_tier(headroom, prev_high_tier) {
        return ((target / 24).clamp(128 << 20, SMALL_CEILING), false);
    }
    // Reach 10% at 15 GiB without a jump as the budget crosses 12 GiB.
    let ramp = SMALL_CEILING + (target - SMALL_TARGET) / 3;
    (ramp.min(target / 10).min(MAX_CEILING), true)
}

/// The kept-side ceiling `limit` ([`kept_limit`], a launch limit included)
/// at the system's commit `pressure` (`crate::commit_pressure`): as it is
/// when normal, half when tight, nothing kept when critical. A kept texture
/// dropped for it leaves as any other ([`Store::drop_oldest`]): its memory
/// goes once the submissions running at the drop have finished.
fn kept_limit_under(limit: u64, pressure: crate::commit_pressure::CommitPressure) -> u64 {
    use crate::commit_pressure::CommitPressure;
    match pressure {
        CommitPressure::Normal => limit,
        CommitPressure::Tight => limit / 2,
        CommitPressure::Critical => 0,
    }
}

/// `LARP_KEPT_MIPS_MB=<n>`: an optional override of [`kept_limit`], in MiB.
fn kept_cap() -> Option<u64> {
    static CAP: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| {
        let cap = parse_kept_cap(std::env::var("LARP_KEPT_MIPS_MB").ok().as_deref());
        if let Some(bytes) = cap {
            tracing::info!(mb = bytes >> 20, "kept mip levels: no more than this kept (LARP_KEPT_MIPS_MB)");
        }
        cap
    })
}

fn parse_kept_cap(value: Option<&str>) -> Option<u64> {
    let mb: u64 = value?.trim().parse().ok()?;
    Some(mb.min(1 << 20) << 20)
}

#[cfg(test)]
mod kept_cap_tests {
    use super::{AtomicU64, MemoryHeadroom, Mips, Mutex, Name, Store, kept_limit, kept_limit_under, parse_kept_cap};
    use crate::commit_pressure::CommitPressure;
    use std::sync::atomic::AtomicBool;

    const GIB: u64 = 1 << 30;
    const MIB: u64 = 1 << 20;
    const LARGE_CARD: crate::cardmem::Figures = crate::cardmem::Figures { budget: 24 * GIB, system: 24 * GIB, used: 0 };
    const HEALTHY: MemoryHeadroom = MemoryHeadroom {
        total_ram: 30 * GIB,
        avail_ram: 8 * GIB,
        commit_headroom: Some(512 * MIB),
    };

    #[test]
    fn commit_pressure_halves_then_empties_the_kept_side_and_normal_changes_nothing() {
        // Every ceiling kept_limit can give: the floor, a target's, the
        // base top, the high-tier top, a launch limit, none.
        for limit in [128 << 20, 320 << 20, 512 << 20, 1024 << 20, 2048 << 20, 0, u64::MAX] {
            assert_eq!(kept_limit_under(limit, CommitPressure::Normal), limit, "normal: {limit}");
            assert_eq!(kept_limit_under(limit, CommitPressure::Tight), limit / 2, "tight: {limit}");
            assert_eq!(kept_limit_under(limit, CommitPressure::Critical), 0, "critical: {limit}");
        }
        // Base tier: a 7.5 GiB target's 320 MiB.
        let (target, high) = kept_limit(Some(7680 << 20), None, false, None);
        assert!(!high);
        assert_eq!(kept_limit_under(target, CommitPressure::Tight), 160 << 20);
        // High tier: a 24 GiB target's 2048 MiB ceiling halves under Tight.
        let (high_ceiling, high) = kept_limit(Some(24 * GIB), Some(HEALTHY), false, None);
        assert!(high);
        assert_eq!(high_ceiling, 2048 * MIB);
        assert_eq!(kept_limit_under(high_ceiling, CommitPressure::Tight), 1024 * MIB);
        assert_eq!(kept_limit_under(high_ceiling, CommitPressure::Critical), 0);
    }

    #[derive(Default)]
    struct FrozenFrame {
        mips: Mutex<Option<Mips>>,
        trimmed: super::SubmissionTrim,
        next: AtomicU64,
        below_min_ram: AtomicBool,
        ram_queries: usize,
        commit_queries: usize,
        figures_queries: usize,
        locks: usize,
        card_look: u64,
    }

    impl FrozenFrame {
        // The title frame stays fixed while submission time advances.
        const FRAME: u64 = 7;

        fn store(&mut self) -> &mut Store {
            &mut self.mips.get_mut().unwrap().get_or_insert_with(Mips::default).store
        }

        // Stand in for four 512 MiB textures without allocating GPU resources.
        fn fill(&mut self) {
            let store = self.store();
            for index in 1..=4 {
                store.kept.insert(u64::from(index), Name { path: 0, index, first: 0 });
            }
            store.kept_bytes = 2 * GIB;
        }

        fn submit(&mut self, now_ms: u64, reading: MemoryHeadroom, cap: Option<u64>) {
            self.submit_with_card(now_ms, reading, cap, Some(LARGE_CARD), 512 * MIB);
        }

        fn submit_with_card(
            &mut self,
            now_ms: u64,
            reading: MemoryHeadroom,
            cap: Option<u64>,
            figures: Option<crate::cardmem::Figures>,
            bytes: u64,
        ) {
            let sample = || super::sample_headroom_with(
                cap,
                &self.below_min_ram,
                &self.next,
                || now_ms,
                || {
                    self.ram_queries += 1;
                    Some(crate::host::PhysicalMemory {
                        total_bytes: reading.total_ram,
                        available_bytes: reading.avail_ram,
                    })
                },
                || {
                    self.commit_queries += 1;
                    reading.commit_headroom.map(|free| (GIB, GIB + free))
                },
            );
            let recheck = || {
                // This frame recheck happens once per lock, even if the trim is skipped.
                self.locks += 1;
                Self::FRAME
            };
            let trim = |store: &mut Store| {
                let budget = || {
                    self.figures_queries += 1;
                    (figures, cap, self.card_look)
                };
                store.trim_with(Self::FRAME, budget, || 0, || Some([0, 0]), |s, _| drop_bytes(s, Self::FRAME, bytes));
            };
            super::submission_with(&self.trimmed, Self::FRAME, || self.card_look, sample, |sample| {
                super::trim_store_for_submission(&self.mips, &self.trimmed, sample, recheck, || self.card_look, trim);
            });
        }
    }

    #[test]
    fn empty_submission_checks_an_unseen_frame_without_a_host_sample() {
        let mut frame = FrozenFrame::default();
        frame.submit(0, HEALTHY, Some(GIB));
        assert_eq!((frame.ram_queries, frame.commit_queries, frame.figures_queries), (0, 0, 1));
        let store = frame.store();
        assert_eq!((store.limit, store.looked), (GIB, Some(FrozenFrame::FRAME)));
    }

    // Model the kept side and pending drops without allocating GPU textures.
    fn drop_texture(store: &mut Store, frame: u64) -> Option<u64> {
        drop_bytes(store, frame, 512 * MIB)
    }

    fn drop_bytes(store: &mut Store, frame: u64, bytes: u64) -> Option<u64> {
        store.kept.pop_first()?;
        store.kept_bytes -= bytes;
        store.going.push_back((frame, frame, bytes));
        Some(bytes)
    }

    fn keep_texture(store: &mut Store, index: u32, bytes: u64) {
        store.kept.insert(u64::from(index), Name { path: 0, index, first: 0 });
        store.kept_bytes += bytes;
    }

    fn worker_release(store: &mut Store, frame: u64, index: u32) {
        worker_release_bytes(store, frame, index, 512 * MIB);
    }

    fn worker_release_bytes(store: &mut Store, frame: u64, index: u32, bytes: u64) {
        keep_texture(store, index, bytes);
        store.trim_with(
            frame,
            || panic!("worker queried the card budget"),
            || panic!("worker checked finished submissions"),
            || panic!("worker queried the texture heaps"),
            |s, _| drop_bytes(s, frame, bytes),
        );
    }

    const SMALL_RAM: MemoryHeadroom = MemoryHeadroom { total_ram: 16 * GIB, ..HEALTHY };
    const CARD: crate::cardmem::Figures = crate::cardmem::Figures { budget: 8 * GIB, system: 8 * GIB, used: 7 * GIB };
    const ENTRY: u64 = 16 * MIB;

    #[test]
    fn sweep_pending_survives_completed_frames_until_the_piece_is_returned() {
        let mut store = Store::default();
        for index in 1..=4 {
            keep_texture(&mut store, index, 400 * MIB);
        }
        assert_eq!(crate::texheap::sweep_taken(300 * MIB, 400 * MIB), 0);
        let card = crate::cardmem::Figures { used: 7824 * MIB, ..CARD };
        // 7824 + 512 reserve - 7936 target = 400 MiB. The fence has
        // passed, but the texture still has another owner for two looks.
        for (frame, pending, free) in [(1, 0, 0), (61, 400, 0), (121, 500, 0), (181, 0, 400)] {
            store.trim_with(
                frame,
                || (Some(card), Some(2 * GIB), frame),
                || frame,
                || Some([2 * GIB, crate::texheap::sweep_taken(2 * GIB - free * MIB, pending * MIB)]),
                |s, _| drop_bytes(s, frame, 400 * MIB),
            );
            assert_eq!(store.kept_bytes, 1200 * MIB, "frame {frame}");
            assert_eq!(store.pressure_need, 0);
        }
        store.trim_with(
            241,
            || (Some(card), Some(2 * GIB), 241),
            || 241,
            || Some([2 * GIB, crate::texheap::sweep_taken(2 * GIB, 350 * MIB)]),
            |s, _| drop_bytes(s, 241, 400 * MIB),
        );
        assert_eq!(store.kept_bytes, 800 * MIB, "50 MiB still missing");
    }

    #[test]
    fn frozen_card_recovery_cancels_the_cached_deficit() {
        let mut frame = FrozenFrame::default();
        let mut card = crate::cardmem::Figures { used: 7680 * MIB, ..CARD };
        frame.submit_with_card(0, SMALL_RAM, None, Some(card), ENTRY);
        assert_eq!(frame.store().pressure_need, 256 * MIB);
        for step in 1..=8 {
            // A heap growth check refreshed the card while the title frame stood still.
            card.used -= 64 * MIB;
            frame.card_look += 1;
            frame.submit_with_card(step * 250, SMALL_RAM, None, Some(card), ENTRY);
        }
        for index in 1..=20 {
            worker_release_bytes(frame.store(), FrozenFrame::FRAME, index, ENTRY);
        }
        assert_eq!(frame.store().kept.len(), 20);
        assert_eq!((frame.ram_queries, frame.commit_queries, frame.figures_queries, frame.locks), (1, 0, 9, 9));
    }

    #[test]
    fn frozen_card_missing_budget_revokes_the_ceiling() {
        for populated in [false, true] {
            let mut frame = FrozenFrame::default();
            frame.submit_with_card(0, SMALL_RAM, None, Some(CARD), ENTRY);
            let release = |frame: &mut FrozenFrame| {
                for index in 1..=20 {
                    worker_release_bytes(frame.store(), FrozenFrame::FRAME, index, ENTRY);
                }
            };
            if populated {
                release(&mut frame);
                assert_eq!(frame.store().kept_bytes, 320 * MIB);
            }
            frame.card_look += 1;
            frame.submit_with_card(250, SMALL_RAM, None, None, ENTRY);
            if !populated {
                release(&mut frame);
            }
            assert_eq!(frame.store().kept_bytes, 0, "populated: {populated}");
            assert_eq!((frame.ram_queries, frame.commit_queries, frame.figures_queries, frame.locks), (1, 0, 2, 2));
        }
    }

    #[test]
    fn frozen_card_unchanged_submissions_and_workers_skip_queries() {
        let mut frame = FrozenFrame::default();
        frame.submit_with_card(0, SMALL_RAM, None, Some(CARD), ENTRY);
        for index in 1..=20 {
            frame.submit_with_card(u64::from(index) * 250, SMALL_RAM, None, Some(CARD), ENTRY);
            worker_release_bytes(frame.store(), FrozenFrame::FRAME, index, ENTRY);
        }
        assert_eq!(frame.store().kept_bytes, 320 * MIB);
        assert_eq!((frame.ram_queries, frame.commit_queries, frame.figures_queries, frame.locks), (1, 0, 1, 1));
    }

    #[test]
    fn empty_submission_expires_completed_drops_with_a_zero_limit() {
        let mut store = Store::default();
        let figures = crate::cardmem::Figures { budget: 8 * GIB, system: 8 * GIB, used: 0 };
        for frame in 1..=2 * super::GOING_FRAMES {
            assert!(store.kept.is_empty());
            store.trim_with(
                frame,
                || (Some(figures), Some(0), 0),
                || frame - 1,
                || panic!("no card pressure"),
                |s, _| drop_texture(s, frame),
            );
            worker_release(&mut store, frame, 1);
            assert!(store.kept.is_empty());
            assert_eq!(store.going.len() as u64, frame.min(super::GOING_FRAMES), "frame {frame}");
            assert_eq!(store.going.back(), Some(&(frame, frame, 512 * MIB)));
        }
    }

    #[test]
    fn no_budget_is_reported_only_when_there_was_something_to_trim() {
        // The premise counter is process-wide. Only the child reads or increments it.
        const CHILD: &str = "LARP_TEST_MIP_BUDGET_CHILD";
        const NAME: &str = "mips::kept_cap_tests::no_budget_is_reported_only_when_there_was_something_to_trim";
        if std::env::var_os(CHILD).is_none() {
            let out = std::process::Command::new(std::env::current_exe().expect("this test binary"))
                .args(["--exact", NAME])
                .env(CHILD, "1")
                .output()
                .expect("the test binary started again");
            let report = String::from_utf8_lossy(&out.stdout);
            assert!(
                out.status.success() && report.contains("test result: ok. 1 passed;"),
                "{report}\n{}",
                String::from_utf8_lossy(&out.stderr)
            );
            return;
        }

        for had_kept in [false, true] {
            let mut store = Store::default();
            if had_kept {
                keep_texture(&mut store, 1, 512 * MIB);
            }
            store.trim_with(1, || (None, None, 0), || 0, || panic!("no card budget"), |s, _| drop_texture(s, 1));
            assert!(store.kept.is_empty());
            assert_eq!(super::WRONG[super::KEPT_NO_BUDGET].load(super::Relaxed), u64::from(had_kept));
        }
    }

    #[test]
    fn empty_submission_carries_card_pressure_into_worker_releases() {
        let frame = FrozenFrame::FRAME;
        let figures = crate::cardmem::Figures { budget: 8 * GIB, system: 8 * GIB, used: 8 * GIB };
        for heaps in [Some([0, 0]), None] {
            let mut store = Store::default();
            let mut heap_queries = 0;
            store.trim_with(
                frame,
                || (Some(figures), Some(GIB), 0),
                || 0,
                || {
                    heap_queries += 1;
                    heaps
                },
                |s, _| drop_texture(s, frame),
            );
            assert_eq!(store.limit, GIB);
            // The 256 MiB margin plus 512 MiB reserve needs two 512 MiB drops.
            worker_release(&mut store, frame, 1);
            assert_eq!((store.going.len(), store.kept_bytes), (1, 0), "heaps: {heaps:?}");
            worker_release(&mut store, frame, 2);
            assert_eq!((store.going.len(), store.kept_bytes), (2, 0), "heaps: {heaps:?}");
            worker_release(&mut store, frame, 3);
            assert_eq!((store.going.len(), store.kept_bytes), (2, 512 * MIB), "heaps: {heaps:?}");
            assert_eq!(heap_queries, 1);
        }
    }

    #[test]
    fn fresh_and_cached_drops_distinguish_the_ceiling_from_the_target() {
        use crate::cardmem::KeptDrop;

        let figures = crate::cardmem::Figures { budget: 8 * GIB, system: 8 * GIB, used: 8 * GIB };
        for (cap, expected) in [(256 * MIB, KeptDrop::Ceiling), (GIB, KeptDrop::Target)] {
            let mut store = Store::default();
            let mut reasons = Vec::new();
            // The first drop leaves 256 MiB of pressure for the next release.
            for index in 1..=2 {
                keep_texture(&mut store, index, 512 * MIB);
                store.trim_with(
                    1,
                    || {
                        assert_eq!(index, 1, "same-frame release queried the card");
                        (Some(figures), Some(cap), 0)
                    },
                    || 0,
                    || Some([0, 0]),
                    |s, why| {
                        let bytes = drop_texture(s, 1)?;
                        reasons.push(why);
                        Some(bytes)
                    },
                );
            }
            assert_eq!(reasons, [expected, expected]);
            assert_eq!(store.pressure_need, 0);
        }
    }

    #[test]
    fn ceiling_drops_count_once_against_fresh_and_cached_pressure() {
        let frame = FrozenFrame::FRAME;
        let figures = crate::cardmem::Figures { budget: 8 * GIB, system: 8 * GIB, used: 8 * GIB };
        for already_kept in [true, false] {
            let mut store = Store::default();
            if already_kept {
                keep_texture(&mut store, 1, 512 * MIB);
            }
            store.trim_with(
                frame,
                || (Some(figures), Some(256 * MIB), 0),
                || 0,
                || Some([0, 0]),
                |s, _| drop_texture(s, frame),
            );
            if !already_kept {
                worker_release(&mut store, frame, 1);
            }
            assert_eq!(store.going.len(), 1);
            assert_eq!(store.pressure_need, 256 * MIB, "already kept: {already_kept}");

            // A new frame with no pressure cancels the unsatisfied balance.
            store.trim_with(
                frame + 1,
                || (Some(crate::cardmem::Figures { used: 0, ..figures }), Some(GIB), 0),
                || frame,
                || panic!("no card pressure"),
                |s, _| drop_texture(s, frame + 1),
            );
            worker_release(&mut store, frame + 1, 2);
            assert_eq!(store.kept_bytes, 512 * MIB);
        }
    }

    #[test]
    fn empty_submission_refreshes_the_limit_before_same_frame_releases() {
        let mut frame = FrozenFrame::default();
        frame.fill();
        frame.submit(0, HEALTHY, None);
        let store = frame.store();
        assert_eq!((store.high_tier, store.limit, store.looked), (true, 2 * GIB, Some(FrozenFrame::FRAME)));
        store.kept.clear();
        store.kept_bytes = 0;

        frame.submit(250, MemoryHeadroom { avail_ram: 5 * GIB, ..HEALTHY }, None);
        let store = frame.store();
        let submitted = (store.high_tier, store.limit, store.looked);

        // Model the kept side after each worker release, without a GPU.
        for index in 1..=2 {
            worker_release(store, FrozenFrame::FRAME, index);
            assert_eq!(store.kept_bytes, 512 * MIB);
        }
        assert_eq!(submitted, (false, 512 * MIB, Some(FrozenFrame::FRAME)));
        assert_eq!(frame.figures_queries, 2);
    }

    #[test]
    fn frozen_frame_revokes_the_high_tier_on_the_next_due_submission() {
        let mut frame = FrozenFrame::default();
        for (start, pressure) in [
            (0, MemoryHeadroom { avail_ram: 5 * GIB, ..HEALTHY }),
            (500, MemoryHeadroom { commit_headroom: Some(255 * MIB), ..HEALTHY }),
        ] {
            frame.fill();
            frame.submit(start, HEALTHY, None);
            let store = frame.store();
            assert!(store.high_tier);
            assert_eq!(store.limit, 2 * GIB);
            assert_eq!(store.kept.len(), 4);
            frame.submit(start + 249, pressure, None);
            assert_eq!(frame.store().kept_bytes, 2 * GIB);
            frame.submit(start + 250, pressure, None);
            let store = frame.store();
            assert!(!store.high_tier, "pressure at {} ms", start + 250);
            assert_eq!(store.limit, 512 * MIB);
            assert_eq!(store.kept_bytes, 512 * MIB);
            assert_eq!(store.kept.keys().copied().collect::<Vec<_>>(), [4]);
        }
        assert_eq!((frame.ram_queries, frame.commit_queries, frame.locks), (4, 4, 4));
    }

    #[test]
    fn frozen_frame_override_skips_queries_and_repeated_locks() {
        let mut frame = FrozenFrame::default();
        frame.fill();
        let cap = parse_kept_cap(Some("1024"));
        for ms in [0, 1, 250, 500] {
            frame.submit(ms, HEALTHY, cap);
        }
        assert_eq!((frame.ram_queries, frame.commit_queries, frame.locks), (0, 0, 1));
        assert_eq!(frame.store().limit, GIB);
        assert_eq!(frame.store().kept_bytes, GIB);
    }

    #[test]
    fn frozen_frame_before_deadline_skips_queries_and_locks() {
        let mut frame = FrozenFrame::default();
        frame.fill();
        frame.submit(0, HEALTHY, None);
        assert_eq!((frame.ram_queries, frame.commit_queries, frame.locks), (1, 1, 1));
        for ms in [0, 1, 125, 249] {
            frame.submit(ms, HEALTHY, None);
        }
        assert_eq!((frame.ram_queries, frame.commit_queries, frame.locks), (1, 1, 1));
    }

    #[test]
    fn frozen_frame_below_minimum_ram_stops_sampling() {
        let mut frame = FrozenFrame::default();
        frame.fill();
        for ms in [0, 250, 500] {
            frame.submit(ms, MemoryHeadroom { total_ram: 16 * GIB, ..HEALTHY }, None);
        }
        assert_eq!((frame.ram_queries, frame.commit_queries, frame.locks), (1, 0, 1));
        assert_eq!(frame.store().kept_bytes, 512 * MIB);
    }

    #[test]
    fn a_late_sample_reaches_the_store_after_another_submission_trimmed() {
        let mips = super::Mutex::new(None);
        let trimmed = super::SubmissionTrim::default();
        let mut checks = 0;
        super::trim_store_for_submission(&mips, &trimmed, None, || 7, || 0, |store| {
            store.looked = Some(7);
            checks += 1;
        });
        super::trim_store_for_submission(&mips, &trimmed, Some(Some(HEALTHY)), || 7, || 0, |store| {
            assert_eq!(store.looked, None);
            assert_eq!(store.headroom.map(|m| m.avail_ram), Some(8 * GIB));
            checks += 1;
        });
        assert_eq!(checks, 2);
    }

    #[test]
    fn idle_store_preserves_the_high_tier_only_while_headroom_holds() {
        let stay = MemoryHeadroom { total_ram: 64 * GIB, avail_ram: 16 * GIB, commit_headroom: Some(300 * MIB) };
        for pressure in [
            None,
            Some(MemoryHeadroom { total_ram: 30 * GIB - 1, ..stay }),
            Some(MemoryHeadroom { avail_ram: 6 * GIB - 1, ..stay }),
            Some(MemoryHeadroom { commit_headroom: Some(256 * MIB - 1), ..stay }),
            Some(MemoryHeadroom { commit_headroom: None, ..stay }),
        ] {
            let mut store = Store { high_tier: true, ..Store::default() };
            let mut queries = 0;
            let mut submit = |store: &mut Store, sample| {
                store.update_headroom(sample);
                let budget = || {
                    queries += 1;
                    (Some(LARGE_CARD), None, 0)
                };
                let frame = FrozenFrame::FRAME;
                store.trim_with(frame, budget, || 0, || panic!("no card pressure"), |s, _| drop_texture(s, frame));
            };
            submit(&mut store, Some(stay));
            assert!(store.high_tier);
            submit(&mut store, pressure);
            assert!(!store.high_tier);
            assert_eq!(store.looked, Some(FrozenFrame::FRAME));
            submit(&mut store, Some(stay));
            assert!(!store.high_tier);
            assert_eq!(queries, 3);
        }
    }

    #[test]
    fn fresh_headroom_invalidates_a_limit_checked_earlier_this_frame() {
        // Neither the automatic ceiling nor a parsed override can reach this sentinel.
        let mut store = Store {
            looked: Some(crate::frame::current()),
            limit: u64::MAX,
            pressure_need: GIB,
            ..Store::default()
        };
        store.kept.insert(1, Name { path: 0, index: 0, first: 0 });
        store.update_headroom(Some(HEALTHY));
        assert_eq!(store.looked, None);
        assert_eq!(store.pressure_need, 0);
        store.trim();
        assert_ne!(store.limit, u64::MAX);
    }

    #[test]
    fn small_targets_keep_the_same_limit_regardless_of_ram() {
        for sample in [None, Some(HEALTHY)] {
            assert_eq!(kept_limit(Some(0), sample, false, None), (128 * MIB, false));
            assert_eq!(kept_limit(Some(7680 * MIB), sample, false, None), (320 * MIB, false));
            assert_eq!(kept_limit(Some(8 * GIB), sample, false, None), (357_913_941, false));
            assert_eq!(kept_limit(Some(12 * GIB), sample, true, None), (512 * MIB, false));
        }
    }

    #[test]
    fn insufficient_ram_or_missing_readings_disable_the_high_tier() {
        for sample in [
            None,
            Some(MemoryHeadroom { total_ram: 30 * GIB - 1, ..HEALTHY }),
            Some(MemoryHeadroom { commit_headroom: None, ..HEALTHY }),
        ] {
            for prev in [false, true] {
                assert_eq!(kept_limit(Some(24 * GIB), sample, prev, None), (512 * MIB, false));
            }
        }
    }

    #[test]
    fn with_at_least_30_gib_of_ram_large_targets_ramp_to_ten_percent_up_to_two_gib() {
        for total_ram in [30 * GIB, 64 * GIB] {
            let sample = Some(MemoryHeadroom { total_ram, ..HEALTHY });
            let limit = |target| kept_limit(Some(target), sample, false, None);
            assert_eq!(limit(12 * GIB + 1), (512 * MIB, true));
            assert_eq!(limit(13 * GIB), (894_784_853, true));
            assert_eq!(limit(15 * GIB), (1536 * MIB, true));
            assert_eq!(limit(16 * GIB), (1_717_986_918, true));
            assert_eq!(limit(20 * GIB), (2048 * MIB, true));
            assert_eq!(limit(24 * GIB), (2048 * MIB, true));
            assert_eq!(limit(u64::MAX), (2048 * MIB, true));
        }
    }

    #[test]
    fn ram_and_commit_pressure_each_require_recovery_before_reentering_the_high_tier() {
        let mut high = false;
        let mut check = |avail_ram, commit, expected| {
            let sample = MemoryHeadroom { total_ram: 64 * GIB, avail_ram, commit_headroom: Some(commit) };
            let result = kept_limit(Some(24 * GIB), Some(sample), high, None);
            assert_eq!(result, expected, "available {avail_ram}, commit headroom {commit}, previously high {high}");
            high = result.1;
        };
        let enabled = (2048 * MIB, true);
        let disabled = (512 * MIB, false);
        check(16 * GIB, 18 * GIB, enabled);
        check(16 * GIB, 298 * MIB, enabled);
        check(6 * GIB, 256 * MIB, enabled);
        check(6 * GIB - 1, 512 * MIB, disabled);
        check(8 * GIB - 1, 512 * MIB, disabled);
        check(8 * GIB, 512 * MIB, enabled);
        check(8 * GIB, 256 * MIB - 1, disabled);
        check(8 * GIB, 512 * MIB - 1, disabled);
        check(8 * GIB, 512 * MIB, enabled);
    }

    #[test]
    fn explicit_limits_override_both_automatic_ceilings() {
        let tight = MemoryHeadroom { avail_ram: GIB, commit_headroom: Some(64 * MIB), ..HEALTHY };
        for sample in [None, Some(tight), Some(HEALTHY)] {
            for target in [8 * GIB, 12 * GIB, 16 * GIB, 24 * GIB] {
                for cap in [0, 256 * MIB, 1024 * MIB, 3072 * MIB] {
                    assert_eq!(kept_limit(Some(target), sample, true, Some(cap)), (cap, false));
                }
            }
        }
    }

    #[test]
    fn with_no_card_budget_only_an_explicit_limit_keeps_anything() {
        assert_eq!(kept_limit(None, Some(HEALTHY), true, None), (0, false));
        assert_eq!(kept_limit(None, None, false, Some(256 * MIB)), (256 * MIB, false));
        assert_eq!(kept_limit(None, None, false, Some(0)), (0, false));
    }

    #[test]
    fn the_cap_is_megabytes_and_unset_or_unreadable_is_no_cap() {
        assert_eq!(parse_kept_cap(None), None);
        assert_eq!(parse_kept_cap(Some("")), None);
        assert_eq!(parse_kept_cap(Some("lots")), None);
        assert_eq!(parse_kept_cap(Some("-1")), None);
        assert_eq!(parse_kept_cap(Some(" 512 ")), Some(512 << 20));
        assert_eq!(parse_kept_cap(Some("0")), Some(0));
        // Never overflows.
        assert_eq!(parse_kept_cap(Some("18446744073709551615")), Some(1 << 40));
    }
}

#[cfg(test)]
mod kept_drop_tests {
    use super::{Arc, Hosted, Mips, Mutex, Name, Room, Stored, drop_reason};
    use crate::cardmem::KeptDrop;

    const MB: u64 = 1 << 20;

    #[test]
    fn placement_survives_registry_release_under_mips() {
        let _state = crate::host::test_retirement_state(0, 0);
        let handle = super::HANDLE | 0xfff2 << 24 | 1;
        let key = [3, 0, 0, 0, 256, 0, 256, 0x1_0001, 28, 1, 0, 0, 0, 0];
        let shape = crate::texevents::handle_shape(&key, 0).expect("a plain texture has a layout");
        let (hosted, refs) = Hosted::counted_mip();
        crate::texevents::handle_shows(handle, key, 0, shape, hosted);
        let mips = Mutex::new(None);
        let locked = super::with_locked_mips(mips.lock().unwrap(), |_| {
            crate::texevents::handle_released(handle);
            refs()
        });
        assert_eq!(locked, [2, 1], "releasing REGISTRY must not release the owners under MIPS");
        assert_eq!(refs(), [0, 0]);
    }

    #[test]
    fn eviction_releases_the_last_hosted_reference_after_unlocking_mips() {
        let mips = Arc::new(Mutex::new(None));
        let lock = Arc::downgrade(&mips);
        let (send, dropped) = std::sync::mpsc::channel();
        let hosted = Hosted::with_drop_probe(move || {
            let unlocked = lock.upgrade().is_some_and(|mips| mips.try_lock().is_ok());
            let _ = send.send(unlocked);
        });
        super::trim_store_for_submission(&mips, &Default::default(), None, || 0, || 0, |store| {
            let name = Name { path: 0, index: 1, first: 0 };
            store.kept.insert(1, name);
            store.kept_bytes = MB;
            let entry = Stored { hosted, key: [0; 14], users: 0, since: 1, bytes: MB, hashes: None };
            store.by_name.insert(name, entry);
            assert_eq!(store.drop_oldest(0, KeptDrop::Target), Some(MB));
        });
        assert_eq!(dropped.try_recv(), Ok(true), "Hosted must drop after unlocking and before returning");
    }

    #[test]
    fn commit_pressure_trim_releases_evicted_hosted_references_after_unlocking_mips() {
        let mips = Arc::new(Mutex::new(Some(Mips::default())));
        let lock = Arc::downgrade(&mips);
        let (send, dropped) = std::sync::mpsc::channel();
        let hosted = Hosted::with_drop_probe(move || {
            let unlocked = lock.upgrade().is_some_and(|mips| mips.try_lock().is_ok());
            let _ = send.send(unlocked);
        });
        {
            let mut guard = mips.lock().unwrap();
            let store = &mut guard.as_mut().unwrap().store;
            store.limit = 16 * MB;
            store.ceiling = 16 * MB;
            let name = Name { path: 0, index: 2, first: 0 };
            store.kept.insert(1, name);
            store.kept_bytes = MB;
            let entry = Stored { hosted, key: [0; 14], users: 0, since: 1, bytes: MB, hashes: None };
            store.by_name.insert(name, entry);
        }
        super::trim_kept_in(&mips, crate::commit_pressure::CommitPressure::Critical, 1);
        assert_eq!(
            dropped.try_recv(),
            Ok(true),
            "trim_kept_in must drop evicted Hosted references after unlocking MIPS"
        );
    }

    /// A drop over the kept side's own ceiling is the ceiling's, also at a
    /// look at the card where the heaps are short (the ceiling goes first):
    /// only a kept side under its ceiling drops for the card's target.
    #[test]
    fn a_drop_is_the_ceilings_when_over_it_and_the_targets_only_under_it() {
        let short = Some(Room { free: 10 * MB, asked: 50 * MB });
        assert_eq!(drop_reason(320 * MB, 400 * MB, None), Some(KeptDrop::Ceiling));
        assert_eq!(drop_reason(320 * MB, 400 * MB, short), Some(KeptDrop::Ceiling));
        assert_eq!(drop_reason(320 * MB, 200 * MB, short), Some(KeptDrop::Target));
        // No budget: the ceiling is zero and nothing is kept, whatever the
        // heaps' room.
        let roomy = Some(Room { free: 100 * MB, asked: 0 });
        assert_eq!(drop_reason(0, 0, roomy), Some(KeptDrop::Ceiling));
    }

    /// Under the ceiling, with no look or with the room the target asks
    /// for, nothing is dropped; at the ceiling is not over it.
    #[test]
    fn a_kept_side_under_its_ceiling_with_room_stays() {
        assert_eq!(drop_reason(320 * MB, 200 * MB, None), None);
        assert_eq!(drop_reason(320 * MB, 320 * MB, None), None);
        assert_eq!(drop_reason(320 * MB, 200 * MB, Some(Room { free: 50 * MB, asked: 50 * MB })), None);
    }
}

/// The bytes of the kept textures (`crate::hostmem`'s line), under the
/// handles' lock.
pub(crate) fn kept_bytes() -> u64 {
    with_mips(|m| m.store.kept_bytes)
}

/// Holds the kept textures to their ceiling at the system's commit
/// `pressure` (`crate::commit_pressure`, when its level rises) at once,
/// not at the next keep or the next frame's first submission
/// ([`Store::trim_for_commit_pressure`]). With no store yet nothing is kept,
/// and none is made.
///
/// Lock order: takes the handles' lock ([`MIPS`]) as [`release`] does,
/// and the caller holds no lock. Evicted owners are released after unlocking.
pub(crate) fn trim_kept(pressure: crate::commit_pressure::CommitPressure) {
    trim_kept_in(&MIPS, pressure, crate::frame::current());
}

fn trim_kept_in(mips: &Mutex<Option<Mips>>, pressure: crate::commit_pressure::CommitPressure, frame: u64) {
    let mut guard = TextureLock::new(mips.lock().unwrap_or_else(|e| e.into_inner()));
    let deferred = if let Some(m) = guard.as_mut() {
        let _zone = larp_tracy::zone!("mips: trim kept textures for commit pressure");
        m.store.trim_for_commit_pressure(pressure, frame);
        std::mem::take(&mut m.store.deferred)
    } else {
        Vec::new()
    };
    drop(guard);
    drop(deferred);
}

/// Replaces the process-wide mip store with `textures` kept under `ceiling`,
/// for isolated single-test child processes exercising `commit_pressure::note`
/// -> [`trim_kept`] -> `crate::host::retire`.
#[cfg(test)]
pub(crate) fn test_seed_kept(ceiling: u64, textures: Vec<(u32, Arc<Hosted>, u64)>) {
    let mut store = Store { limit: ceiling, ceiling, looked: Some(crate::frame::current()), ..Store::default() };
    for (id, hosted, bytes) in textures {
        store.tick += 1;
        let name = Name { path: id, index: id, first: 0 };
        store.by_name.insert(
            name,
            Stored { hosted, key: [0; 14], users: 0, since: store.tick, bytes, hashes: None },
        );
        store.kept.insert(store.tick, name);
        store.kept_bytes += bytes;
    }
    let mut mips = MIPS.lock().unwrap_or_else(|e| e.into_inner());
    *mips = Some(Mips { store, ..Mips::default() });
}

/// Returns clones of the `ID3D12Resource`s currently kept in the process-wide
/// mip store, in kept order.
#[cfg(test)]
pub(crate) fn test_kept_resources() -> Vec<windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    let mips = MIPS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(m) = mips.as_ref() else { return Vec::new() };
    m.store.kept.values().filter_map(|name| m.store.by_name.get(name)?.hosted.test_resource()).collect()
}

/// Clears the process-wide mip store so no test textures outlive a test device.
#[cfg(test)]
pub(crate) fn test_clear_kept() {
    let mut mips = MIPS.lock().unwrap_or_else(|e| e.into_inner());
    *mips = None;
}

/// Hints for skipping the lock. Only MIPS publishes the store's contents.
#[derive(Default)]
struct SubmissionTrim {
    /// Latest title frame checked plus one, zero before the first submission.
    frame: AtomicU64,
    card_look: AtomicU64,
}

static SUBMISSION_TRIMMED: SubmissionTrim = SubmissionTrim {
    frame: AtomicU64::new(0),
    card_look: AtomicU64::new(0),
};

/// Check the store once per title frame and when either memory reading
/// changes. Same-frame releases use the last check without sampling.
pub(crate) fn submission() {
    let card_look = || crate::cardmem::room().0;
    submission_with(&SUBMISSION_TRIMMED, crate::frame::current(), card_look, sample_headroom, |sample| {
        trim_store_for_submission(&MIPS, &SUBMISSION_TRIMMED, sample, crate::frame::current, card_look, Store::trim);
    });
}

fn submission_with(
    trimmed: &SubmissionTrim,
    frame: u64,
    card_look: impl FnOnce() -> u64,
    sample_headroom: impl FnOnce() -> Option<Option<MemoryHeadroom>>,
    trim: impl FnOnce(Option<Option<MemoryHeadroom>>),
) {
    // A load can keep submitting for seconds without advancing the title frame.
    let sample = sample_headroom();
    if sample.is_some() || trimmed.frame.load(Relaxed) <= frame || trimmed.card_look.load(Relaxed) != card_look() {
        trim(sample);
    }
}

fn trim_store_for_submission(
    mips: &Mutex<Option<Mips>>,
    trimmed: &SubmissionTrim,
    sample: Option<Option<MemoryHeadroom>>,
    frame: impl FnOnce() -> u64,
    card_look: impl FnOnce() -> u64,
    trim: impl FnOnce(&mut Store),
) {
    let guard = {
        let _wait = larp_tracy::zone_fine!("mips: acquire store for submission");
        mips.lock().unwrap_or_else(|e| e.into_inner())
    };
    with_locked_mips(guard, |mips| {
        // Both the frame and the card reading can advance while waiting for MIPS.
        let checked = frame() + 1;
        let store = &mut mips.store;
        let card_changed = store.card_look != card_look();
        if card_changed {
            store.looked = None;
        }
        if let Some(reading) = sample {
            store.update_headroom(reading);
        }
        // A competing submission may have trimmed with the previous reading.
        let previous = trimmed.frame.load(Relaxed);
        if previous < checked || sample.is_some() || card_changed {
            let _zone = larp_tracy::zone_fine!("mips: trim retained textures for submission");
            trim(store);
            // The budget query itself can refresh the card. Remember precisely
            // the look it returned, never a later one published during the trim.
            trimmed.card_look.store(store.card_look, Relaxed);
            trimmed.frame.store(previous.max(checked), Relaxed);
        }
    });
}

#[test]
fn mip_submissions_in_the_same_title_frame_skip_rechecking_the_store() {
    let mips = Mutex::new(None);
    let trimmed = SubmissionTrim::default();
    let mut checks = 0;
    for frame in [0, 0, 0, 1, 1, 3, 2, 3] {
        trim_store_for_submission(&mips, &trimmed, None, || frame, || 0, |_| checks += 1);
    }
    assert_eq!(checks, 3);
}

#[test]
fn concurrent_mip_submissions_recheck_under_the_store_lock() {
    let mips = Mutex::new(None);
    let trimmed = SubmissionTrim::default();
    let frame = AtomicU64::new(0);
    let card_look = AtomicU64::new(0);
    let checks = AtomicU64::new(0);
    let ready = std::sync::Barrier::new(3);
    let wait = std::sync::Barrier::new(3);

    std::thread::scope(|scope| {
        for _ in 0..2 {
            scope.spawn(|| {
                // Both callers miss the fast path in frame zero.
                assert!(trimmed.frame.load(Relaxed) <= frame.load(Relaxed));
                ready.wait();
                wait.wait();
                let current = || frame.load(Relaxed);
                let look = || card_look.load(Relaxed);
                trim_store_for_submission(&mips, &trimmed, None, current, look, |store| {
                    // The first budget query publishes its own new reading.
                    store.card_look = card_look.fetch_add(1, Relaxed) + 1;
                    checks.fetch_add(1, Relaxed);
                });
            });
        }
        ready.wait();
        frame.store(1, Relaxed);
        wait.wait();
    });

    assert_eq!(checks.load(Relaxed), 1);
    assert_eq!(trimmed.frame.load(Relaxed), 2);
    submission_with(&trimmed, 1, || 1, || None, |_| panic!("already checked this reading"));
}

#[cfg(test)]
mod kept_pressure_tests {
    use std::sync::Mutex;

    use super::{MemoryHeadroom, Mips, Name, Store, Stored, kept_limit, trim_kept_in};
    use crate::commit_pressure::CommitPressure::{Critical, Normal, Tight};
    use crate::texevents::Hosted;

    const GIB: u64 = 1 << 30;
    const MIB: u64 = 1 << 20;
    /// The frame of the store's last look: a trim in it keeps that look's
    /// limit (`Store::trim`), so only a pressure trim lowers it.
    const FRAME: u64 = 7;
    /// A texture the store shows: in use, never on the kept side.
    const SHOWN: u32 = 99;

    fn name(n: u32) -> Name {
        Name { path: n, index: n, first: 0 }
    }

    /// A store as a look this frame at a 7.5 GiB target left it, at no
    /// commit pressure (a ceiling of 320 MiB, [`kept_limit`]), with `kept`
    /// textures of 80 MiB kept (name 0 kept first), and one shown.
    fn store(kept: u32) -> Store {
        let (ceiling, _) = kept_limit(Some(7680 * MIB), None, false, None);
        assert_eq!(ceiling, 320 * MIB, "a twenty-fourth of the target");
        let mut s = Store { limit: ceiling, ceiling, looked: Some(FRAME), ..Store::default() };
        let stored = |users, since, bytes| Stored {
            hosted: Hosted::never_made(),
            key: [0; 14],
            users,
            since,
            bytes,
            hashes: None,
        };
        for n in 0..kept {
            s.tick += 1;
            s.by_name.insert(name(n), stored(0, s.tick, 80 * MIB));
            s.kept.insert(s.tick, name(n));
            s.kept_bytes += 80 * MIB;
        }
        s.by_name.insert(name(SHOWN), stored(1, 0, 0));
        s
    }

    fn handles(store: Store) -> Mutex<Option<Mips>> {
        Mutex::new(Some(Mips { store, ..Mips::default() }))
    }

    /// The names left in the store, kept and shown, in order.
    fn names(mips: &Mutex<Option<Mips>>) -> Vec<u32> {
        let mips = mips.lock().unwrap();
        let mut left: Vec<u32> = mips.as_ref().unwrap().store.by_name.keys().map(|n| n.path).collect();
        left.sort_unstable();
        left
    }

    fn with_store<R>(mips: &Mutex<Option<Mips>>, f: impl FnOnce(&Store) -> R) -> R {
        f(&mips.lock().unwrap().as_ref().unwrap().store)
    }

    #[test]
    fn a_rise_of_commit_pressure_halves_then_empties_the_kept_side_without_a_release() {
        let mips = handles(store(4));
        assert_eq!(with_store(&mips, |s| s.kept_bytes), 320 * MIB, "at its ceiling, nothing over");

        // Tight: half the ceiling, the two kept first dropped at once.
        trim_kept_in(&mips, Tight, FRAME);
        assert_eq!(with_store(&mips, |s| (s.limit, s.kept_bytes, s.kept.len())), (160 * MIB, 160 * MIB, 2));
        assert_eq!(names(&mips), [2, 3, SHOWN], "least recently kept first; the shown one stays");
        // Dropped textures leave as at any trim: counted going, of the frame.
        let going = |mips: &Mutex<Option<Mips>>| {
            with_store(mips, |s| s.going.iter().map(|g| (g.1, g.2)).collect::<Vec<_>>())
        };
        assert_eq!(going(&mips), [(FRAME, 80 * MIB); 2]);

        // Critical: nothing kept; the shown texture is not the kept side's.
        trim_kept_in(&mips, Critical, FRAME);
        assert_eq!(with_store(&mips, |s| (s.limit, s.kept_bytes, s.kept.len())), (0, 0, 0));
        assert_eq!(names(&mips), [SHOWN]);
        assert_eq!(going(&mips).len(), 4);
    }

    #[test]
    fn normal_pressure_drops_nothing_and_a_fall_never_raises_the_limit() {
        // Positive control: the same store at no pressure keeps every texture.
        let mips = handles(store(4));
        trim_kept_in(&mips, Normal, FRAME);
        assert_eq!(with_store(&mips, |s| (s.limit, s.kept_bytes, s.going.len())), (320 * MIB, 320 * MIB, 0));
        assert_eq!(names(&mips), [0, 1, 2, 3, SHOWN]);

        // A level that falls back keeps the lowered limit until the next look.
        trim_kept_in(&mips, Critical, FRAME);
        trim_kept_in(&mips, Normal, FRAME);
        trim_kept_in(&mips, Tight, FRAME);
        assert_eq!(with_store(&mips, |s| s.limit), 0);
    }

    #[test]
    fn a_rise_with_nothing_kept_still_lowers_the_limit_and_makes_no_store() {
        // Nothing kept yet: a texture kept later this frame is held to the
        // lowered limit.
        let mips = handles(store(0));
        trim_kept_in(&mips, Tight, FRAME);
        assert_eq!(with_store(&mips, |s| (s.limit, s.kept_bytes)), (160 * MIB, 0));
        assert_eq!(names(&mips), [SHOWN]);
        // No handles yet: no store is made for the trim.
        let none = Mutex::new(None);
        trim_kept_in(&none, Critical, FRAME);
        assert!(none.lock().unwrap().is_none());
    }

    #[test]
    fn commit_pressure_composes_with_high_tier_ceiling_and_card_pressure_deficit() {
        let large_card = crate::cardmem::Figures { budget: 24 * GIB, system: 24 * GIB, used: 0 };
        let healthy = Some(MemoryHeadroom {
            total_ram: 32 * GIB,
            avail_ram: 12 * GIB,
            commit_headroom: Some(4 * GIB),
        });
        let mut s = Store { headroom: healthy, ..Store::default() };
        let stored = |since, bytes| Stored {
            hosted: Hosted::never_made(),
            key: [0; 14],
            users: 0,
            since,
            bytes,
            hashes: None,
        };
        for n in 0..4 {
            s.tick += 1;
            s.by_name.insert(name(n), stored(s.tick, 512 * MIB));
            s.kept.insert(s.tick, name(n));
            s.kept_bytes += 512 * MIB;
        }
        // A normal-pressure look grants the 2048 MiB high tier and keeps all 4 textures.
        s.trim_with_pressure(
            FRAME,
            Normal,
            || (Some(large_card), None, 1),
            || 0,
            || Some([0, 0]),
            |store, why| store.drop_oldest(FRAME, why),
        );
        assert_eq!((s.ceiling, s.limit, s.high_tier, s.kept_bytes), (2048 * MIB, 2048 * MIB, true, 2048 * MIB));

        // A mid-frame Tight rise halves the high-tier ceiling to 1024 MiB and
        // credits the dropped bytes against any cached card-pressure deficit.
        s.pressure_need = 768 * MIB;
        s.trim_for_commit_pressure(Tight, FRAME);
        assert_eq!((s.ceiling, s.limit, s.kept_bytes, s.pressure_need), (2048 * MIB, 1024 * MIB, 1024 * MIB, 0));

        // A fresh look on the next frame under Tight still sees the halved ceiling.
        s.trim_with_pressure(
            FRAME + 1,
            Tight,
            || (Some(large_card), None, 1),
            || 0,
            || Some([0, 0]),
            |store, why| store.drop_oldest(FRAME + 1, why),
        );
        assert_eq!((s.ceiling, s.limit, s.high_tier, s.kept_bytes), (2048 * MIB, 1024 * MIB, true, 1024 * MIB));

        // Critical on the next frame empties the kept side even with the high tier active.
        s.trim_with_pressure(
            FRAME + 2,
            Critical,
            || (Some(large_card), None, 1),
            || 0,
            || Some([0, 0]),
            |store, why| store.drop_oldest(FRAME + 2, why),
        );
        assert_eq!((s.ceiling, s.limit, s.high_tier, s.kept_bytes), (2048 * MIB, 0, true, 0));
    }
}

/// Diagnostics builds with `LARP_KEPT_CHECK=1` (read once): a change
/// answered from the store is still read and detiled as before, and the
/// hash of each piece it detiles is compared with the hash of what filled
/// the found texture there ([`Stored::hashes`], made at its fill and
/// carried through the card copies of the levels a change keeps). The
/// found texture is the one shown all the same.
fn kept_check() -> bool {
    #[cfg(feature = "diagnostics")]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("LARP_KEPT_CHECK").is_some_and(|v| v.to_str().is_some_and(|s| s.trim() == "1")))
    }
    #[cfg(not(feature = "diagnostics"))]
    false
}

/// How many differences [`compare`] says, each with its piece.
const DIFFERENCES_SAID: u64 = 8;
static DIFFERENCES: AtomicU64 = AtomicU64::new(0);

/// The pieces a read for the check detiled (`hashes`) against what filled
/// the found texture: counted compared and different, the first few said.
fn compare(check: &Check, handle: u64, hashes: &[((u32, u32), u64)]) {
    for &((level, slice), hash) in hashes {
        let Some(&(expected, kind, shifted)) = check.expected.as_ref().and_then(|e| e.get(&(level, slice))) else {
            add(CHECK_UNCOMPARED, 1);
            continue;
        };
        add(CHECK_COMPARED, 1);
        if expected == hash {
            continue;
        }
        add(CHECK_DIFFERENT, 1);
        let what = || {
            format!(
                "{:?}: level {level} slice {slice} read by handle {handle:#x} ({:?}, shifted {}) differs from what filled \
                 the found texture there (read by a handle {kind:?}, shifted {shifted})",
                check.name, check.kind, check.shifted
            )
        };
        if DIFFERENCES.fetch_add(1, Relaxed) < DIFFERENCES_SAID {
            tracing::debug!("kept mip textures: the check: {}", what());
        }
        premise(KEPT_DIFFERENT, what);
    }
}

// ---------------------------------------------------------------------------
// Loaded handles.

/// A loaded texture at its place (`tex_init_loaded_q`, replaced whole in
/// the front end): what [`hand_out_loaded`] takes.
#[derive(Clone, Copy, Debug)]
pub struct Loaded {
    /// The title's texture object (its address: a name for the
    /// diagnostics).
    pub texture: usize,
    /// The console description as it stands when the title creates the
    /// texture's resource (the level count cut to what its bytes hold).
    pub desc: [u32; 14],
    /// The texture's bytes in title memory, whole there (a resource's
    /// chunks are read before its place), and their size.
    pub memory: usize,
    pub size: u64,
    /// Maximum prefix the title's CPU row reader can address for this width.
    pub row_prefix_len: usize,
}

/// A loaded handle's own part of its record.
struct Loading {
    /// The texture's memory field names the handle ([`field_names`]), and
    /// whether the front end has said so once (before that the handle lives
    /// whatever names it: the title is creating its resource).
    field: bool,
    told: bool,
    /// The layer's resource objects at the handle that live
    /// (`crate::resource` `at_handle`).
    objects: u32,
    /// Original bytes, including tile padding that no GPU readback can supply.
    /// Discarded when a resource object can start changing the texture.
    row_prefix: Option<Arc<[u8]>>,
    /// Its upload while the drain has not sent it ([`sent`]): where
    /// [`level_image`] reads its levels; and whether the drain has sent its
    /// upload and exchange (its texture is in its resting state from then).
    unsent: Option<Unsent>,
    sent: bool,
}

/// A loaded handle's upload memory, kept until its upload is on the queue.
struct Unsent {
    /// Keeps the memory mapped.
    buffer: ID3D12Resource,
    /// The mapping's start: the footprints' offsets are from there.
    base: *const u8,
    copies: Vec<(u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)>,
    _pin: Option<crate::staging::Pin>,
}
// SAFETY: detiling finishes before publication. The upload allocation is
// dedicated or kept alive in its arena by `_pin` until `Unsent` (and any
// `Got::Upload` cloned from it) drops, and the card only reads it.
unsafe impl Send for Unsent {}

thread_local! {
    /// The loaded textures handed out on this thread since its last place
    /// ended ([`placed_pages`]): handle, memory, bytes.
    static NOTES: std::cell::RefCell<Vec<(u64, usize, usize)>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// A handle for loaded texture `l`, its texture complete at once: the bytes
/// at `l.memory` are detiled here, on the calling thread, into upload
/// memory by the full layout of `l.desc` (the levels and places the texture
/// events take for the description, `crate::texevents::handle_shape`), and
/// their upload is queued for the next submission's drain; the handle shows
/// that texture from now on, and its level set never changes. The texture
/// rests in the shader-read and copy-source states
/// (`crate::texevents::Hosted::for_loaded`). Its range is noted for this
/// thread's place ([`placed_pages`]). Never 0.
pub fn hand_out_loaded(l: &Loaded) -> u64 {
    let _zone = larp_tracy::zone!("mips: a loaded texture handed out");
    add(LOADED_HANDED, 1);
    let key = crate::resource::placed_desc_key(&l.desc);
    let shape = crate::texevents::handle_shape(&key, 0);
    let hosted = shape.as_deref().and_then(Hosted::for_loaded);
    let texture = l.texture;
    let bytes: &[u8] = if l.memory == 0 || l.size == 0 {
        &[]
    } else {
        // SAFETY: the title's storage read filled this range before placement.
        unsafe { std::slice::from_raw_parts(l.memory as *const u8, l.size as usize) }
    };
    let prefix_len = l.row_prefix_len.min(bytes.len());
    let row_prefix = (prefix_len != 0).then(|| Arc::from(&bytes[..prefix_len]));
    let range = Range {
        kind: Kind::Whole,
        texinfo: l.texture,
        class: 0,
        desc: l.desc,
        first: 0,
        size: l.size,
        cpu_read: false,
        shifted: false,
        content: None,
    };
    let mut record = Record {
        range,
        key,
        shown: None,
        shown_name: None,
        shown_whole: false,
        shown_hashes: None,
        target: 0,
        changes: VecDeque::new(),
        next_change: 0,
        cpu_slices: BTreeMap::new(),
        cpu_image: None,
        loaded: Some(Box::new(Loading { field: false, told: false, objects: 0, row_prefix, unsent: None, sent: false })),
    };
    let mut ops = Vec::new();
    match (&shape, &hosted) {
        (Some(shape), Some(hosted)) if !bytes.is_empty() => {
            let mips = shape.layout().desc.mips;
            let d = detile(shape, hosted, (0, mips), 0, bytes, false, None, LOADED_BYTES, false);
            let layout = shape.layout();
            let slices = if layout.desc.dimension == larp_formats::texture::Dimension::Tex3d { 1 } else { layout.slices };
            let missing = (mips * slices) as usize - d.done.len().min((mips * slices) as usize);
            if d.misplaced || missing > 0 {
                premise(PLACE, || {
                    format!(
                        "loaded texture {texture:#x}: {missing} of its (level, slice) pieces are not in its {:#x} bytes \
                         where the layout puts them (size {:#x}): not uploaded",
                        l.size, layout.size
                    )
                });
            }
            if let Some(Op::Upload { buffer, copies, pin, .. }) = &d.upload
                && let Some(loading) = record.loaded.as_mut()
            {
                loading.unsent = Some(Unsent {
                    buffer: buffer.clone(),
                    base: d.base,
                    copies: copies.clone(),
                    _pin: pin.clone(),
                });
            }
            ops.extend(d.upload);
            ops.push(Op::Shows { handle: 0, hosted: hosted.clone() });
            record.shown = Some((0, shape.clone(), hosted.clone()));
        }
        _ => premise(PLACE, || {
            format!(
                "the layout library knows no console layout of loaded texture {texture:#x}'s description, or it has \
                 no bytes: it is not uploaded"
            )
        }),
    }
    let handle = with_mips(|m| {
        let handle = insert(m, record);
        if handle == HANDLE {
            return handle;
        }
        // The entry and the ops under the queue's lock, as at a change's
        // completion: a drain takes both or neither.
        if let (Some(shape), Some(hosted)) = (&shape, &hosted)
            && let Some(Op::Shows { handle: h, .. }) = ops.last_mut()
        {
            *h = handle;
            let mut queued = OPS.lock().unwrap_or_else(|e| e.into_inner());
            crate::texevents::handle_shows(handle, key, 0, shape.clone(), hosted.clone());
            put(&mut queued, ops);
        }
        handle
    });
    if handle != HANDLE {
        NOTES.with(|n| n.borrow_mut().push((handle, l.memory, l.size as usize)));
    }
    handle
}

/// Whether `handle` is a loaded handle that lives.
pub fn is_loaded(handle: u64) -> bool {
    with_mips(|m| record(m, handle).is_ok_and(|r| r.loaded.is_some()))
}

/// Whether the texture's memory field names loaded handle `handle`: true
/// when `tex_create_d3d_resource` has returned and kept it there, false
/// when it has not (it kept 0, or took a committed way) and from the
/// replaced `tex_release`. The handle is released when neither the field
/// nor an object of the layer's names it any more; one that nothing names
/// when the front end first says is counted. Idempotent; a handle of the
/// other kind, or one not known, is left alone.
pub fn field_names(handle: u64, names: bool) {
    with_mips(|m| {
        let Ok(r) = record(m, handle) else { return };
        let Some(l) = r.loaded.as_mut() else { return };
        let first = !l.told;
        l.told = true;
        l.field = names;
        if l.field || l.objects > 0 {
            return;
        }
        if first {
            add(UNNAMED, 1);
        }
        add(LOADED_RELEASED, 1);
        free(m, handle);
    });
}

/// The answer to an object asked for at a handle (`crate::resource`
/// `create_at_address`, device method 0x428).
pub(crate) enum AtHandle {
    /// A mip handle, or one not known: success with no object, as before.
    Mip,
    /// A loaded handle: an object whose texture is this one, in this
    /// resting state (a host resource state).
    Loaded(ID3D12Resource, u32),
    /// Refused (said).
    Refused,
}

/// An object of description `words` in initial layout `layout` (the title's
/// barrier layout) asked for at `handle`. At a loaded handle the object
/// names the handle from here until [`object_gone`] (also when its texture
/// cannot be made: then it is gone here).
pub(crate) fn object_asked(handle: u64, words: &[u32; 14], layout: u32) -> AtHandle {
    let hosted = with_mips(|m| {
        let r = match record(m, handle) {
            Ok(r) => r,
            Err(kind) => {
                add(OBJECTS_ASKED, 1);
                premise(kind, || format!("a resource object asked for at {handle:#x}"));
                return Err(AtHandle::Mip);
            }
        };
        if r.loaded.is_none() {
            add(OBJECTS_ASKED, 1);
            return Err(AtHandle::Mip);
        }
        let texinfo = r.range.texinfo;
        // The description's layout word (11) names how the memory at the
        // address is tiled. The title leaves it 0 where the place named
        // one, in the place's own tracked path (`tex_create_d3d_resource`,
        // its description made with no swizzle allowed, 0x14193E066) and in
        // the promotion of a placed texture
        // (`tex_ensure_d3d_resource_at_address` 0x1456F7FC0): the object is
        // of the same texels, which the handle's texture holds detiled, so
        // a 0 there is the handle's own.
        let mut asked = crate::resource::placed_desc_key(words);
        if asked[11] == 0 {
            asked[11] = r.key[11];
        }
        if asked != r.key {
            premise(OTHER_DESC, || {
                format!(
                    "a resource object asked for at loaded handle {handle:#x} (texture {texinfo:#x}) with description \
                     {words:x?}, not the handle's {:x?}: refused",
                    r.key
                )
            });
            return Err(AtHandle::Refused);
        }
        // The layouts that write: render target, unordered access, depth
        // write, copy and resolve destination, and the queue-specific
        // unordered access and copy destination ones.
        const WRITES: [u32; 9] = [2, 3, 4, 8, 10, 20, 23, 26, 29];
        if WRITES.contains(&layout) {
            premise(LAYOUT, || {
                format!(
                    "a resource object asked for at loaded handle {handle:#x} (texture {texinfo:#x}) in layout {layout}, \
                     which writes"
                )
            });
        }
        let Some((_, _, hosted)) = r.shown.clone() else {
            premise(PLACE, || format!("a resource object asked for at loaded handle {handle:#x}, which has no texture: refused"));
            return Err(AtHandle::Refused);
        };
        if let Some(l) = r.loaded.as_mut() {
            l.objects += 1;
        }
        Ok(hosted)
    });
    let hosted = match hosted {
        Ok(hosted) => hosted,
        Err(answer) => return answer,
    };
    // Made outside the handles' lock (the object names the handle already,
    // so it lives meanwhile).
    match hosted.texture(crate::texevents::Maker::Slot) {
        Some(texture) => {
            // The reference acquired above pins the record. Invalidate before
            // publishing the object, even if it starts in a read-only layout.
            with_mips(|m| {
                if let Ok(r) = record(m, handle)
                    && let Some(l) = r.loaded.as_mut()
                {
                    l.row_prefix = None;
                }
            });
            add(OBJECTS_MADE, 1);
            AtHandle::Loaded(texture.clone(), hosted.rest().0 as u32)
        }
        None => {
            premise(PLACE, || format!("a resource object asked for at loaded handle {handle:#x}, whose texture the host did not make: refused"));
            object_gone(handle);
            AtHandle::Refused
        }
    }
}

/// The layer's object at loaded handle `handle` is gone (the title's last
/// Release landed, or the object was refused): it names the handle no
/// more.
pub(crate) fn object_gone(handle: u64) {
    with_mips(|m| {
        let Ok(r) = record(m, handle) else { return };
        let Some(l) = r.loaded.as_mut() else { return };
        l.objects = l.objects.saturating_sub(1);
        if !l.told || l.field || l.objects > 0 {
            return;
        }
        add(LOADED_RELEASED, 1);
        free(m, handle);
    });
}

/// The title mapped the layer's object at loaded handle `handle`: it is
/// given the handle, which faults where it is used as an address.
pub(crate) fn object_mapped(handle: u64) {
    premise(MAPPED, || format!("the resource object at loaded handle {handle:#x} was mapped: given the handle"));
}

/// A texture view (`view`) or object of the title's, of description `desc`,
/// at `address` in the streaming arena. A resource's texture there is a
/// loaded texture, at its handle; the title's kind-3 external allocations
/// are in the arena too and hold textures of their own at their address
/// (the video planes, the composed sets, the render targets made in them),
/// which no place
/// covers. So the premise is broken by a texture in a resource's physical
/// chunk: one already placed (a streamed final range,
/// `crate::streamed::placed`), or one this thread's place is making, which
/// is known only at its end ([`placed_arena_textures`]): the texture is
/// noted for this thread until then.
pub(crate) fn arena_texture(address: u64, view: bool, desc: &[u32; 14]) {
    if crate::finals::in_class(crate::finals::Class::Streamed, address as usize) {
        in_chunk(address, view, desc);
        return;
    }
    ARENA_NOTES.with(|n| {
        let mut n = n.borrow_mut();
        if n.len() == ARENA_NOTED {
            n.pop_front();
        }
        n.push_back((address, view, *desc));
    });
}

/// At the end of a place on this thread (`crate::streamed::placed`, with
/// the place's physical chunks): the arena textures noted on this thread
/// since its last place that lie in one of them break the premise; the
/// notes go, whatever they were.
pub(crate) fn placed_arena_textures(chunks: &[(usize, usize)]) {
    let notes = ARENA_NOTES.with(|n| std::mem::take(&mut *n.borrow_mut()));
    for (address, view, desc) in notes {
        let at = address as usize;
        if chunks.iter().any(|&(c, n)| at >= c && at - c < n) {
            in_chunk(address, view, &desc);
        }
    }
}

/// A texture of the title's in a resource's chunk ([`arena_texture`]).
/// Beside the premise's count, each kind and description is said the first
/// time it is seen, so a run names what the title makes there (the first
/// [`ARENA_SAID`] of them).
fn in_chunk(address: u64, view: bool, desc: &[u32; 14]) {
    let kind = if view { "view" } else { "object" };
    premise(ARENA, || format!("a texture {kind} at {address:#x}, in a resource's chunk, of description {desc:x?}"));
    let mut seen = ARENA_SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if seen.len() < ARENA_SAID && seen.insert((view, *desc)) {
        tracing::debug!(
            "mip handles: a texture {kind} in a resource's chunk of a description not seen there before \
             (number {} of at most {ARENA_SAID} said): at {address:#x}, description {desc:x?}",
            seen.len()
        );
    }
}

/// How many distinct textures in a resource's chunk [`in_chunk`] says.
const ARENA_SAID: usize = 64;
static ARENA_SEEN: Mutex<BTreeSet<(bool, [u32; 14])>> = Mutex::new(BTreeSet::new());

/// The arena textures a thread notes at most until its next place ends:
/// the oldest go first (a thread that never places, a view writer, holds
/// no more).
const ARENA_NOTED: usize = 256;

thread_local! {
    /// The arena textures not in a placed chunk made on this thread since
    /// its last place ended ([`arena_texture`]): address, view, description.
    static ARENA_NOTES: std::cell::RefCell<VecDeque<(u64, bool, [u32; 14])>> =
        const { std::cell::RefCell::new(VecDeque::new()) };
}

/// The drain sent the uploads queued ahead of `handle`'s exchange
/// (`Host::mips_send`, after its list is on the graphics queue): a loaded
/// handle's levels are read on the card from here on ([`level_image`]),
/// and its upload memory goes.
pub(crate) fn sent(handle: u64) {
    with_mips(|m| {
        if let Ok(r) = record(m, handle)
            && let Some(l) = r.loaded.as_mut()
        {
            l.unsent = None;
            l.sent = true;
        }
    });
}

/// A reader's plain image of title level `level` of loaded handle
/// `handle`'s texture: tight rows (of blocks), slices in order. From its
/// upload memory while the drain has not sent its upload; else copied on
/// the card into a read-back buffer by a list of the layer's own on the
/// graphics queue, behind the upload, with a fence of its own, which this
/// thread waits for (`Host::read_now`). The texture is in its resting
/// state, which a copy reads, as no list moves a texture with no object.
/// None, with the premise said: not a live loaded handle, a texture with a
/// resource object (its state is the title's lists'), a level not held.
pub fn level_image(handle: u64, level: u32) -> Option<CpuImage> {
    let _zone = larp_tracy::zone!("mips: a loaded level's image");
    enum Got {
        Upload(ID3D12Resource, *const u8, Option<crate::staging::Pin>, Plan),
        Card(Arc<Hosted>, Plan),
    }
    let got = with_mips(|m| {
        let r = match record(m, handle) {
            Ok(r) => r,
            Err(kind) => {
                premise(kind, || format!("level_image({handle:#x}, {level})"));
                return None;
            }
        };
        let texinfo = r.range.texinfo;
        let Some(l) = r.loaded.as_ref() else {
            premise(OTHER_KIND, || format!("level_image({handle:#x}, {level}) of a mip handle"));
            return None;
        };
        if l.objects > 0 {
            premise(READ_OBJECT, || {
                format!("level {level} of loaded texture {texinfo:#x} (handle {handle:#x}) asked for: it has a resource object")
            });
            return None;
        }
        let Some((_, shape, hosted)) = r.shown.clone() else {
            premise(NOT_READ, || format!("level {level} of loaded handle {handle:#x} asked for: it has no texture"));
            return None;
        };
        let Some(mut plan) = plan(&shape, &hosted, level) else {
            premise(NOT_READ, || format!("level {level} of loaded handle {handle:#x} asked for: it does not hold it"));
            return None;
        };
        match &l.unsent {
            Some(u) => {
                if let Err(sub) = upload_footprints(&mut plan.parts, &u.copies) {
                    premise(NOT_READ, || {
                        format!("level {level} of loaded handle {handle:#x} asked for: subresource {sub} was not detiled")
                    });
                    return None;
                }
                Some(Got::Upload(u.buffer.clone(), u.base, u._pin.clone(), plan))
            }
            None if l.sent => Some(Got::Card(hosted, plan)),
            None => {
                premise(NOT_READ, || format!("level {level} of loaded handle {handle:#x} asked for: it had no upload memory"));
                None
            }
        }
    })?;
    let (hosted, plan) = match got {
        Got::Upload(buffer, base, pin, plan) => {
            // SAFETY: the cloned resource and pin keep the mapping and arena
            // cut alive even if the handle is sent or released. The footprints
            // name an immutable upload cut; the drain can read it concurrently.
            let bytes = unsafe { tight_upload(base, &plan.parts, plan.rows, plan.row_bytes) };
            drop((buffer, pin));
            add(IMAGES_UPLOAD, 1);
            return Some(plan.image(bytes));
        }
        Got::Card(hosted, plan) => (hosted, plan),
    };
    let began = std::time::Instant::now();
    let read = crate::host::host().zip(hosted.made()).and_then(|(host, texture)| {
        host.read_now(texture, &plan.parts, plan.total, |bytes| {
            // SAFETY: read_now waited for this plan's copies. Only the
            // initialized row bytes of each footprint are read, never padding.
            unsafe { tight(bytes.as_ptr().cast(), &plan.parts, plan.rows, plan.row_bytes) }
        })
    });
    add(WAIT_US, began.elapsed().as_micros() as u64);
    let Some(bytes) = read else {
        premise(NOT_READ, || format!("level {level} of loaded handle {handle:#x} could not be read back from the card"));
        return None;
    };
    add(IMAGES_CARD, 1);
    Some(plan.image(bytes))
}

/// Share the original row prefix if it covers the request (or the entire
/// placement, for a short texture). A resource object permanently invalidates
/// this snapshot even after its last Release. Readers keep their own reference.
pub fn placed_row_prefix(handle: u64, len: usize) -> Option<Arc<[u8]>> {
    with_mips(|m| {
        let r = record(m, handle).ok()?;
        let bytes = r.loaded.as_ref()?.row_prefix.as_ref()?;
        (bytes.len() >= len.min(r.range.size as usize)).then(|| bytes.clone())
    })
}

/// The first `len` bytes of loaded handle `handle`'s memory as the title
/// placed them (fewer where the texture is smaller), for title code that
/// reads a texture's memory itself, with no layout object (`apps/larp`
/// `mips.rs` `rows_from_memory`): the plain images ([`level_image`]) of the
/// levels that begin there, each put back by the layout the bytes came in
/// (`larp_formats::texture::Layout::tile`). What the layout leaves
/// between levels is zero. None, with the premise said: not a live loaded
/// handle, a level's image not to be had, a layout with no address for an
/// element.
pub fn memory_start(handle: u64, len: usize) -> Option<Vec<u8>> {
    let _zone = larp_tracy::zone!("mips: a loaded texture's memory rebuilt");
    let layout = with_mips(|m| match record(m, handle) {
        Ok(r) if r.loaded.is_some() => r.shown.as_ref().map(|(_, shape, _)| shape.layout().clone()),
        _ => None,
    });
    let Some(layout) = layout else {
        premise(NOT_READ, || format!("the memory of loaded handle {handle:#x} asked for: it has no texture"));
        return None;
    };
    let len = len.min(layout.size as usize);
    let three_d = layout.desc.dimension == larp_formats::texture::Dimension::Tex3d;
    let slices = if three_d { 1 } else { layout.slices };
    let mut tiled = vec![0u8; layout.size as usize];
    for level in 0..layout.desc.mips.min(layout.mips.len() as u32) {
        let mut image = None;
        for slice in 0..slices {
            if place(&layout, level, slice).0 >= len as u64 {
                continue;
            }
            if image.is_none() {
                image = Some(level_image(handle, level)?);
            }
            let i = image.as_ref()?;
            let slice_bytes = i.row_bytes as usize * i.rows as usize;
            let rows = if three_d { i.bytes.get(..) } else { i.bytes.get(slice as usize * slice_bytes..) };
            let put = rows.map(|rows| layout.tile(&mut tiled, level, slice, rows, i.row_bytes as usize, slice_bytes));
            if !matches!(put, Some(Ok(()))) {
                premise(NOT_READ, || {
                    format!("the memory of loaded handle {handle:#x} asked for: level {level} of slice {slice} is not put back by its layout ({put:?})")
                });
                return None;
            }
        }
    }
    tiled.truncate(len);
    Some(tiled)
}

/// A level's subresources, one per slice, and their footprints packed in a
/// read-back buffer of `total` bytes; the rows of each depth slice of a
/// subresource and the bytes of a row with no padding; the level's size.
struct Plan {
    parts: Vec<(u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)>,
    total: u64,
    rows: u32,
    row_bytes: u32,
    width: u32,
    height: u32,
    depth: u32,
}

impl Plan {
    fn image(&self, bytes: Vec<u8>) -> CpuImage {
        CpuImage {
            bytes: bytes.into(),
            width: self.width,
            height: self.height,
            depth: self.depth,
            row_bytes: self.row_bytes,
            rows: self.rows,
        }
    }
}

/// The [`Plan`] of title level `level` of `hosted` (of `shape`).
fn plan(shape: &Shape, hosted: &Hosted, level: u32) -> Option<Plan> {
    let host = crate::host::host()?;
    let d = hosted.desc();
    let three_d = d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    let slices = if three_d { 1 } else { u32::from(d.DepthOrArraySize).max(1) };
    let (base, _) = shape.levels();
    let mut parts = Vec::with_capacity(slices as usize);
    let (mut total, mut rows, mut row_bytes) = (0u64, 0u32, 0u64);
    for slice in 0..slices {
        let sub = subresource(shape, hosted, level, slice)?;
        let mut f = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        let mut bytes = 0u64;
        total = total.next_multiple_of(PLACEMENT);
        // SAFETY: outputs for one subresource.
        unsafe {
            host.device.GetCopyableFootprints(d, sub, 1, total, Some(&mut f), Some(&mut rows), Some(&mut row_bytes), Some(&mut bytes));
        }
        if bytes == u64::MAX || bytes == 0 {
            return None;
        }
        total += bytes;
        parts.push((sub, f));
    }
    let host_level = level.checked_sub(base)?;
    let depth = if three_d { (u32::from(d.DepthOrArraySize) >> host_level).max(1) } else { slices };
    Some(Plan {
        parts,
        total,
        rows,
        row_bytes: u32::try_from(row_bytes).ok()?,
        width: u32::try_from((d.Width >> host_level).max(1)).ok()?,
        height: (d.Height >> host_level).max(1),
        depth,
    })
}

/// Substitute the detiler's offsets and pitches without changing slice order.
fn upload_footprints(
    parts: &mut [(u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)],
    copies: &[(u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)],
) -> Result<(), u32> {
    for (sub, footprint) in parts {
        *footprint = copies.iter().find(|c| c.0 == *sub).ok_or(*sub)?.1;
    }
    Ok(())
}

/// Packs unsent rows directly from the write-combined upload mapping.
///
/// # Safety
/// `base` holds every footprint in `parts`, the rows are immutable for the
/// duration of the read, and the upload producer's writes are ordered before
/// this call.
unsafe fn tight_upload(
    base: *const u8,
    parts: &[(u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)],
    rows: u32,
    row_bytes: u32,
) -> Vec<u8> {
    #[cfg(target_arch = "x86_64")]
    if row_bytes >= 32
        && std::arch::is_x86_feature_detected!("avx2")
        && parts.iter().all(|(_, f)| {
            base.wrapping_add(f.Offset as usize).addr().is_multiple_of(32)
                && f.Footprint.RowPitch.is_multiple_of(32)
        })
    {
        // SAFETY: AVX2 is available and every row starts on a 32-byte boundary.
        return unsafe { tight_upload_avx2(base, parts, rows, row_bytes) };
    }
    // SAFETY: the caller guarantees every footprint is mapped and immutable.
    unsafe { tight(base, parts, rows, row_bytes) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn tight_upload_avx2(
    base: *const u8,
    parts: &[(u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)],
    rows: u32,
    row_bytes: u32,
) -> Vec<u8> {
    use std::arch::x86_64::{_mm_mfence, _mm256_storeu_si256, _mm256_stream_load_si256};

    let (rows, row_bytes) = (rows as usize, row_bytes as usize);
    let capacity = parts
        .iter()
        .map(|(_, f)| f.Footprint.Depth as usize * rows * row_bytes)
        .sum();
    let mut out = Vec::with_capacity(capacity);

    // SAFETY: the MIPS lock hand-off orders the producer's writes; MFENCE
    // drains pending write-combined stores before MOVNTDQA reads them.
    // Each aligned vector stays within its row; the scalar tail completes it.
    unsafe {
        _mm_mfence();
        for (_, f) in parts {
            let pitch = f.Footprint.RowPitch as usize;
            for row in 0..f.Footprint.Depth as usize * rows {
                let src = base.add(f.Offset as usize + row * pitch);
                let end = row_bytes - row_bytes % 32;
                let dst = out.spare_capacity_mut().as_mut_ptr().cast::<u8>();
                for at in (0..end).step_by(32) {
                    _mm256_storeu_si256(
                        dst.add(at).cast(),
                        _mm256_stream_load_si256(src.add(at).cast()),
                    );
                }
                std::ptr::copy_nonoverlapping(src.add(end), dst.add(end), row_bytes - end);
                out.set_len(out.len() + row_bytes);
            }
        }
        _mm_mfence();
    }
    out
}

/// The pieces `parts` (footprints from `base`) as one plain image: per
/// piece, per depth slice, `rows` rows of `row_bytes`.
///
/// # Safety
/// `base` holds every footprint.
unsafe fn tight(base: *const u8, parts: &[(u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)], rows: u32, row_bytes: u32) -> Vec<u8> {
    let (rows, row_bytes) = (rows as usize, row_bytes as usize);
    let mut out = Vec::with_capacity(parts.iter().map(|(_, f)| f.Footprint.Depth as usize * rows * row_bytes).sum());
    for (_, f) in parts {
        let pitch = f.Footprint.RowPitch as usize;
        let count = f.Footprint.Depth as usize * rows;
        let (count, bytes) = if pitch == row_bytes && count != 0 { (1, count * row_bytes) } else { (count, row_bytes) };
        for row in 0..count {
            // SAFETY: the caller holds the footprint. With no row padding its rows are contiguous.
            let from = unsafe { std::slice::from_raw_parts(base.add(f.Offset as usize + row * pitch), bytes) };
            out.extend_from_slice(from);
        }
    }
    out
}

#[cfg(test)]
mod upload_row_tests {
    use super::*;

    #[test]
    fn upload_rows_keep_slice_order_and_exclude_padding() {
        #[repr(align(32))]
        struct Mapped([u8; 512]);
        let mapped = Mapped(std::array::from_fn(|i| (i ^ (i >> 4)) as u8));
        for (offset, pitch) in [(32, 96), (33, 96), (32, 97)] {
            let footprint = |at| D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                Offset: at as u64,
                Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                    RowPitch: pitch as u32,
                    Depth: 2,
                    ..Default::default()
                },
                ..Default::default()
            };
            let parts = [(5, footprint(256 + offset)), (1, footprint(offset))];
            for width in [31, 32, 49, 64, 81] {
                // SAFETY: both footprints hold two rows wholly inside the mapping.
                let got = unsafe { tight_upload(mapped.0.as_ptr(), &parts, 1, width) };
                let expected: Vec<_> = [
                    256 + offset,
                    256 + offset + pitch,
                    offset,
                    offset + pitch,
                ]
                .into_iter()
                .flat_map(|at| {
                    let at = at as usize;
                    mapped.0[at..at + width as usize].iter().copied()
                })
                .collect();
                assert_eq!(
                    got,
                    expected,
                    "offset={offset}, pitch={pitch}, width={width}"
                );

                #[cfg(target_arch = "x86_64")]
                if offset == 32
                    && pitch == 96
                    && width == 81
                    && std::arch::is_x86_feature_detected!("avx2")
                {
                    // SAFETY: the CPU supports AVX2 and the mapped rows are 32-byte aligned.
                    let avx2 = unsafe { tight_upload_avx2(mapped.0.as_ptr(), &parts, 1, width) };
                    assert_eq!(avx2, expected);
                }
            }
        }
    }
}

#[cfg(test)]
mod upload_image_tests {
    use super::*;

    #[test]
    fn packed_rows_keep_depth_planes_and_skip_padding_between_rows() {
        let footprint = |offset, pitch, depth| D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            Offset: offset,
            Footprint: D3D12_SUBRESOURCE_FOOTPRINT { RowPitch: pitch, Depth: depth, ..Default::default() },
        };
        let parts = [(2, footprint(1, 2, 2)), (6, footprint(10, 3, 1))];
        let mapped = [0, 1, 2, 3, 4, 5, 6, 7, 8, 0, 9, 10, 0, 11, 12];
        // SAFETY: the two footprints occupy bytes 1..9 and 10..15 in mapped.
        let image = unsafe { tight(mapped.as_ptr(), &parts, 2, 2) };
        assert_eq!(image, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
    }

    /// `cargo test --release -p larp-gpu --lib bench_level_readback -- --ignored --nocapture --test-threads=1`
    #[test]
    #[ignore = "D3D12 readback benchmark"]
    fn bench_level_readback() {
        let Some(host) = crate::host::host() else {
            eprintln!("skipping level readback without a supported D3D12 device");
            return;
        };
        // RGBA8, one level. The first width needs padding in the readback buffer.
        for (w, h) in [(253, 256), (1024, 1024), (1920, 1080)] {
            let desc = [3, 0, 0, 0, w, 0, h, 1 | (1 << 16), 28, 1, 0, 0, 0, 0];
            let shape = crate::texevents::handle_shape(&desc, 0).unwrap();
            let layout = shape.layout();
            let pixels: Vec<_> = (0..w * h * 4).map(|i| (i * 7 + i / 61) as u8).collect();
            let mut tiled = vec![0; layout.size as usize];
            layout.tile(&mut tiled, 0, 0, &pixels, w as usize * 4, pixels.len()).unwrap();
            let handle = hand_out_loaded(&Loaded {
                texture: 1,
                desc,
                memory: tiled.as_ptr() as usize,
                size: layout.size,
                row_prefix_len: 0,
            });
            field_names(handle, true);
            let list = host.new_list().unwrap();
            list.close();
            host.execute(&[&list]);
            assert!(with_mips(|m| record(m, handle).unwrap().loaded.as_ref().unwrap().sent));
            assert!(level_image(handle, 0).unwrap().bytes.as_ref() == pixels);
            let start = std::time::Instant::now();
            for _ in 0..16 {
                std::hint::black_box(level_image(handle, 0).unwrap());
            }
            println!("{w} x {h} RGBA8 readback in {:?} per image", start.elapsed() / 16);
            field_names(handle, false);
        }
    }

    #[test]
    fn unsent_image_uses_upload_footprints_in_level_order() {
        let footprint = |offset, pitch| D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            Offset: offset,
            Footprint: D3D12_SUBRESOURCE_FOOTPRINT { RowPitch: pitch, Depth: 1, ..Default::default() },
        };
        let mut level = [(2, footprint(0, 2)), (6, footprint(4, 2))];
        let copies = [(6, footprint(0, 3)), (2, footprint(8, 4))];
        upload_footprints(&mut level, &copies).unwrap();

        let mapped = [21, 22, 0, 23, 24, 0, 0, 0, 11, 12, 0, 0, 13, 14];
        // SAFETY: both remapped footprints are within `mapped`.
        let image = unsafe { tight(mapped.as_ptr(), &level, 2, 2) };
        assert_eq!(image, [11, 12, 13, 14, 21, 22, 23, 24]);
        assert_eq!(upload_footprints(&mut level, &copies[..1]), Err(2));
    }

    #[test]
    fn detile_part_placement_covers_padded_last_row_and_rejects_overflow() {
        let footprint = |offset, pitch, depth| D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            Offset: offset,
            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                RowPitch: pitch,
                Depth: depth,
                ..Default::default()
            },
        };
        let mut one_by_one = footprint(99, 256, 1);
        assert_eq!(place_detile_part(0, &mut one_by_one, 1, 4), Some(256));
        assert_eq!(one_by_one.Offset, 0);

        let mut tex_32 = footprint(0, 256, 1);
        assert_eq!(place_detile_part(256, &mut tex_32, 32, 8_064), Some(512 + 8_192));
        assert_eq!(tex_32.Offset, 512);

        let mut overflow = footprint(7, u32::MAX, 2);
        assert_eq!(place_detile_part(0, &mut overflow, u32::MAX, 4), None);
        assert_eq!(overflow.Offset, 7);

        let mut align_overflow = tex_32;
        assert_eq!(place_detile_part(u64::MAX - 1, &mut align_overflow, 1, 4), None);
        assert_eq!(place_detile_part(u64::MAX - 10, &mut align_overflow, 32, 8_064), None);
    }
}

/// At the end of a place on this thread (`crate::streamed::placed`, with
/// the place's chunks, title addresses and bytes): the 4 KiB pages of the
/// streaming arena that lie wholly inside the ranges of the loaded
/// textures handed out on this thread since its last place, ranges that
/// touch taken as one, sorted and apart. A range is taken only while its
/// handle lives and when it lies inside one of the chunks and the arena;
/// the thread's notes go here whatever they were.
pub(crate) fn placed_pages(chunks: &[(usize, usize)]) -> Vec<(usize, usize)> {
    const SMALL: usize = 4096;
    let notes = NOTES.with(|n| std::mem::take(&mut *n.borrow_mut()));
    if notes.is_empty() {
        return Vec::new();
    }
    let live: Vec<bool> = with_mips(|m| notes.iter().map(|&(h, ..)| record(m, h).is_ok_and(|r| r.loaded.is_some())).collect());
    let mut ranges = Vec::with_capacity(notes.len());
    for (&(_, at, len), live) in notes.iter().zip(live) {
        if !crate::pager::in_arena(at, len.max(1)) {
            add(OUTSIDE_ARENA, 1);
            add(OUTSIDE_BYTES, len as u64);
            continue;
        }
        if !live || !chunks.iter().any(|&(c, n)| at >= c && at + len <= c + n) {
            add(NOTES_UNUSED, 1);
            continue;
        }
        ranges.push((at, at + len));
    }
    ranges.sort_unstable();
    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
    for (a, b) in ranges {
        match merged.last_mut() {
            Some(last) if a <= last.1 => last.1 = last.1.max(b),
            _ => merged.push((a, b)),
        }
    }
    let noted: usize = merged.iter().map(|&(a, b)| b - a).sum();
    let pages: Vec<(usize, usize)> = merged
        .into_iter()
        .filter_map(|(a, b)| {
            let (a, b) = (a.next_multiple_of(SMALL), b / SMALL * SMALL);
            (a < b).then_some((a, b))
        })
        .collect();
    let given: usize = pages.iter().map(|&(a, b)| b - a).sum();
    add(SHARED_BYTES, (noted - given) as u64);
    pages
}

/// Bytes of loaded textures' pages given up since the start ([`given_up`]),
/// in every build.
static GIVEN_UP: AtomicU64 = AtomicU64::new(0);

/// The pages [`placed_pages`] gave were given up to the system: `discarded`
/// bytes by `DiscardVirtualMemory`, `reset` by `MEM_RESET`, `refused` by
/// neither (said once).
pub(crate) fn given_up(discarded: u64, reset: u64, refused: u64) {
    GIVEN_UP.fetch_add(discarded + reset, Relaxed);
    add(DISCARDED_BYTES, discarded);
    add(RESET_BYTES, reset);
    if refused > 0 {
        premise(NOT_GIVEN, || format!("{refused:#x} bytes of loaded textures' pages the system would not take back"));
    }
}

/// [`GIVEN_UP`].
pub(crate) fn given_up_bytes() -> u64 {
    GIVEN_UP.load(Relaxed)
}

/// The premises ([`premise`]): a handle not known (not of a handle's
/// shape, or never handed out); used after its release; a view or object
/// of another description than the handle's; bytes landing past a
/// buffer, at a handle, or twice in a buffer (requests that overlap); a
/// buffer never completed; a level's place in the layout disagreeing with a read
/// or a loaded texture's bytes; a read or issue with no change open; a
/// handle of one kind used as the other; an object at a loaded handle in a
/// layout that writes; a loaded handle's object mapped; a texture view or
/// object in the streaming arena; a CPU reader's texture with an object; a
/// level not read back; pages the system would not take back; of the kept
/// textures (module comment): a mip texture with no name; a name found
/// with another description; a read of a change answered from the store; a
/// piece detiled again that differs from what filled the found texture; no
/// budget reported for the card.
const UNKNOWN: usize = 0;
const STALE: usize = 1;
const OTHER_DESC: usize = 2;
const OUTSIDE: usize = 3;
const UNLANDED: usize = 4;
const PLACE: usize = 5;
const NO_CHANGE: usize = 6;
const OTHER_KIND: usize = 7;
const LAYOUT: usize = 8;
const MAPPED: usize = 9;
const ARENA: usize = 10;
const READ_OBJECT: usize = 11;
const NOT_READ: usize = 12;
const NOT_GIVEN: usize = 13;
const KEPT_UNNAMED: usize = 14;
const KEPT_OTHER_DESC: usize = 15;
const KEPT_READ: usize = 16;
const KEPT_DIFFERENT: usize = 17;
const KEPT_NO_BUDGET: usize = 18;
const PREMISES: usize = 19;
const PREMISE_NAMES: [&str; PREMISES] = [
    "a handle not known",
    "a handle used after its release",
    "a view or an object of another description than the handle's",
    "bytes landing past a transient buffer, at a handle, or twice in a buffer",
    "a buffer never completed (a view of levels whose reads have not landed, a release with reads to land, a failed read)",
    "a level's place in the layout disagreeing with a read's or a loaded texture's bytes or size",
    "a read or an issue with no change open",
    "a handle of one kind used as the other (a mip handle's call with a loaded handle, or the reverse)",
    "a resource object at a loaded handle asked for in a layout that writes",
    "a loaded handle's resource object mapped",
    "a texture view or object in a resource's chunk of the streaming arena (must be none: loaded textures are at their handles)",
    "a CPU reader's loaded texture with a resource object (its state is the title's lists')",
    "a loaded texture's level not read back",
    "loaded textures' pages the system would not take back",
    "a mip texture with no name (no file record for its texinfo, or the texinfo before its file's table): never kept",
    "a name found in the store with another description than the change's (the name does not name one texture)",
    "a read made for a change answered from the store",
    "a piece of a found texture detiled again differs from what filled it (LARP_KEPT_CHECK; expected 0)",
    "no budget reported for the card's memory (nothing is kept)",
];
/// Since the start, in every build.
static WRONG: [AtomicU64; PREMISES] = [const { AtomicU64::new(0) }; PREMISES];

/// A premise of the design found wrong: counted, said once per kind (with
/// `what`), in every build.
fn premise(kind: usize, what: impl FnOnce() -> String) {
    if WRONG[kind].fetch_add(1, Relaxed) == 0 {
        tracing::warn!(
            "mip handles: a premise is wrong: {}: {} (said once; counted in the line \"mip handles: premises\")",
            PREMISE_NAMES[kind],
            what()
        );
    }
}

// Per-frame counts (diagnostics builds).
const HANDED_WHOLE: usize = 0;
const HANDED_IN_PLACE: usize = 1;
const GROWN: usize = 2;
const SHRUNK: usize = 3;
const RELEASED: usize = 4;
const READS: usize = 5;
const READ_BYTES: usize = 6;
const DETILED_BYTES: usize = 7;
const CARD_COPIES: usize = 8;
const CARD_BYTES: usize = 9;
const VIEWS: usize = 10;
const VIEWS_DEVICE: usize = 11;
const EXCHANGED: usize = 12;
const SLOTS_REMADE: usize = 13;
const OBJECTS_ASKED: usize = 14;
const NO_UPLOAD: usize = 15;
const NOT_DETILED: usize = 16;
const LOADED_HANDED: usize = 17;
const LOADED_RELEASED: usize = 18;
const LOADED_BYTES: usize = 19;
const UNNAMED: usize = 20;
const OBJECTS_MADE: usize = 21;
const IMAGES_UPLOAD: usize = 22;
const IMAGES_CARD: usize = 23;
const WAIT_US: usize = 24;
const DISCARDED_BYTES: usize = 25;
const RESET_BYTES: usize = 26;
const SHARED_BYTES: usize = 27;
const OUTSIDE_ARENA: usize = 28;
const OUTSIDE_BYTES: usize = 29;
const NOTES_UNUSED: usize = 30;
const FROM_SHOWN: usize = 31;
const FROM_KEPT: usize = 32;
const NOT_FOUND: usize = 33;
const READS_SAVED: usize = 34;
const READ_BYTES_SAVED: usize = 35;
const KEPT_ENTERED: usize = 36;
const DROPPED: usize = 37;
const DROPPED_BYTES: usize = 38;
const SUPERSEDED: usize = 39;
const NOT_INDEXED: usize = 40;
const CHECK_COMPARED: usize = 41;
const CHECK_DIFFERENT: usize = 42;
const CHECK_UNCOMPARED: usize = 43;
const COUNTS: usize = 44;

static FRAME: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];

#[inline]
fn add(i: usize, n: u64) {
    #[cfg(feature = "diagnostics")]
    FRAME[i].fetch_add(n, Relaxed);
    #[cfg(not(feature = "diagnostics"))]
    let _ = (i, n, &FRAME);
}

/// The drain made `n` slots showing a handle again (`Host::texture_send`).
pub(crate) fn remade(n: u64) {
    add(SLOTS_REMADE, n);
}

/// Formats the periodic mip-ahead skip line for [`line`] (`None` when nothing
/// was skipped since the last report).
fn ahead_skips_line(skips: AheadSkips) -> Option<String> {
    if !skips.any() {
        return None;
    }
    Some(format!(
        "mip handles: mip-ahead skipped since the last line: {} jobs for critical commit pressure \
         ({} before enqueue, {} on worker), {} dropped, {} already settled",
        skips.critical_total(),
        skips.critical_enqueue,
        skips.critical_worker,
        skips.dropped,
        skips.settled,
    ))
}

/// The periodic line, beside the allocator's (`crate::host`): in a
/// diagnostics build the handles' counts per frame and any worker mip-ahead
/// skips; in every build mip-ahead skips caused by critical commit pressure
/// and the premises found wrong since the start, when one of the counts moved
/// since the line last said them.
pub(crate) fn line(frames: f64) {
    let ahead_skips = AHEAD_SKIPS.take();
    #[cfg(feature = "diagnostics")]
    {
        let c: [f64; COUNTS] = std::array::from_fn(|i| FRAME[i].swap(0, Relaxed) as f64 / frames);
        let mb = |i: usize| c[i] / 1e6;
        if c.iter().any(|&n| n > 0.0) {
            let (live, buffers) = with_mips(|m| (m.slots.iter().filter(|s| s.record.is_some()).count(), m.buffers.len()));
            tracing::debug!(
                "mip handles per frame: handed out {:.2} whole, {:.2} in place; level sets grown {:.2}, shrunk {:.2}; \
                 released {:.2}; reads into transient buffers {:.2}, {:.2} MB; detiled {:.2} MB (reads with no upload \
                 memory {:.2}, slices not detiled {:.2}); card copies {:.1} subresources, {:.2} MB; views of handles \
                 {:.1}, through device 0x230 {:.2}; textures exchanged {:.2}, slots made again {:.1}; resource \
                 objects asked for at a handle {:.2}; now {live} handles, {buffers} buffers waiting for bytes",
                c[HANDED_WHOLE],
                c[HANDED_IN_PLACE],
                c[GROWN],
                c[SHRUNK],
                c[RELEASED],
                c[READS],
                mb(READ_BYTES),
                mb(DETILED_BYTES),
                c[NO_UPLOAD],
                c[NOT_DETILED],
                c[CARD_COPIES],
                mb(CARD_BYTES),
                c[VIEWS],
                c[VIEWS_DEVICE],
                c[EXCHANGED],
                c[SLOTS_REMADE],
                c[OBJECTS_ASKED],
            );
            let images = c[IMAGES_CARD].max(f64::MIN_POSITIVE);
            tracing::debug!(
                "loaded handles per frame: handed out {:.2}, released {:.2} ({:.2} named by nothing when made); detiled at the place {:.2} MB; resource objects made at a handle {:.2}; level images from upload memory {:.2}, read back from the card {:.2} (waited {:.3} ms each); pages given up {:.3} MB (discarded {:.3}, reset {:.3}); texture bytes on shared pages {:.3} MB; textures outside the arena {:.2} ({:.3} MB); noted textures not taken (released, or outside the place's chunks) {:.2}",
                c[LOADED_HANDED],
                c[LOADED_RELEASED],
                c[UNNAMED],
                mb(LOADED_BYTES),
                c[OBJECTS_MADE],
                c[IMAGES_UPLOAD],
                c[IMAGES_CARD],
                c[WAIT_US] / 1e3 / images,
                mb(DISCARDED_BYTES) + mb(RESET_BYTES),
                mb(DISCARDED_BYTES),
                mb(RESET_BYTES),
                mb(SHARED_BYTES),
                c[OUTSIDE_ARENA],
                mb(OUTSIDE_BYTES),
                c[NOTES_UNUSED],
            );
        }
        let (kept, kept_bytes, stored) = with_mips(|m| (m.store.kept.len(), m.store.kept_bytes, m.store.by_name.len()));
        let found = [FROM_SHOWN, FROM_KEPT, NOT_FOUND, KEPT_ENTERED, DROPPED, CHECK_COMPARED, CHECK_UNCOMPARED];
        if kept > 0 || found.iter().any(|&i| c[i] > 0.0) {
            let card = crate::cardmem::figures().map_or("not reported".to_owned(), |f| {
                let heaps = crate::texheap::bytes().map_or(String::new(), |[heaps, taken]| {
                    format!(
                        "; the host textures' heaps: {} MB, {} MB of them free ({} MB asked free by the budget now)",
                        heaps >> 20,
                        heaps.saturating_sub(taken) >> 20,
                        (f.used + f.reserve()).saturating_sub(f.target()) >> 20
                    )
                });
                format!(
                    "{} MB in use against a target of {} MB (a budget of {} MB, the reserve {} MB){heaps}",
                    f.used >> 20,
                    f.target() >> 20,
                    f.budget >> 20,
                    f.reserve() >> 20
                )
            });
            tracing::debug!(
                "kept mip textures per frame: changes answered from a shown texture {:.2}, from a kept one {:.2}, not \
                 found {:.2}; reads not made {:.2}, {:.2} MB; textures kept {:.2}, dropped for the limit {:.2} ({:.2} \
                 MB), kept ones replaced by a new texture of their name {:.2}, new textures of a name shown elsewhere \
                 (not indexed) {:.2}; the check: pieces compared {:.1}, different {:.2} (expected 0), with nothing to \
                 compare {:.1}; now {kept} kept textures, {:.1} MB, {} shown; the card: {card}",
                c[FROM_SHOWN],
                c[FROM_KEPT],
                c[NOT_FOUND],
                c[READS_SAVED],
                mb(READ_BYTES_SAVED),
                c[KEPT_ENTERED],
                c[DROPPED],
                mb(DROPPED_BYTES),
                c[SUPERSEDED],
                c[NOT_INDEXED],
                c[CHECK_COMPARED],
                c[CHECK_DIFFERENT],
                c[CHECK_UNCOMPARED],
                kept_bytes as f64 / 1e6,
                stored - kept,
            );
        }
        if ahead_skips.critical_total() == 0
            && let Some(skip_line) = ahead_skips_line(ahead_skips)
        {
            tracing::debug!("{skip_line}");
        }
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = frames;
    if ahead_skips.critical_total() > 0
        && let Some(skip_line) = ahead_skips_line(ahead_skips)
    {
        tracing::info!("{skip_line}");
    }
    // Said when a count moved since the line last said them: the counts
    // only rise, so their sum tells.
    static SAID: AtomicU64 = AtomicU64::new(0);
    let wrong: [u64; PREMISES] = std::array::from_fn(|i| WRONG[i].load(Relaxed));
    let sum: u64 = wrong.iter().sum();
    if sum != SAID.swap(sum, Relaxed) {
        let all: Vec<String> =
            wrong.iter().zip(PREMISE_NAMES).filter(|(n, _)| **n > 0).map(|(n, name)| format!("{name} {n}")).collect();
        tracing::warn!("mip handles: premises found wrong since the start (each said once): {}", all.join("; "));
    }
}

#[cfg(test)]
mod make_ahead_tests {
    use std::cell::Cell;
    use std::collections::VecDeque;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    use std::sync::{Arc, Weak};

    use crate::commit_pressure::CommitPressure;

    use super::{
        AheadEnqueue, AheadSkip, AheadSkipCounters, AheadSkips, ahead_skips_line, enqueue_ahead, make_ahead_of,
        record_ahead_enqueue,
    };

    #[test]
    fn makes_a_live_unsettled_texture_once() {
        let live = Arc::new(5u32);
        let made = Cell::new(Vec::new());
        let ran = make_ahead_of(Arc::downgrade(&live), CommitPressure::Normal, |_| false, |v| made.set(vec![*v]));
        assert_eq!(ran, Ok(()));
        assert_eq!(made.take(), vec![5]);

        let calls = Cell::new(0);
        let tight = make_ahead_of(
            Arc::downgrade(&live),
            CommitPressure::Tight,
            |_| false,
            |_| calls.set(calls.get() + 1),
        );
        assert_eq!(tight, Ok(()));
        assert_eq!(calls.get(), 1);
    }

    #[test]
    fn skips_a_texture_let_go_or_already_settled() {
        let calls = Cell::new(0);
        let skips = AheadSkipCounters::new();
        // Let go before a worker reached it: not upgraded, not made.
        let gone = Arc::downgrade(&Arc::new(1u32));
        let err = make_ahead_of(gone, CommitPressure::Normal, |_| false, |_| calls.set(calls.get() + 1))
            .expect_err("dropped target should skip");
        assert_eq!(err, AheadSkip::Dropped);
        skips.record_worker_skip(err);

        let never: Weak<u32> = Weak::new();
        let err = make_ahead_of(never, CommitPressure::Normal, |_| false, |_| calls.set(calls.get() + 1))
            .expect_err("empty weak should skip");
        assert_eq!(err, AheadSkip::Dropped);
        skips.record_worker_skip(err);

        // Made (or settled unmade) by another maker first.
        let settled = Arc::new(2u32);
        let err = make_ahead_of(
            Arc::downgrade(&settled),
            CommitPressure::Normal,
            |_| true,
            |_| calls.set(calls.get() + 1),
        )
        .expect_err("settled target should skip");
        assert_eq!(err, AheadSkip::Settled);
        skips.record_worker_skip(err);
        assert_eq!(calls.get(), 0);

        assert_eq!(
            skips.take(),
            AheadSkips { critical_enqueue: 0, critical_worker: 0, dropped: 2, settled: 1 },
        );
        assert_eq!(skips.take(), AheadSkips::default());

        // Positive control: the same calls on a live, unsettled one make it under non-critical pressure.
        let live = Arc::new(3u32);
        for pressure in [CommitPressure::Normal, CommitPressure::Tight] {
            assert_eq!(
                make_ahead_of(Arc::downgrade(&live), pressure, |v| *v != 3, |_| calls.set(calls.get() + 1)),
                Ok(()),
            );
        }
        assert_eq!(calls.get(), 2);
    }

    #[test]
    fn a_weak_does_not_keep_the_texture_alive() {
        let strong = Arc::new(4u32);
        let weak = Arc::downgrade(&strong);
        drop(strong);
        assert_eq!(weak.strong_count(), 0);
        assert_eq!(
            make_ahead_of(weak, CommitPressure::Normal, |_| false, |_| panic!("a texture let go is never made")),
            Err(AheadSkip::Dropped),
        );
    }

    #[test]
    fn skips_under_critical_commit_pressure_without_touching_no_place_and_recovers() {
        let live = Arc::new(9u32);
        let skips = AheadSkipCounters::new();
        let no_place = AtomicU64::new(0);

        // Enqueue-side under Critical: unsettled target is skipped and counted without touching no_place.
        let push_calls = Cell::new(0);
        let outcome = enqueue_ahead(&live, false, CommitPressure::Critical, |_| {
            push_calls.set(push_calls.get() + 1);
            true
        });
        assert_eq!(outcome, AheadEnqueue::CriticalPressure);
        assert_eq!(push_calls.get(), 0);
        record_ahead_enqueue(outcome, &skips, Some(&no_place));
        assert_eq!(no_place.load(Relaxed), 0);

        // Decoy: already-settled target under Critical does not count as a pressure skip.
        let settled_outcome = enqueue_ahead(&live, true, CommitPressure::Critical, |_| {
            push_calls.set(push_calls.get() + 1);
            true
        });
        assert_eq!(settled_outcome, AheadEnqueue::Settled);
        assert_eq!(push_calls.get(), 0);
        record_ahead_enqueue(settled_outcome, &skips, Some(&no_place));
        assert_eq!(no_place.load(Relaxed), 0);

        // Queue full under non-critical pressure increments no_place, not critical skips.
        for pressure in [CommitPressure::Normal, CommitPressure::Tight] {
            let full_outcome = enqueue_ahead(&live, false, pressure, |_| false);
            assert_eq!(full_outcome, AheadEnqueue::NoPlace);
            record_ahead_enqueue(full_outcome, &skips, Some(&no_place));
        }
        assert_eq!(no_place.load(Relaxed), 2);

        // Worker-side under Critical: drops Weak before upgrade/settled/make and records worker skip.
        let settled_checks = Cell::new(0);
        let make_calls = Cell::new(0);
        let worker_err = make_ahead_of(
            Arc::downgrade(&live),
            CommitPressure::Critical,
            |_| {
                settled_checks.set(settled_checks.get() + 1);
                false
            },
            |_| make_calls.set(make_calls.get() + 1),
        )
        .expect_err("critical pressure must skip on worker");
        assert_eq!(worker_err, AheadSkip::CriticalPressure);
        assert_eq!(Arc::weak_count(&live), 0);
        assert_eq!(settled_checks.get(), 0);
        assert_eq!(make_calls.get(), 0);
        skips.record_worker_skip(worker_err);

        // Recovery under Tight and Normal: enqueues and runs make without incrementing skips or no_place.
        let mut recovered = Vec::new();
        for pressure in [CommitPressure::Tight, CommitPressure::Normal] {
            let outcome = enqueue_ahead(&live, false, pressure, |weak| {
                recovered.push(weak);
                true
            });
            assert_eq!(outcome, AheadEnqueue::Queued);
            record_ahead_enqueue(outcome, &skips, Some(&no_place));
            let weak = recovered.pop().expect("job queued once pressure recovered");
            assert_eq!(
                make_ahead_of(weak, pressure, |_| false, |_| make_calls.set(make_calls.get() + 1)),
                Ok(()),
            );
        }
        assert_eq!(make_calls.get(), 2);
        assert_eq!(no_place.load(Relaxed), 2);
        assert_eq!(
            skips.take(),
            AheadSkips { critical_enqueue: 1, critical_worker: 1, dropped: 0, settled: 0 },
        );
    }

    #[test]
    fn critical_pressure_skip_releases_weak_ref_and_does_not_block_worker_queue() {
        let item = Arc::new(11u32);
        let skips = AheadSkipCounters::new();
        let mut queue: VecDeque<Weak<u32>> = VecDeque::with_capacity(1);
        let push_bounded = |queue: &mut VecDeque<Weak<u32>>, weak| {
            if queue.len() >= 1 {
                return false;
            }
            queue.push_back(weak);
            true
        };

        assert_eq!(
            enqueue_ahead(&item, false, CommitPressure::Normal, |weak| push_bounded(&mut queue, weak)),
            AheadEnqueue::Queued,
        );
        assert_eq!(Arc::weak_count(&item), 1);
        assert_eq!(
            enqueue_ahead(&item, false, CommitPressure::Normal, |weak| push_bounded(&mut queue, weak)),
            AheadEnqueue::NoPlace,
        );

        let queued = queue.pop_front().expect("queued job");
        let calls = Cell::new(0);
        let err = make_ahead_of(queued, CommitPressure::Critical, |_| false, |_| calls.set(calls.get() + 1))
            .expect_err("critical pressure must skip queued job");
        assert_eq!(err, AheadSkip::CriticalPressure);
        skips.record_worker_skip(err);
        assert_eq!(Arc::weak_count(&item), 0);
        assert_eq!(calls.get(), 0);
        assert!(queue.is_empty());

        assert_eq!(
            enqueue_ahead(&item, false, CommitPressure::Tight, |weak| push_bounded(&mut queue, weak)),
            AheadEnqueue::Queued,
        );
        assert_eq!(Arc::weak_count(&item), 1);
        let fresh = queue.pop_front().expect("queued fresh job");
        assert_eq!(
            make_ahead_of(fresh, CommitPressure::Tight, |_| false, |_| calls.set(calls.get() + 1)),
            Ok(()),
        );
        assert_eq!(calls.get(), 1);
        assert_eq!(Arc::weak_count(&item), 0);

        assert_eq!(
            enqueue_ahead(&item, true, CommitPressure::Normal, |_| {
                panic!("settled texture should not be queued")
            }),
            AheadEnqueue::Settled,
        );
        assert_eq!(
            skips.take(),
            AheadSkips { critical_enqueue: 0, critical_worker: 1, dropped: 0, settled: 0 },
        );
    }

    #[test]
    fn ahead_skips_line_formats_counts_and_stays_quiet_when_empty() {
        assert_eq!(ahead_skips_line(AheadSkips::default()), None);

        let counters = AheadSkipCounters::new();
        for _ in 0..3 {
            counters.record_enqueue_critical();
        }
        for _ in 0..2 {
            counters.record_worker_skip(AheadSkip::CriticalPressure);
        }
        for _ in 0..4 {
            counters.record_worker_skip(AheadSkip::Dropped);
        }
        for _ in 0..5 {
            counters.record_worker_skip(AheadSkip::Settled);
        }

        let snapshot = counters.take();
        assert_eq!(snapshot.critical_total(), 5);
        assert_eq!(
            ahead_skips_line(snapshot).as_deref(),
            Some(
                "mip handles: mip-ahead skipped since the last line: 5 jobs for critical commit pressure \
                 (3 before enqueue, 2 on worker), 4 dropped, 5 already settled"
            ),
        );
        assert_eq!(ahead_skips_line(counters.take()), None);

        let non_pressure = AheadSkips { critical_enqueue: 0, critical_worker: 0, dropped: 1, settled: 2 };
        assert_eq!(non_pressure.critical_total(), 0);
        assert_eq!(
            ahead_skips_line(non_pressure).as_deref(),
            Some(
                "mip handles: mip-ahead skipped since the last line: 0 jobs for critical commit pressure \
                 (0 before enqueue, 0 on worker), 1 dropped, 2 already settled"
            ),
        );
    }

    #[test]
    fn ahead_pool_workers_caps_at_two_on_sixteen_or_fewer_cpus() {
        for (cpus, want) in [(4, 1), (8, 2), (12, 2), (16, 2), (24, 4), (32, 4)] {
            assert_eq!(super::ahead_pool_workers(cpus), want, "cpus={cpus}");
        }
    }
}
