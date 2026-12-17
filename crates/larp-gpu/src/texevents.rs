//! Textures driven by the title's events: placed views, and texture
//! objects the title fills. Textures the host writes hold what the host
//! wrote (`crate::texture`), but for a lock of the title's that writes one
//! ([`lock_written`]).
//!
//! A texture the title places in memory and views with device method 0x230
//! changes only at an event of the title's: the view's creation
//! (`tex_init_loaded_q`, `tex_create`), its rewrite with another first
//! level, and the release of its memory (a placed chunk's release, the
//! pager's unmap). Here:
//!
//! - At a 0x230 call with a texture view ([`placed`]) the host texture
//!   holding exactly the levels the view shows is described (a registry
//!   entry by start address), or the entry's own is to be filled again for
//!   the same description and first level, and its upload is queued in
//!   event order. After the call the texture is made by the first that
//!   needs it ([`Hosted`]), and the levels' bytes are read from the address
//!   the view names and detiled into upload memory, by the layer's texture
//!   workers or by the drain that reaches the upload first ([`Late`]): the
//!   title keeps the memory a view names as it is until it releases it.
//! - A submission puts the queued copies on the host queue ahead of its
//!   lists (`Host::texture_send`, [`take`]), then makes the slots the events
//!   wrote. A slot that shows the same texture at other levels keeps
//!   showing it until every list that can read the slot is ordered after
//!   the new texture's copy ([`hold`], on every path that makes a slot).
//! - Every host view of such a record ([`lookup`]) is the entry's texture,
//!   found by address and description; no title memory is read for it.
//! - A release takes the entries starting in the range out, and the slots
//!   showing their textures are made null at the next drain. Releases: a
//!   placed chunk's, the pager's unmap, and a mip handle's release.
//!
//! A view of memory where a texture object lies (one the title created at
//! that address, or one the host writes) is not the registry's ([`takes`]):
//! its texture is the one `crate::resource::texture_at` makes for it, filled
//! at that object's events (below), or brought from the texture the host
//! writes there (`crate::texture::alias`).
//!
//! Streamed mip levels are held under handles (`crate::mips`), not in title
//! memory. A handle's shown texture is an entry of the registry keyed by
//! the handle (no address is a handle): [`lookup`], [`hold`] and [`linger`]
//! serve its views as any entry's; a texture given to a handle
//! before any drain sent its copies waits behind the entry until one does
//! ([`handle_shows`]). Its uploads and card copies
//! are `crate::mips`' own; no title memory is read for it. One host texture
//! may be the entry of several handles at once, or leave the registry and
//! come back under another handle (`crate::mips`, the kept textures): its
//! drain state (`ready`, `sent`) is the texture's and stays true, as nothing
//! writes it once a handle has shown it; `left` is the registry's, true
//! when the last entry holding it has left.
//!
//! Texture objects the title fills (resource objects: created at an
//! address, committed or in a heap, with no target, depth or unordered
//! flag) take their contents from the title's events too
//! (`crate::resource` `evented`), and so do the textures made for views
//! the title places at the memory of its own object there. A host copy of
//! such a texture is filled whole from its memory when it is made
//! ([`object_made`]: at its first use; when it has both a statement and a
//! slot of the view heap waiting for it, whichever comes second, [`feed`]
//! and `crate::descriptor` `WAITING`; the memory holds what the texture's
//! last event left, the initial data its creation tiled in for the first),
//! and again at each event:
//! the last Unmap of the Maps open on it after a lock that may have
//! written ([`object_unmapped`], the lock's mode left by the detour on
//! `tex_unlock`), and the video write-back. Video planes are texture
//! objects the decoder writes through pointers it keeps, with no lock: at
//! the player's write-back of a decoded set ([`video_written`], a detour on
//! `tex_bink_writeback_frame_planes`) each present plane is read whole at
//! its window-B address. Every such upload goes into the host copies of
//! the textures the title fills at the address (the title's own object and
//! the textures placed views of its memory show), ahead of the next
//! submission's lists (`Host::object_send`,
//! [`take_objects`]); from it a host copy is fed ([`serves`]). Until its
//! first event a host copy holds zeros.
//!
//! A texture whose contents are the host's (a target or unordered access
//! flag, or written by a host copy or resolve) is not filled from title
//! memory, with one exception: the title's lock that writes it. The last
//! Unmap of a lock whose mode may write (as `tex_unlock` states it) says the
//! texture's memory holds its contents then, whoever wrote it before; the
//! memory goes up whole into the texture's own host copy as for a texture
//! the title fills, and a host copy made after it is filled from it
//! ([`lock_written`]). The texture stays the host's otherwise.
//!
//! The registry's host textures are made in the copy state and leave each
//! drain in their resting state ([`Hosted::rest`]: shader read; for a
//! loaded handle's, shader read and copy source). No barrier of the title's
//! is passed to them and no list moves them, but for a loaded handle's
//! texture under a resource object of the title's (`crate::resource`
//! `at_handle`): a list moves that one for a use its resting state does
//! not hold, and back before it closes (`HostList::own_use`).
//!
//! The queue's lock protects the queue: upload memory is made with no lock
//! held and installed under the lock afterwards, what was decided before
//! decided again there ([`upload_then`]).

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::{Acquire, Relaxed, Release}};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;

use crate::descriptor::View;
use crate::descriptor::host::By;

const BUFFER: u32 = 1;
/// The most upload bytes that wait for a submission; past it an event's
/// bytes are read and detiled at the drain instead.
const BOUND: u64 = 256 << 20;
/// Upload memory is cut from buffers of this size; a request over
/// [`OWN_UPLOAD`] gets a buffer of its own.
const ARENA: u64 = 32 << 20;
const OWN_UPLOAD: u64 = 8 << 20;
/// `D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT`.
const PLACEMENT: u64 = 512;
/// The host's shader-read state for textures.
const SHADER_READ: D3D12_RESOURCE_STATES =
    D3D12_RESOURCE_STATES(D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0 | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0);

/// The address a placed view's description names (words 10 and 11).
fn address(desc: &[u32; 16]) -> u64 {
    u64::from(desc[10]) | u64::from(desc[11]) << 32
}

/// Whether `view` is the registry's: a shader view of a texture placed in
/// memory where no texture object lies, or of a mip handle
/// (`crate::mips`).
pub(crate) fn takes(view: &View) -> bool {
    matches!(view, View::Placed(false, r, d) if r[0] != BUFFER
        && (crate::mips::is_handle(address(d)) || crate::resource::object_at(address(d)).is_none()))
}

/// How the levels of a texture of one description, from one first level,
/// go from title memory to the host.
pub(crate) struct Shape {
    /// The console layout of the full description, plane 0.
    layout: larp_formats::texture::Layout,
    /// The title level that is the host texture's level 0.
    base: u32,
    /// The first title level uploaded: the view's first level, or 0 where
    /// the layout does not put the levels from it at the start.
    held: u32,
    /// The host texture's levels.
    levels: u32,
    /// The bytes from the address that hold the uploaded levels: what the
    /// detiling is handed (the whole layout where the levels are one run
    /// per slice).
    size: usize,
    /// The pieces of those bytes read from title memory, (offset, length):
    /// one run from 0. The rest of the `size` bytes is not read.
    runs: Vec<(u64, u64)>,
    /// The bytes of the levels shown: the entry's range.
    len: u64,
    /// The host texture's description (the title's from `base` on).
    desc: [u32; 14],
    footprints: OnceLock<Option<Footprints>>,
}

/// The uploaded subresources as the host lays them out for a copy (offsets
/// from the upload memory's start), and their bytes.
struct Footprints {
    parts: Vec<crate::texture::Part>,
    subresources: Vec<u32>,
    total: u64,
}

impl Shape {
    /// The console layout of the full description.
    pub(crate) fn layout(&self) -> &larp_formats::texture::Layout {
        &self.layout
    }

    /// The title level that is the host texture's level 0, and the first
    /// title level it holds.
    pub(crate) fn levels(&self) -> (u32, u32) {
        (self.base, self.held)
    }

    /// The footprints, worked out from the description of its host
    /// textures (`host`, [`Hosted`]'s).
    fn footprints(&self, host: &D3D12_RESOURCE_DESC) -> Option<&Footprints> {
        self.footprints.get_or_init(|| footprints(host, self.held - self.base, self.base)).as_ref()
    }

    /// Whether the levels it shows, at `start`, meet `[from, to)`.
    fn meets(&self, start: u64, from: u64, to: u64) -> bool {
        if self.runs.len() > 1 {
            self.runs.iter().any(|&(at, len)| start + at < to && start + at + len > from)
        } else {
            start < to && start + self.len.max(1) > from
        }
    }
}

/// The footprints of the subresources from `first` on of a texture with
/// the host description `d`, for title levels from `base` on: of one slice
/// (or a 3D texture) every subresource from `first`; of several slices the
/// levels from `first` of each slice.
fn footprints(d: &D3D12_RESOURCE_DESC, first: u32, base: u32) -> Option<Footprints> {
    let host = crate::host::host()?;
    let mips = u32::from(d.MipLevels).max(1);
    let three_d = d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    let slices = if three_d { 1 } else { u32::from(d.DepthOrArraySize).max(1) };
    let subresources = mips * slices;
    // The ranges of subresources copied, each (first, count).
    let ranges: Vec<(u32, u32)> = if first == 0 || slices == 1 {
        let first = first.min(subresources - 1);
        vec![(first, subresources - first)]
    } else {
        let first = first.min(mips - 1);
        (0..slices).map(|s| (s * mips + first, mips - first)).collect()
    };
    let mut parts = Vec::with_capacity(subresources as usize);
    let mut subs = Vec::with_capacity(subresources as usize);
    let mut total = 0u64;
    for (start, count) in ranges {
        // (A next range starts on the placement alignment; the first at 0.)
        total = total.checked_next_multiple_of(PLACEMENT)?;
        let mut footprints = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); count as usize];
        let mut rows = vec![0u32; count as usize];
        let mut bytes = 0;
        // SAFETY: outputs for `count` subresources.
        unsafe {
            host.device.GetCopyableFootprints(
                d,
                start,
                count,
                0,
                Some(footprints.as_mut_ptr()),
                Some(rows.as_mut_ptr()),
                None,
                Some(&mut bytes),
            );
        }
        if bytes == 0 || bytes == u64::MAX {
            return None;
        }
        for (i, (mut footprint, rows)) in footprints.into_iter().zip(rows).enumerate() {
            footprint.Offset = footprint.Offset.checked_add(total)?;
            let sub = start + i as u32;
            let (mip, slice) = if three_d { (sub, 0) } else { (sub % mips, sub / mips) };
            parts.push(crate::texture::Part { mip: base + mip, slice, footprint, rows });
            subs.push(sub);
        }
        total = crate::texture::detile_upload_bytes(total.checked_add(bytes)?, &parts)?;
    }
    Some(Footprints { parts, subresources: subs, total })
}

/// The pieces of a texture's memory laid out as `layout` that hold its
/// levels from `first` on, (offset, length), smallest level first in each
/// slice: one run from 0 for one slice (`Layout::bytes_from`), one run per
/// slice for several (slice s at s times the slice's size, its levels from
/// `first` a prefix of it: `tex_mip_commit_levels_q` 0x1443C4850 reads and
/// maps them so per slice). `None` where the layout's slices are not the
/// title's (3D, thick blocks, several samples) and `first` is not 0.
fn runs(layout: &larp_formats::texture::Layout, first: u32) -> Option<Vec<(u64, u64)>> {
    let d = &layout.desc;
    if first == 0 || first >= d.mips {
        return Some(vec![(0, layout.size)]);
    }
    if layout.slices == 1 {
        return Some(vec![(0, layout.bytes_from(first))]);
    }
    if layout.thick || d.dimension == larp_formats::texture::Dimension::Tex3d || d.samples != 1 {
        return None;
    }
    let end = layout.mips[first as usize..]
        .iter()
        .map(|m| match m.tail {
            Some(_) => layout.alignment,
            None => m.offset + u64::from(m.pitch) * u64::from(m.rows) * u64::from(d.element_bytes),
        })
        .max()
        .unwrap_or(layout.slice_size)
        .min(layout.slice_size);
    Some((0..u64::from(layout.slices)).map(|s| (s * layout.slice_size, end)).collect())
}

/// The textures the title placed in `[base, base + len)`, for the line of
/// the allocator whose arena that is (the textures of resources' chunks:
/// a mip texture is at a handle, not an address): how many, the bytes their
/// levels take there, and the bytes of the 4 KiB pages that lie wholly
/// inside them, textures that touch taken as one run.
pub(crate) fn placed_in(base: u64, len: u64) -> (u64, u64, u64) {
    fn pages((start, end): (u64, u64)) -> u64 {
        (end & !0xFFF).saturating_sub((start + 0xFFF) & !0xFFF)
    }
    with_registry(|r| {
        let (mut textures, mut bytes, mut whole) = (0u64, 0u64, 0u64);
        let mut run: Option<(u64, u64)> = None;
        for (&at, e) in r.entries.range(base..base.saturating_add(len)) {
            let end = at + e.shape.size as u64;
            textures += 1;
            bytes += e.shape.size as u64;
            run = match run {
                Some((start, reached)) if at <= reached => Some((start, reached.max(end))),
                Some(closed) => {
                    whole += pages(closed);
                    Some((at, end))
                }
                None => Some((at, end)),
            };
        }
        whole += run.map_or(0, pages);
        (textures, bytes, whole)
    })
}

/// The shape of a mip handle's texture of description `key` that holds the
/// levels from `first` on (`crate::mips`).
pub(crate) fn handle_shape(key: &[u32; 14], first: u32) -> Option<Arc<Shape>> {
    shape(key, first, true)
}

/// Several textures' runs at one address as one list: sorted, joined where
/// they meet.
fn union(mut all: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    all.sort_unstable();
    let mut out: Vec<(u64, u64)> = Vec::with_capacity(all.len());
    for (at, len) in all {
        match out.last_mut() {
            Some((a, l)) if *a + *l >= at => *l = (*l).max(at + len - *a),
            _ => out.push((at, len)),
        }
    }
    out
}

/// The hash of the runs of `bytes`: of all of them as one when they are a
/// single run from 0.
fn hash_runs(bytes: &[u8], runs: &[(u64, u64)]) -> blake3::Hash {
    if let [(0, len)] = runs {
        return blake3::hash(&bytes[..*len as usize]);
    }
    let mut h = blake3::Hasher::new();
    for &(at, len) in runs {
        h.update(&bytes[at as usize..(at + len) as usize]);
    }
    h.finalize()
}

/// Whether the host takes block-compressed textures whose top level is no
/// multiple of the block.
fn unaligned_blocks() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let Some(host) = crate::host::host() else { return false };
        let mut o = D3D12_FEATURE_DATA_D3D12_OPTIONS8::default();
        // SAFETY: a plain query into a struct of its size.
        let asked = unsafe {
            host.device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS8, (&raw mut o).cast(), size_of_val(&o) as u32)
        };
        let on = asked.is_ok() && o.UnalignedBlockTexturesSupported.as_bool();
        tracing::debug!(
            unaligned_blocks = on,
            "texture events: block-compressed host textures that start at a level smaller than the block{}",
            if on { " are made with that level on top" } else { " keep the title's top level" }
        );
        on
    })
}

/// Shapes by description key, first level shown and whether the texture is
/// a mip handle's (`crate::mips`); `None`: the layout library does not know
/// the description.
static SHAPES: Mutex<BTreeMap<([u32; 14], u32, bool), Option<Arc<Shape>>>> = Mutex::new(BTreeMap::new());

fn shape(key: &[u32; 14], first: u32, handle: bool) -> Option<Arc<Shape>> {
    if let Some(s) = SHAPES.lock().unwrap_or_else(|e| e.into_inner()).get(&(*key, first, handle)) {
        return s.clone();
    }
    let made = make_shape(key, first, handle).map(Arc::new);
    SHAPES.lock().unwrap_or_else(|e| e.into_inner()).insert((*key, first, handle), made.clone());
    made
}

/// The shape of a texture of description `key` whose view shows the levels
/// from `first` on. A placed texture holds them where the layout puts them
/// at the start of its memory (else all levels); a mip handle's texture
/// (`handle`) holds them always, of every slice: its levels come from the
/// handle's reads and card copies, not from title memory.
fn make_shape(key: &[u32; 14], first: u32, handle: bool) -> Option<Shape> {
    let layout = crate::resource::placed_layout(key)?;
    let mips = layout.desc.mips;
    if layout.desc.swizzle.xor() || mips == 0 {
        return None;
    }
    let shown = first > 0 && first < mips;
    let held = if shown && (layout.bytes_from(first) < layout.size || handle) { first } else { 0 };
    let block = layout.desc.block.max(1);
    let top = |n: u32| (n >> held).max(1);
    let unaligned = block > 1 && (top(layout.desc.width) % block != 0 || top(layout.desc.height) % block != 0);
    let base = if held > 0 && unaligned && !unaligned_blocks() { 0 } else { held };
    let size = layout.bytes_from(held);
    let (size, runs) = (size as usize, vec![(0, size)]);
    let len = crate::resource::placed_bytes_from(key, first).unwrap_or(size as u64);
    Some(Shape {
        base,
        held,
        levels: mips - base,
        size,
        runs,
        len,
        desc: crate::resource::placed_desc_from(key, base, mips),
        footprints: OnceLock::new(),
        layout,
    })
}

/// How an event found the registry: no entry at its address, the same
/// description with another first level, another description, the same
/// description and first level.
const NEW: usize = 0;
const LEVELS: usize = 1;
const OTHER: usize = 2;
const AGAIN: usize = 3;
/// The kind of a host texture made for a mip handle (`crate::mips`), in
/// [`Hosted`]'s counts (no event's kind is [`AGAIN`]).
const MIP_HANDLE: usize = 3;

/// A host texture of the registry.
///
/// The event that makes it only describes it. The texture itself is made
/// by the first that needs it ([`Hosted::texture`]): a texture worker,
/// handed the event's upload at once, before it reads the bytes; or, if
/// they come first, the drain that sends the upload or a bind or copy that
/// makes a slot showing it. A mip handle's texture is made ahead too, once
/// a copy into it is queued ([`Hosted::make_ahead`]). Nothing of the
/// title's call needs it: the call writes a record, and the levels'
/// footprints follow from the description. Placing a texture in a heap
/// in the title's call took 3.5 ms of a 20 ms stretch of the title's
/// serial thread where many views were written (a kernel trace).
pub(crate) struct Hosted {
    /// The host's description of it.
    desc: D3D12_RESOURCE_DESC,
    /// The title's description it is made from ([`Shape`]'s).
    title: [u32; 14],
    /// The texture and its bytes on the card, once settled; `None` inside:
    /// the host had no memory after the allocator was ready. An unset cell retries.
    made: OnceLock<Option<(ID3D12Resource, u64)>>,
    /// Whose turn it is to make it: one thread at a time.
    making: HostedMaking,
    /// What a make ahead of the first need gave ([`Hosted::make_ahead`]),
    /// which [`Hosted::texture`] takes from here; `None` inside: the host
    /// had no memory for it then, the allocator was unavailable, or the
    /// texture was needed first. A later need retries an unsettled make.
    ahead: OnceLock<Option<(ID3D12Resource, u64)>>,
    /// The kind of event that made it (not [`AGAIN`]), or [`MIP_HANDLE`].
    kind: usize,
    /// It has had a drain: it is in the shader-read state.
    ready: AtomicBool,
    /// The submission whose lists its first drain's copy went ahead of (0:
    /// not drained yet): a list of a submission before it may run before
    /// the copy ([`hold`]).
    sent: AtomicU64,
    /// A mip's piece, queried once before publication, outside the store lock.
    placement: OnceLock<crate::texheap::Placement>,
    #[cfg(test)]
    on_drop: Option<Box<dyn FnOnce() + Send + Sync>>,
    /// Copies into it queued and not drained yet.
    queued: std::sync::atomic::AtomicU32,
    /// Its entry left the registry (released, or replaced by a later event
    /// at its address): a slot held for it is decided again ([`due`]). A
    /// mip handle's texture may be the entry of several handles at once, and
    /// leave and enter again (`crate::mips`, the kept textures): it has left
    /// when the last entry that held it has ([`Hosted::enter`],
    /// [`Hosted::leave`], under the registry's lock).
    left: AtomicBool,
    /// The registry's entries that hold it.
    entries: std::sync::atomic::AtomicU32,
    /// The state each drain leaves it in, where every slot showing it reads
    /// it: the shader-read state ([`SHADER_READ`]); with a copy source too
    /// for a loaded handle's texture ([`Hosted::for_loaded`]).
    rest: D3D12_RESOURCE_STATES,
    /// The host views made of it (their words), each with the number of
    /// the last submission started when it was made ([`view_age`]).
    viewed: Mutex<Vec<([u32; 10], ViewNote)>>,
    /// The view words of the event that described it ([`placed`]): the
    /// view made ahead when the texture is made.
    first_view: OnceLock<[u32; 10]>,
    /// Diagnostics: the first title level from which every level's bytes
    /// were there at its last read that went into a copy
    /// (`crate::texlevels::NEVER_READ`, `NONE_THERE`), for `crate::texlevels`.
    #[cfg(feature = "diagnostics")]
    present: std::sync::atomic::AtomicU32,
}
// SAFETY: D3D12 resources and D3D12MA allocation references are free-threaded.
// The block vector lock serializes changes to a placement's pending state.
unsafe impl Send for Hosted {}
// SAFETY: as above.
unsafe impl Sync for Hosted {}

/// Host textures of the registry alive, and their bytes; made and retired
/// by event kind (and those of mip handles), since the start.
static ALIVE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// The same by what a texture takes of its heap: up to each of
/// [`SIZES`], then more; the count and the bytes.
static ALIVE_BY: [[AtomicU64; 2]; SIZES.len() + 1] = [const { [AtomicU64::new(0), AtomicU64::new(0)] }; SIZES.len() + 1];
/// The bounds of [`ALIVE_BY`]'s classes, in bytes. A texture placed at the
/// default alignment takes 64 KiB at least (`crate::texheap`).
const SIZES: [u64; 7] = [16 << 10, 32 << 10, 64 << 10, 128 << 10, 256 << 10, 1 << 20, 4 << 20];

/// The class of [`ALIVE_BY`] a texture of `bytes` is in.
fn size_class(bytes: u64) -> usize {
    SIZES.iter().position(|&most| bytes <= most).unwrap_or(SIZES.len())
}
static MADE: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static RETIRED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// Host textures of the registry made, by who needed them first
/// ([`Maker`]), and those the host had no memory for; those made with
/// another description than the one their footprints were worked out from
/// (must be 0).
#[cfg(feature = "diagnostics")]
static MADE_BY: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
#[cfg(not(feature = "diagnostics"))]
static MADE_BY: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static NOT_MADE: AtomicU64 = AtomicU64::new(0);
static MADE_UNLIKE: AtomicU64 = AtomicU64::new(0);
/// Makes ahead ([`Hosted::make_ahead`]) the host had no memory for (left
/// to the maker that needs the texture).
#[cfg(feature = "diagnostics")]
static AHEAD_FAILED: AtomicU64 = AtomicU64::new(0);

/// Who needed a registry texture first and so made it.
#[derive(Clone, Copy)]
pub(crate) enum Maker {
    /// A texture worker, before it reads the levels' bytes.
    Thread = 0,
    /// A drain: its upload, or the read a texture worker had not
    /// reached.
    Drain = 1,
    /// A bind or a copy that makes a slot showing it.
    Slot = 2,
    /// The mip handles' copies ahead of a submission (`Host::mips_send`).
    #[cfg(feature = "diagnostics")]
    Handles = 3,
    /// The mip handles' worker pool that makes the textures of queued copies
    /// before the drain that sends them (`crate::mips`).
    #[cfg(feature = "diagnostics")]
    Ahead = 4,
}

/// One try at making a value ahead of the first that needs it: `make` runs
/// unless a try was made before, or a maker that needs the value has asked
/// already ([`ahead_or_now`]). What the cell holds then, and whether
/// `make` ran.
fn try_ahead<T>(ahead: &OnceLock<Option<T>>, make: impl FnOnce() -> Option<T>) -> (&Option<T>, bool) {
    let mut ran = false;
    let held = ahead.get_or_init(|| {
        ran = true;
        make()
    });
    (held, ran)
}

/// The value for a maker that needs it now: the one a try ahead left in
/// `ahead`, else `make`'s. A try in the air is waited for, and none starts
/// after this, so one value is never made twice; a try that gave nothing
/// is no verdict, `make` runs all the same. With the value, whether it
/// came from ahead.
fn ahead_or_now<T: Clone>(ahead: &OnceLock<Option<T>>, make: impl FnOnce() -> Option<T>) -> (Option<T>, bool) {
    match ahead.get_or_init(|| None) {
        Some(value) => (Some(value.clone()), true),
        None => (make(), false),
    }
}

/// Lets one thread at a time make a hosted texture, while the others that need
/// it wait for what comes of that. The lock covers the flag alone: no thread
/// holds it across a host call.
#[derive(Default)]
struct HostedMaking {
    busy: Mutex<bool>,
    /// Told when a make ends, whatever came of it.
    ended: std::sync::Condvar,
}

/// What [`HostedMaking::turn`] gave.
enum HostedTurn<'a, T> {
    /// The caller makes the texture, until the guard is dropped.
    Make(HostedMakingGuard<'a>),
    /// A maker settled it: what it left.
    Settled(T),
}

impl HostedMaking {
    /// The caller's turn to make the texture, or what `settled` finds once a
    /// maker has settled it. Waits for a make in progress; one that ended with
    /// nothing settled hands the turn to one of those that waited.
    fn turn<T>(&self, settled: impl Fn() -> Option<T>) -> HostedTurn<'_, T> {
        let mut busy = self.busy.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(value) = settled() {
                return HostedTurn::Settled(value);
            }
            if !*busy {
                *busy = true;
                return HostedTurn::Make(HostedMakingGuard(self));
            }
            busy = self.ended.wait(busy).unwrap_or_else(|e| e.into_inner());
        }
    }
}

/// Ends a hosted texture's make and wakes those that wait for it, also if the
/// make unwinds.
struct HostedMakingGuard<'a>(&'a HostedMaking);

impl Drop for HostedMakingGuard<'_> {
    fn drop(&mut self) {
        *self.0.busy.lock().unwrap_or_else(|e| e.into_inner()) = false;
        self.0.ended.notify_all();
    }
}

/// Whether a failed make can be settled as a permanent per-texture failure.
fn allocator_failure_is_permanent(ready_before: bool, ready_after: bool) -> bool {
    ready_before && ready_after
}

impl Hosted {
    /// For the levels of `shape`: described, not made yet. `None`: the
    /// description is no texture's.
    fn make(shape: &Shape, kind: usize) -> Option<Hosted> {
        crate::host::host()?;
        let desc = crate::resource::placed_host_desc(&shape.desc)?;
        Some(Self::described(desc, shape.desc, kind))
    }

    /// Of the host description `desc` made from the title's `title`, by
    /// `kind`: not made yet, and no host asked.
    fn described(desc: D3D12_RESOURCE_DESC, title: [u32; 14], kind: usize) -> Self {
        Self {
            desc,
            title,
            made: OnceLock::new(),
            making: HostedMaking::default(),
            ahead: OnceLock::new(),
            kind,
            ready: AtomicBool::new(false),
            sent: AtomicU64::new(0),
            placement: OnceLock::new(),
            #[cfg(test)]
            on_drop: None,
            queued: Default::default(),
            left: AtomicBool::new(false),
            entries: Default::default(),
            rest: SHADER_READ,
            viewed: Mutex::new(Vec::new()),
            first_view: OnceLock::new(),
            #[cfg(feature = "diagnostics")]
            present: std::sync::atomic::AtomicU32::new(crate::texlevels::NEVER_READ),
        }
    }

    /// A mip handle's texture never made, for tests of what holds one
    /// (`crate::mips`' store): no host is needed, and dropping it retires
    /// nothing.
    #[cfg(test)]
    pub(crate) fn never_made() -> Arc<Hosted> {
        Arc::new(Hosted::described(D3D12_RESOURCE_DESC::default(), [0; 14], MIP_HANDLE))
    }

    /// A mip handle's texture already placed on a test device, for isolated
    /// hardware tests of `crate::mips` and `crate::host::retire`: dropping it
    /// balances the alive counters and retires `texture` through
    /// `crate::host::retire`.
    #[cfg(test)]
    pub(crate) fn with_test_texture(texture: ID3D12Resource, bytes: u64) -> Arc<Hosted> {
        let hosted = Hosted::described(D3D12_RESOURCE_DESC::default(), [0; 14], MIP_HANDLE);
        hosted.count_made(bytes, None);
        let _ = hosted.made.set(Some((texture, bytes)));
        Arc::new(hosted)
    }

    #[cfg(test)]
    pub(crate) fn test_resource(&self) -> Option<ID3D12Resource> {
        self.made.get()?.as_ref().map(|(tex, _)| tex.clone())
    }

    /// A mip made ahead and a probe of its resource and allocation reference counts.
    #[cfg(test)]
    pub(crate) fn counted_mip() -> (Arc<Self>, impl Fn() -> [u32; 2]) {
        use crate::pieces::test_support::counted_resource;

        let (texture, resources) = counted_resource();
        let (piece, allocations) = counted_resource();
        let hosted = Self::with_test_texture(texture.clone(), 1);
        assert!(hosted.ahead.set(Some((texture, 1))).is_ok());
        assert!(hosted.placement.set(crate::texheap::Placement::test_piece(piece.into())).is_ok());
        (hosted, move || [resources.load(Relaxed), allocations.load(Relaxed)])
    }

    /// An unmade mip that reports when its last owner lets go, without a device.
    #[cfg(test)]
    pub(crate) fn with_drop_probe(probe: impl FnOnce() + Send + Sync + 'static) -> Arc<Self> {
        let mut hosted = Self::described(Default::default(), [0; 14], MIP_HANDLE);
        hosted.on_drop = Some(Box::new(probe));
        Arc::new(hosted)
    }

    /// For the levels of a mip handle's `shape` (`crate::mips`): described,
    /// not made yet. `None`: the description is no texture's.
    pub(crate) fn for_handle(shape: &Shape) -> Option<Arc<Hosted>> {
        Hosted::make(shape, MIP_HANDLE).map(Arc::new)
    }

    /// For a loaded handle's texture of `shape` (`crate::mips`): as
    /// [`Hosted::for_handle`], resting in the shader-read and copy-source
    /// states together, which a view and a copy out of it both read with
    /// no move (`crate::mips::level_image`).
    pub(crate) fn for_loaded(shape: &Shape) -> Option<Arc<Hosted>> {
        let mut hosted = Hosted::make(shape, MIP_HANDLE)?;
        hosted.rest = D3D12_RESOURCE_STATES(SHADER_READ.0 | D3D12_RESOURCE_STATE_COPY_SOURCE.0);
        Some(Arc::new(hosted))
    }

    /// The state each drain leaves it in ([`Hosted::rest`]).
    pub(crate) fn rest(&self) -> D3D12_RESOURCE_STATES {
        self.rest
    }

    /// The host's description of it.
    pub(crate) fn desc(&self) -> &D3D12_RESOURCE_DESC {
        &self.desc
    }

    /// A drain moved it to the shader-read state, ahead of a submission
    /// that is not yet the one readers may rely on ([`Hosted::set_sent`]
    /// is told that one): a mip handle's texture between its first upload
    /// and the completion of its level set.
    pub(crate) fn drained(&self) {
        self.ready.store(true, Relaxed);
    }

    /// Diagnostics: a read of `shape`'s levels at `address` for a copy into
    /// it found `missing` bytes of them not there: the first level from
    /// which all were there is noted ([`complete_from`]).
    #[cfg(feature = "diagnostics")]
    fn read_for_copy(&self, address: u64, shape: &Shape, missing: u64) {
        let present = if missing == 0 { shape.held } else { complete_from(address, shape) };
        self.present.store(present, Relaxed);
    }

    /// The texture, made now if none needed it before (`by`: who asks; one
    /// that asks while another makes it waits for that one's, a make ahead in
    /// the air too). A miss while the allocator is unavailable leaves this
    /// Hosted unsettled for a later retry; [`Hosted::unmade`] tells it from the
    /// host having had no memory after the allocator was ready.
    pub(crate) fn texture(&self, by: Maker) -> Option<&ID3D12Resource> {
        self.texture_impl::<true>(by)
    }

    #[cfg(not(feature = "diagnostics"))]
    pub(crate) fn texture_uncounted(&self) -> Option<&ID3D12Resource> {
        self.texture_impl::<false>(Maker::Drain)
    }

    fn texture_impl<const COUNT_MAKER: bool>(&self, by: Maker) -> Option<&ID3D12Resource> {
        if let Some(made) = self.made.get() {
            return made.as_ref().map(|(texture, _)| texture);
        }
        let _making = match self.making.turn(|| self.made.get()) {
            HostedTurn::Settled(made) => return made.as_ref().map(|(texture, _)| texture),
            HostedTurn::Make(guard) => guard,
        };
        // Check on both sides: another worker may publish the allocator while
        // this make is in flight, and that miss must not be cached as permanent.
        let allocator_was_ready = crate::texheap::allocator_ready();
        let (made, ahead) = ahead_or_now(&self.ahead, || {
            let _zone = larp_tracy::zone!("texture events: a host texture for the placement");
            self.make_texture(crate::host::host()?)
        });
        let Some((texture, bytes)) = made else {
            if allocator_failure_is_permanent(
                allocator_was_ready,
                crate::texheap::allocator_ready(),
            ) {
                NOT_MADE.fetch_add(1, Relaxed);
                let _ = self.made.set(None);
            }
            return None;
        };
        // Counted before the cell has it, so a reader that finds it finds it counted.
        let maker = if COUNT_MAKER {
            if ahead {
                #[cfg(feature = "diagnostics")]
                {
                    Some(Maker::Ahead)
                }
                #[cfg(not(feature = "diagnostics"))]
                {
                    None
                }
            } else {
                Some(by)
            }
        } else {
            None
        };
        self.count_made(bytes, maker);
        let _ = self.made.set(Some((texture, bytes)));
        self.made
            .get()
            .and_then(|made| made.as_ref())
            .map(|(texture, _)| texture)
    }

    /// Makes its texture ahead of the first that needs it, on the mip
    /// handles' worker pool (`crate::mips`), which holds no lock of theirs. One
    /// that needs it meanwhile waits for this make instead of placing a
    /// second texture ([`ahead_or_now`]); a failed ahead is left to the first
    /// need. If the allocator is unavailable, that need leaves this Hosted
    /// unsettled so a later ask can retry.
    pub(crate) fn make_ahead(&self) {
        if self.settled() {
            return;
        }
        let Some(host) = crate::host::host() else { return };
        let (made, ran) = try_ahead(&self.ahead, || {
            let _zone = larp_tracy::zone!("texture events: a host texture made ahead");
            self.make_texture(host)
        });
        if made.is_some() {
            // Published at once, so it is counted and retired as any other.
            #[cfg(feature = "diagnostics")]
            let _ = self.texture(Maker::Ahead);
            #[cfg(not(feature = "diagnostics"))]
            let _ = self.texture_uncounted();
        } else if ran {
            #[cfg(feature = "diagnostics")]
            AHEAD_FAILED.fetch_add(1, Relaxed);
        }
    }

    /// Places its host texture and gives its bytes on the card, counting
    /// nothing but a texture made with another description than its own.
    /// `None`: the host had no memory for it.
    fn make_texture(&self, host: &crate::host::Host) -> Option<(ID3D12Resource, u64)> {
        let texture = crate::resource::placed_host_texture(&self.title)?;
        // SAFETY: plain queries on a live resource and device.
        let (made, bytes) = unsafe {
            let made = texture.GetDesc();
            (made, host.device.GetResourceAllocationInfo(0, &[made]).SizeInBytes)
        };
        // What the footprints go by ([`footprints`]).
        let d = &self.desc;
        let unlike = (made.Dimension, made.Width, made.Height, made.DepthOrArraySize, made.MipLevels)
            != (d.Dimension, d.Width, d.Height, d.DepthOrArraySize, d.MipLevels)
            || (made.Format, made.SampleDesc.Count) != (d.Format, d.SampleDesc.Count);
        if unlike && MADE_UNLIKE.fetch_add(1, Relaxed) == 0 {
            tracing::error!(
                ?made,
                described = ?d,
                "texture events: a host texture was made with another description than the one its levels' \
                 footprints were worked out from (said once; counted)"
            );
        }
        if self.kind == MIP_HANDLE
            && let Some(placement) = crate::texheap::Placement::of(&texture)
        {
            let _ = self.placement.set(placement);
        }
        Some((texture, bytes))
    }

    /// Counts a texture of `bytes` made by `by` as alive and made.
    fn count_made(&self, bytes: u64, by: Option<Maker>) {
        ALIVE[0].fetch_add(1, Relaxed);
        ALIVE[1].fetch_add(bytes, Relaxed);
        let sized = &ALIVE_BY[size_class(bytes)];
        sized[0].fetch_add(1, Relaxed);
        sized[1].fetch_add(bytes, Relaxed);
        MADE[self.kind].fetch_add(1, Relaxed);
        if let Some(by) = by {
            MADE_BY[by as usize].fetch_add(1, Relaxed);
        }
    }

    /// The texture if it was made.
    pub(crate) fn made(&self) -> Option<&ID3D12Resource> {
        self.made.get()?.as_ref().map(|(texture, _)| texture)
    }

    /// The placement of a made mip texture, without a driver query.
    pub(crate) fn placement(&self) -> Option<&crate::texheap::Placement> {
        self.placement.get()
    }

    /// Its bytes on the card, if it was made.
    pub(crate) fn bytes(&self) -> Option<u64> {
        self.made.get()?.as_ref().map(|(_, bytes)| *bytes)
    }

    /// Whether a maker settled it: its texture was made, or the host had
    /// no memory for it.
    pub(crate) fn settled(&self) -> bool {
        self.made.get().is_some()
    }

    /// The host had no memory for it (it never will).
    pub(crate) fn unmade(&self) -> bool {
        matches!(self.made.get(), Some(None))
    }

    /// An entry of the registry holds it from now on.
    fn enter(&self) {
        self.entries.fetch_add(1, Relaxed);
        self.left.store(false, Relaxed);
    }

    /// An entry that held it left the registry: it has left with the last.
    fn leave(&self) {
        if self.entries.fetch_sub(1, Relaxed) <= 1 {
            self.entries.store(0, Relaxed);
            self.left.store(true, Relaxed);
        }
    }

    /// Whether it has had a drain (it is in the shader-read state).
    pub(crate) fn ready(&self) -> bool {
        self.ready.load(Relaxed)
    }

    /// Its drain is recorded: its copy went ahead of submission `number`'s
    /// lists (the first such number is kept).
    pub(crate) fn set_sent(&self, number: u64) {
        let _ = self.sent.compare_exchange(0, number, Relaxed, Relaxed);
        self.ready.store(true, Relaxed);
    }

    /// Whether every list that runs after a write of a slot now is ordered
    /// after its first copy: the copy is on the queue, and every submission
    /// sent before it has finished (the host's one queue runs them in
    /// order).
    fn copied_before_any_reader(&self) -> bool {
        let sent = self.sent.load(Relaxed);
        sent != 0 && crate::host::finished() + 1 >= sent && (!view_age() || self.views_old())
    }

    /// What is noted of the host view of `words`, if anything.
    pub(crate) fn view_note(&self, words: &[u32; 10]) -> Option<ViewNote> {
        self.viewed.lock().unwrap_or_else(|e| e.into_inner()).iter().find(|(w, _)| w == words).map(|&(_, note)| note)
    }

    /// Notes of the host view of `words` that it was made, or that none is
    /// made of them ([`note_view`]).
    pub(crate) fn view_noted(&self, words: &[u32; 10], note: ViewNote) {
        let mut viewed = self.viewed.lock().unwrap_or_else(|e| e.into_inner());
        note_view(&mut viewed, words, note);
        VIEWS_MOST.fetch_max(viewed.len() as u64, Relaxed);
    }

    /// Every submission started before any of its views was made has
    /// finished: no list on the card is older than a view of it.
    fn views_old(&self) -> bool {
        views_old_at(&self.viewed.lock().unwrap_or_else(|e| e.into_inner()), crate::host::finished())
    }
}

/// What is noted of a texture's host view of some view words
/// ([`Hosted::view_noted`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ViewNote {
    /// Made, with this many submissions started.
    Made(u64),
    /// The slot's write makes no view of these words (a texture the host
    /// had no memory for, a view that does not fit its texture): the slot
    /// reads null, and there is nothing to wait for.
    NoView,
}

/// Notes `note` of the view of `words` among a texture's `viewed`. The
/// first note that a view was made is kept: the view is as old as its
/// first making. A note that none is made gives way to a later note that
/// one was, which counts from then: it is never read as an old view.
fn note_view(viewed: &mut Vec<([u32; 10], ViewNote)>, words: &[u32; 10], note: ViewNote) {
    match viewed.iter_mut().find(|(w, _)| w == words) {
        None => viewed.push((*words, note)),
        Some((_, was @ ViewNote::NoView)) => *was = note,
        Some((_, ViewNote::Made(_))) => {}
    }
}

/// [`Hosted::views_old`] for the views `viewed` with `finished` submissions
/// finished (words no view is made of have none to be young).
fn views_old_at(viewed: &[([u32; 10], ViewNote)], finished: u64) -> bool {
    viewed.iter().all(|&(_, note)| !matches!(note, ViewNote::Made(stamp) if finished < stamp))
}

/// Whether a title slot waits before it is made of a view with `note`
/// (`None`: no view was made ahead, and the slot's write would make it),
/// with `finished` submissions finished. A view with no note waits as a
/// young one does: only a view known to be older than every list on the
/// card is shown.
fn view_young_at(note: Option<ViewNote>, finished: u64) -> bool {
    match note {
        None => true,
        Some(ViewNote::Made(stamp)) => finished < stamp,
        Some(ViewNote::NoView) => false,
    }
}

/// A slot is made of a registry texture only with a host view older than
/// every list on the card: under Wine, or with `LARP_VIEW_AGE=1`
/// ([`view_age_mode`]).
///
/// The host writes a slot from the CPU while lists sent before may still
/// read it (a program that picks its textures by index reads whatever slot
/// its data names). The host's image view is made by the write
/// (`CreateShaderResourceView`), so such a list reads a view made after its
/// submission, which vkd3d-proton's descriptor QA reports ("view made
/// after the submission"). On a driver whose image descriptors are indices
/// into a table of its own (NVIDIA), a list older than the view can read
/// the entry's previous content: a view of memory freed since, a page
/// fault on the card (Xid 31, Xid 109 on Linux).
///
/// So the view is made ahead, in a slot of a heap no list reads
/// (`crate::descriptor::host` `preview`; vkd3d-proton keeps a texture's
/// views by description, so the slot's write finds that one): when the
/// texture is made, of its event's view ([`placed`]), and when a slot's
/// record is first judged ([`hold`]). And a slot waits, held on what it
/// shows, until every submission started before the view was made has
/// finished ([`Hosted::views_old`]).
pub(crate) fn view_age() -> bool {
    view_age_mode() == VIEW_AGE_HELD
}

/// [`view_age_mode`]: nothing is noted or held (native Windows, whose
/// descriptors carry the whole view).
const VIEW_AGE_UNWATCHED: u8 = 0;
/// [`view_age_mode`]: view ages are counted, nothing is held
/// (`LARP_VIEW_AGE=0`, for an A/B).
const VIEW_AGE_COUNTED: u8 = 1;
/// [`view_age_mode`]: views are made ahead and slots wait for them.
const VIEW_AGE_HELD: u8 = 2;

/// What [`view_age`] does in this run ([`view_age_mode_of`]).
pub(crate) fn view_age_mode() -> u8 {
    static MODE: OnceLock<u8> = OnceLock::new();
    *MODE.get_or_init(|| view_age_mode_of(std::env::var_os("LARP_VIEW_AGE").as_deref(), crate::host::on_wine()))
}

/// The mode for `LARP_VIEW_AGE`'s value and whether we run under Wine:
/// held under Wine, unwatched on Windows. An off word (`larp_core::switch`:
/// `0`, `off`, `false`, `no`) counts only, an on word holds; unset, empty
/// or any other value (warned of) leaves the platform's default.
fn view_age_mode_of(var: Option<&std::ffi::OsStr>, wine: bool) -> u8 {
    const WORDS: [&str; 8] = ["0", "off", "false", "no", "1", "on", "true", "yes"];
    match larp_core::switch::word_in("LARP_VIEW_AGE", var, &WORDS) {
        Some("0" | "off" | "false" | "no") => VIEW_AGE_COUNTED,
        Some(_) => VIEW_AGE_HELD,
        None if wine => VIEW_AGE_HELD,
        None => VIEW_AGE_UNWATCHED,
    }
}

/// Whether view ages are noted at all ([`view_age_mode`]).
pub(crate) fn view_age_watched() -> bool {
    view_age_mode() != VIEW_AGE_UNWATCHED
}

/// Title slots made of a registry texture by its view's age then: older
/// than every running submission; younger than one; with nothing running.
pub(crate) static VIEW_AGES: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Views first made in a list's own slot (`crate::descriptor::stage`,
/// which only lists recorded after the making read).
pub(crate) static VIEWS_BY_LISTS: AtomicU64 = AtomicU64::new(0);

/// Title slots that waited for a view with no note ([`view_young_at`]).
static VIEW_UNNOTED: AtomicU64 = AtomicU64::new(0);

/// The most views noted of one texture.
static VIEWS_MOST: AtomicU64 = AtomicU64::new(0);

/// The view-age counts, said once in 60 calls (a call a second).
pub(crate) fn view_age_line() {
    static CALLS: AtomicU64 = AtomicU64::new(0);
    if !view_age_watched() || CALLS.fetch_add(1, Relaxed) % 60 != 0 {
        return;
    }
    let ages: [u64; 3] = std::array::from_fn(|i| VIEW_AGES[i].load(Relaxed));
    tracing::info!(
        "  view age ({}): {} views made ahead; title slots made of a registry texture: {} of a view older than every \
         running submission, {} of a younger one, {} with nothing running; {} waited for a view not made ahead; {} views \
         first made in a list's own slot; at most {} views of one texture",
        if view_age() { "on" } else { "off" },
        crate::descriptor::host::PREVIEWS.load(Relaxed),
        ages[0],
        ages[1],
        ages[2],
        VIEW_UNNOTED.load(Relaxed),
        VIEWS_BY_LISTS.load(Relaxed),
        VIEWS_MOST.load(Relaxed),
    );
}

// A make ahead leaves two resource references. Release both before the
// allocation reference, even if publication stopped before setting made.
#[derive(Default)]
struct TextureOwners {
    made: Option<ID3D12Resource>,
    ahead: Option<ID3D12Resource>,
    placement: Option<crate::texheap::Placement>,
}

// Retirement may drop inline on an idle card. Conversely, a synchronous
// submission can bury an earlier retirement while it still holds submitted.
// In both cases the last lock on this thread must go before COM Release.
struct Retiring(TextureOwners);

impl Drop for Retiring {
    fn drop(&mut self) {
        if TEXTURE_LOCKS.get() != 0 {
            let owners = std::mem::take(&mut self.0);
            AFTER_UNLOCK.with_borrow_mut(|queue| queue.push(AfterUnlock::Release(owners)));
        }
    }
}

enum AfterUnlock {
    Retire(TextureOwners),
    Release(TextureOwners),
}

thread_local! {
    static TEXTURE_LOCKS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static AFTER_UNLOCK: std::cell::RefCell<Vec<AfterUnlock>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Keeps texture retirement outside nested submission, mip and registry locks.
pub(crate) struct TextureLock<'a, T> {
    // Field order unlocks the mutex before draining, including on unwind.
    guard: std::sync::MutexGuard<'a, T>,
    _unlock: TextureUnlock,
}

impl<'a, T> TextureLock<'a, T> {
    /// Tracks a lock already acquired by the caller, preserving its lock order.
    pub(crate) fn new(guard: std::sync::MutexGuard<'a, T>) -> Self {
        TEXTURE_LOCKS.set(TEXTURE_LOCKS.get() + 1);
        Self { guard, _unlock: TextureUnlock }
    }
}

impl<T> std::ops::Deref for TextureLock<'_, T> {
    type Target = T;

    fn deref(&self) -> &T {
        &self.guard
    }
}

impl<T> std::ops::DerefMut for TextureLock<'_, T> {
    fn deref_mut(&mut self) -> &mut T {
        &mut self.guard
    }
}

struct TextureUnlock;

impl Drop for TextureUnlock {
    fn drop(&mut self) {
        let remaining = TEXTURE_LOCKS.get() - 1;
        TEXTURE_LOCKS.set(remaining);
        if remaining == 0 {
            // Take the batch first: a release may re-enter the registry.
            for action in AFTER_UNLOCK.take() {
                match action {
                    AfterUnlock::Retire(owners) => crate::host::retire(Retiring(owners)),
                    AfterUnlock::Release(owners) => drop(owners),
                }
            }
        }
    }
}

impl Drop for Hosted {
    fn drop(&mut self) {
        #[cfg(test)]
        if let Some(probe) = self.on_drop.take() {
            probe();
        }
        let made = self.made.take().flatten().map(|(texture, bytes)| {
            ALIVE[0].fetch_sub(1, Relaxed);
            ALIVE[1].fetch_sub(bytes, Relaxed);
            let by = &ALIVE_BY[size_class(bytes)];
            by[0].fetch_sub(1, Relaxed);
            by[1].fetch_sub(bytes, Relaxed);
            RETIRED[self.kind].fetch_add(1, Relaxed);
            texture
        });
        let ahead = self.ahead.take().flatten().map(|(texture, _)| texture);
        let placement = self.placement.take();
        let owners = TextureOwners { made, ahead, placement };
        if owners.made.is_none() && owners.ahead.is_none() && owners.placement.is_none() {
            return;
        }
        if TEXTURE_LOCKS.get() == 0 {
            crate::host::retire(Retiring(owners));
        } else {
            AFTER_UNLOCK.with_borrow_mut(|queue| queue.push(AfterUnlock::Retire(owners)));
        }
    }
}

/// Events numbered in their order: an entry carries its last event's
/// number, so a doubt about an entry is settled by a later event at its
/// address (a new number there), whatever texture that event made.
static SERIAL: AtomicU64 = AtomicU64::new(1);

/// A texture the title placed, by its start address.
struct Entry {
    key: [u32; 14],
    /// The first level its last event showed.
    first: u32,
    /// Its last event's number ([`SERIAL`]) and kind ([`NEW`] and the others).
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    serial: u64,
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    kind: usize,
    shape: Arc<Shape>,
    hosted: Arc<Hosted>,
    /// For the check: the hash of the bytes read for its last upload, and
    /// the frame of its last event.
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    hash: Option<blake3::Hash>,
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    frame: u64,
    /// With the check: the title's return chain of its last event.
    #[cfg(feature = "diagnostics")]
    chain: [u64; crate::writers::DEPTH],
}

#[derive(Default)]
struct Registry {
    entries: BTreeMap<u64, Entry>,
    /// Title slots whose host slot shows a texture of the registry: by
    /// handle the view it was made from, and by address the handles and
    /// textures.
    by_handle: BTreeMap<u64, Shown>,
    /// Title slots whose record a texture event wrote (device 0x230 through
    /// [`placed`]: the title's own view slot of the texture), with that
    /// record's key (`descriptor::record_key`). A record copied into a slot
    /// is not the slot's own ([`hold`]).
    written: BTreeMap<u64, u64>,
    by_address: BTreeMap<u64, Vec<(u64, Arc<Hosted>)>>,
    /// Title slots whose host slot still shows a texture whose memory the
    /// title released ([`release`]): the view it was made from and the
    /// texture, until the slot is made again or made null ([`linger`]). The
    /// console's slot names the released memory until the title writes it.
    lingering: BTreeMap<u64, (Shown, Arc<Hosted>)>,
    /// By mip handle, in the order exchanged: the entries that wait behind
    /// the handle's entry until a drain has sent their texture's copies
    /// ([`handle_shows`], [`handle_sent`]).
    waiting: BTreeMap<u64, Vec<Entry>>,
    /// Where the check goes on.
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    cursor: u64,
}

impl Registry {
    /// The title slot at `handle` is made from `view` of the texture
    /// `found` has, or (none) shows no texture of the registry.
    fn show(&mut self, handle: u64, view: &View, found: &Found) {
        self.forget_slot(handle);
        let (Ok((hosted, _)), View::Placed(_, resource, desc)) = (&found.texture, view) else { return };
        let at = address(desc);
        let mut words = [0; 10];
        words.copy_from_slice(&desc[..10]);
        self.by_handle.insert(handle, Shown { address: at, key: crate::resource::placed_desc_key(resource), view: words });
        self.by_address.entry(at).or_default().push((handle, hosted.clone()));
    }

    fn forget_slot(&mut self, handle: u64) {
        self.lingering.remove(&handle);
        let Some(Shown { address: at, .. }) = self.by_handle.remove(&handle) else { return };
        if let Some(slots) = self.by_address.get_mut(&at) {
            slots.retain(|(h, _)| *h != handle);
            if slots.is_empty() {
                self.by_address.remove(&at);
            }
        }
    }

    /// No entry at `address` after an event that makes none; the event is
    /// the address's last view write. The staged views' entries of the
    /// views written there before it end (`crate::descriptor::stage::left`).
    fn unplace(&mut self, address: u64) {
        self.remove_entry(address);
        crate::descriptor::stage::left(address, address + 1);
    }

    /// The entry at `address` leaves the registry, and those waiting
    /// behind it (a mip handle's, [`handle_shows`]).
    fn remove_entry(&mut self, address: u64) {
        if let Some(e) = self.entries.remove(&address) {
            e.hosted.leave();
        }
        if !self.waiting.is_empty()
            && let Some(waiting) = self.waiting.remove(&address)
        {
            for e in waiting {
                e.hosted.leave();
            }
        }
    }

    /// The starts of the entries whose range meets `[start, end)`.
    fn meeting(&self, start: u64, end: u64) -> Vec<u64> {
        let before = self.entries.range(..start).next_back().filter(|(a, e)| e.shape.meets(**a, start, end)).map(|(a, _)| *a);
        before.into_iter().chain(self.entries.range(start..end).map(|(a, _)| *a)).collect()
    }
}

static REGISTRY: Mutex<Option<Registry>> = Mutex::new(None);

fn with_registry<R>(f: impl FnOnce(&mut Registry) -> R) -> R {
    let mut g = TextureLock::new(REGISTRY.lock().unwrap_or_else(|e| e.into_inner()));
    f(g.get_or_insert_with(Registry::default))
}

/// An upload waiting for a drain.
struct Pending {
    late: Arc<Late>,
    /// The frame its event came in.
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    frame: u64,
}

/// A queued upload's bytes. The title leaves the memory a view names as it
/// is from the view's write to the memory's release (on the console the GPU
/// reads it there at every draw), so the bytes need not be read inside the
/// title's call: the texture workers read and detile them ([`read_late`]),
/// or the drain that reaches the upload first. A release of the memory
/// marks the upload ([`release`], before the memory goes): a read that ends
/// after the mark is thrown away, and none starts.
struct Late {
    hosted: Arc<Hosted>,
    shape: Arc<Shape>,
    address: u64,
    state: Mutex<Bytes>,
    /// Told when a read ends or the upload is dropped (a drain waits for a
    /// read a texture worker is in).
    settled: std::sync::Condvar,
    /// The submission whose drain last left it for a later one, its host
    /// texture not to be made yet ([`settle_miss`]); [`NEVER_LEFT`]: none did.
    left_by: AtomicU64,
}
/// [`Late::left_by`] of an upload no drain left.
const NEVER_LEFT: u64 = u64::MAX;
// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for Late {}
// SAFETY: as above.
unsafe impl Sync for Late {}

struct ReadUpload<R = ID3D12Resource> {
    buffer: R,
    offset: u64,
    arena: Option<usize>,
    pin: Option<crate::staging::Pin>,
}

enum Bytes<R = ID3D12Resource> {
    /// Not read yet.
    Waiting,
    /// One thread is reading them.
    Reading,
    /// In upload memory (`ReadUpload`; none: they could not be detiled, no
    /// copy), with the bytes counted against [`BOUND`].
    Read(Option<ReadUpload<R>>, u64),
    /// Their memory was released first: no copy, only the move to the
    /// shader-read state.
    Dropped,
}

impl Late {
    fn new(hosted: Arc<Hosted>, shape: Arc<Shape>, address: u64) -> Arc<Late> {
        Arc::new(Late {
            hosted,
            shape,
            address,
            state: Mutex::new(Bytes::Waiting),
            settled: std::sync::Condvar::new(),
            left_by: AtomicU64::new(NEVER_LEFT),
        })
    }

    /// Whether the drain of submission `number` left it for a later one.
    fn left_in(&self, number: u64) -> bool {
        self.left_by.load(Acquire) == number
    }

    /// Whether the drain of submission `number` has still to read it, or to
    /// wait for the read a texture worker is in.
    fn unread(&self, number: u64) -> bool {
        match *self.state() {
            Bytes::Reading => true,
            Bytes::Waiting => !self.left_in(number),
            Bytes::Read(..) | Bytes::Dropped => false,
        }
    }

    fn state(&self) -> std::sync::MutexGuard<'_, Bytes> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn begin_read<F: Fn(u64, u64)>(&self, by_drain: bool, unreserve: F) -> Option<Reading<'_, F>> {
        let mut state = self.state();
        while by_drain && matches!(*state, Bytes::Reading) {
            state = self.settled.wait(state).unwrap_or_else(|e| e.into_inner());
        }
        if !matches!(*state, Bytes::Waiting) {
            return None;
        }
        *state = Bytes::Reading;
        Some(Reading { late: self, by_drain, active: true, reserved: 0, epoch: 0, unreserve })
    }
}

/// Owns the turn until it publishes a result. A worker that unwinds leaves
/// the read to the drain, unless a release already dropped it.
struct Reading<'a, F: Fn(u64, u64)> {
    late: &'a Late,
    by_drain: bool,
    active: bool,
    reserved: u64,
    epoch: u64,
    unreserve: F,
}

impl<F: Fn(u64, u64)> Reading<'_, F> {
    fn reserve(&mut self, q: &mut Queue, bytes: u64) {
        if self.by_drain {
            return;
        }
        q.bytes += bytes;
        self.reserved = bytes;
        self.epoch = q.epoch;
    }

    fn settle(mut self, to: Bytes) -> bool {
        let kept = self.publish(to);
        if kept {
            // The queue now owns the reservation until release or drain.
            self.reserved = 0;
        }
        kept
    }

    fn publish(&mut self, to: Bytes) -> bool {
        let mut state = self.late.state();
        let kept = matches!(*state, Bytes::Reading);
        if kept {
            *state = to;
        }
        self.active = false;
        drop(state);
        self.late.settled.notify_all();
        kept
    }
}

impl<F: Fn(u64, u64)> Drop for Reading<'_, F> {
    fn drop(&mut self) {
        if self.active {
            self.publish(Bytes::Waiting);
        }
        // Release takes QUEUE before the state lock. Never hold the latter here.
        if self.reserved != 0 {
            (self.unreserve)(self.epoch, self.reserved);
        }
    }
}

fn drop_for_release<R>(
    state: &Mutex<Bytes<R>>,
    settled: &std::sync::Condvar,
) -> Option<(u64, Bytes<R>)> {
    let mut guard = state.lock().unwrap_or_else(|e| e.into_inner());
    let old = std::mem::replace(&mut *guard, Bytes::Dropped);
    drop(guard);
    let freed = match &old {
        Bytes::Dropped => return None,
        Bytes::Read(_, bytes) => *bytes,
        Bytes::Waiting | Bytes::Reading => 0,
    };
    settled.notify_all();
    Some((freed, old))
}

/// Ends a read of `late` whose host texture was not made. One the host had no
/// memory for has no copy, and its entry leaves: its views read null. One that
/// could not be made yet (the allocator is not there) waits again and keeps its
/// entry. Whether it waits again.
fn settle_miss(reading: Reading<'_, impl Fn(u64, u64)>) -> bool {
    let late = reading.late;
    let unmade = late.hosted.unmade();
    let to = if unmade { Bytes::Read(None, 0) } else { Bytes::Waiting };
    if !reading.settle(to) {
        return false;
    }
    if !unmade {
        return true;
    }
    add(REFUSED, 1);
    let gone = with_registry(|r| {
        let its = r.entries.get(&late.address).is_some_and(|e| Arc::ptr_eq(&e.hosted, &late.hosted));
        if its {
            r.unplace(late.address);
        }
        its
    });
    if gone {
        told(late.address);
    }
    false
}

/// Reads and detiles `late`'s bytes unless that is done, being done by the
/// other reader (a drain then waits for it) or of no use any more.
/// `by_drain`: a drain reads what the texture workers have not reached; a
/// texture worker leaves an upload over the upload bound to the drain.
/// Whether it waits again because its host texture could not be made yet
/// ([`settle_miss`]): asking again at once would find no more.
fn read_late(late: &Late, by_drain: bool) -> bool {
    let Some(mut reading) = late.begin_read(by_drain, |epoch, n| with_queue(|q| q.unreserve(epoch, n))) else {
        return false;
    };
    let _zone = larp_tracy::zone!("texture events: detile");
    #[cfg(feature = "diagnostics")]
    let began = std::time::Instant::now();
    // No lock is held over the read: a release marks the upload and goes on.
    // The host texture, if no slot needed it yet: here, on a texture
    // worker, for nearly every one.
    // Its event's view is made with it, long before a slot shows it
    // ([`view_age`]).
    if view_age()
        && let Some(words) = late.hosted.first_view.get()
    {
        crate::descriptor::host::preview(&late.hosted, words, if by_drain { Maker::Drain } else { Maker::Thread });
    }
    if late.hosted.texture(if by_drain { Maker::Drain } else { Maker::Thread }).is_none() {
        return settle_miss(reading);
    }
    let footprints = late.shape.footprints(&late.hosted.desc);
    let memory = footprints.and_then(|f| {
        upload_then(
            f.total,
            // A release may have dropped it while the host texture was made
            // (no lock held): no memory is cut and nothing reserved then.
            |q| q.may_reserve(matches!(*late.state(), Bytes::Reading), by_drain, f.total),
            |q, cut| {
                reading.reserve(q, f.total);
                cut
            },
        )
    });
    let (Some(f), Some(cut)) = (footprints, memory) else {
        // No upload memory: the drain's turn, which goes without the copy.
        reading.settle(if by_drain { Bytes::Read(None, 0) } else { Bytes::Waiting });
        return false;
    };
    let mut hash = None;
    let reader = if by_drain { Reader::Drain } else { Reader::Thread };
    let (detiled, _missing) = with_runs(late.address, late.shape.size, &late.shape.runs, reader, |tiled| {
        if check_on() {
            hash = Some(hash_runs(tiled, &late.shape.runs));
        }
        crate::texture::detile_into(&late.shape.layout, tiled, cut.data, &f.parts)
    });
    let counted = reading.reserved;
    let ready = detiled.then_some(ReadUpload {
        buffer: cut.buffer,
        offset: cut.offset,
        arena: cut.arena,
        pin: cut.pin,
    });
    if !reading.settle(Bytes::Read(ready, counted)) {
        // Released while it was read: the bytes may be anything; queue accounting was undone above.
        add(READ_RELEASED, 1);
        return false;
    }
    #[cfg(feature = "diagnostics")]
    add(if by_drain { DRAIN_READ_US } else { LATE_US }, began.elapsed().as_micros() as u64);
    if !detiled {
        add(NOT_DETILED, 1);
        return false;
    }
    add(if by_drain { BYTES_AT_DRAIN } else { BYTES_AT_EVENT }, f.total);
    if by_drain {
        add(DEFERRED, 1);
    }
    #[cfg(feature = "diagnostics")]
    late.hosted.read_for_copy(late.address, &late.shape, _missing);
    // (Bytes not there are counted in diagnostics builds only.)
    if hash.is_some() || _missing > 0 {
        with_registry(|r| {
            if let Some(e) = r.entries.get_mut(&late.address)
                && Arc::ptr_eq(&e.hosted, &late.hosted)
            {
                if hash.is_some() {
                    e.hash = hash;
                }
                #[cfg(feature = "diagnostics")]
                {
                    let serial = e.serial;
                    not_there(r, (late.address, serial), &late.shape, _missing, by_drain, crate::frame::current());
                }
            }
        });
    }
    false
}

/// Maximum workers in the [`send_late`] texture detiling pool (capped to keep
/// per-worker TLS read buffers bounded).
const LATE_MAX_WORKERS: usize = 3;
/// Uploads each of the pool's workers awake is left with before another is
/// woken: none, an upload is long enough to be worth a worker of its own.
const LATE_BACKLOG: usize = 0;

fn late_pool_workers(logical_cpus: usize) -> usize {
    crate::work_queue::pool_workers(logical_cpus, LATE_MAX_WORKERS)
}

/// Ensures the `larp-textures` detiling pool is initialized outside locks.
fn late_pool() -> Option<&'static Arc<crate::work_queue::WorkQueue<Arc<Late>>>> {
    static POOL: OnceLock<Option<Arc<crate::work_queue::WorkQueue<Arc<Late>>>>> = OnceLock::new();
    POOL.get_or_init(|| {
        let workers = late_pool_workers(crate::work_queue::available_parallelism());
        crate::work_queue::spawn_pool(
            "larp-textures",
            workers,
            None,
            LATE_BACKLOG,
            crate::host::frame_thread,
            |late: Arc<Late>| {
                read_late(&late, false);
            },
        )
    })
    .as_ref()
}

/// Hands `late` to the texture worker pool, initialized ahead of `REGISTRY`.
/// Without workers, the drain reads it.
fn send_late(late: &Arc<Late>) {
    if let Some(pool) = late_pool() {
        let _ = pool.push(late.clone());
    }
}

/// Unused ahead-created upload arena carrying its creation timestamp and RAII
/// budget reservation until consumed, evicted, or dropped on teardown/unwind.
struct AheadArena<T, R = crate::ahead::Reservation<'static>> {
    arena: T,
    since_ms: u64,
    _reservation: R,
}

impl<T, R> AheadArena<T, R> {
    /// Extracts the arena for active use, dropping its RAII budget reservation.
    fn into_arena(self) -> T {
        self.arena
    }
}

/// Ahead-created upload arena slot with 60 s unused eviction and cooldown
/// (`crate::ahead`, adapted from `ka1qux/clancy-larp` `51d5e554`, GPL-3.0-or-later).
///
/// Generic over `T` and reservation `R` so unit tests verify 75% triggering,
/// 60 s eviction/cooldown, duplicate-spare refusal, unwind budget refund, and
/// off-lock creation/drop without D3D12 hardware.
struct AheadArenaSlot<T, R = crate::ahead::Reservation<'static>> {
    spare: Option<AheadArena<T, R>>,
    rest_until: u64,
}

impl<T, R> Default for AheadArenaSlot<T, R> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T, R> AheadArenaSlot<T, R> {
    const fn new() -> Self {
        Self {
            spare: None,
            rest_until: 0,
        }
    }

    fn wants_ahead(
        &self,
        current_used: Option<u64>,
        has_reusable_spare: bool,
        now_ms: u64,
        may_make: impl FnOnce(bool, bool, u64) -> bool,
    ) -> bool {
        if now_ms < self.rest_until {
            return false;
        }
        let has_spare = self.spare.is_some() || has_reusable_spare;
        let full = current_used.is_some_and(|used| crate::ahead::past(used, ARENA));
        may_make(full, has_spare, ARENA)
    }

    fn install(
        &mut self,
        arena: T,
        now_ms: u64,
        reservation: R,
        has_reusable_spare: bool,
    ) -> Result<(), AheadArena<T, R>> {
        let entry = AheadArena {
            arena,
            since_ms: now_ms,
            _reservation: reservation,
        };
        if self.spare.is_some() || has_reusable_spare {
            return Err(entry);
        }
        self.spare = Some(entry);
        Ok(())
    }

    fn take_spare(&mut self) -> Option<AheadArena<T, R>> {
        self.spare.take()
    }

    fn take_expired(&mut self, now_ms: u64, max_idle_ms: u64) -> Option<AheadArena<T, R>> {
        let expired = self
            .spare
            .as_ref()
            .is_some_and(|entry| now_ms.saturating_sub(entry.since_ms) >= max_idle_ms);
        if expired {
            self.rest_until = now_ms.saturating_add(max_idle_ms);
            self.spare.take()
        } else {
            None
        }
    }
}

struct Queue {
    pending: Vec<Pending>,
    /// Title slots the events wrote, to make at the drain.
    mirrors: Vec<u64>,
    /// Title slots to make null at the drain if their host slot still shows
    /// that texture (its memory was released).
    unbind: Vec<(u64, Arc<Hosted>)>,
    /// Upload bytes waiting.
    bytes: u64,
    /// Raised each time a drain takes the queue and sets `bytes` to 0
    /// ([`Queue::taken`]): bytes a read reserved in an earlier epoch are no
    /// longer in `bytes`, so its undo leaves `bytes` alone ([`Queue::unreserve`]).
    epoch: u64,
    uploads: crate::staging::PinnedStaging,
    /// Pre-created 32 MiB upload arena spare and 60 s eviction cooldown (`crate::ahead`).
    ahead: AheadArenaSlot<crate::staging::PinnedMade>,
    /// Uploads into title texture objects' host copies (the video planes),
    /// in event order, their bytes taken at the event ([`take_objects`]);
    /// told of by [`HAS_OBJECTS`].
    objects: Flagged<ObjectUpload>,
}
// SAFETY: D3D12 objects are free-threaded; each arena cut's mapping is
// written only by the thread that cut it.
unsafe impl Send for Queue {}

impl Default for Queue {
    fn default() -> Self {
        Self {
            pending: Vec::new(),
            mirrors: Vec::new(),
            unbind: Vec::new(),
            bytes: 0,
            epoch: 0,
            uploads: crate::staging::PinnedStaging::new(
                ARENA,
                OWN_UPLOAD,
                PLACEMENT,
                false,
                "texture events' upload memory",
                |_, _| {},
                Some(&UPLOAD_STATS),
            ),
            ahead: AheadArenaSlot::new(),
            objects: Flagged::default(),
        }
    }
}

/// What a drain finds in the queue ([`Queue::take_read`]).
enum Taken {
    /// Uploads whose bytes are still to be read: the queue is as it was.
    Unread,
    /// Nothing for this drain.
    Nothing,
    /// What the drain sends.
    Drain(Ready),
}

/// The queue's uploads that have their bytes, and its slots.
struct Ready {
    pending: Vec<Pending>,
    mirrors: Vec<u64>,
    unbind: Vec<(u64, Arc<Hosted>)>,
    /// The addresses of the uploads left in the queue for a later drain.
    later: Vec<u64>,
}

impl Queue {
    /// The uploads the drain of submission `number` has still to read.
    fn unread(&self, number: u64) -> Vec<Arc<Late>> {
        self.pending.iter().filter(|p| p.late.unread(number)).map(|p| p.late.clone()).collect()
    }

    /// Takes what waits for the drain of submission `number`, once every upload
    /// has its bytes but those that drain left for a later one
    /// ([`Late::left_by`]), which stay queued.
    fn take_read(&mut self, number: u64) -> Taken {
        let mut left = false;
        for p in &self.pending {
            if p.late.unread(number) {
                return Taken::Unread;
            }
            left |= p.late.left_in(number);
        }
        let later: Vec<Pending> = if left {
            // (A texture worker may begin to read one meanwhile. It reserves
            // its bytes under the lock held here, so in the next epoch.)
            self.pending.extract_if(.., |p| matches!(*p.late.state(), Bytes::Waiting | Bytes::Reading)).collect()
        } else {
            Vec::new()
        };
        let pending = std::mem::replace(&mut self.pending, later);
        if pending.is_empty() && self.mirrors.is_empty() && self.unbind.is_empty() {
            return Taken::Nothing;
        }
        self.taken();
        Taken::Drain(Ready {
            pending,
            mirrors: std::mem::take(&mut self.mirrors),
            unbind: std::mem::take(&mut self.unbind),
            later: self.pending.iter().map(|p| p.late.address).collect(),
        })
    }

    /// Whether a read of `total` bytes may cut upload memory now: only while
    /// its entry is still being read (`reading`: a release has not dropped
    /// it, so its memory is still the title's), and for the texture workers
    /// only within the upload bound. Decided under `QUEUE`, which a release
    /// also holds while it drops entries, so none drops it between this and
    /// the reservation.
    fn may_reserve(&self, reading: bool, by_drain: bool, total: u64) -> bool {
        reading && (by_drain || self.bytes == 0 || self.bytes + total <= BOUND)
    }

    /// Takes back `n` bytes reserved in `epoch`, unless a drain has taken
    /// the queue since (and with it every byte reserved before).
    fn unreserve(&mut self, epoch: u64, n: u64) {
        if self.epoch == epoch {
            self.bytes = self.bytes.saturating_sub(n);
        }
    }

    /// A drain took the queue: no byte reserved so far is waiting any more.
    fn taken(&mut self) {
        self.bytes = 0;
        self.epoch = self.epoch.wrapping_add(1);
    }

    fn wants_ahead(&self, finished: u64, now_ms: u64) -> bool {
        self.ahead.wants_ahead(
            self.uploads.current_used_bytes(),
            self.uploads.has_reusable_spare(finished),
            now_ms,
            crate::ahead::may_make,
        )
    }
}

/// Gate name for texture events' 32 MiB upload arenas in `crate::ahead`.
const ARENA_GATE: &str = "texture events' upload arenas";

/// Outcome of attempting an upload cut under the queue mutex before allocating.
enum CutAttempt<Cut, Want, Made> {
    /// Cut succeeded, with an optional displaced spare to drop off-lock.
    Ready(Cut, Option<Made>),
    /// No existing room or ahead spare: allocate `Want` off-lock.
    NeedMake(Want),
    /// Consumed spare could not satisfy `len`; drop it off-lock and abort.
    Rejected(Made),
}

/// Queue operations needed by [`upload_then_with`], implemented by production
/// [`Queue`] and by deterministic concurrency tests without D3D12 hardware.
trait ArenaUploadQueue {
    type Cut;
    type Want;
    type Made;

    fn cut_or_use_ahead(
        &mut self,
        len: u64,
        finished: u64,
    ) -> CutAttempt<Self::Cut, Self::Want, Self::Made>;

    fn cut_with_made(
        &mut self,
        len: u64,
        made: Self::Made,
        finished: u64,
    ) -> Result<(Self::Cut, Option<Self::Made>), Self::Made>;

    fn want_is_arena(want: &Self::Want) -> bool;

    fn wants_ahead(&self, finished: u64, now_ms: u64) -> bool;
}

impl ArenaUploadQueue for Queue {
    type Cut = UploadCut;
    type Want = crate::staging::PinnedWant;
    type Made = crate::staging::PinnedMade;

    fn cut_or_use_ahead(
        &mut self,
        len: u64,
        finished: u64,
    ) -> CutAttempt<Self::Cut, Self::Want, Self::Made> {
        match self.uploads.cut(len, finished) {
            Ok(cut) => CutAttempt::Ready(cut, None),
            Err(want) if want.is_arena() => {
                if let Some(ahead) = self.ahead.take_spare() {
                    let arena = ahead.into_arena();
                    match self.uploads.cut_with(len, arena, finished) {
                        Ok((cut, spare)) => CutAttempt::Ready(cut, spare),
                        Err(rejected) => CutAttempt::Rejected(rejected),
                    }
                } else {
                    CutAttempt::NeedMake(want)
                }
            }
            Err(want) => CutAttempt::NeedMake(want),
        }
    }

    fn cut_with_made(
        &mut self,
        len: u64,
        made: Self::Made,
        finished: u64,
    ) -> Result<(Self::Cut, Option<Self::Made>), Self::Made> {
        self.uploads.cut_with(len, made, finished)
    }

    fn want_is_arena(want: &Self::Want) -> bool {
        want.is_arena()
    }

    fn wants_ahead(&self, finished: u64, now_ms: u64) -> bool {
        Queue::wants_ahead(self, finished, now_ms)
    }
}

/// Result of [`upload_then_with`].
struct UploadThenResult<R> {
    value: R,
    ask_ahead: bool,
}

/// Shared production coalesced cut-or-create loop for [`upload_then`].
///
/// Mirrors `heaps::take_from_pool_with`: when an arena cut misses without a
/// coalescing turn, `QUEUE` is released to acquire a turn from `turn_gate`, and
/// the loop re-locks `QUEUE` to re-check arena and ahead-spare availability
/// **after** acquiring the ticket before calling `make`. All allocations,
/// gate waits, and drops occur off-lock.
fn upload_then_with<'g, Q, R, Guard>(
    len: u64,
    ahead_on: bool,
    mut lock_queue: impl FnMut() -> Guard,
    finished: impl Fn() -> u64,
    now_ms: impl Fn() -> u64,
    may: impl Fn(&Q) -> bool,
    then: impl FnOnce(&mut Q, Q::Cut) -> R,
    mut turn_gate: impl FnMut() -> crate::ahead::Turn<'g>,
    mut make: impl FnMut(Q::Want) -> Option<Q::Made>,
) -> Option<UploadThenResult<R>>
where
    Q: ArenaUploadQueue,
    Guard: std::ops::DerefMut<Target = Q>,
{
    let mut made: Option<(Q::Made, Option<crate::ahead::Ticket<'g>>)> = None;
    let mut turn: Option<Option<crate::ahead::Ticket<'g>>> = None;
    loop {
        let finished = finished();
        let next_step = {
            let mut q = lock_queue();
            if !may(&*q) {
                drop(q);
                drop(turn);
                drop(made);
                return None;
            }
            let outcome = match made.take() {
                Some((m, ticket)) => match q.cut_with_made(len, m, finished) {
                    Ok((cut, spare)) => Ok((cut, spare, ticket)),
                    Err(rejected) => {
                        drop(q);
                        drop(turn);
                        drop(ticket);
                        drop(rejected);
                        return None;
                    }
                },
                None => match q.cut_or_use_ahead(len, finished) {
                    CutAttempt::Ready(cut, spare) => Ok((cut, spare, turn.take().flatten())),
                    CutAttempt::NeedMake(want) => Err(want),
                    CutAttempt::Rejected(rejected) => {
                        drop(q);
                        drop(turn);
                        drop(rejected);
                        return None;
                    }
                },
            };
            match outcome {
                Ok((cut, spare, ticket)) => {
                    let value = then(&mut *q, cut);
                    let ask_ahead = ahead_on && q.wants_ahead(finished, now_ms());
                    drop(q);
                    drop(turn);
                    drop(ticket);
                    drop(spare);
                    return Some(UploadThenResult { value, ask_ahead });
                }
                Err(want) => {
                    if !Q::want_is_arena(&want) || turn.is_some() {
                        Some((want, turn.take().flatten()))
                    } else {
                        None
                    }
                }
            }
        };
        match next_step {
            Some((want, ticket)) => {
                let Some(m) = make(want) else {
                    drop(ticket);
                    return None;
                };
                made = Some((m, ticket));
            }
            None => match turn_gate() {
                crate::ahead::Turn::Make(ticket) => turn = Some(ticket),
                crate::ahead::Turn::Again => {}
            },
        }
    }
}

/// Background worker job (`crate::ahead`): pre-creates one 32 MiB upload arena
/// off-lock when the active arena is past 75% with no spare and budget + commit
/// headroom allow it.
fn arena_ahead() {
    if crate::ahead::is_shutdown() || crate::host::device_removed() {
        return;
    }
    let Some(ticket) = crate::ahead::try_ticket(ARENA_GATE) else { return };
    let finished = crate::host::finished();
    let now = crate::host::now_ms();
    let reservation = {
        let mut g = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        let q = g.get_or_insert_with(Queue::default);
        if !q.wants_ahead(finished, now) {
            drop(g);
            drop(ticket);
            return;
        }
        let Some(reservation) = crate::ahead::try_reserve(ARENA) else {
            drop(g);
            drop(ticket);
            return;
        };
        reservation
    };
    let Some(arena) =
        crate::staging::make_ahead_pinned_arena(ARENA, "texture events' upload memory")
    else {
        drop(reservation);
        drop(ticket);
        return;
    };
    let finished = crate::host::finished();
    let installed_at = crate::host::now_ms();
    let discarded = {
        let mut g = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        let q = g.get_or_insert_with(Queue::default);
        q.ahead
            .install(
                arena,
                installed_at,
                reservation,
                q.uploads.has_reusable_spare(finished),
            )
            .err()
    };
    if let Some(discarded) = discarded {
        drop(ticket);
        // Dropping `discarded` drops both the COM resource and its RAII budget reservation.
        drop(discarded);
    } else {
        crate::ahead::made(crate::ahead::What::Arena, true);
        drop(ticket);
    }
}

struct QueueGuard<'a>(std::sync::MutexGuard<'a, Option<Queue>>);

impl std::ops::Deref for QueueGuard<'_> {
    type Target = Queue;
    fn deref(&self) -> &Self::Target {
        self.0.as_ref().expect("Queue initialized on lock")
    }
}

impl std::ops::DerefMut for QueueGuard<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.0.as_mut().expect("Queue initialized on lock")
    }
}

fn lock_queue() -> QueueGuard<'static> {
    let mut g = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    g.get_or_insert_with(Queue::default);
    QueueGuard(g)
}

/// `len` bytes of upload memory cut under `QUEUE`, and `then` run on the
/// queue with the cut in the same lock section. `may` decides under the
/// lock whether to cut at all (`None` if not).
///
/// `QUEUE` protects the queue only: memory to be made (a new arena, or a
/// buffer of its own over [`OWN_UPLOAD`]) is made unlocked via [`upload_then_with`],
/// coalesced per arena behind [`ARENA_GATE`] (`crate::ahead`) with a post-ticket
/// re-check under `QUEUE`, so that drains are not held up by creation and
/// concurrent exhaustion never double-allocates; any discarded or replaced
/// buffer is dropped outside `QUEUE`.
fn upload_then<R>(
    len: u64,
    may: impl Fn(&Queue) -> bool,
    then: impl FnOnce(&mut Queue, UploadCut) -> R,
) -> Option<R> {
    let ahead_on = crate::ahead::on();
    let result = upload_then_with(
        len,
        ahead_on,
        lock_queue,
        crate::host::finished,
        crate::host::now_ms,
        may,
        then,
        || crate::ahead::turn(ARENA_GATE),
        |want| {
            let made = want.make()?;
            if ahead_on && made.is_arena() {
                crate::ahead::made(crate::ahead::What::Arena, false);
            }
            Some(made)
        },
    )?;
    if result.ask_ahead {
        crate::ahead::ask(arena_ahead);
    }
    Some(result.value)
}

static UPLOAD_STATS: crate::staging::UploadStats = crate::staging::UploadStats::new();
static UPLOAD_REPORT: crate::staging::UploadReport =
    crate::staging::UploadReport::new(&UPLOAD_STATS);

static QUEUE: Mutex<Option<Queue>> = Mutex::new(None);
/// Whether [`Queue`]'s `objects` holds any, for [`take_objects`] to leave
/// `QUEUE` alone when it holds none.
static HAS_OBJECTS: AtomicBool = AtomicBool::new(false);

/// A flag beside a lock that says whether the list under it holds anything,
/// abstracted so `loom` can model [`Flagged`] alongside
/// `std::sync::atomic::AtomicBool`.
trait WaitingFlag {
    fn say(&self, waiting: bool);
    fn waiting(&self) -> bool;
}

impl WaitingFlag for AtomicBool {
    fn say(&self, waiting: bool) {
        // Release: pairs with the Acquire load in `waiting`, so a thread that
        // reads the flag set then finds the item under the lock.
        self.store(waiting, Release);
    }

    fn waiting(&self) -> bool {
        // Acquire: pairs with the Release store in `say`.
        self.load(Acquire)
    }
}

/// A list under a lock whose every change also says in a [`WaitingFlag`]
/// whether it holds anything. The flag is written under the lock too, so its
/// last value is the list's: a look at the flag after a push finds it set,
/// unless a take in between had the item.
struct Flagged<T> {
    items: Vec<T>,
}

impl<T> Default for Flagged<T> {
    fn default() -> Self {
        Self { items: Vec::new() }
    }
}

impl<T> Flagged<T> {
    fn push(&mut self, item: T, flag: &impl WaitingFlag) {
        self.items.push(item);
        flag.say(true);
    }

    fn take(&mut self, flag: &impl WaitingFlag) -> Vec<T> {
        flag.say(false);
        std::mem::take(&mut self.items)
    }
}

fn with_queue<R>(f: impl FnOnce(&mut Queue) -> R) -> R {
    let mut g = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    f(g.get_or_insert_with(Queue::default))
}

/// One event at a time: its registry decision, host texture and upload.
static EVENT: Mutex<()> = Mutex::new(());

thread_local! {
    static READ: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Who reads title memory through [`with_runs`] (counted apart where pages
/// are not there): an entry's read by a texture worker, by a drain (one
/// it reached first, over the upload bound, or again after a write of
/// ours), a texture object's host copy at its event or making, the check's
/// hash.
#[derive(Clone, Copy)]
enum Reader {
    Thread,
    Drain,
    Object,
    #[cfg(feature = "diagnostics")]
    Check,
}

/// `f` with `size` bytes from `address` of which only the pieces `runs`
/// (offset, length) are read from title memory (pages not there read as
/// zeros; counted by `reader`); the bytes between them are whatever this
/// thread's buffer held, and nothing may look at them. Also returns, in
/// diagnostics builds, the bytes of the runs that were not there (by
/// 64 KiB block, `crate::texture::mapped_bytes`; 0 in other builds).
fn with_runs<R>(address: u64, size: usize, runs: &[(u64, u64)], reader: Reader, f: impl FnOnce(&[u8]) -> R) -> (R, u64) {
    READ.with(|read| {
        let mut read = read.borrow_mut();
        if read.len() < size {
            read.resize(size, 0);
        }
        let bytes = &mut read[..size];
        #[cfg_attr(not(feature = "diagnostics"), allow(unused_mut))]
        let mut missing = 0;
        for &(at, len) in runs {
            let (at, len) = (at as usize, len as usize);
            let Some(piece) = bytes.get_mut(at..at + len) else { continue };
            let from = address + at as u64;
            if !crate::host::read_title(from as *const u8, piece) {
                add(UNREADABLE + reader as usize, 1);
                #[cfg(feature = "diagnostics")]
                {
                    missing += (len as u64).saturating_sub(crate::texture::mapped_bytes(from as *const u8, len));
                }
                // The piecewise copy skips what is not there: zeros first,
                // not the bytes of an earlier read of this thread's.
                piece.fill(0);
                crate::host::copy_mapped(piece.as_mut_ptr(), from as *const u8, len, false);
            }
        }
        (f(bytes), missing)
    })
}

/// Diagnostics: the levels an entry shows were not all there at its read
/// (`missing` bytes of them, read as zeros): counted, and followed until a
/// later event at the address or the entry's release ([`NOT_THERE`]), so
/// the report says how long such zeros were shown. Called with the
/// registry's lock held.
#[cfg(feature = "diagnostics")]
fn not_there(r: &Registry, entry: (u64, u64), shape: &Shape, missing: u64, at_drain: bool, frame: u64) {
    if missing == 0 {
        return;
    }
    add(MISSING_READS, 1);
    add(MISSING_BYTES, missing);
    let shown: u64 = shape.runs.iter().map(|r| r.1).sum();
    let seen = format!(
        "{missing:#x} of the {shown:#x} bytes of its shown levels not there at its {} read",
        if at_drain { "drain's" } else { "event's" },
    );
    static SAID: AtomicU64 = AtomicU64::new(0);
    if SAID.fetch_add(1, Relaxed) < 16 {
        tracing::warn!(
            entry = %described(r, entry.0, frame),
            seen = %seen,
            "texture events: the levels an entry shows were not all there at its read (zeros shown until a later \
             event at its address or its release; followed)"
        );
    }
    follow(NOT_THERE, entry, None, frame, seen);
}

/// Diagnostics: the first title level of `shape` from which every level's
/// bytes at `address` are there now (by 64 KiB block,
/// `crate::texture::mapped_bytes`), the levels from `l` on being the pieces
/// [`runs`] gives for `l` (the smaller levels first in each slice). Where
/// the layout's slices are not the title's (3D, thick), all or nothing.
/// `crate::texlevels::NONE_THERE`: not even the smallest level.
#[cfg(feature = "diagnostics")]
fn complete_from(address: u64, shape: &Shape) -> u32 {
    let there = |pieces: &[(u64, u64)]| {
        pieces.iter().all(|&(at, len)| crate::texture::mapped_bytes((address + at) as *const u8, len as usize) >= len)
    };
    (shape.held..shape.layout.desc.mips.max(shape.held + 1))
        .find(|&level| match runs(&shape.layout, level) {
            Some(pieces) => there(&pieces),
            None => level == shape.held && there(&shape.runs),
        })
        .unwrap_or(crate::texlevels::NONE_THERE)
}

/// Diagnostics, `crate::draw` `readable`: a stage binds `view` (a placed
/// view of the registry's): its levels against those its host texture has
/// bytes of (`crate::texlevels`).
#[cfg(feature = "diagnostics")]
fn drawn(view: &View, e: &Entry) {
    let View::Placed(_, _, desc) = view else { return };
    let mips = e.shape.layout.desc.mips;
    let first = crate::resource::first_mip(desc);
    let end = if desc[5] == u32::MAX { mips } else { first.saturating_add(desc[5]).min(mips) };
    let held = e.shape.held;
    let shown = first.max(held);
    let present = e.hosted.present.load(Relaxed);
    let kind = if present == crate::texlevels::NEVER_READ {
        if e.hosted.ready() { crate::texlevels::NEVER } else { crate::texlevels::NOT_DRAINED }
    } else if present > shown {
        crate::texlevels::MISSING
    } else if e.hosted.ready() {
        crate::texlevels::FULL
    } else {
        crate::texlevels::NOT_DRAINED
    };
    let tex = || {
        let (width, height, slices, levels, format) = crate::resource::ResourceDesc::brief_of(&e.key);
        crate::texlevels::Tex {
            address: address(desc),
            bytes: e.shape.len,
            width,
            height,
            slices,
            mips: levels,
            format,
            registry: true,
        }
    };
    crate::texlevels::bound(kind, first < held, tex, (first, end), held, present);
}

/// Diagnostics, `crate::draw` `readable`: a stage binds a view of the
/// texture object `resource`: of a host copy the title's events feed,
/// whether pages were not there at its last fill (`crate::texlevels`). A
/// use of one no statement fed is counted by `crate::texture::used`.
#[cfg(feature = "diagnostics")]
pub(crate) fn drawn_object(resource: crate::object::This) {
    if resource.is_null() || !crate::resource::evented(resource) {
        return;
    }
    let Some((memory, desc)) = crate::resource::texture_memory(resource) else { return };
    let missing = with_objects(|o| o.seen.get(&(resource as usize)).map_or(0, |s| s.missing));
    let kind = match crate::resource::host_copy_fed(resource) {
        Some(true) if missing > 0 => crate::texlevels::OBJ_MISSING,
        Some(true) => crate::texlevels::OBJ_FED,
        _ => return,
    };
    let (width, height, slices, mips, format) = desc.brief();
    let tex = || crate::texlevels::Tex {
        address: memory as u64,
        bytes: crate::resource::texture_layout(&desc).and_then(|t| t.planes.first().map(|p| p.layout.size)).unwrap_or(0),
        width,
        height,
        slices,
        mips,
        format,
        registry: false,
    };
    crate::texlevels::bound(kind, false, tex, (0, mips), 0, 0);
}

/// Device method 0x230 wrote `view` (a texture view the registry takes,
/// [`takes`]): the levels it shows go up, into the host texture made for
/// them or into the entry's own. Called before the record is written, so a
/// copy of the record finds the entry.
pub(crate) fn placed(view: &View) {
    let View::Placed(false, resource, desc) = view else { return };
    // (Thousands a second while the title streams: the profile's long
    // frames are runs of these.)
    let _zone = larp_tracy::zone!("texture events: a view placed");
    let _one = EVENT.lock().unwrap_or_else(|e| e.into_inner());
    #[cfg(feature = "diagnostics")]
    let began = std::time::Instant::now();
    let address = address(desc);
    // A mip slot's texture object before its first levels: no memory
    // (`tex_mip_slot_texture_create_unplaced` 0x14501F1A0 views GPU
    // address 0, with 15 levels and 4095 slices, unclamped). The title
    // reads it only after the swap-in gave it a handle and wrote the view
    // again; until then its slot is null.
    if address == 0 {
        add(NO_MEMORY, 1);
        return;
    }
    // (A handle's views are `crate::mips::view`'s.)
    if crate::mips::is_handle(address) {
        return;
    }
    // A loaded texture of a resource's chunks is at a handle: a view in a
    // resource's chunk is counted (`crate::mips::arena_texture`, must be 0),
    // and served as before.
    if crate::pager::in_arena(address as usize, 1) {
        crate::mips::arena_texture(address, true, resource);
    }
    let key = crate::resource::placed_desc_key(resource);
    let first = crate::resource::first_mip(desc);
    let serial = SERIAL.fetch_add(1, Relaxed);
    let Some(shape) = shape(&key, first, false) else {
        add(NO_LAYOUT, 1);
        with_registry(|r| r.unplace(address));
        told(address);
        return;
    };
    // Initialize the texture worker pool before taking `REGISTRY` so thread
    // spawning never runs under the registry lock.
    let _ = late_pool();
    let (kind, refill, others) = with_registry(|r| {
        let found = match r.entries.get(&address) {
            Some(e) if e.key == key && e.first == first => (AGAIN, Some(e.hosted.clone())),
            Some(e) if e.key == key => (LEVELS, None),
            Some(_) => (OTHER, None),
            None => (NEW, None),
        };
        // Other entries this event's range meets, with their events.
        let others: Vec<(u64, u64)> = r
            .meeting(address, address + shape.len.max(1))
            .into_iter()
            .filter(|&a| a != address)
            .filter_map(|a| r.entries.get(&a).map(|e| (a, e.serial)))
            .collect();
        if !others.is_empty() {
            add(OVERLAPS, 1);
        }
        (found.0, found.1, others)
    });
    add(EVENTS + kind, 1);
    let refilled = refill.is_some();
    let hosted = match refill {
        Some(h) => h,
        // (Described here; made by the first that needs it, [`Hosted`].)
        None => match Hosted::make(&shape, kind) {
            Some(h) => Arc::new(h),
            None => {
                add(REFUSED, 1);
                with_registry(|r| r.unplace(address));
                told(address);
                return;
            }
        },
    };
    if shape.footprints(&hosted.desc).is_none() {
        add(REFUSED, 1);
        with_registry(|r| r.unplace(address));
        told(address);
        return;
    }
    // (Its bytes are read after this call: `Late`.)
    let hash = None;
    let frame = crate::frame::current();
    #[cfg(feature = "diagnostics")]
    let chain = if check_on() { crate::writers::title_chain() } else { Default::default() };
    with_registry(|r| {
        if !refilled {
            hosted.enter();
            let replaced = r.entries.insert(
                address,
                Entry {
                    key,
                    first,
                    serial,
                    kind,
                    shape: shape.clone(),
                    hosted: hosted.clone(),
                    hash,
                    frame,
                    #[cfg(feature = "diagnostics")]
                    chain,
                },
            );
            if let Some(old) = replaced {
                old.hosted.leave();
            }
            told(address);
        } else if let Some(e) = r.entries.get_mut(&address)
            && Arc::ptr_eq(&e.hosted, &hosted)
        {
            (e.hash, e.frame, e.serial, e.kind) = (hash, frame, serial, kind);
            #[cfg(feature = "diagnostics")]
            {
                e.chain = chain;
            }
        }
        // Each overlap is followed until one of the two entries has a later
        // event or leaves; so are shown levels not there at the read.
        #[cfg(feature = "diagnostics")]
        {
            for &other in &others {
                follow(OVERLAP, other, Some((address, serial)), frame, String::new());
            }
        }
        // The view this event's record is made of ([`view_age`]).
        if view_age()
            && let Ok((found, words)) = find(r, view).texture
            && Arc::ptr_eq(&found, &hosted)
        {
            let _ = hosted.first_view.set(words);
        }
        // Under the registry's lock: the queue's order is the registry's.
        hosted.queued.fetch_add(1, Relaxed);
        let late = Late::new(hosted, shape, address);
        with_queue(|q| q.pending.push(Pending { late: late.clone(), frame }));
        let _zone = larp_tracy::zone!("texture events: the placement handed to the reader");
        send_late(&late);
    });
    #[cfg(not(feature = "diagnostics"))]
    let _ = others;
    #[cfg(feature = "diagnostics")]
    add(EVENT_US, began.elapsed().as_micros() as u64);
}

/// The record of an event, of key `key` (as `crate::descriptor::host`
/// `HostHeap::mirror` reads it), is about to be written at `handle`: the
/// title's own slot of the texture ([`hold`]). Noted with the record
/// written under the lock every making holds over its read of the record
/// and its judgement (`crate::descriptor` `event_record`), so a making
/// that reads the record finds it noted, and one that reads the record
/// before finds the note before.
pub(crate) fn slot_writing(handle: u64, key: u64) {
    with_registry(|r| r.written.insert(handle, key));
}

/// The record of an event was written at `handle` ([`slot_writing`]): its
/// slot is made at the next drain, after the event's copy.
pub(crate) fn slot_written(handle: u64) {
    with_queue(|q| q.mirrors.push(handle));
}

/// A placed texture view the registry leaves at its 0x230 call, because a
/// texture object lies at its address (counted).
pub(crate) fn left(view: &View) {
    if let View::Placed(false, resource, desc) = view
        && resource[0] != BUFFER
    {
        match crate::resource::object_at(address(desc)) {
            Some(crate::resource::ObjectAt::HostWritten) => add(LEFT_HOST_WRITTEN, 1),
            Some(crate::resource::ObjectAt::Created) => add(LEFT_CREATED, 1),
            None => {}
        }
    }
}

/// The entry at `address` is another's, or none, from now on: a staged view
/// of it (`crate::descriptor::stage`) is made again at its next use.
fn told(address: u64) {
    crate::descriptor::stage::changed(address, address + 1);
}

/// Why [`lookup`] found no host texture for a record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Miss {
    /// No entry at the view's address.
    NoEntry,
    /// An entry of another description (or a view that is not of a
    /// texture's levels).
    Other,
    /// The view names address 0: a mip slot's texture before it has memory
    /// ([`placed`]).
    NoMemory,
    /// The view is of a mip handle with no texture yet: its creation view,
    /// written before its reads (`crate::mips`).
    Creation,
}

/// Diagnostics, since the last line: copies drained by the frames from
/// their event (0, 1, 2, 3-4, 5-8, more), of an entry's first copy and of
/// a later one; the most frames; stage binds' picks of a registry texture
/// with a copy queued and not drained (its first, a later one), and picks
/// in all.
#[cfg(feature = "diagnostics")]
static WAITS: [[AtomicU64; 6]; 2] = [const { [const { AtomicU64::new(0) }; 6] }; 2];
#[cfg(feature = "diagnostics")]
static WAIT_MOST: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "diagnostics")]
static PICKS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Diagnostics: a copy drained `frames` after its event; `later`: the
/// entry had had a drain before (a refill).
#[cfg(feature = "diagnostics")]
fn waited(frames: u64, later: bool) {
    let bucket = match frames {
        0..=2 => frames as usize,
        3..=4 => 3,
        5..=8 => 4,
        _ => 5,
    };
    WAITS[usize::from(later)][bucket].fetch_add(1, Relaxed);
    WAIT_MOST.fetch_max(frames, Relaxed);
}

/// Diagnostics: a stage bind reads `view` (`crate::draw` `readable`): if
/// it is a registry texture with a copy queued and not drained, counted
/// (the copy goes ahead of the submission the bind's list is in, so the
/// draw reads it; what the count shows is how often a draw is recorded
/// between an event and its drain).
#[cfg(feature = "diagnostics")]
pub(crate) fn picked(view: &View) {
    let View::Placed(false, resource, desc) = view else { return };
    if resource[0] == BUFFER {
        return;
    }
    let key = crate::resource::placed_desc_key(resource);
    let Some((ready, queued)) = with_registry(|r| {
        r.entries.get(&address(desc)).filter(|e| e.key == key).map(|e| {
            drawn(view, e);
            (e.hosted.ready(), e.hosted.queued.load(Relaxed))
        })
    }) else {
        return;
    };
    PICKS[2].fetch_add(1, Relaxed);
    if queued > 0 {
        PICKS[usize::from(ready)].fetch_add(1, Relaxed);
    }
}

#[cfg(feature = "diagnostics")]
fn waits_report(frames: f64) {
    let w = WAITS.each_ref().map(|k| k.each_ref().map(|n| n.swap(0, Relaxed) as f64 / frames));
    let most = WAIT_MOST.swap(0, Relaxed);
    let picks = PICKS.each_ref().map(|n| n.swap(0, Relaxed) as f64 / frames);
    let row = |k: &[f64; 6]| format!("{:.1}/{:.1}/{:.1}/{:.1}/{:.1}/{:.1}", k[0], k[1], k[2], k[3], k[4], k[5]);
    tracing::debug!(
        "  texture events' copies per frame by frames from the event to the drain (0/1/2/3-4/5-8/more): an entry's \
         first {}, a later one {}; the most {most} frames; stage binds' picks of a registry texture {:.1}, of them \
         with a copy queued and not drained: its first {:.1}, a later one {:.1}",
        row(&w[0]),
        row(&w[1]),
        picks[2],
        picks[0],
        picks[1],
    );
}

/// Diagnostics: whether the registry's entry for `view` (at its address,
/// of its description) has had its first copy drained; `None`: no such
/// entry. Counts nothing, unlike [`lookup`].
#[cfg(feature = "diagnostics")]
pub(crate) fn peek_ready(view: &View) -> Option<bool> {
    let View::Placed(false, resource, desc) = view else { return None };
    let key = crate::resource::placed_desc_key(resource);
    with_registry(|r| r.entries.get(&address(desc)).filter(|e| e.key == key).map(|e| e.hosted.ready()))
}

/// The host texture and view description for a record of the registry's
/// (`View::Placed`): the entry's at the view's address if it has the
/// view's description, with the view's levels moved to the host texture's
/// and clamped to the levels it holds. Else why not (counted): no entry, one
/// of another description, no memory (address 0, not counted here), a mip
/// handle with no texture yet.
pub(crate) fn lookup(view: &View) -> Result<(Arc<Hosted>, [u32; 10]), Miss> {
    with_registry(|r| find(r, view)).take()
}

/// What the registry has for a record ([`find`]): the texture and the view
/// words, or why none; counted when a slot or a view is made from it
/// ([`Found::take`]), not when it is only judged ([`hold`]).
pub(crate) struct Found {
    texture: Result<(Arc<Hosted>, [u32; 10]), Miss>,
    /// The count a miss adds to.
    miss: Option<usize>,
    /// The view's first level is not the entry's.
    clamped: bool,
}

impl Found {
    fn none(miss: Miss, count: Option<usize>) -> Found {
        Found { texture: Err(miss), miss: count, clamped: false }
    }

    /// The texture and the view words, counted.
    pub(crate) fn take(self) -> Result<(Arc<Hosted>, [u32; 10]), Miss> {
        if self.clamped {
            add(CLAMPED, 1);
        }
        if let Some(count) = self.miss {
            add(count, 1);
        }
        self.texture
    }
}

/// [`lookup`], in the registry as it stands under its lock.
fn find(r: &Registry, view: &View) -> Found {
    let View::Placed(false, resource, desc) = view else { return Found::none(Miss::Other, None) };
    let address = address(desc);
    if address == 0 {
        return Found::none(Miss::NoMemory, None);
    }
    let key = crate::resource::placed_desc_key(resource);
    let e = match r.entries.get(&address) {
        Some(e) if e.key == key => e,
        Some(_) => return Found::none(Miss::Other, Some(NO_TEXTURE_OTHER)),
        None if crate::mips::is_handle(address) => return Found::none(Miss::Creation, Some(CREATION_NULL)),
        None => return Found::none(Miss::NoEntry, Some(NO_TEXTURE_NONE)),
    };
    let clamped = e.first != crate::resource::first_mip(desc);
    let Ok(mut words) = <[u32; 10]>::try_from(&desc[..10]) else {
        return Found { texture: Err(Miss::Other), miss: None, clamped };
    };
    if e.shape.held > 0 && !from_level(&mut words, e.shape.base, e.shape.held, e.shape.levels) {
        return Found { texture: Err(Miss::Other), miss: Some(NO_TEXTURE_OTHER), clamped };
    }
    Found { texture: Ok((e.hosted.clone(), words)), miss: None, clamped }
}

/// Moves a texture view's levels (description words) to a host texture
/// whose level 0 is the title's level `base`, which has `levels` levels and
/// was filled from title level `held` on: the most detailed level and the
/// level count, clamped to the levels filled, and the minimum level clamp.
/// False for a view that is not of a texture.
fn from_level(w: &mut [u32; 10], base: u32, held: u32, levels: u32) -> bool {
    // Where the minimum level clamp is, by view dimension (1D, 1D array,
    // 2D, 2D array, 3D, cube, cube array); the most detailed level and the
    // level count are words 4 and 5 in all of them.
    let clamp_at = match w[1] {
        2 | 8 | 9 => 6,
        3 | 10 => 8,
        4 => 7,
        5 => 9,
        _ => return false,
    };
    let levels = levels.max(1);
    let (first, count) = (w[4], w[5]);
    let host_first = first.max(held).saturating_sub(base).min(levels - 1);
    w[5] = if count == u32::MAX {
        u32::MAX
    } else {
        first.saturating_add(count).saturating_sub(base).saturating_sub(host_first).clamp(1, levels - host_first)
    };
    w[4] = host_first;
    let clamp = f32::from_bits(w[clamp_at]);
    w[clamp_at] = (clamp - base as f32).max(0.0).to_bits();
    true
}

/// The title slot at `handle`, noted by [`hold`] as showing the texture it
/// judged, was not made of it (the host had no memory for it, or the view
/// does not fit it): it reads null and shows no texture of the registry.
pub(crate) fn unshown(handle: u64) {
    with_registry(|r| r.forget_slot(handle));
}

/// The title slot at `handle` shows no texture of the registry any more.
pub(crate) fn not_shown(handle: u64) {
    with_registry(|r| r.forget_slot(handle));
    not_held(handle);
}

/// The record at `handle` names a view that is not the registry's, or none:
/// a hold of the slot for a registry texture is over.
pub(crate) fn not_held(handle: u64) {
    if HOLDING.load(Relaxed) > 0
        && let Some(h) = held().remove(&handle)
    {
        HOLDING.fetch_sub(1, Relaxed);
        h.given_up(GAVE_UP_OTHER_VIEW);
    }
}

/// The view a title slot's host slot was made from, when it shows a
/// texture of the registry: the view's address, its resource description
/// key and its view description words.
struct Shown {
    address: u64,
    key: [u32; 14],
    view: [u32; 10],
}

/// What a slot showed when its host slot is to be made from a record of the
/// registry ([`hold`]): the texture it is to show (a refill, or a copy of a
/// record of the same entry); nothing of the registry (never made, made
/// null, a creation view's null, a view that is not the registry's); a
/// texture of the registry, but the record is not the slot's own (copied
/// into it) and does not name the mip handle the slot shows; another texture (another dimension, format, slices or
/// description); the same texture at the same address (at other levels: an
/// in-place swap or drop; at the same levels: dropped and loaded again, or
/// released and placed again, since the slot was made), at another address
/// (a fresh range).
const SHOWED_SAME: usize = 0;
const SHOWED_NOTHING: usize = 1;
const SHOWED_COPIED: usize = 2;
const SHOWED_OTHER: usize = 3;
const SHOWED_IN_PLACE: usize = 4;
const SHOWED_MOVED: usize = 5;
#[cfg(feature = "diagnostics")]
const SHOWED: usize = 6;

/// Why a hold ended without its flip: the slot shows nothing of the
/// registry now (made null since; made from its record at once); its record is copied or of
/// another texture now; its record names a view that is not the registry's,
/// or none; the texture it waited for left the registry; its record names
/// again the view the slot shows (written back); the drain's making of a due
/// slot found it still held (no shader-visible heap at the handle: none of
/// the others, so 0).
const GAVE_UP_NOTHING: usize = 0;
const GAVE_UP_OTHER: usize = 1;
const GAVE_UP_OTHER_VIEW: usize = 2;
const GAVE_UP_NO_TEXTURE: usize = 3;
const GAVE_UP_REVERTED: usize = 4;
const GAVE_UP_NOT_MADE: usize = 5;

/// A title slot whose host slot keeps showing the texture it showed
/// ([`hold`]).
struct Held {
    /// The record it is held from (the key `crate::descriptor::host`'s
    /// `made` has for it) and the texture that record shows.
    key: u64,
    hosted: Arc<Hosted>,
    /// Submissions started and the frame when the hold began.
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    started: u64,
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    frame: u64,
    /// The drain is making it now ([`due`]).
    due: bool,
    /// It showed nothing when the hold began: its making once the copy
    /// runs first is its flip, as the others' is.
    nothing: bool,
}

impl Held {
    /// Counted as a flip.
    fn flipped(&self) {
        add(FLIPS, 1);
        #[cfg(feature = "diagnostics")]
        {
            let subs = crate::host::started().saturating_sub(self.started);
            let frames = crate::frame::current().saturating_sub(self.frame);
            add(HELD_SUBMISSIONS, subs);
            add(HELD_FRAMES, frames);
            HELD_MOST[0].fetch_max(subs, Relaxed);
            HELD_MOST[1].fetch_max(frames, Relaxed);
        }
    }

    fn given_up(&self, why: usize) {
        add(GIVEN_UP + why, 1);
    }
}

static HELD: Mutex<BTreeMap<u64, Held>> = Mutex::new(BTreeMap::new());
/// How many [`HELD`] has: with none, a making does not take its lock.
static HOLDING: AtomicU64 = AtomicU64::new(0);
/// Diagnostics, since the last line: the most submissions and frames a
/// slot was held for.
#[cfg(feature = "diagnostics")]
static HELD_MOST: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

fn held() -> std::sync::MutexGuard<'static, BTreeMap<u64, Held>> {
    HELD.lock().unwrap_or_else(|e| e.into_inner())
}

/// What [`hold`] decided for a making of a registry record.
pub(crate) enum Hold {
    /// The slot keeps showing what it shows.
    Keep,
    /// The slot is made from the record now, of what the registry had for
    /// it when that was decided ([`Found`]); with a texture of the registry
    /// to show, counted once it is made ([`slot_made`]).
    Make(Option<Making>, Found),
    /// A making ahead of the drain ([`By::Ahead`]) that may not make the slot
    /// yet ([`ready_ahead`]): the slot, its hold and the registry are as they
    /// were, and the drain decides.
    Leave,
}

/// A making [`hold`] let through: what the slot showed (`SHOWED_SAME` and
/// the others), and whether a list that may run before the new texture's
/// copy was unfinished then (`early`; `Some(true)`: the copy was not sent
/// and nothing was running on the card, so no list could read the slot
/// before it).
#[derive(Clone, Copy)]
pub(crate) struct Making {
    class: usize,
    early: Option<bool>,
    /// Diagnostics (`crate::texlevels::exposed`): the slot's handle; the
    /// first submission whose lists the new texture's copy goes ahead of;
    /// for "another texture", whether the slot's old view is the new one
    /// but for its address, and its old texture still in the registry; for
    /// "nothing", what the slot was made from before; the new view's
    /// address, first level and description, and the address the slot
    /// showed.
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    diag: MakingSeen,
}

#[cfg(not(feature = "diagnostics"))]
type MakingSeen = ();
#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy)]
struct MakingSeen {
    handle: u64,
    before_sub: u64,
    moved: Option<bool>,
    before: u8,
    address: u64,
    first: u32,
    key: [u32; 14],
    old_address: Option<u64>,
}

/// Whether a write that shows `new` in a slot now comes before every list
/// that can read the slot is ordered after its copy: `None` if not; else
/// whether nothing runs on the card (the copy not sent yet, every
/// submission started has finished). `young`: its view is not known to be
/// older than every list on the card ([`view_young_at`]), which is no
/// better than a copy not run yet.
fn exposure(new: &Hosted, young: bool) -> Option<bool> {
    (young || !new.copied_before_any_reader()).then(|| crate::host::finished() >= crate::host::started())
}

/// Counts a write that came while a list could run before the copy (a
/// making or a hold begun), apart when nothing ran.
fn exposed(class: usize, early: Option<bool>) {
    match early {
        Some(false) => add(EXPOSED + class, 1),
        Some(true) => add(IDLE + class, 1),
        None => {}
    }
}

/// A making [`hold`] let through made the slot from a texture of the
/// registry (`crate::descriptor::host` `HostHeap::mirror`): counted, once.
pub(crate) fn slot_made(m: Making) {
    add(SLOT_MADE + m.class, 1);
    exposed(m.class, m.early);
    #[cfg(feature = "diagnostics")]
    if m.early == Some(false) && m.class != SHOWED_SAME {
        let d = m.diag;
        let in_flight = crate::texlevels::in_flight(d.handle, d.before_sub);
        let name = || {
            let (width, height, slices, mips, format) = crate::resource::ResourceDesc::brief_of(&d.key);
            format!(
                "{:#x} first level {} of {width}x{height}x{slices} format {format} levels {mips}; the slot showed {}",
                d.address,
                d.first,
                d.old_address.map_or("nothing of the registry".to_owned(), |a| format!("a texture at {a:#x}")),
            )
        };
        crate::texlevels::exposed(m.class, false, d.moved, d.before, in_flight, name);
    }
}

/// Diagnostics: the first submission whose lists `new`'s copy goes ahead
/// of: its drain's, or the next one if it has not been drained.
#[cfg(feature = "diagnostics")]
fn copy_before(new: &Hosted) -> u64 {
    match new.sent.load(Relaxed) {
        0 => crate::host::started() + 1,
        sent => sent,
    }
}

/// Whether a slot's view `old` (its resource description key and view
/// words) is `new` but for its address: the same description and view
/// (dimension, format, slices, first level). A fresh range's swap-in names
/// the texture so: a fresh -> fresh load's swap-in view the previous level
/// count over the new range, a fresh -> in-place load's at the new base, a
/// drop to fresh's the submit view's levels over the new range; the old
/// memory stays mapped until the release view two frames on.
/// At the same address it is the view the slot shows, written again
/// for a host texture made since: a drop and a load back to the levels
/// shown, both before the slot was made from the drop's record (the title
/// swaps one texture twice in a frame), or before the drop's
/// hold ended.
fn same_but_place(old_key: &[u32; 14], old: &[u32; 10], new_key: &[u32; 14], new: &[u32; 16]) -> bool {
    // The dimensions [`same_texture`] takes: 2D, 2D array, 3D, cube, cube
    // array.
    old_key == new_key
        && old[0] == new[0]
        && old[1] == new[1]
        && matches!(new[1], 4 | 5 | 8 | 9 | 10)
        && (!matches!(new[1], 5 | 10) || (old[6], old[7]) == (new[6], new[7]))
        && crate::resource::first_mip(old) == crate::resource::first_mip(new)
}

/// Whether the host slot of the title slot at `handle`, about to be made
/// from the record `key` naming `view` (a record of the registry's,
/// [`takes`]), keeps showing what it shows instead (`crate::descriptor::
/// host` `HostHeap::mirror`, every path that makes a slot: the drain's,
/// a bind's ([`By::Draw`]), a copy's). One made ahead of the drain
/// ([`By::Ahead`]) begins no hold: what is not ready is left
/// ([`ready_ahead`], [`Hold::Leave`]).
///
/// The host writes a slot from the CPU, and the root signatures declare
/// their tables' descriptors volatile: a list reads the slot when it runs.
/// A list of a submission sent before the copy into the new texture can run
/// after the write and before the copy: it would read the new texture
/// unfilled and in the copy state. Such a write waits while the slot shows
/// the same texture at other levels, or at the same levels at another
/// address or in a host texture made since (the title's own slot rewritten
/// by a mip swap-in or drop, a fresh range's swap-in, a drop and a load
/// back, [`same_but_place`]), which every list can read:
/// the slot is held on it
/// until the new texture's copy is on the queue and every submission sent
/// before it has finished ([`Hosted`]'s `sent`); then the drain makes it
/// ([`due`]). A slot that showed nothing is held as it is in the same way:
/// the title's lists sent before the write do not bind it, but a program
/// that picks its textures by index reads whatever slot its data names, and
/// no list's binds show which. The new texture is a piece of a heap that
/// stays (`crate::texheap`) and holds what the texture before it held, so
/// read before its copy it shows that texture's texels: seen by the user as
/// textures flashing garbage where they load in, in a driven run with
/// nothing kept and the heaps not growing (`crate::cardmem`), 1.8 such
/// makings a frame, and not with them held. A slot that showed another
/// texture, or a record copied into it, is made at once, as the console's
/// write is: a slot of another texture is the title's to reuse once no list
/// reads it, and every list sent after the write is ordered after the copy.
///
/// A record at the mip handle the slot shows (`crate::mips`) is not such a
/// write, whoever wrote it: a handle names one texture, so the slot shows
/// that texture at another residency, and it is held as the title's own
/// slot is. The layer makes every slot showing a handle again when the
/// handle's texture is exchanged (`Host::mips_send`), the copied entries of
/// the title's tables among them (`crate::descriptor` `copy_simple`), from
/// records the title did not write then: lists sent before read those slots,
/// and made at once they read the new texture before the copy of the levels
/// it keeps.
///
/// What a slot shows includes a texture whose memory the title released
/// since ([`linger`]): the console's slot names that memory until this
/// write. A record with no texture yet (a creation view's) leaves such a
/// slot as it is. A slot the title freed since shows nothing
/// ([`slot_freed`]): the record written there next is another view's, and
/// is made as from nothing. (Until the title's pool has the slot back its
/// host slot keeps what it showed at the free: [`freed_held`], asked before
/// this.)
///
/// The slot is made of the texture judged here ([`Hold::Make`]'s
/// [`Found`]), read under the same lock: a mip handle's texture is
/// exchanged by a storage worker (`crate::mips` `complete`) or made the
/// entry by a drain ([`handle_sent`]), and a second reading after the
/// decision could find the next one with no hold. A mip handle's texture
/// that no drain has sent waits behind its entry and is not found here
/// ([`handle_shows`]).
///
/// A slot made is noted under that texture in the same step (by handle and
/// by address, [`Registry`]'s `by_handle`), or as showing nothing of the
/// registry when there is none. So a change of the registry comes either
/// before the judgement, which sees it, or after the note, and finds the
/// slot: an exchange of a mip handle's texture ([`handle_shows`],
/// [`handle_sent`]) makes it again ([`slots_showing_batch`]), and a release lets
/// it linger on the texture ([`release`]), both under the lock over the
/// made keys (`crate::descriptor::host` `HostHeap::remake`,
/// `HostHeap::unmake_shown`), which the making holds until the slot is
/// written. A making that finds the texture cannot be shown takes the note
/// back ([`unshown`]).
pub(crate) fn hold(handle: u64, key: u64, view: &View, by: By) -> Hold {
    let (for_draw, ahead) = (by == By::Draw, by == By::Ahead);
    let View::Placed(false, resource, desc) = view else {
        return if ahead { Hold::Leave } else { Hold::Make(None, Found::none(Miss::Other, None)) };
    };
    if !ahead
        && HOLDING.load(Relaxed) > 0
        && let Some(h) = held().get(&handle)
        && h.key == key
        && !h.due
    {
        if for_draw {
            add(HELD_BINDS, 1);
        }
        return Hold::Keep;
    }
    let address = address(desc);
    let new_key = crate::resource::placed_desc_key(resource);
    // The view the slot would be made of exists from here on, and is judged
    // below with its age ([`view_age`]). (Not ahead: a view made now would
    // only have the slot wait, which is the drain's to begin.)
    if !ahead
        && view_age()
        && let Ok((hosted, words)) = with_registry(|r| find(r, view)).texture
    {
        crate::descriptor::host::preview(&hosted, &words, Maker::Slot);
    }
    let judged = with_registry(|r| {
        // What the slot is made of if it is made: read under the lock the
        // decision is taken under.
        let texture = find(r, view);
        // Before anything is noted or counted.
        if ahead && !ready_ahead(r, handle, key, address, &texture) {
            return None;
        }
        // What the slot shows: a texture of the registry, or one whose
        // memory the title released since (`released`), which the slot
        // shows until it is made again or its lists have finished.
        let (showing, released) = match r.by_handle.get(&handle) {
            Some(s) => (r.by_address.get(&s.address).and_then(|v| v.iter().find(|(h, _)| *h == handle)).map(|(_, old)| (s, old)), false),
            None => (r.lingering.get(&handle).map(|(s, old)| (s, old)), true),
        };
        let Some(new) = r.entries.get(&address).filter(|e| e.key == new_key).map(|e| e.hosted.clone()) else {
            let released = released && showing.is_some();
            // (Kept on the released texture; else made null.)
            if !released {
                r.show(handle, view, &texture);
            }
            return Some((texture, Err(released)));
        };
        let own = r.written.get(&handle) == Some(&key);
        // The record names the mip handle the slot shows: the same texture
        // by its name, the slot's own record or not.
        let same_mip_handle = |s: &Shown| s.address == address && crate::mips::is_handle(address);
        let class = match showing {
            None => SHOWED_NOTHING,
            Some((_, old)) if Arc::ptr_eq(old, &new) => SHOWED_SAME,
            Some((s, _)) if !own && !same_mip_handle(s) => SHOWED_COPIED,
            Some((s, _)) if same_texture(&s.key, &s.view, &new_key, desc) => {
                if s.address == address { SHOWED_IN_PLACE } else { SHOWED_MOVED }
            }
            // (At the same address too: the texture's levels dropped and
            // loaded again, or its memory released and given out again for
            // the same view, since the slot was made. The record names the
            // view the slot shows, of a host texture made since and not
            // filled yet.)
            Some((s, _)) if same_but_place(&s.key, &s.view, &new_key, desc) => {
                if s.address == address { SHOWED_IN_PLACE } else { SHOWED_MOVED }
            }
            Some(_) => SHOWED_OTHER,
        };
        if released && showing.is_some() {
            add(LINGER_MADE + usize::from(matches!(class, SHOWED_IN_PLACE | SHOWED_MOVED)), 1);
        }
        // Judged on the entry's texture while a newer one of the handle
        // waits for the drain that sends it ([`handle_shows`]).
        #[cfg(feature = "diagnostics")]
        if !r.waiting.is_empty() && r.waiting.contains_key(&address) {
            add(HANDLE_MADE_WAITING, 1);
        }
        // The same texture at two residencies, a volume's ([`same_texture`]).
        if desc[1] == 8 && matches!(class, SHOWED_IN_PLACE | SHOWED_MOVED) {
            add(VOLUME_SAME, 1);
        }
        #[cfg(feature = "diagnostics")]
        let diag = {
            let shown = showing.map(|(s, _)| s);
            let moved = matches!(class, SHOWED_OTHER | SHOWED_MOVED).then_some(shown).flatten().and_then(|s| {
                (s.address != address && same_but_place(&s.key, &s.view, &new_key, desc)).then(|| {
                    r.entries.get(&s.address).is_some_and(|e| showing.is_some_and(|(_, o)| Arc::ptr_eq(o, &e.hosted)))
                })
            });
            MakingSeen {
                handle,
                before_sub: copy_before(&new),
                moved,
                before: if own { crate::texlevels::BEFORE_OWN } else { crate::texlevels::BEFORE_COPIED },
                address,
                first: crate::resource::first_mip(desc),
                key: new_key,
                old_address: shown.map(|s| s.address),
            }
        };
        #[cfg(not(feature = "diagnostics"))]
        let diag = ();
        // Held on what it shows (below), or made of `texture` and noted so.
        // A slot of any class waits for a view younger than a running
        // submission ([`view_age`]): a list sent before the view was made
        // must not read it, whatever the slot showed. Judged on the note of
        // the very view the slot would be made of, read under this lock: a
        // view with none (the registry changed since the making ahead
        // above, or that making failed) waits too ([`view_young_at`]), and
        // the drain's making of the due slot makes it ahead again.
        let note = match &texture.texture {
            Ok((hosted, words)) if view_age() => Some(hosted.view_note(words)),
            // (Made null, or not watched: no view to wait for.)
            _ => None,
        };
        let young = note.is_some_and(|n| view_young_at(n, crate::host::finished()));
        if note == Some(None) {
            VIEW_UNNOTED.fetch_add(1, Relaxed);
        }
        let early = if class == SHOWED_SAME && !young { None } else { exposure(&new, young) };
        let keep = !ahead && early.is_some() && (young || matches!(class, SHOWED_IN_PLACE | SHOWED_MOVED | SHOWED_NOTHING));
        if !keep {
            r.show(handle, view, &texture);
        }
        Some((texture, Ok((new, class, early, keep, diag))))
    });
    let Some((texture, found)) = judged else { return Hold::Leave };
    let mut held = if HOLDING.load(Relaxed) > 0 { Some(held()) } else { None };
    let (new, class, early, keep, diag) = match found {
        Ok(found) => found,
        Err(released) => {
            // No texture to show: the making reads null (and counts why),
            // unless the slot shows a released texture: then it keeps it,
            // as the console's slot names memory with nothing loaded yet,
            // until its lists have finished ([`linger`]) or a record with
            // a texture comes.
            if let Some(h) = held.as_mut().and_then(|h| h.remove(&handle)) {
                HOLDING.fetch_sub(1, Relaxed);
                h.given_up(GAVE_UP_NO_TEXTURE);
            }
            if released {
                add(LINGER_KEPT, 1);
                return Hold::Keep;
            }
            return Hold::Make(None, texture);
        }
    };
    if keep {
        let held = held.get_or_insert_with(self::held);
        match held.get_mut(&handle) {
            Some(h) => {
                if !Arc::ptr_eq(&h.hosted, &new) {
                    add(HELD_NEWER, 1);
                }
                (h.key, h.hosted, h.due) = (key, new, false);
                h.nothing &= class == SHOWED_NOTHING;
            }
            None => {
                held.insert(
                    handle,
                    Held {
                        key,
                        hosted: new,
                        started: crate::host::started(),
                        frame: crate::frame::current(),
                        due: false,
                        nothing: class == SHOWED_NOTHING,
                    },
                );
                HOLDING.fetch_add(1, Relaxed);
                exposed(class, early);
                #[cfg(feature = "diagnostics")]
                if early == Some(false) {
                    let in_flight = crate::texlevels::in_flight(handle, diag.before_sub);
                    crate::texlevels::exposed(class, true, diag.moved, 0, in_flight, String::new);
                }
            }
        }
        if for_draw {
            add(HELD_BINDS, 1);
        }
        return Hold::Keep;
    }
    if let Some(h) = held.as_mut().and_then(|h| h.remove(&handle)) {
        HOLDING.fetch_sub(1, Relaxed);
        match class {
            SHOWED_IN_PLACE | SHOWED_MOVED => h.flipped(),
            SHOWED_NOTHING if h.nothing => h.flipped(),
            SHOWED_NOTHING => h.given_up(GAVE_UP_NOTHING),
            // (The same texture: a later record names what it waited for.)
            SHOWED_SAME => h.flipped(),
            _ => h.given_up(GAVE_UP_OTHER),
        }
    }
    Hold::Make(Some(Making { class, early, diag }), texture)
}

/// Whether the slot at `handle` may be made from its record `key` ahead of
/// the drain ([`By::Ahead`]), of the texture `found` the registry `r` has for
/// it at `address`: asked under the registry's lock the slot is then noted
/// under, inside the lock every making holds over its slot.
///
/// The making must need nothing from the title and give no list less than
/// the drain's would:
/// - The record is the slot's own still ([`slot_writing`]), or the one its
///   hold is from. The title may have written the slot again since it was
///   handed over, for a texture of its own that it can release meanwhile, or
///   have freed it ([`slot_freed`] takes the record's note away under this
///   lock).
/// - The texture is made ([`Hosted::made`]): none is placed here, and no make
///   in progress is waited for.
/// - Its copy runs before every list that can read the slot
///   ([`Hosted::copied_before_any_reader`]), so no hold is needed, and the
///   very view the slot gets is as old ([`view_age`]).
/// - No newer texture of the handle waits ([`handle_shows`]): the drain that
///   sends it makes the handle's slots, so one made now would be made twice.
///
/// Lock order: the registry's, then [`HELD`]'s or [`FREED`]'s.
fn ready_ahead(r: &Registry, handle: u64, key: u64, address: u64, found: &Found) -> bool {
    let Ok((hosted, words)) = &found.texture else { return false };
    let held_from_it = || HOLDING.load(Relaxed) > 0 && held().get(&handle).is_some_and(|h| h.key == key);
    let given_back = || FREED_COUNT.load(Relaxed) > 0 && freed().contains_key(&handle);
    !r.waiting.contains_key(&address)
        && hosted.made().is_some()
        && hosted.copied_before_any_reader()
        && !(view_age() && view_young_at(hosted.view_note(words), crate::host::finished()))
        && (r.written.get(&handle) == Some(&key) || held_from_it())
        && !given_back()
}

/// Whether a slot's view `old` (its resource description key and view
/// words) and the view `new` written there are one texture at two
/// residencies: the same view dimension (2D, 2D array, 3D, cube, cube
/// array), format and slices; the same resource description, or one with
/// its levels shifted (a cube's rewrite passes the description shifted right
/// by the first level); other levels shown. Of
/// the title's own slot, such a pair is a mip swap-in or drop: a slot the
/// title frees and gives to another texture of the same description shows
/// nothing from the free on ([`slot_freed`]), and is not compared.
///
/// The dimensions are those the title's level rewrite writes
/// (`desc_rewrite_texture_srv_mip_range`, and the layer's `rewrite_view`
/// in its place: 2D, 2D array, 3D, cube), with the cube array. A volume's
/// depth is in the slices' half-word of the description, which a shifted
/// description halves: a volume is the same texture only with its
/// description unshifted. No rewrite writes a 1D view, and the level a 1D
/// view shows is not read (`crate::resource::first_mip`): 1D views are not
/// compared.
fn same_texture(old_key: &[u32; 14], old: &[u32; 10], new_key: &[u32; 14], new: &[u32; 16]) -> bool {
    let dimension = new[1];
    if old[0] != new[0] || old[1] != dimension || !matches!(dimension, 4 | 5 | 8 | 9 | 10) {
        return false;
    }
    // Arrays: the first slice (face) and the count.
    if matches!(dimension, 5 | 10) && (old[6], old[7]) != (new[6], new[7]) {
        return false;
    }
    // The description's words but size and levels: dimension, alignment,
    // format, samples, layout, flags; slices (the low half of word 7).
    if [0, 2, 3, 8, 9, 10, 11, 12].iter().any(|&i| old_key[i] != new_key[i]) || old_key[7] & 0xFFFF != new_key[7] & 0xFFFF {
        return false;
    }
    if old_key == new_key {
        return crate::resource::first_mip(old) != crate::resource::first_mip(new);
    }
    let (old_levels, new_levels) = (old_key[7] >> 16, new_key[7] >> 16);
    let (big, small, shift) = if old_levels > new_levels {
        (old_key, new_key, old_levels - new_levels)
    } else {
        (new_key, old_key, new_levels.saturating_sub(old_levels))
    };
    // Width (word 4; word 5 its high half) and height (word 6).
    (1..16).contains(&shift)
        && big[5] == 0
        && small[5] == 0
        && (big[4] >> shift).max(1) == small[4]
        && (big[6] >> shift).max(1) == small[6]
}

/// The held slots whose texture's copy now runs before every list that can
/// read them, or whose texture left the registry, marked due: the drain
/// makes each again (`Host::texture_send`, at every submission), and
/// [`hold`] decides it from its record.
///
/// The slot-upkeep worker may have made some of them since the landing that
/// let them go ([`held_copied`]); those are not held any more. One it makes
/// after this, before the drain comes to it, the drain finds made and
/// [`tried`] finds not held. The worker marks nothing due, so the mark is
/// always this drain's own.
pub(crate) fn due() -> Vec<u64> {
    let mut due = Vec::new();
    if HOLDING.load(Relaxed) > 0 {
        let mut held = held();
        due.extend(held.iter_mut().filter(|(_, h)| h.hosted.left.load(Relaxed) || h.hosted.copied_before_any_reader()).map(
            |(&handle, h)| {
                h.due = true;
                handle
            },
        ));
    }
    due
}

/// Whether any slot is held ([`hold`]), with no lock taken: a hint, which may
/// miss a hold begun just now. The next drain asks again ([`due`]).
pub(crate) fn any_held() -> bool {
    HOLDING.load(Relaxed) > 0
}

/// Puts into `slots`, emptied first, the held slots whose texture's copy now
/// runs before every list that can read them, for the slot-upkeep worker to
/// make ahead of the drain (`crate::descriptor` `upkeep`). Marks nothing and
/// ends no hold: each is judged again as it is made ([`ready_ahead`]), and
/// what that leaves, with the slots whose texture left the registry, is the
/// drain's ([`due`]).
pub(crate) fn held_copied(slots: &mut Vec<u64>) {
    slots.clear();
    if any_held() {
        let copied = |h: &Held| !h.hosted.left.load(Relaxed) && h.hosted.copied_before_any_reader();
        slots.extend(held().iter().filter(|(_, h)| copied(h)).map(|(&handle, _)| handle));
    }
}

/// Runs `f` while one slot is held. The caller holds [`HOLDS_TEST_LOCK`].
#[cfg(test)]
pub(crate) fn test_holding(f: impl FnOnce()) {
    let (slot, hosted) = (0x7e57_0000, Hosted::never_made());
    let held_from = Held { key: 1, hosted, started: 0, frame: 0, due: false, nothing: true };
    held().insert(slot, held_from);
    HOLDING.fetch_add(1, Relaxed);
    f();
    not_held(slot);
}

/// Held by every test that begins a hold or asks [`any_held`], [`held_copied`]
/// or [`due`], which read all the run's holds, and by those that have a freed
/// slot wait in `crate::slotfree`.
#[cfg(test)]
pub(crate) static HOLDS_TEST_LOCK: Mutex<()> = Mutex::new(());

/// Forgets the slot at `handle` whole, as a test that is done with it leaves
/// it: nothing of it, and no texture it showed, is left for the next drain.
#[cfg(test)]
pub(crate) fn test_forget(handle: u64) {
    not_shown(handle);
    let left = with_queue(|q| q.unbind.extract_if(.., |(slot, _)| *slot == handle).collect::<Vec<_>>());
    drop(left);
}

/// Whether the slot at `handle` is held, and if so whether a drain has it due.
#[cfg(test)]
pub(crate) fn test_hold(handle: u64) -> Option<bool> {
    held().get(&handle).map(|h| h.due)
}

/// Whether the slot at `handle` is kept as the title freed it ([`freed_held`]).
#[cfg(test)]
pub(crate) fn test_freed(handle: u64) -> bool {
    freed().contains_key(&handle)
}

/// Slots that show a texture whose memory the title released: the
/// submission whose lists were the last sent when the drain heard of it,
/// the frame then, the slot and the texture.
static LINGER: Mutex<Vec<(u64, u64, u64, Arc<Hosted>)>> = Mutex::new(Vec::new());
static LINGERING: AtomicU64 = AtomicU64::new(0);

/// Frames a slot keeps a released texture: the title's own wait between a
/// range's last view and its free (`g_frame_render_counter + 2`).
const LINGER_FRAMES: u64 = 2;

/// The slot at `handle` shows `hosted`, whose memory the title released
/// (the drain ahead of submission `number`, `Host::texture_drain`). The
/// console's slot goes on naming that memory until the title writes the
/// slot again, and a list that picks the slot by index reads the old
/// texture till then. So the host slot keeps the texture (the layer's own
/// copy): until it is made from a record ([`hold`] takes the released
/// texture for what the slot shows, and a record of the same texture is
/// held on it until its copy runs before every reader), or else until
/// submission `number` and every one before it have finished and
/// [`LINGER_FRAMES`] frames have gone by ([`lingered`]).
pub(crate) fn linger(handle: u64, hosted: Arc<Hosted>, number: u64) {
    add(LINGER_BEGUN, 1);
    LINGER.lock().unwrap_or_else(|e| e.into_inner()).push((number, crate::frame::current(), handle, hosted));
    LINGERING.fetch_add(1, Relaxed);
}

/// The slots of [`linger`] whose time is over (`finished`: the last
/// submission finished), with the texture each showed: the drain makes
/// each null if it still shows it and its linger is still over then
/// ([`linger_over`]). One held on its released texture stays
/// until its hold ends (the flip makes it), and so does one the title freed
/// until `crate::slotfree` gives it back ([`slot_returning`] makes it); one
/// made from a record since is not among them.
pub(crate) fn lingered(finished: u64) -> Vec<(u64, Arc<Hosted>)> {
    if LINGERING.load(Relaxed) == 0 {
        return Vec::new();
    }
    let frame = crate::frame::current();
    let holding = (HOLDING.load(Relaxed) > 0).then(held);
    let mut over = Vec::new();
    {
        let mut all = LINGER.lock().unwrap_or_else(|e| e.into_inner());
        // A freed slot held on it stays until its hold ends ([`freed_held`]).
        let freed_holding = (FREED_COUNT.load(Relaxed) > 0).then(freed);
        let freed_held = |handle: &u64| freed_holding.as_ref().is_some_and(|f| f.contains_key(handle));
        let mut i = 0;
        while i < all.len() {
            let (number, since, handle, _) = &all[i];
            if *number <= finished
                && since + LINGER_FRAMES <= frame
                && !holding.as_ref().is_some_and(|h| h.contains_key(handle))
                && !freed_held(handle)
            {
                let (_, _, handle, hosted) = all.swap_remove(i);
                over.push((handle, hosted));
            } else {
                i += 1;
            }
        }
    }
    drop(holding);
    if over.is_empty() {
        return over;
    }
    LINGERING.fetch_sub(over.len() as u64, Relaxed);
    with_registry(|r| {
        over.retain(|(handle, hosted)| {
            if r.lingering.get(handle).is_some_and(|(_, h)| Arc::ptr_eq(h, hosted)) {
                r.lingering.remove(handle);
            }
            // One made again since shows what the registry records for it:
            // another texture, or this one again (a slot freed and given to
            // another view of a texture still loaded, [`slot_freed`]).
            !r.by_handle.contains_key(handle)
        });
    });
    over
}

/// Whether the linger of the slot at `handle`, over by [`lingered`], is
/// still over: the slot is not held ([`hold`]), not held as freed
/// ([`freed_held`]), and shows no texture of the registry. [`lingered`]
/// decides with no making kept out, and the drain makes the slot null
/// later; asked again by that null under the lock every making holds over
/// its judgement (`crate::descriptor::host` `HostHeap::unmake_shown`), so a
/// hold begun or a making of a registry texture between the two keeps the
/// slot. Lock order: the registry's, then [`HELD`]'s, then [`FREED`]'s.
pub(crate) fn linger_over(handle: u64) -> bool {
    with_registry(|r| {
        !r.by_handle.contains_key(&handle)
            && !(HOLDING.load(Relaxed) > 0 && held().contains_key(&handle))
            && !(FREED_COUNT.load(Relaxed) > 0 && freed().contains_key(&handle))
    })
}

/// A making of the slot at `handle` off a bind found its record as the slot
/// was made (`crate::descriptor::host` `HostHeap::mirror`): the title wrote
/// back the view the slot shows, and a hold of the slot for another record
/// is over.
pub(crate) fn record_as_made(handle: u64) {
    if HOLDING.load(Relaxed) > 0
        && let Some(h) = held().remove(&handle)
    {
        HOLDING.fetch_sub(1, Relaxed);
        h.given_up(GAVE_UP_REVERTED);
    }
}

/// After the drain made the due slot at `handle` again: one still due was
/// not made (no shader-visible heap has the handle: every other making
/// ends the hold), and the hold is given up.
pub(crate) fn tried(handle: u64) {
    let mut held = held();
    if held.get(&handle).is_some_and(|h| h.due)
        && let Some(h) = held.remove(&handle)
    {
        HOLDING.fetch_sub(1, Relaxed);
        h.given_up(GAVE_UP_NOT_MADE);
    }
}

/// Diagnostics: the drain's makings of due slots took `us`.
pub(crate) fn flips_took(_us: u64) {
    add(FLIP_US, _us);
}

/// The title gave the placed chunk `[start, start + len)` (window-B
/// address) back to the pager (`crate::streamed::released`).
pub(crate) fn released(start: usize, len: usize) {
    let _ = release(start as u64, len as u64, RELEASES);
}

/// GPU memory `[at, at + len)` of the streaming allocator's arena went
/// back (`crate::pager`: a release of GPU chunks, or the mip code's unmap).
/// Called with the allocator's lock held: this takes the lock of the
/// staged views' entries, then two locks of its own, and calls nothing
/// else.
pub fn unmapped(at: usize, len: usize) {
    let _ = release(at as u64, len as u64, UNMAPS);
}

/// The title is giving the view slot at `handle` back to its pool of
/// single views (`crate::descriptor` `view_slot_freeing`, before the free):
/// it is no texture's slot from here on. The pool gives out the slot freed
/// last, with no frame count, so
/// the record written there next is as a rule another texture's, and while
/// the title streams often one of the same description: compared with what
/// the slot showed ([`same_texture`], [`same_but_place`]) it would pass for
/// that texture at another residency. So the slot shows nothing of the
/// registry from here on, its record is no longer its own, and a hold of it
/// ([`hold`]) is over.
///
/// The title waits for no GPU work at the free itself: a streamed
/// resource's slots go once the streamer's keep-alive has run out, the
/// frames that drew it finished; a material's parameter change and the mip
/// record3 release free one with frames in flight, whose lists pick the
/// slot by an index in their data, some of them recorded after the free.
/// The console's slot names the old memory
/// for them until it is written again. So a slot that showed a texture of
/// the registry, or a released one, keeps showing it ([`freed_held`]) while
/// `crate::slotfree` keeps the slot from the title's pool, which it does
/// until those lists have run; it ends the hold just before it gives the
/// slot back ([`slot_returning`]). Where `desc_view_pool_free` is not
/// detoured this is never called.
pub(crate) fn slot_freed(handle: u64) {
    let began = crate::host::started();
    let frame = crate::frame::current();
    let showed = with_registry(|r| {
        r.written.remove(&handle);
        let lingering = r.lingering.get(&handle).map(|(_, hosted)| hosted.clone());
        let shows = r.by_handle.get(&handle).and_then(|s| {
            let slots = r.by_address.get(&s.address)?;
            slots.iter().find(|(h, _)| *h == handle).map(|(_, hosted)| hosted.clone())
        });
        r.forget_slot(handle);
        // (One released before is with the drain or lingers already.)
        if let Some(hosted) = &shows {
            with_queue(|q| q.unbind.push((handle, hosted.clone())));
        }
        let showed = shows.or(lingering);
        // Under the registry's lock: a making judges the slot under it too.
        let mut freed = freed();
        if freed.contains_key(&handle) {
            // Freed again while held back from the pool: the title freed
            // it twice (must be 0).
            add(FREED_RENEWED, 1);
        } else if let Some(hosted) = &showed {
            freed.insert(handle, Freed { began, frame, showed: hosted.clone() });
            FREED_COUNT.fetch_add(1, Relaxed);
            add(FREED_BEGUN, 1);
        }
        showed.is_some()
    });
    if showed {
        add(FREED_SHOWING, 1);
    }
    if HOLDING.load(Relaxed) > 0
        && let Some(h) = held().remove(&handle)
    {
        HOLDING.fetch_sub(1, Relaxed);
        h.given_up(GAVE_UP_OTHER_VIEW);
        add(FREED_HELD, 1);
    }
}

/// `crate::slotfree` is about to give the slot at `handle` back to the
/// title's pool: the lists that may pick it by an index from before the
/// free have run. A hold of it ([`slot_freed`]) ends, and its host slot is
/// made from its record, which names no view (null), before the texture it
/// showed is let go. After the push the pool may give the slot to a view on
/// any thread, whose making finds no hold and is made as from nothing.
/// Guard keeping a returning freed slot's held texture alive until the host
/// slot has been nulled ([`take_freed_hold`]).
pub(crate) struct FreedHold(#[allow(dead_code)] Freed);

/// Ends the registry hold on a returning freed slot at `handle` without
/// mirroring yet, returning the dropped texture guard so the caller can null
/// the host slot before dropping it.
pub(crate) fn take_freed_hold(handle: u64) -> Option<FreedHold> {
    if FREED_COUNT.load(Relaxed) == 0 {
        return None;
    }
    let f = freed().remove(&handle)?;
    FREED_COUNT.fetch_sub(1, Relaxed);
    add(FREED_ENDED, 1);
    #[cfg(feature = "diagnostics")]
    {
        let subs = crate::host::started().saturating_sub(f.began);
        let frames = crate::frame::current().saturating_sub(f.frame);
        add(FREED_SUBMISSIONS, subs);
        add(FREED_FRAMES, frames);
        FREED_MOST[0].fetch_max(subs, Relaxed);
        FREED_MOST[1].fetch_max(frames, Relaxed);
    }
    Some(FreedHold(f))
}

pub(crate) fn slot_returning(handle: u64) {
    let Some(f) = take_freed_hold(handle) else { return };
    crate::descriptor::mirror_now(handle);
    drop(f);
}

/// A title slot the title freed ([`slot_freed`]) while it showed a texture
/// of the registry or a released one: its host slot keeps showing that
/// texture ([`freed_held`]) until `crate::slotfree` gives the slot back to
/// the title's pool ([`slot_returning`]).
struct Freed {
    /// Submissions started and the frame at the free.
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    began: u64,
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    frame: u64,
    /// The texture the slot shows, kept alive while it does.
    #[allow(dead_code)]
    showed: Arc<Hosted>,
}

/// By title slot. Lock order: the registry's lock, and [`HELD`]'s and
/// [`LINGER`]'s, before this one; none of the layer's is taken under it.
static FREED: Mutex<BTreeMap<u64, Freed>> = Mutex::new(BTreeMap::new());
/// How many [`FREED`] has: with none, a making does not take its lock.
static FREED_COUNT: AtomicU64 = AtomicU64::new(0);
/// Diagnostics, since the last line: the most submissions and frames a
/// freed slot was held for.
#[cfg(feature = "diagnostics")]
static FREED_MOST: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

fn freed() -> std::sync::MutexGuard<'static, BTreeMap<u64, Freed>> {
    FREED.lock().unwrap_or_else(|e| e.into_inner())
}

/// Whether the host slot of the title slot at `handle` keeps showing what
/// it showed when the title freed the slot ([`slot_freed`]), instead of
/// being made from the record there now, naming `view` (none: no view, as
/// after the free). Asked by every making that would change the slot,
/// before anything else is judged.
///
/// While the hold stands `crate::slotfree` keeps the slot from the title's
/// pool, so the record names no view and the slot is kept: lists that pick
/// it by an index from before the free may still run, and the console's
/// slot names the old memory for them. A view there would be the title's
/// write into a slot it freed (counted, must be 0): the hold ends and the
/// slot is made from it, as the console's slot shows it from the write on.
pub(crate) fn freed_held(handle: u64, view: Option<&View>, for_draw: bool) -> bool {
    if FREED_COUNT.load(Relaxed) == 0 {
        return false;
    }
    let mut all = freed();
    if !all.contains_key(&handle) {
        return false;
    }
    if view.is_some() {
        all.remove(&handle);
        FREED_COUNT.fetch_sub(1, Relaxed);
        add(FREED_WRITTEN, 1);
        return false;
    }
    if for_draw {
        add(FREED_BINDS, 1);
    }
    true
}

/// The mip handle `handle` was released (`crate::mips::release`): its
/// entry leaves, and the slots showing its texture show a released texture
/// from here on ([`linger`]).
pub(crate) fn handle_released(handle: u64) {
    let _ = release(handle, 1, HANDLE_RELEASES);
}

/// The mip handle `handle` (`crate::mips`) shows `hosted`, of `shape`, of
/// description `key` from title level `first` on, from now on (its
/// exchange, queued behind the texture's copies under the ops queue's
/// lock). `hosted` may be the entry of other handles already, or one that
/// left the registry and is kept (`crate::mips`, the kept textures): it is
/// in the registry again.
///
/// What a making finds at the handle ([`find`], [`hold`]) is the entry's
/// texture. A storage worker exchanges at any time, a drain's among them:
/// after the drain took the queued ops (`Host::mips_send`) the new
/// texture's copies go ahead of the next submission's lists, not this one's,
/// and a slot this drain made of it (a record the events wrote, a slot made
/// again, a due flip) would be read by this submission's lists unfilled and
/// in the copy state, with no hold if it showed nothing or another texture.
/// So a texture no drain has sent ([`Hosted::set_sent`]) does not replace
/// the entry: it waits behind it ([`Registry`]'s `waiting`), and makings go
/// on showing the entry's texture, whose copies are ahead of every list
/// sent from here on, until the drain that sends the new texture's copies
/// makes it the entry ([`handle_sent`]) and then the slots that show the
/// handle again ([`slots_showing_batch`]) under [`hold`], which keeps each on the
/// old texture until the new one's copy runs before every list that can
/// read it. A making on a bind or a copy shows the older texture too: the
/// slot it writes is read by every list that names it, those of a
/// submission in its drain among them.
///
/// A texture already sent (a kept one drained before) replaces the entry
/// at once, and those waiting before it are passed over; so does any
/// texture at a handle with no entry yet (its first: no older texture to
/// show; the records written before it are its creation view, null).
/// Either way a staged view of the handle is made again at its next use.
pub(crate) fn handle_shows(handle: u64, key: [u32; 14], first: u32, shape: Arc<Shape>, hosted: Arc<Hosted>) {
    let serial = SERIAL.fetch_add(1, Relaxed);
    let frame = crate::frame::current();
    let replaced = with_registry(|r| {
        let waits = hosted.sent.load(Relaxed) == 0 && r.entries.contains_key(&handle);
        hosted.enter();
        let entry = Entry {
            key,
            first,
            serial,
            kind: LEVELS,
            shape,
            hosted,
            hash: None,
            frame,
            #[cfg(feature = "diagnostics")]
            chain: Default::default(),
        };
        if waits {
            r.waiting.entry(handle).or_default().push(entry);
            add(HANDLE_WAITED, 1);
            return false;
        }
        if let Some(old) = r.entries.insert(handle, entry) {
            old.hosted.leave();
        }
        if let Some(passed) = r.waiting.remove(&handle) {
            add(HANDLE_PASSED, passed.len() as u64);
            for e in passed {
                e.hosted.leave();
            }
        }
        true
    });
    if replaced {
        told(handle);
    }
}

/// A drain sent `hosted`'s copies ahead of its submission's lists
/// (`Host::mips_send`, after [`Hosted::set_sent`] and before it makes the
/// slots showing `handle` again): if it waits behind the handle's entry
/// ([`handle_shows`]), it is the entry from now on, and those that waited
/// before it, exchanged earlier and never shown, are passed over. One
/// that waits behind it stays, for the drain that sends it.
///
/// For the test of [`handle_sent_batch`], which every drain calls.
#[cfg(test)]
pub(crate) fn handle_sent(handle: u64, hosted: &Arc<Hosted>) {
    if with_registry(|r| sent_is_entry(r, handle, hosted)) {
        told(handle);
    }
}

/// [`handle_sent`] for each of `entries` in their order, under one take of
/// the registry's lock. The staged views of the handles whose entry changed
/// are told after it, with no lock held, as [`handle_sent`] tells one.
pub(crate) fn handle_sent_batch(entries: &[(u64, &Arc<Hosted>)]) {
    if entries.is_empty() {
        return;
    }
    let made: Vec<u64> = with_registry(|r| {
        entries.iter().filter(|(handle, hosted)| sent_is_entry(r, *handle, hosted)).map(|&(handle, _)| handle).collect()
    });
    for handle in made {
        told(handle);
    }
}

/// [`handle_sent`] in the registry `r`: whether `handle`'s entry is another
/// from now on.
fn sent_is_entry(r: &mut Registry, handle: u64, hosted: &Arc<Hosted>) -> bool {
    let Some(waiting) = r.waiting.get_mut(&handle) else { return false };
    let Some(at) = waiting.iter().position(|e| Arc::ptr_eq(&e.hosted, hosted)) else { return false };
    let mut ahead: Vec<Entry> = waiting.drain(..=at).collect();
    if waiting.is_empty() {
        r.waiting.remove(&handle);
    }
    let Some(entry) = ahead.pop() else { return false };
    add(HANDLE_PASSED, ahead.len() as u64);
    for e in ahead {
        e.hosted.leave();
    }
    // (The handle's entry leaves only at its release, which takes
    // those waiting with it.)
    let Some(shown) = r.entries.get_mut(&handle) else {
        entry.hosted.leave();
        return false;
    };
    std::mem::replace(shown, entry).hosted.leave();
    add(HANDLE_SENT, 1);
    true
}

/// Collects every distinct title slot showing a texture at any of `addresses`,
/// preserving first-seen order without repeating duplicate addresses or slots.
fn collect_slots_showing<T>(
    addresses: &[u64],
    by_address: &BTreeMap<u64, Vec<(u64, T)>>,
) -> Vec<u64> {
    let mut seen_addrs = crate::host::FastSet::default();
    let mut seen_slots = crate::host::FastSet::default();
    let mut out = Vec::new();
    for &address in addresses {
        if !seen_addrs.insert(address) {
            continue;
        }
        if let Some(entries) = by_address.get(&address) {
            for &(slot, _) in entries {
                if seen_slots.insert(slot) {
                    out.push(slot);
                }
            }
        }
    }
    out
}

/// All distinct title slots whose host slot shows a texture at any of
/// `addresses`, gathered under one registry lock.
pub(crate) fn slots_showing_batch(addresses: &[u64]) -> Vec<u64> {
    if addresses.is_empty() {
        return Vec::new();
    }
    with_registry(|r| collect_slots_showing(addresses, &r.by_address))
}

/// Upload cut returned by [`upload_memory`]: buffer, offset, mapping
/// pointer, arena index, and lock-free pin (`crate::mips`).
pub(crate) type UploadCut = crate::staging::PinnedCut;

/// `len` bytes of the upload memory the registry's copies are cut from
/// (`crate::mips`).
pub(crate) fn upload_memory(len: u64) -> Option<UploadCut> {
    upload_then(len, |_| true, |_, cut| cut)
}

/// Marks mip-handle upload `arenas` as referenced by GPU submission `number`
/// before the caller drops their `Pin`s.
pub(crate) fn mark_uploads_submitted(arenas: impl IntoIterator<Item = usize>, number: u64) {
    let mut arenas = arenas.into_iter().peekable();
    if arenas.peek().is_none() {
        return;
    }
    with_queue(|q| {
        for arena in arenas {
            q.uploads.submitted(Some(arena), number);
        }
    });
}

/// Drops idle spare upload arenas past `IDLE_MS` and unused ahead-created
/// arenas past `UNUSED_RECLAIM_MS` (60 s) outside `QUEUE`.
pub(crate) fn trim_uploads(finished: u64, now: u64) {
    let ahead_on = crate::ahead::on();
    let (released, expired_ahead, stats) = match QUEUE.try_lock() {
        Ok(mut g) => {
            let Some(q) = g.as_mut() else { return };
            let released = q.uploads.trim(finished, now);
            let expired_ahead = if ahead_on {
                q.ahead.take_expired(now, crate::ahead::UNUSED_RECLAIM_MS)
            } else {
                None
            };
            (released, expired_ahead, q.uploads.stats())
        }
        Err(_) => return,
    };
    if let Some(expired) = expired_ahead {
        tracing::debug!(
            arena_mib = ARENA >> 20,
            "texture events: evicted unused ahead-created upload arena after 60 s cooldown"
        );
        drop(expired);
    }
    if !released.is_empty() {
        tracing::debug!(
            arenas = released.len(),
            made = stats.0,
            reused = stats.1,
            own = stats.2,
            "texture events: released idle upload arenas"
        );
    }
}

/// Drops any unused ahead-created upload arena (and its RAII budget
/// reservation) outside `QUEUE` on device teardown.
pub(crate) fn drop_unused_ahead() {
    let unused = {
        let mut g = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        g.as_mut().and_then(|q| q.ahead.take_spare())
    };
    drop(unused);
}

/// Logs periodic upload-arena allocation, reuse, and dedicated-own fallback
/// counts without locking `QUEUE`.
pub(crate) fn line() {
    const EVERY_MS: u64 = 60_000;
    if let Some(text) =
        UPLOAD_REPORT.take_line("texture events", crate::host::now_ms(), EVERY_MS)
    {
        tracing::info!("{text}");
    }
}

/// The memory `[start, start + len)` holds no texture any more: the entries
/// starting there leave the registry, their queued uploads are dropped,
/// and the slots showing textures of the range show released textures from
/// here on ([`linger`], from the next drain). The entries removed.
fn release(start: u64, len: u64, why: usize) -> u64 {
    if len == 0 {
        return 0;
    }
    add(why, 1);
    let end = start.saturating_add(len);
    // The staged views' entries of every view written of the range end,
    // whether or not the registry has an entry there.
    crate::descriptor::stage::left(start, end);
    let mut displaced = Vec::new();
    let gone = with_registry(|r| {
        let gone: Vec<u64> = r.entries.range(start..end).map(|(a, _)| *a).collect();
        for a in &gone {
            r.remove_entry(*a);
            told(*a);
        }
        add(REMOVED, gone.len() as u64);
        if r.entries.range(..start).next_back().is_some_and(|(a, e)| e.shape.meets(*a, start, end)) {
            add(OVERLAP_LEFT, 1);
        }
        let addresses: Vec<u64> = r.by_address.range(start..end).map(|(a, _)| *a).collect();
        let mut unbind = Vec::new();
        for a in addresses {
            for (handle, hosted) in r.by_address.remove(&a).unwrap_or_default() {
                if let Some(shown) = r.by_handle.remove(&handle) {
                    r.lingering.insert(handle, (shown, hosted.clone()));
                }
                unbind.push((handle, hosted));
            }
        }
        with_queue(|q| {
            // Before the memory goes: a read of it that has not ended is
            // thrown away (`read_late`), and none starts.
            let mut freed = 0;
            for p in q.pending.iter().filter(|p| (start..end).contains(&p.late.address)) {
                let Some((bytes, old)) = drop_for_release(&p.late.state, &p.late.settled) else {
                    continue;
                };
                freed += bytes;
                displaced.push(old);
                add(DROPPED, 1);
            }
            q.bytes = q.bytes.saturating_sub(freed);
            q.unbind.extend(unbind);
        });
        gone.len() as u64
    });
    drop(displaced);
    gone
}

/// A write of the layer's own into title memory `[at, at + len)`
/// (`crate::watch::writing`): an entry whose range it meets is counted and
/// uploaded again at the next drain. `at` may be the pager's CPU window.
pub(crate) fn ours(at: usize, len: usize) {
    if len == 0 {
        return;
    }
    let (start, end) = (at as u64, (at as u64).saturating_add(len as u64));
    let alias = crate::streamed::alias(at).map(|from| {
        let start = from as u64;
        (start, start.saturating_add(len as u64))
    });
    with_registry(|r| {
        // Keep both virtual views under one registry/queue lock pair.
        let hit = r.meeting(start, end);
        let alias_hit = alias.map(|(start, end)| (start, end, r.meeting(start, end)));
        if hit.is_empty() && alias_hit.as_ref().map_or(true, |(_, _, hit)| hit.is_empty()) {
            return;
        }
        with_queue(|q| {
            for (_start, _end, hit) in std::iter::once((start, end, hit)).chain(alias_hit) {
                for a in hit {
                    let Some(e) = r.entries.get(&a) else { continue };
                    add(OWN_WRITES, 1);
                    // Followed until the entry has a later event or leaves.
                    #[cfg(feature = "diagnostics")]
                    follow(
                        OWN_WRITE,
                        (a, e.serial),
                        None,
                        crate::frame::current(),
                        format!("write {_start:#x}+{:#x}", _end - _start),
                    );
                    e.hosted.queued.fetch_add(1, Relaxed);
                    // (Read at the drain, after the write.)
                    q.pending.push(Pending {
                        late: Late::new(e.hosted.clone(), e.shape.clone(), a),
                        frame: crate::frame::current(),
                    });
                }
            }
        });
    });
}

/// Why the video write-back did nothing (`tex_bink_writeback_frame_planes`,
/// read by the front end's detour after the function ran).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VideoSkip {
    /// The player has no plane textures of its own (byte player+408 is not
    /// 0): it decodes nothing and no texture is drawn.
    NoTextures,
    /// The player is not playing (byte player+452 is not 9): no frame is
    /// decoded.
    NotPlaying,
    /// The set index (player+108) is past the sets a player has.
    SetIndex,
}

/// The write-back did nothing, and why (counted).
pub fn video_skipped(why: VideoSkip) {
    add(
        match why {
            VideoSkip::NoTextures => VIDEO_SKIP_NO_TEXTURES,
            VideoSkip::NotPlaying => VIDEO_SKIP_NOT_PLAYING,
            VideoSkip::SetIndex => VIDEO_SKIP_SET,
        },
        1,
    );
}

/// Queued upload into a title texture object's host copy before submission.
struct ObjectUpload {
    host: Arc<crate::resource::HostTexture>,
    buffer: ID3D12Resource,
    copies: Vec<(u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)>,
    arena: Option<usize>,
    pin: Option<crate::staging::Pin>,
}
// SAFETY: D3D12 resources are free-threaded, and `Pin` is Send.
unsafe impl Send for ObjectUpload {}

/// An upload into a title texture object's host copy handed out at
/// submission ([`take_objects`]).
pub(crate) struct TakenObjectUpload {
    pub(crate) host: Arc<crate::resource::HostTexture>,
    /// The upload memory, and per subresource the footprint of its bytes
    /// in it.
    pub(crate) buffer: ID3D12Resource,
    pub(crate) copies: Vec<(u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)>,
    /// Whether `buffer` is a dedicated upload buffer to retire after copy.
    pub(crate) own_buffer: bool,
}
// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for TakenObjectUpload {}

/// What last filled the host copies of the textures at an address.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
enum Fill {
    /// A host copy was made, filled from what the memory holds (what the
    /// texture's last event left there).
    #[default]
    Made,
    /// The last Unmap closing locks of which one may have written.
    Unmap,
    /// The video write-back of plane `plane` (Y, cR, cB, A, H) of set `set`.
    Video { plane: u32, set: u32 },
}

/// The texture memory at an address, by its window-B address: what its last
/// event read.
#[derive(Default)]
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
struct Filled {
    fill: Fill,
    /// Whether an event of the title's (an Unmap after a write, a video
    /// write-back) has filled the memory: only then does a host copy made
    /// later take its contents from it and count as fed.
    told: bool,
    /// The first title level the last event showed (0: all), and the pieces
    /// of the memory that hold its levels ([`runs`]; none: all `size`).
    from: u32,
    runs: Vec<(u64, u64)>,
    /// Events at the address so far.
    events: u64,
    /// The bytes the last event's textures take (the runs lie in them),
    /// the hash of the runs read (with the check), its frame, and the frame
    /// of the last check at a use.
    size: usize,
    hash: Option<blake3::Hash>,
    frame: u64,
    checked: u64,
}

/// How a title texture is detiled into its host copy: for the host copy it
/// was worked out for.
struct Fed {
    host: std::sync::Weak<crate::resource::HostTexture>,
    layout: larp_formats::texture::Layout,
    /// By the first level uploaded (0: all).
    footprints: Vec<(u32, Arc<Footprints>)>,
}

/// A title texture's lock pairing: the frames of the Maps open (oldest
/// first; an Unmap closes the newest), and whether a lock among them may
/// have written.
#[derive(Default)]
struct Open {
    maps: Vec<u64>,
    written: bool,
    /// A lock among them stated a mode that may write (an Unmap with no
    /// mode is taken as a write for a texture the title fills only).
    stated: bool,
}

impl Open {
    /// Whether a Map open now is recent: not one kept by its title.
    fn recent(&self, frame: u64) -> bool {
        self.maps.last().is_some_and(|&f| f + KEPT_OPEN >= frame)
    }
}

/// Frames after which a Map still open is taken for one its title keeps
/// (a pointer kept for reading; not read in the title): an Unmap after a
/// write whose remaining open Maps are all older is then the event
/// although they stay open (counted).
const KEPT_OPEN: u64 = 2;

#[derive(Default)]
struct Objects {
    filled: BTreeMap<u64, Filled>,
    /// By resource.
    fed: crate::host::FastMap<usize, Fed>,
    /// By resource: Maps not yet closed by an Unmap.
    open: crate::host::FastMap<usize, Open>,
    /// Each video player's set at its last write-back.
    last_set: crate::host::FastMap<usize, u32>,
    /// With diagnostics: what is known of each title texture, by resource.
    #[cfg(feature = "diagnostics")]
    seen: crate::host::FastMap<usize, Seen>,
}

static OBJECTS: Mutex<Option<Objects>> = Mutex::new(None);

fn with_objects<R>(f: impl FnOnce(&mut Objects) -> R) -> R {
    let mut g = OBJECTS.lock().unwrap_or_else(|e| e.into_inner());
    f(g.get_or_insert_with(Objects::default))
}

/// Whether a host copy has ever been fed by an event: until then
/// [`serves`] answers without a lock.
static ANY_FED: AtomicBool = AtomicBool::new(false);

/// The lock mode `rage_tex_lock` +60 calls read (`tex_lock` never passes it
/// to Map).
const READ_LOCK: u8 = 1;

thread_local! {
    /// The mode of the lock `tex_unlock` is closing on this thread (0:
    /// none): the detour in `apps/larp` `hooks.rs` leaves it for the
    /// Unmap the function makes.
    static UNLOCKING: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
}

/// The calling thread enters `tex_unlock` 0x144E8ABE0 with a lock of
/// `mode` (`rage_tex_lock` +60: 1 read, 2 write, 3 read-write, 4 discard,
/// 5 no-overwrite), or (`None`) has left it. The Unmap it makes takes the
/// mode ([`object_unmapped`]).
pub fn unlocking(mode: Option<u8>) {
    UNLOCKING.set(mode.unwrap_or(0));
}

/// What is known of a title texture (diagnostics: `crate::resource::describe_at`,
/// the check's names).
#[cfg(feature = "diagnostics")]
#[derive(Default)]
struct Seen {
    creation: Option<crate::resource::Creation>,
    /// The title's return chain at its creation.
    chain: [u64; crate::writers::DEPTH],
    maps: u64,
    /// Unmaps of a read lock, of a lock that may write, with no mode.
    unmaps: [u64; 3],
    /// Uploads at its events (its making included), and the frame of the
    /// last.
    fills: u64,
    filled: u64,
    /// The bytes of its last fill's read that were not there.
    missing: u64,
}

/// Diagnostics: a title texture as [`Seen`] has it.
#[cfg(feature = "diagnostics")]
pub(crate) fn seen(resource: crate::object::This) -> String {
    let frame = crate::frame::current();
    with_objects(|o| match o.seen.get(&(resource as usize)) {
        None => "nothing seen of it".into(),
        Some(s) => format!(
            "created {} (the title's return chain {}), maps {} ({} open), unmaps of a read lock {}, of a lock that \
             may write {}, with no lock mode {}, uploads at its events {} (the last {} frames ago)",
            s.creation.map_or("before the texture events", |c| c.name()),
            crate::writers::chain_text(&s.chain),
            s.maps,
            o.open.get(&(resource as usize)).map_or(0, |e| e.maps.len()),
            s.unmaps[0],
            s.unmaps[1],
            s.unmaps[2],
            s.fills,
            if s.fills > 0 { frame.saturating_sub(s.filled) } else { 0 },
        ),
    })
}

/// A title texture was created (`kind`); counted if the title fills it.
pub(crate) fn object_created(resource: crate::object::This, kind: crate::resource::Creation) {
    if crate::resource::title_fills(resource) {
        add(OBJECT_CREATED + kind.index(), 1);
    }
    // A new object of the title's at this memory: what an earlier object's
    // events said of the bytes there says nothing of this one's (seen in a run:
    // streamed textures created where another object had been filled by an
    // event were taken as filled at their making).
    if kind != crate::resource::Creation::PlacedView {
        if let Some((memory, _)) = crate::resource::texture_memory(resource) {
            with_objects(|o| {
                o.filled.remove(&(memory as u64));
            });
        }
    }
    #[cfg(feature = "diagnostics")]
    {
        let chain = crate::writers::title_chain();
        with_objects(|o| {
            o.seen.insert(resource as usize, Seen { creation: Some(kind), chain, ..Seen::default() });
        });
    }
}

/// The title released texture `resource`: what was kept for it goes.
pub(crate) fn object_released(resource: crate::object::This) {
    with_objects(|o| {
        let key = resource as usize;
        o.fed.remove(&key);
        o.open.remove(&key);
        #[cfg(feature = "diagnostics")]
        o.seen.remove(&key);
    });
}

/// A Map of texture `resource` gave the title its memory.
pub(crate) fn object_mapped(resource: crate::object::This) {
    let frame = crate::frame::current();
    with_objects(|o| {
        o.open.entry(resource as usize).or_default().maps.push(frame);
        #[cfg(feature = "diagnostics")]
        if let Some(s) = o.seen.get_mut(&(resource as usize)) {
            s.maps += 1;
        }
    });
}

/// The title unmapped texture `resource`. The last Unmap of the Maps open
/// on it, if one of their locks may have written (any mode but read; an
/// Unmap with no mode, one not made by `tex_unlock`, counts as a write for a
/// texture the title fills), is the event: the texture's memory goes up
/// whole into every host copy of a texture the title fills there (its own,
/// and for the title's object at an address those of the textures views
/// placed at its memory show), ahead of the next submission's lists. Neither
/// Map nor Unmap names what was written (the Scaleform path maps every level
/// as subresource 0), so the whole texture goes, never less than was
/// written. One the host writes or wrote goes into its own host copy if a
/// lock among them stated a mode that may write ([`lock_written`]); with no
/// mode stated it is not uploaded (counted).
pub(crate) fn object_unmapped(resource: crate::object::This) {
    let mode = UNLOCKING.get();
    let flagged = !crate::resource::title_fills(resource);
    let wrote = crate::texture::host_wrote(resource as usize);
    let host_side = flagged || wrote;
    add(UNMAPS_SEEN, 1);
    match mode {
        0 => add(UNMAP_NO_MODE + usize::from(host_side), 1),
        READ_LOCK => add(UNMAP_READ, 1),
        _ => {}
    }
    let written = mode != READ_LOCK;
    let stated = mode != 0 && mode != READ_LOCK;
    let frame = crate::frame::current();
    let last = with_objects(|o| {
        #[cfg(feature = "diagnostics")]
        if let Some(s) = o.seen.get_mut(&(resource as usize)) {
            s.unmaps[match mode {
                READ_LOCK => 0,
                0 => 2,
                _ => 1,
            }] += 1;
        }
        let key = resource as usize;
        match o.open.get_mut(&key) {
            // An Unmap with no Map seen: the last.
            None => Some((written, stated)),
            Some(e) => {
                e.maps.pop();
                e.written |= written;
                e.stated |= stated;
                let w = (e.written, e.stated);
                if e.maps.is_empty() {
                    o.open.remove(&key);
                    Some(w)
                } else if w.0 && !e.recent(frame) {
                    // The Maps left open are older than this one's: kept
                    // by their title (counted), not part of this write.
                    add(UNMAP_KEPT_OPEN, 1);
                    e.written = false;
                    e.stated = false;
                    Some(w)
                } else {
                    None
                }
            }
        }
    });
    let Some((written, stated)) = last else {
        add(UNMAP_NOT_LAST, 1);
        return;
    };
    if !written {
        return;
    }
    if host_side {
        add(UNMAP_HOST, 1);
        if stated {
            lock_written(resource, mode, flagged, wrote);
        }
        return;
    }
    if !crate::resource::evented(resource) {
        add(UNMAP_NOT_EVENTED, 1);
        return;
    }
    let Some((memory, desc)) = crate::resource::texture_memory(resource) else { return };
    add(UNMAPS_WRITTEN, 1);
    let address = memory as u64;
    let found = if crate::resource::addressed(resource) {
        crate::resource::textures_at(address)
    } else {
        vec![crate::resource::AtAddress {
            resource,
            placed: false,
            desc,
            host: crate::resource::host_copy_made(resource),
        }]
    };
    if feed(address, found, Fill::Unmap, &UNMAP_COUNTS, 0) == 0 {
        add(UNMAP_NO_HOST, 1);
    }
}

/// The last Unmap of texture `resource` after a lock whose mode may write
/// (`mode`, the closing one's), of a texture whose contents are the host's
/// by its flags (`flagged`: target or unordered access) or because a host
/// copy or resolve wrote it (`wrote`). The lock is the title's statement
/// that the texture's memory holds its contents now, whoever wrote it
/// before: the memory goes up whole into the texture's own host copy, ahead
/// of the next submission's lists (`Host::object_send` moves the copy from
/// the state the queue leaves it in to the copy state and back), and from
/// now on a host copy made after such an event is filled from the memory
/// at its making (`crate::resource::follow_locks`). The texture stays the
/// host's otherwise: the host wrote it stays said (a copy into it recorded
/// before this Unmap and submitted after it lands after this upload, as on
/// the console).
///
/// What the layer cannot know: which bytes the lock wrote. Where a GPU
/// writer (a draw, dispatch or host copy) wrote bytes the CPU did not write
/// again, title memory does not hold them and the upload replaces them with
/// what the memory held. Counted with diagnostics as a list that recorded
/// the texture in a write state since its last such upload (a barrier into
/// a write state with no writer behind it counts too), the first named.
/// Depth and multisampled textures are left out
/// ([`crate::resource::lock_excluded`]).
fn lock_written(resource: crate::object::This, mode: u8, flagged: bool, wrote: bool) {
    let Some((memory, desc)) = crate::resource::texture_memory(resource) else { return };
    if let Some(why) = crate::resource::lock_excluded(resource) {
        add(LOCK_EXCLUDED, 1);
        static SAID: AtomicU64 = AtomicU64::new(0);
        if SAID.fetch_add(1, Relaxed) < 16 {
            tracing::debug!(
                resource = ?resource,
                shape = %crate::resource::shape(resource),
                mode,
                "texture events: a lock wrote a {why} texture the host writes; not uploaded (left out by design)"
            );
        }
        return;
    }
    let first = crate::resource::follow_locks(resource);
    let address = memory as u64;
    // Recorded before the host copy is looked for: one made from here on is
    // filled from this memory at its making (`object_made`).
    with_objects(|o| {
        let p = o.filled.entry(address).or_default();
        p.fill = Fill::Unmap;
        p.told = true;
    });
    let host = crate::resource::host_copy_made(resource);
    if wrote {
        add(LOCK_OF_HOST_WROTE, 1);
    }
    #[cfg(feature = "diagnostics")]
    let list_wrote = host.as_ref().is_some_and(|h| h.take_list_write());
    #[cfg(not(feature = "diagnostics"))]
    let list_wrote = false;
    if first {
        static NAMED: AtomicU64 = AtomicU64::new(0);
        if NAMED.fetch_add(1, Relaxed) < 64 {
            #[cfg(feature = "diagnostics")]
            let seen = seen(resource);
            #[cfg(not(feature = "diagnostics"))]
            let seen = "(its creation chain: diagnostics builds)";
            tracing::debug!(
                resource = ?resource,
                at = format_args!("{address:#x}"),
                shape = %crate::resource::shape(resource),
                condition = match (flagged, wrote) {
                    (true, true) => "its flags (target or unordered access) and a host copy or resolve into it",
                    (true, false) => "its flags (target or unordered access)",
                    _ => "a host copy or resolve into it (host_wrote)",
                },
                mode,
                host_copy = %host.as_ref().map_or_else(
                    || "none yet (its making fills it)".to_string(),
                    |h| format!("made, in host layouts {:?}", h.layouts())
                ),
                seen = %seen,
                "texture events: the first lock that writes a texture the host writes or wrote: its lock writes go into \
                 its host copy from now on"
            );
        }
    }
    if list_wrote {
        add(LOCK_GPU_WROTE, 1);
        static SAID: AtomicU64 = AtomicU64::new(0);
        if SAID.fetch_add(1, Relaxed) < 16 {
            tracing::warn!(
                resource = ?resource,
                shape = %crate::resource::shape(resource),
                host_wrote = wrote,
                mode,
                "texture events: a lock wrote a texture a list recorded in a write state since its last upload at a \
                 lock (or since its host copy was made): what a GPU writer left where the lock did not write is \
                 replaced by title memory's bytes"
            );
        }
    }
    let Some(host) = host else {
        add(LOCK_NO_HOST, 1);
        return;
    };
    let t = crate::resource::AtAddress { resource, placed: false, desc, host: Some(host) };
    feed(address, vec![t], Fill::Unmap, &LOCK_COUNTS, 0);
}

/// The host copy `host` of texture `resource`, whose contents come from the
/// title's events, was just made (`crate::resource` `hosted`, under its
/// lock): it is filled whole from the texture's memory, which holds what
/// its last event left there, ahead of the next submission's lists, and is
/// fed from then on. One the host wrote is left to the host.
pub(crate) fn object_made(resource: crate::object::This, host: &Arc<crate::resource::HostTexture>) {
    if crate::texture::host_wrote(resource as usize) {
        add(MADE_HOST_WROTE, 1);
        return;
    }
    let Some((memory, desc)) = crate::resource::texture_memory(resource) else { return };
    // Until an event of the title's has filled this memory, its making says
    // nothing of when the bytes are complete (seen in a run: streamed textures
    // made for placed views were filled at making and changed some 70 frames
    // later with no event): the copy holds zeros until the first event.
    let Some(from) = with_objects(|o| o.filled.get(&(memory as u64)).filter(|p| p.told).map(|p| p.from)) else {
        return;
    };
    let kind = crate::resource::creation(resource);
    add(OBJECT_MADE + kind.index(), 1);
    let t = crate::resource::AtAddress {
        resource,
        placed: kind == crate::resource::Creation::PlacedView,
        desc,
        host: Some(host.clone()),
    };
    feed(memory as u64, vec![t], Fill::Made, &MADE_COUNTS, from);
}

/// Where one class of event counts its uploads: textures uploaded, their
/// bytes, and textures not uploaded, each two (by kind: a texture placed
/// views show, the title's own object).
/// `host_wrote`: whether a texture the host wrote is uploaded too (a
/// lock's write, [`lock_written`]) rather than left to the host.
struct Counts {
    textures: usize,
    bytes: usize,
    left: usize,
    host_wrote: bool,
}

const VIDEO_COUNTS: Counts =
    Counts { textures: VIDEO_TEXTURES, bytes: VIDEO_BYTES, left: VIDEO_LEFT, host_wrote: false };
const UNMAP_COUNTS: Counts =
    Counts { textures: UNMAP_TEXTURES, bytes: UNMAP_BYTES, left: UNMAP_LEFT, host_wrote: false };
const MADE_COUNTS: Counts = Counts { textures: MADE_TEXTURES, bytes: MADE_BYTES, left: MADE_LEFT, host_wrote: false };
const LOCK_COUNTS: Counts = Counts { textures: LOCK_TEXTURES, bytes: LOCK_BYTES, left: LOCK_LEFT, host_wrote: true };

/// The texture memory at `address` (window B) goes up whole, read once,
/// into the host copy of every texture of `found` (textures the title fills
/// whose memory starts there, each detiled in its own layout), ahead of the
/// next submission's lists ([`take_objects`]):
/// at the event, never deferred. Each host copy uploaded is fed from then
/// on ([`serves`]). Not uploaded (counted by kind): a texture with
/// no host copy (its making fills it), one the host wrote (unless `counts`
/// takes those: a lock's write), one with no
/// console layout, a texture made for placed views that does not take its
/// contents from this memory's events. No event is skipped as a repeat.
/// With `from` above 0 only the levels from `from` of each slice go, and
/// only their runs of the memory are read ([`runs`]; a texture whose slices
/// are not the title's goes whole). The textures uploaded.
///
/// A texture of `found` with no host copy and slots waiting for one
/// (`crate::descriptor` `WAITING`) gets its copy here, once the statement is
/// recorded and with no lock of the objects' held: its making fills it from
/// the statement ([`object_made`]) and notes it made, so the next submission
/// makes those slots and then sends the fill, both ahead of its lists.
fn feed(address: u64, found: Vec<crate::resource::AtAddress>, fill: Fill, counts: &Counts, from: u32) -> usize {
    let mut unmade = Vec::new();
    let uploaded = feed_made(address, found, fill, counts, from, &mut unmade);
    for resource in unmade {
        if crate::resource::host_copy_stated(resource) {
            #[cfg(feature = "diagnostics")]
            crate::descriptor::MAKINGS[crate::descriptor::COPY_AT_STATEMENT].fetch_add(1, Relaxed);
        }
    }
    uploaded
}

/// [`feed`] of the textures that have a host copy; `unmade` takes those that
/// have none.
fn feed_made(
    address: u64,
    found: Vec<crate::resource::AtAddress>,
    fill: Fill,
    counts: &Counts,
    from: u32,
    unmade: &mut Vec<crate::object::This>,
) -> usize {
    let mut jobs = Vec::with_capacity(found.len());
    for t in found {
        let kind = usize::from(!t.placed);
        let Some(host) = t.host else {
            add(counts.left + kind, 1);
            unmade.push(t.resource);
            continue;
        };
        if !counts.host_wrote && crate::texture::host_wrote(t.resource as usize)
            || t.placed && !crate::resource::evented(t.resource)
        {
            add(counts.left + kind, 1);
            continue;
        }
        let key = t.resource as usize;
        let known = with_objects(|o| {
            o.fed.get(&key).filter(|f| std::ptr::eq(f.host.as_ptr(), Arc::as_ptr(&host))).map(|f| f.layout.clone())
        });
        let layout = known.or_else(|| {
            let layout = crate::resource::texture_layout(&t.desc)?.planes.first()?.layout.clone();
            if layout.desc.swizzle.xor() {
                return None;
            }
            with_objects(|o| {
                o.fed.insert(key, Fed { host: Arc::downgrade(&host), layout: layout.clone(), footprints: Vec::new() })
            });
            Some(layout)
        });
        let Some(layout) = layout else {
            add(counts.left + kind, 1);
            continue;
        };
        if from >= layout.desc.mips {
            add(counts.left + kind, 1);
            continue;
        }
        // The levels from `from` of each slice, where its slices are the
        // title's; else all of it.
        let (first, runs) = match runs(&layout, from) {
            Some(r) => (from, r),
            None => (0, vec![(0, layout.size)]),
        };
        let cached = with_objects(|o| {
            o.fed.get(&key).and_then(|f| f.footprints.iter().find(|(at, _)| *at == first).map(|(_, f)| f.clone()))
        });
        let footprints = cached.or_else(|| {
            // SAFETY: a live resource.
            let f = Arc::new(footprints(&unsafe { host.texture.GetDesc() }, first, 0)?);
            with_objects(|o| {
                if let Some(fed) = o.fed.get_mut(&key) {
                    fed.footprints.push((first, f.clone()));
                }
            });
            Some(f)
        });
        let Some(footprints) = footprints else {
            add(counts.left + kind, 1);
            continue;
        };
        jobs.push((t.resource, kind, host, layout, footprints, runs));
    }
    if jobs.is_empty() {
        stated(address, fill, from);
        return 0;
    }
    let size = jobs.iter().map(|(_, _, _, layout, _, _)| layout.size as usize).max().unwrap_or(0);
    let runs = union(jobs.iter().flat_map(|(.., runs)| runs.iter().copied()).collect());
    let mut hash = None;
    let mut fed = Vec::with_capacity(jobs.len());
    let ((), _missing) = with_runs(address, size, &runs, Reader::Object, |tiled| {
        if check_on() {
            hash = Some(hash_runs(tiled, &runs));
        }
        for (resource, kind, host, layout, f, _) in jobs {
            // A host copy fed already that misses an event keeps the last
            // one's contents: counted apart.
            let Some(cut) = upload_then(f.total, |_| true, |_, cut| cut) else {
                add(if host.fed() { EVENT_LOST } else { counts.left + kind }, 1);
                continue;
            };
            if !crate::texture::detile_into(
                &layout,
                &tiled[..layout.size as usize],
                cut.data,
                &f.parts,
            ) {
                add(NOT_DETILED, 1);
                if host.fed() {
                    add(EVENT_LOST, 1);
                }
                continue;
            }
            let copies = f
                .parts
                .iter()
                .zip(&f.subresources)
                .map(|(p, &sub)| {
                    let mut footprint = p.footprint;
                    footprint.Offset += cut.offset;
                    (sub, footprint)
                })
                .collect();
            add(counts.textures + kind, 1);
            add(counts.bytes + kind, f.total);
            // Queued before the host copy is said fed: a list that finds it
            // fed is submitted after this upload's drain.
            with_queue(|q| {
                let upload = ObjectUpload {
                    host: host.clone(),
                    buffer: cut.buffer,
                    copies,
                    arena: cut.arena,
                    pin: cut.pin,
                };
                q.objects.push(upload, &HAS_OBJECTS);
            });
            fed.push((resource, host));
        }
    });
    let uploaded = fed.len();
    if uploaded == 0 {
        stated(address, fill, from);
        return 0;
    }
    for (_resource, host) in fed {
        if !host.feed() {
            ANY_FED.store(true, Relaxed);
        }
        #[cfg(feature = "diagnostics")]
        {
            let frame = crate::frame::current();
            with_objects(|o| {
                if let Some(s) = o.seen.get_mut(&(_resource as usize)) {
                    s.fills += 1;
                    s.filled = frame;
                    s.missing = _missing;
                }
            });
        }
    }
    let frame = crate::frame::current();
    with_objects(|o| {
        let p = o.filled.entry(address).or_default();
        p.fill = fill;
        p.told |= !matches!(fill, Fill::Made);
        p.from = from;
        p.runs = runs;
        p.events += 1;
        p.size = size;
        p.hash = hash;
        p.frame = frame;
        p.checked = 0;
    });
    uploaded
}

/// Whether an event of the title's has said the memory of texture object
/// `resource` written ([`Filled`] `told`): a host copy made from here on is
/// filled from it ([`object_made`]).
pub(crate) fn object_told(resource: crate::object::This) -> bool {
    crate::resource::texture_memory(resource)
        .is_some_and(|(memory, _)| with_objects(|o| o.filled.get(&(memory as u64)).is_some_and(|p| p.told)))
}

/// An event of the title's (`fill`, from level `from`) said the memory at
/// `address` written and no texture there was uploaded (none has a host
/// copy yet, or none could take it). The statement stands whoever heard it:
/// a host copy made from here on is filled from this memory at its making
/// ([`object_made`]), as after an event that uploaded. A texture the title
/// makes, locks, fills and unlocks before its first use is such a one.
/// Nothing is read, so the check has no hash of this event.
fn stated(address: u64, fill: Fill, from: u32) {
    if matches!(fill, Fill::Made) {
        return;
    }
    let frame = crate::frame::current();
    with_objects(|o| {
        let p = o.filled.entry(address).or_default();
        p.fill = fill;
        p.told = true;
        p.from = from;
        p.runs.clear();
        p.events += 1;
        p.size = 0;
        p.hash = None;
        p.frame = frame;
        p.checked = 0;
    });
}

/// The video player wrote back the set `set` of `player`
/// (`tex_bink_writeback_frame_planes` 0x14532F140, at the end of
/// `tex_bink_decode_frame` after the decode was waited for): `planes` are
/// its present planes, (index in the set, pointer in window A). Each plane
/// is read whole at its window-B address, where the title created its
/// texture, and detiled into upload memory for every title texture there
/// that has a host copy (the title's own object, and the textures placed
/// views of its memory show); the copies go ahead of the next submission's
/// lists ([`take_objects`]). No event is skipped as a repeat.
pub fn video_written(windows: crate::streamed::Windows, player: usize, set: u32, planes: &[(u32, usize)]) {
    let _zone = larp_tracy::zone!("texture events: video planes written back");
    #[cfg(feature = "diagnostics")]
    let began = std::time::Instant::now();
    add(VIDEO_WRITEBACKS, 1);
    if with_objects(|o| o.last_set.insert(player, set)) == Some(set) {
        add(VIDEO_SAME_SET, 1);
    }
    for &(plane, at) in planes {
        let address = windows.bound(at) as u64;
        video_plane(address, at, plane, set);
    }
    #[cfg(feature = "diagnostics")]
    add(VIDEO_US, began.elapsed().as_micros() as u64);
}

/// One plane of [`video_written`], at window-B `address` (window-A `at`).
fn video_plane(address: u64, at: usize, plane: u32, set: u32) {
    let found = crate::resource::textures_at(address);
    if found.is_empty() {
        add(VIDEO_NO_TEXTURE, 1);
        static SAID: AtomicU64 = AtomicU64::new(0);
        if SAID.fetch_add(1, Relaxed) < 16 {
            tracing::warn!(
                window_b = format_args!("{address:#x}"),
                window_a = format_args!("{at:#x}"),
                plane,
                set,
                object_at_window_a = !crate::resource::textures_at(at as u64).is_empty(),
                "texture events: a video plane written back with no texture the title fills at its address"
            );
        }
        return;
    }
    if feed(address, found, Fill::Video { plane, set }, &VIDEO_COUNTS, 0) > 0 {
        add(VIDEO_PLANES, 1);
    }
}

/// Whether `resource`'s host copy gets its contents at the title's events
/// (it is fed: [`feed`]), asked at a use (`crate::texture::used`).
/// Counted, and with the check its memory is compared, once a frame, with
/// its hash at the address's last event.
#[cfg(feature = "diagnostics")]
pub(crate) fn serves(resource: crate::object::This) -> bool {
    if !ANY_FED.load(Relaxed) || !crate::resource::host_copy_made(resource).is_some_and(|h| h.fed()) {
        return false;
    }
    add(SERVED, 1);
    if check_on() {
        fed_check(resource);
    }
    true
}

/// Fed textures found changed after their event at a use, since the start:
/// video planes, other texture objects.
#[cfg(feature = "diagnostics")]
static CHANGED_ALL: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The check at a use of a fed texture: its memory now against its hash at
/// the address's last event, at most once a frame per address. A
/// difference is a write after the event with no event after it, as seen
/// by a list recorded now: counted once per change, the first 16 of each
/// kind named. A texture with a Map open is not looked at (counted): its
/// event, the Unmap, is still to come. Of textures other than video planes
/// at most `OBJECT_BYTES` are hashed a frame (the rest counted).
#[cfg(feature = "diagnostics")]
fn fed_check(resource: crate::object::This) {
    const OBJECT_BYTES: u64 = 64 << 20;
    static FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
    static SPENT: AtomicU64 = AtomicU64::new(0);
    let Some((memory, _)) = crate::resource::texture_memory(resource) else { return };
    let address = memory as u64;
    let frame = crate::frame::current();
    if FRAME.swap(frame, Relaxed) != frame {
        SPENT.store(0, Relaxed);
    }
    let Some((size, runs, hash, events, fill)) = with_objects(|o| {
        if o.open.get(&(resource as usize)).is_some_and(|e| e.recent(frame)) {
            add(CHECK_MAPPED, 1);
            return None;
        }
        let p = o.filled.get_mut(&address)?;
        if p.checked == frame {
            return None;
        }
        let video = matches!(p.fill, Fill::Video { .. });
        if !video && SPENT.load(Relaxed) + p.size as u64 > OBJECT_BYTES {
            add(CHECK_OVER, 1);
            return None;
        }
        p.checked = frame;
        let runs = if p.runs.is_empty() { vec![(0, p.size as u64)] } else { p.runs.clone() };
        Some((p.size, runs, p.hash?, p.events, p.fill))
    }) else {
        return;
    };
    let video = matches!(fill, Fill::Video { .. });
    if !video {
        SPENT.fetch_add(size as u64, Relaxed);
    }
    let began = std::time::Instant::now();
    let (now, _) = with_runs(address, size, &runs, Reader::Check, |b| hash_runs(b, &runs));
    add(CHECK_BYTES, runs.iter().map(|r| r.1).sum());
    add(if video { VIDEO_CHECKED } else { OBJECT_CHECKED }, 1);
    if now != hash {
        // Counted once per change: the hash now stands for the event's.
        let since = with_objects(|o| {
            let p = o.filled.get_mut(&address)?;
            (p.events == events).then(|| {
                p.hash = Some(now);
                frame.saturating_sub(p.frame)
            })
        });
        if let Some(since) = since {
            add(if video { VIDEO_CHANGED } else { OBJECT_CHANGED }, 1);
            CHANGED_ALL[usize::from(!video)].fetch_add(1, Relaxed);
            static SAID: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
            if SAID[usize::from(!video)].fetch_add(1, Relaxed) < 16 {
                match fill {
                    Fill::Video { plane, set } => tracing::warn!(
                        address = format_args!("{address:#x}"),
                        size,
                        plane,
                        set,
                        frames_since_event = since,
                        "texture events: a video plane changed after its event (its bytes at a use differ from those \
                         its last write-back uploaded, and no write-back came since)"
                    ),
                    _ => tracing::warn!(
                        address = format_args!("{address:#x}"),
                        size,
                        event = ?fill,
                        frames_since_event = since,
                        texture = %crate::resource::describe_at(address, Some(resource)),
                        "texture events: a texture object changed after its event (its bytes at a use differ from \
                         those its last event uploaded, and no event came since: a writer with no event)"
                    ),
                }
            }
        }
    }
    add(CHECK_US, began.elapsed().as_micros() as u64);
}

/// The uploads into title texture objects' host copies that wait (`Host::
/// object_send`, ahead of the submission's lists: their copy takes each
/// texture from the layouts the lists submitted so far left it in and
/// back), marking upload arenas submitted in `number`. With none waiting, as
/// for most submissions, the queue's lock is not taken.
pub(crate) fn take_objects(number: u64) -> Vec<TakenObjectUpload> {
    if !HAS_OBJECTS.waiting() {
        return Vec::new();
    }
    with_queue(|q| {
        let queued = q.objects.take(&HAS_OBJECTS);
        let mut out = Vec::with_capacity(queued.len());
        for u in queued {
            q.uploads.submitted(u.arena, number);
            out.push(TakenObjectUpload {
                host: u.host,
                buffer: u.buffer,
                copies: u.copies,
                own_buffer: u.arena.is_none(),
            });
            drop(u.pin);
        }
        out
    })
}

/// An upload a drain records.
pub(crate) struct Upload {
    pub(crate) hosted: Arc<Hosted>,
    /// The upload memory and the offset of its bytes, with the shape that
    /// lays them out; none: no copy.
    from: Option<(ID3D12Resource, u64, Arc<Shape>)>,
    own_buffer: bool,
}
// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for Upload {}

impl Upload {
    /// Returns the dedicated upload buffer when this upload bypassed the
    /// arena ring (`arena.is_none()`), to hold until its submission finishes.
    pub(crate) fn own_buffer(&self) -> Option<ID3D12Resource> {
        self.own_buffer
            .then(|| self.from.as_ref().map(|(buffer, _, _)| buffer.clone()))
            .flatten()
    }

    /// The upload buffer, and per subresource of the host texture the
    /// footprint of its bytes in it.
    pub(crate) fn copies(&self) -> Option<(&ID3D12Resource, Vec<(u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)>)> {
        let (buffer, offset, shape) = self.from.as_ref()?;
        let f = shape.footprints.get()?.as_ref()?;
        let copies = f
            .parts
            .iter()
            .zip(&f.subresources)
            .map(|(p, &sub)| {
                let mut footprint = p.footprint;
                footprint.Offset += offset;
                (sub, footprint)
            })
            .collect();
        Some((buffer, copies))
    }
}

/// What a submission puts ahead of its lists ([`take`]).
pub(crate) struct Drained {
    /// Slots showing that texture, whose memory the title released: made
    /// null, if they still show it, once the lists sent by then have
    /// finished ([`linger`]).
    pub(crate) unbind: Vec<(u64, Arc<Hosted>)>,
    pub(crate) uploads: Vec<Upload>,
    pub(crate) mirrors: Vec<u64>,
}

/// Takes from `mirrors` the slots whose own record (`written`, [`Registry`]'s)
/// views a texture placed at one of the sorted `addresses`.
fn take_written(written: &BTreeMap<u64, u64>, mirrors: &mut Vec<u64>, addresses: &[u64]) -> Vec<u64> {
    mirrors
        .extract_if(.., |handle| {
            written
                .get(handle)
                .and_then(|&key| crate::descriptor::placed_address(key as u32, (key >> 32) as u32))
                .is_some_and(|address| addresses.binary_search(&address).is_ok())
        })
        .collect()
}

/// What waits for the submission `number` about to start (`Host::texture_send`):
/// the uploads in event order, those that waited without bytes read and
/// detiled now, marking any upload arenas submitted in `number`.
pub(crate) fn take(number: u64) -> Option<Drained> {
    let _zone = larp_tracy::zone!("texture events: take for a submission");
    #[cfg(feature = "diagnostics")]
    {
        static FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
        let frame = crate::frame::current();
        if FRAME.swap(frame, Relaxed) != frame {
            settle(frame);
            check(frame);
            mips::frame();
        }
    }
    #[cfg(feature = "diagnostics")]
    let began = std::time::Instant::now();
    // Every upload that waits has its bytes before it leaves the queue,
    // where a release of its memory still finds it: the drain reads those
    // the texture workers have not reached, and waits for any they are in.
    // One whose host texture cannot be made yet is left for a later drain: to
    // wait for it here would hold the submission for as long as that takes.
    let Ready { pending, mut mirrors, unbind, mut later } = loop {
        for late in &with_queue(|q| q.unread(number)) {
            if read_late(late, true) {
                late.left_by.store(number, Release);
            }
        }
        match with_queue(|q| q.take_read(number)) {
            Taken::Unread => {}
            Taken::Nothing => return None,
            Taken::Drain(ready) => break ready,
        }
    };
    if !later.is_empty() {
        later.sort_unstable();
        later.dedup();
        // Their slots wait with them. Made now, a slot would read null with
        // nothing to make it again, or show the texture, should it be made in
        // this very moment, to lists sent ahead of its copy.
        let wait = with_registry(|r| take_written(&r.written, &mut mirrors, &later));
        with_queue(|q| q.mirrors.extend(wait));
    }
    add(DRAINS, 1);
    let mut uploads = Vec::with_capacity(pending.len());
    let mut used_arenas: Vec<(usize, Option<crate::staging::Pin>)> = Vec::new();
    #[cfg(feature = "diagnostics")]
    let now = crate::frame::current();
    for p in pending {
        let late = p.late;
        late.hosted.queued.fetch_sub(1, Relaxed);
        #[cfg(feature = "diagnostics")]
        waited(now.saturating_sub(p.frame), late.hosted.ready());
        let (from, own_buffer) = match std::mem::replace(&mut *late.state(), Bytes::Dropped) {
            Bytes::Read(
                Some(ReadUpload {
                    buffer,
                    offset,
                    arena,
                    pin,
                }),
                _,
            ) => {
                let own_buffer = arena.is_none();
                if let Some(idx) = arena {
                    used_arenas.push((idx, pin));
                }
                (Some((buffer, offset, late.shape.clone())), own_buffer)
            }
            _ => (None, false),
        };
        if let Some((_, _, shape)) = &from
            && let Some(Some(f)) = shape.footprints.get()
        {
            add(COPIES, f.parts.len() as u64);
        }
        uploads.push(Upload { hosted: late.hosted.clone(), from, own_buffer });
    }
    if !used_arenas.is_empty() {
        with_queue(|q| {
            for &(idx, _) in &used_arenas {
                q.uploads.submitted(Some(idx), number);
            }
        });
        drop(used_arenas);
    }
    #[cfg(feature = "diagnostics")]
    {
        let drain_ns = elapsed_ns(began);
        add(DRAIN_US, drain_ns / 1_000);
        record_drain_ns(drain_ns);
    }
    Some(Drained { unbind, uploads, mirrors })
}

/// The nanoseconds since `began`, for the drains' totals ([`DrainStats`]):
/// whole microseconds would count a sub-microsecond drain as nothing.
#[cfg(feature = "diagnostics")]
pub(crate) fn elapsed_ns(began: std::time::Instant) -> u64 {
    u64::try_from(began.elapsed().as_nanos()).unwrap_or(u64::MAX)
}

/// Adds `ns` nanoseconds of drain work ahead of a submission
/// (`Host::mips_send`, [`take`], `Host::texture_drain`) to the totals.
#[cfg(feature = "diagnostics")]
pub(crate) fn record_drain_ns(ns: u64) {
    DRAIN.drain_ns.fetch_add(ns, Relaxed);
}

/// Counts one submission that had drain work ahead of its lists
/// (`Host::mips_send`, [`take`] or both), in diagnostics builds.
#[cfg(feature = "diagnostics")]
pub(crate) fn record_drain_submission() {
    DRAIN.drains.fetch_add(1, Relaxed);
}

/// What the drains (`Host::mips_send`, [`take`], `Host::texture_drain`) did
/// ahead of submissions since the start: the thread that submits waits for
/// all of it. A reader keeps the totals it last printed and prints
/// [`DrainStats::since`] them. Drain totals are collected only in diagnostics builds
/// (`MADE_BY`); the submissions and their time only in diagnostics builds,
/// Non-diagnostics builds compile these counters and reports out.
#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct DrainStats {
    /// Submissions that had drain work ahead of them (diagnostics builds).
    pub(crate) drains: u64,
    /// Nanoseconds in `mips_send`, [`take`] (with the uploads it read and
    /// detiled itself) and `texture_drain` (diagnostics builds).
    pub(crate) drain_ns: u64,
    /// Host textures a texture-event drain ([`take`], `texture_drain`) was
    /// the first to need, and so made ([`Maker::Drain`]).
    pub(crate) made: u64,
    /// Host textures the mip handles' copies were the first to need
    /// ([`Maker::Handles`]): those not made ahead.
    pub(crate) made_handles: u64,
    /// Host textures the mip handles' worker pool made ahead of the drain that
    /// sends their copies ([`Maker::Ahead`]).
    pub(crate) made_ahead: u64,
    /// Textures left to the drain because the ahead pool's queue had no place
    /// for them (`crate::mips::ahead_no_place`), and because the host had
    /// no memory for the make ahead.
    pub(crate) ahead_no_place: u64,
    pub(crate) ahead_no_memory: u64,
}

#[cfg(feature = "diagnostics")]
impl DrainStats {
    /// What was done after `earlier`, a snapshot of the same totals: a
    /// total read lower than the snapshot (none goes down) counts as 0.
    pub(crate) fn since(self, earlier: DrainStats) -> DrainStats {
        DrainStats {
            drains: self.drains.saturating_sub(earlier.drains),
            drain_ns: self.drain_ns.saturating_sub(earlier.drain_ns),
            made: self.made.saturating_sub(earlier.made),
            made_handles: self.made_handles.saturating_sub(earlier.made_handles),
            made_ahead: self.made_ahead.saturating_sub(earlier.made_ahead),
            ahead_no_place: self.ahead_no_place.saturating_sub(earlier.ahead_no_place),
            ahead_no_memory: self.ahead_no_memory.saturating_sub(earlier.ahead_no_memory),
        }
    }
}

/// [`DrainStats`]' counts, on a cache line of their own: written by the
/// thread that submits, once a drain, in diagnostics builds.
#[repr(align(64))]
#[cfg(feature = "diagnostics")]
struct DrainCounts {
    drains: AtomicU64,
    drain_ns: AtomicU64,
}

#[cfg(feature = "diagnostics")]
static DRAIN: DrainCounts = DrainCounts { drains: AtomicU64::new(0), drain_ns: AtomicU64::new(0) };

/// The drains' totals since the start ([`DrainStats`]).
#[cfg(feature = "diagnostics")]
pub(crate) fn drain_totals() -> DrainStats {
    DrainStats {
        drains: DRAIN.drains.load(Relaxed),
        drain_ns: DRAIN.drain_ns.load(Relaxed),
        made: MADE_BY[Maker::Drain as usize].load(Relaxed),
        made_handles: MADE_BY[Maker::Handles as usize].load(Relaxed),
        made_ahead: MADE_BY[Maker::Ahead as usize].load(Relaxed),
        ahead_no_place: crate::mips::ahead_no_place(),
        ahead_no_memory: AHEAD_FAILED.load(Relaxed),
    }
}

/// The host state of the registry's textures after a drain.
pub(crate) fn shader_read() -> D3D12_RESOURCE_STATES {
    SHADER_READ
}

/// Diagnostics builds check: the bytes of every entry are hashed at its
/// upload and again, round robin, at the first drain of each frame.
const fn check_on() -> bool {
    cfg!(feature = "diagnostics")
}

/// The check's part of a frame: up to `CHECK_BYTES_A_FRAME` of entries'
/// bytes hashed again, each compared with its hash at its upload. A change
/// is followed ([`follow`]): a later event at the entry's address settles
/// it (a creation view written before its bytes, which the swap-in's view
/// supersedes); one with none is a class with no event.
#[cfg(feature = "diagnostics")]
fn check(frame: u64) {
    let _zone = larp_tracy::zone!("texture events: check");
    const CHECK_BYTES_A_FRAME: usize = 64 << 20;
    if !check_on() {
        return;
    }
    let batch: Vec<(u64, Arc<Shape>, blake3::Hash, u64)> = with_registry(|r| {
        let mut batch = Vec::new();
        let mut sum = 0;
        let cursor = r.cursor;
        let mut last = None;
        for (&a, e) in r.entries.range(cursor..).chain(r.entries.range(..cursor)) {
            if sum >= CHECK_BYTES_A_FRAME {
                break;
            }
            last = Some(a);
            if let Some(hash) = e.hash {
                sum += e.shape.size;
                batch.push((a, e.shape.clone(), hash, e.serial));
            }
        }
        r.cursor = last.map_or(0, |a| a + 1);
        batch
    });
    let began = std::time::Instant::now();
    for (address, shape, hash, serial) in batch {
        let (now, _) = with_runs(address, shape.size, &shape.runs, Reader::Check, |b| hash_runs(b, &shape.runs));
        add(CHECK_BYTES, shape.runs.iter().map(|r| r.1).sum());
        if now == hash {
            continue;
        }
        with_registry(|r| {
            if let Some(e) = r.entries.get_mut(&address)
                && e.serial == serial
            {
                e.hash = Some(now);
                let seen = format!("changed {} frames after its event", frame.saturating_sub(e.frame));
                follow(CHANGED, (address, serial), None, frame, seen);
            }
        });
    }
    add(CHECK_US, began.elapsed().as_micros() as u64);
}

/// What an entry is doubted for: its bytes changed after its event (the
/// check), an event named memory it holds, a write of ours landed in it,
/// the levels it shows were not all there at its read.
#[cfg(feature = "diagnostics")]
const CHANGED: usize = 0;
#[cfg(feature = "diagnostics")]
const OVERLAP: usize = 1;
#[cfg(feature = "diagnostics")]
const OWN_WRITE: usize = 2;
#[cfg(feature = "diagnostics")]
const NOT_THERE: usize = 3;
#[cfg(feature = "diagnostics")]
const DOUBTS: usize = 4;

/// Frames a doubt is followed before it is said to stand: no later event
/// came at the entry's address (or, for an overlap, at either entry's).
#[cfg(feature = "diagnostics")]
const WAIT: u64 = 120;

/// A doubt about an entry (address, the number of its event), and for an
/// overlap the other entry; the frame it was found in and what was seen.
#[cfg(feature = "diagnostics")]
struct Doubt {
    kind: usize,
    entry: (u64, u64),
    other: Option<(u64, u64)>,
    found: u64,
    seen: String,
}

#[cfg(feature = "diagnostics")]
#[derive(Default)]
struct Doubts {
    open: Vec<Doubt>,
    /// The open ones and those found standing: a doubt is followed once.
    known: std::collections::HashSet<(usize, (u64, u64), Option<(u64, u64)>)>,
}

#[cfg(feature = "diagnostics")]
static DOUBTED: Mutex<Option<Doubts>> = Mutex::new(None);

/// Since the start, per kind of doubt: found, settled by a later event at
/// the address, settled by the entry leaving (a release), standing after
/// [`WAIT`] frames, not followed (over the bound); the most frames a
/// settled one took.
#[cfg(feature = "diagnostics")]
static FOLLOWED: [[AtomicU64; 7]; DOUBTS] = [const { [const { AtomicU64::new(0) }; 7] }; DOUBTS];
#[cfg(feature = "diagnostics")]
const FOUND: usize = 0;
#[cfg(feature = "diagnostics")]
const SUPERSEDED: usize = 1;
#[cfg(feature = "diagnostics")]
const LEFT: usize = 2;
#[cfg(feature = "diagnostics")]
const STANDING: usize = 3;
#[cfg(feature = "diagnostics")]
const UNFOLLOWED: usize = 4;
#[cfg(feature = "diagnostics")]
const LONGEST: usize = 5;
/// The frames the settled ones took, summed.
#[cfg(feature = "diagnostics")]
const TOOK: usize = 6;

/// Doubts followed at once, at most.
#[cfg(feature = "diagnostics")]
const OPEN_BOUND: usize = 1 << 16;

/// Follows a doubt about `entry` (and `other`) found in `frame`. Called
/// with the registry's lock held.
#[cfg(feature = "diagnostics")]
fn follow(kind: usize, entry: (u64, u64), other: Option<(u64, u64)>, found: u64, seen: String) {
    let mut d = DOUBTED.lock().unwrap_or_else(|e| e.into_inner());
    let d = d.get_or_insert_with(Doubts::default);
    if !d.known.insert((kind, entry, other)) {
        return;
    }
    FOLLOWED[kind][FOUND].fetch_add(1, Relaxed);
    if d.open.len() >= OPEN_BOUND {
        d.known.remove(&(kind, entry, other));
        FOLLOWED[kind][UNFOLLOWED].fetch_add(1, Relaxed);
        return;
    }
    d.open.push(Doubt { kind, entry, other, found, seen });
}

/// How an entry stands against a doubt about its event `serial`: still
/// that event's (`None`), or settled: by a later event at its address
/// (true), by leaving the registry (false).
#[cfg(feature = "diagnostics")]
fn settled(r: &Registry, (address, serial): (u64, u64)) -> Option<bool> {
    match r.entries.get(&address) {
        Some(e) if e.serial == serial => None,
        Some(_) => Some(true),
        None => Some(false),
    }
}

/// An entry as a log line says it.
#[cfg(feature = "diagnostics")]
fn described(r: &Registry, address: u64, frame: u64) -> String {
    const KINDS: [&str; 4] = ["new address", "same address other levels", "same address another texture", "same texture again"];
    match r.entries.get(&address) {
        Some(e) => format!(
            "{address:#x}+{:#x} (read {:#x}) first level {} of {}, by a {} event {} frames ago (the title's return \
             chain {}), description {:x?}",
            e.shape.len,
            e.shape.size,
            e.first,
            e.shape.layout.desc.mips,
            KINDS[e.kind],
            frame.saturating_sub(e.frame),
            crate::writers::chain_text(&e.chain),
            e.key,
        ),
        None => format!("{address:#x} (no entry)"),
    }
}

/// Settles the doubts a later event or a release answered, and says the
/// first that stood for [`WAIT`] frames.
#[cfg(feature = "diagnostics")]
fn settle(frame: u64) {
    let _zone = larp_tracy::zone!("texture events: settle");
    const SAID_BOUND: u64 = 32;
    static SAID: [AtomicU64; DOUBTS] = [const { AtomicU64::new(0) }; DOUBTS];
    let open = {
        let mut d = DOUBTED.lock().unwrap_or_else(|e| e.into_inner());
        match d.as_mut() {
            Some(d) if !d.open.is_empty() => std::mem::take(&mut d.open),
            _ => return,
        }
    };
    with_registry(|r| {
        let mut kept = Vec::with_capacity(open.len());
        let mut done = Vec::new();
        for doubt in open {
            let answer = match doubt.other {
                // An overlap stands while both entries are there and their
                // ranges meet, whatever events came at their addresses (the
                // same view written again leaves it as it was).
                Some(other) if doubt.kind == OVERLAP => {
                    let range = |a: u64| r.entries.get(&a).map(|e| (a, a + e.shape.len.max(1)));
                    match (range(doubt.entry.0), range(other.0)) {
                        (Some(a), Some(b)) => (a.1 <= b.0 || b.1 <= a.0).then_some(true),
                        _ => Some(false),
                    }
                }
                _ => settled(r, doubt.entry),
            };
            let took = frame.saturating_sub(doubt.found);
            let count = &FOLLOWED[doubt.kind];
            match answer {
                Some(superseded) => {
                    count[if superseded { SUPERSEDED } else { LEFT }].fetch_add(1, Relaxed);
                    count[LONGEST].fetch_max(took, Relaxed);
                    count[TOOK].fetch_add(took, Relaxed);
                    done.push((doubt.kind, doubt.entry, doubt.other));
                }
                None if took >= WAIT => {
                    count[STANDING].fetch_add(1, Relaxed);
                    if SAID[doubt.kind].fetch_add(1, Relaxed) < SAID_BOUND {
                        let what = [
                            "an entry's bytes changed after its event and no later event came at its address (a class \
                             with no event)",
                            "an event named memory an entry of another start holds and neither has had a later event \
                             or left (a release with no event, or shown ranges that overlap)",
                            "a write of ours landed in an entry's range and it has had no later event (a level shown \
                             before its bytes, or a release with no event)",
                            "the levels an entry shows were not all there at its read and it has had no later event \
                             or release (zeros shown where the bytes were missing)",
                        ][doubt.kind];
                        tracing::warn!(
                            entry = %described(r, doubt.entry.0, frame),
                            other = %doubt.other.map_or(String::new(), |(a, _)| described(r, a, frame)),
                            seen = %doubt.seen,
                            frames_since_found = took,
                            "texture events: {what}, {WAIT} frames on"
                        );
                    }
                }
                None => kept.push(doubt),
            }
        }
        let mut d = DOUBTED.lock().unwrap_or_else(|e| e.into_inner());
        let d = d.get_or_insert_with(Doubts::default);
        for key in done {
            d.known.remove(&key);
        }
        // (Found during the settling: after the ones kept.)
        kept.append(&mut d.open);
        d.open = kept;
    });
}

// Per-frame counts (diagnostics builds).
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
mod at {
    /// Four, by [`super::NEW`] and the others.
    pub(super) const EVENTS: usize = 0;
    pub(super) const LEFT_HOST_WRITTEN: usize = 4;
    pub(super) const LEFT_CREATED: usize = 5;
    pub(super) const NO_LAYOUT: usize = 6;
    pub(super) const REFUSED: usize = 7;
    pub(super) const BYTES_AT_EVENT: usize = 8;
    pub(super) const BYTES_AT_DRAIN: usize = 9;
    pub(super) const DEFERRED: usize = 10;
    /// Reads of an entry (at its event or the drain) with bytes of its
    /// shown levels not there, and those bytes.
    pub(super) const MISSING_READS: usize = 11;
    pub(super) const NOT_DETILED: usize = 12;
    pub(super) const DRAINS: usize = 13;
    pub(super) const COPIES: usize = 14;
    pub(super) const NO_TEXTURE_OTHER: usize = 15;
    pub(super) const NO_TEXTURE_NONE: usize = 16;
    pub(super) const CLAMPED: usize = 17;
    pub(super) const OVERLAPS: usize = 18;
    pub(super) const OWN_WRITES: usize = 19;
    pub(super) const RELEASES: usize = 20;
    pub(super) const UNMAPS: usize = 21;
    pub(super) const REMOVED: usize = 22;
    pub(super) const OVERLAP_LEFT: usize = 23;
    pub(super) const DROPPED: usize = 24;
    pub(super) const NULLED: usize = 25;
    pub(super) const CHECK_BYTES: usize = 26;
    pub(super) const EVENT_US: usize = 27;
    pub(super) const DRAIN_US: usize = 28;
    pub(super) const CHECK_US: usize = 29;
    pub(super) const NO_MEMORY: usize = 30;
    /// Records of a mip handle with no texture yet (made null); releases of
    /// mip handles.
    pub(super) const CREATION_NULL: usize = 34;
    pub(super) const HANDLE_RELEASES: usize = 35;
    pub(super) const VIDEO_WRITEBACKS: usize = 39;
    pub(super) const VIDEO_SAME_SET: usize = 40;
    pub(super) const VIDEO_PLANES: usize = 41;
    /// Two each: textures placed views show, the title's own objects.
    pub(super) const VIDEO_TEXTURES: usize = 42;
    pub(super) const VIDEO_BYTES: usize = 44;
    pub(super) const VIDEO_LEFT: usize = 46;
    pub(super) const VIDEO_NO_TEXTURE: usize = 48;
    pub(super) const VIDEO_SKIP_NO_TEXTURES: usize = 49;
    pub(super) const VIDEO_SKIP_NOT_PLAYING: usize = 50;
    pub(super) const VIDEO_SKIP_SET: usize = 51;
    /// Uses of any fed host copy.
    pub(super) const SERVED: usize = 52;
    pub(super) const VIDEO_US: usize = 53;
    pub(super) const VIDEO_CHECKED: usize = 54;
    pub(super) const VIDEO_CHANGED: usize = 55;
    /// Four each, by `crate::resource::Creation`: texture objects the title
    /// fills created, host copies made with an upload.
    pub(super) const OBJECT_CREATED: usize = 56;
    pub(super) const OBJECT_MADE: usize = 60;
    /// Two each, as the video ones.
    pub(super) const MADE_TEXTURES: usize = 64;
    pub(super) const MADE_BYTES: usize = 66;
    pub(super) const MADE_LEFT: usize = 68;
    pub(super) const MADE_HOST_WROTE: usize = 70;
    pub(super) const UNMAPS_SEEN: usize = 71;
    pub(super) const UNMAP_READ: usize = 72;
    /// Two: of title-filled textures, of textures the host writes or wrote.
    pub(super) const UNMAP_NO_MODE: usize = 73;
    pub(super) const UNMAP_NOT_LAST: usize = 75;
    pub(super) const UNMAP_HOST: usize = 76;
    pub(super) const UNMAP_NOT_EVENTED: usize = 77;
    pub(super) const UNMAPS_WRITTEN: usize = 78;
    pub(super) const UNMAP_NO_HOST: usize = 79;
    /// Two each, as the video ones.
    pub(super) const UNMAP_TEXTURES: usize = 80;
    pub(super) const UNMAP_BYTES: usize = 82;
    pub(super) const UNMAP_LEFT: usize = 84;
    pub(super) const OBJECT_CHECKED: usize = 86;
    pub(super) const OBJECT_CHANGED: usize = 87;
    pub(super) const CHECK_MAPPED: usize = 88;
    pub(super) const CHECK_OVER: usize = 89;
    pub(super) const UNMAP_KEPT_OPEN: usize = 90;
    /// Events a fed host copy missed (no upload memory, not detiled).
    pub(super) const EVENT_LOST: usize = 91;
    /// Mip handles' textures (`super::handle_shows`): exchanged while no
    /// drain had sent them, so waiting behind the handle's entry; made the
    /// entry by the drain that sent them (`super::handle_sent`); passed
    /// over, never the entry (a later one made it first); makings judged on
    /// the entry's texture while one waited.
    pub(super) const HANDLE_WAITED: usize = 92;
    pub(super) const HANDLE_SENT: usize = 93;
    pub(super) const HANDLE_PASSED: usize = 94;
    pub(super) const HANDLE_MADE_WAITING: usize = 95;
    /// Makings of a volume's view judged the same texture at another
    /// residency (`super::same_texture`, `super::same_but_place`).
    pub(super) const VOLUME_SAME: usize = 96;
    /// Two each, as the video ones (of them only the title's objects): a
    /// lock's write of a texture the host writes or wrote, uploaded into its
    /// own host copy ([`super::lock_written`]).
    pub(super) const LOCK_TEXTURES: usize = 107;
    pub(super) const LOCK_BYTES: usize = 109;
    pub(super) const LOCK_LEFT: usize = 111;
    /// Of those Unmaps: with no host copy yet (its making fills it); of a
    /// depth or multisampled texture (left out); of a texture the host
    /// wrote by a copy or resolve; of a texture a GPU writer also wrote.
    pub(super) const LOCK_NO_HOST: usize = 113;
    pub(super) const LOCK_EXCLUDED: usize = 114;
    pub(super) const LOCK_OF_HOST_WROTE: usize = 115;
    pub(super) const LOCK_GPU_WROTE: usize = 116;
    /// Six each, by what the slot showed (`super::SHOWED_SAME` and the
    /// others): host slots made from a record of the registry (once each);
    /// writes (makings, and holds begun) that came while a list that may run
    /// before the new texture's copy was unfinished; of the same, those that
    /// came with the copy not sent and nothing running on the card.
    pub(super) const SLOT_MADE: usize = 117;
    pub(super) const EXPOSED: usize = 123;
    pub(super) const IDLE: usize = 129;
    /// Holds: renewed for a later texture; flips; their submissions and
    /// frames held, summed; six ways given up (`super::GAVE_UP_NOTHING`
    /// and the others); binds that found their slot held (the old texture
    /// shown, the record naming the new); microseconds of the drain's
    /// makings of due slots.
    pub(super) const HELD_NEWER: usize = 135;
    pub(super) const FLIPS: usize = 136;
    pub(super) const HELD_SUBMISSIONS: usize = 137;
    pub(super) const HELD_FRAMES: usize = 138;
    pub(super) const GIVEN_UP: usize = 139;
    pub(super) const HELD_BINDS: usize = 145;
    pub(super) const FLIP_US: usize = 146;
    /// Slots showing a texture whose memory the title released
    /// (`super::linger`): kept on it at the drain; made from a record with
    /// a texture while they showed it, at once and (the next) held on it;
    /// left on it by a record with no texture yet.
    pub(super) const LINGER_BEGUN: usize = 155;
    pub(super) const LINGER_MADE: usize = 156;
    pub(super) const LINGER_KEPT: usize = 158;
    /// Four, by `super::Reader`: pieces of title memory [`super::with_runs`]
    /// found not all there.
    pub(super) const UNREADABLE: usize = 147;
    pub(super) const MISSING_BYTES: usize = 151;
    /// Reads of an upload's bytes thrown away: their memory was released
    /// while they were read.
    pub(super) const READ_RELEASED: usize = 152;
    /// Microseconds the texture workers, and the drains, read and detiled.
    pub(super) const LATE_US: usize = 153;
    pub(super) const DRAIN_READ_US: usize = 154;
    /// Slots the title freed (`super::slot_freed`) while they showed a
    /// texture of the registry or a released one; of slots freed, those
    /// held then.
    pub(super) const FREED_SHOWING: usize = 159;
    pub(super) const FREED_HELD: usize = 160;
    /// Freed slots held on what they showed (`super::freed_held`): holds
    /// begun; freed again while held (must be 0); ended with the slot made
    /// from its record (null) as `crate::slotfree` gave it back, and their
    /// submissions and frames from the free, summed; ended by a view
    /// written there while the pool did not have the slot (must be 0);
    /// binds that found their slot so held.
    pub(super) const FREED_BEGUN: usize = 161;
    pub(super) const FREED_RENEWED: usize = 162;
    pub(super) const FREED_ENDED: usize = 163;
    pub(super) const FREED_SUBMISSIONS: usize = 164;
    pub(super) const FREED_FRAMES: usize = 165;
    pub(super) const FREED_WRITTEN: usize = 166;
    pub(super) const FREED_BINDS: usize = 168;
    /// Of the slots made null at the end of a linger, those whose record
    /// names a mip handle the registry has a texture for (`super::nulled_naming`).
    pub(super) const NULLED_NAMING: usize = 169;
    pub(super) const COUNTS: usize = 170;
}
use at::*;

static FRAME: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];

#[inline]
fn add(i: usize, n: u64) {
    #[cfg(feature = "diagnostics")]
    FRAME[i].fetch_add(n, Relaxed);
    #[cfg(not(feature = "diagnostics"))]
    let _ = (i, n, &FRAME);
}

/// A slot showing a released texture was made null (`Host::texture_send`).
pub(crate) fn nulled() {
    add(NULLED, 1);
}

/// Diagnostics: a slot showing a released texture is made null at the end
/// of its linger, its record naming `view` (`crate::descriptor::host`
/// `HostHeap::unmake_shown`); counted if that is a view of a mip handle the
/// registry has a texture of its description for. Must be none: a making
/// notes the slot under the handle's texture as it judges it ([`hold`]), so
/// the slot lingers only after the handle's release, and a released
/// handle's index comes back under another generation (`crate::mips`).
#[cfg(feature = "diagnostics")]
pub(crate) fn nulled_naming(view: Option<&View>) {
    if let Some(view) = view
        && let View::Placed(false, _, desc) = view
        && crate::mips::is_handle(address(desc))
        && peek_ready(view).is_some()
    {
        add(NULLED_NAMING, 1);
    }
}

/// The frame lines.
#[cfg(feature = "diagnostics")]
pub(crate) fn report(frames: f64) {
    mips::report(frames);
    waits_report(frames);
    crate::texlevels::report(frames);
    let c: [u64; COUNTS] = std::array::from_fn(|i| FRAME[i].swap(0, Relaxed));
    let per = |i: usize| c[i] as f64 / frames;
    let mb = |i: usize| c[i] as f64 / 1e6 / frames;
    let (entries, slots) = with_registry(|r| (r.entries.len(), r.by_handle.len()));
    let (waiting, mb_waiting) = with_queue(|q| (q.pending.len(), q.bytes as f64 / 1e6));
    tracing::debug!(
        "  texture events per frame, placed views: new address {:.1}, same address other \
         levels {:.1}, same address another texture {:.1}, same texture again {:.1}; read and detiled {:.2} MB by the \
         texture thread in {:.2} ms, {:.2} MB by a drain in {:.2} ms ({:.1} uploads a drain reached first or over \
         the upload bound), {:.2} reads thrown away (their memory released meanwhile); {:.2} ms in events; left to \
         the texture object at their address: {:.1} of a texture the host writes, {:.1} of a resource object's memory; no \
         console layout {:.2}, host texture refused {:.2}, not detiled {:.2}; reads of pieces not all there: an entry's \
         by the texture thread {:.2}, by a drain {:.2}, a texture object's host copy's {:.2}, the check's {:.2}; entries read \
         with bytes of their shown levels not there {:.2}, {:.3} MB of them (zeros shown until a later event: \
         followed, the line \"texture events followed\"); views of no \
         memory (address 0: a mip slot's texture before its first levels), no entry, their slots null {:.2}",
        per(EVENTS + NEW),
        per(EVENTS + LEVELS),
        per(EVENTS + OTHER),
        per(EVENTS + AGAIN),
        mb(BYTES_AT_EVENT),
        c[LATE_US] as f64 / 1e3 / frames,
        mb(BYTES_AT_DRAIN),
        c[DRAIN_READ_US] as f64 / 1e3 / frames,
        per(DEFERRED),
        per(READ_RELEASED),
        c[EVENT_US] as f64 / 1e3 / frames,
        per(LEFT_HOST_WRITTEN),
        per(LEFT_CREATED),
        per(NO_LAYOUT),
        per(REFUSED),
        per(NOT_DETILED),
        per(UNREADABLE),
        per(UNREADABLE + 1),
        per(UNREADABLE + 2),
        per(UNREADABLE + 3),
        per(MISSING_READS),
        mb(MISSING_BYTES),
        per(NO_MEMORY),
    );
    tracing::debug!(
        "  texture events per frame: drains {:.2} ({:.1} subresource copies, {:.2} ms); records made with no host \
         texture: another description {:.1}, no entry {:.1} (expected 0 in a settled frame), a mip handle with no \
         texture yet (its creation view) {:.1} (null by design, not counted with them); views of another first level, clamped to the levels held \
         {:.1}; events naming memory an entry of another start holds {:.2}, writes of ours into an entry's range \
         {:.2} (each followed: the line \"texture events followed\")",
        per(DRAINS),
        per(COPIES),
        c[DRAIN_US] as f64 / 1e3 / frames,
        per(NO_TEXTURE_OTHER),
        per(NO_TEXTURE_NONE),
        per(CREATION_NULL),
        per(CLAMPED),
        per(OVERLAPS),
        per(OWN_WRITES),
    );
    let by = |at: usize, n: usize| (0..n).map(|i| format!("{:.1}", per(at + i))).collect::<Vec<_>>().join("/");
    let flips = c[FLIPS].max(1) as f64;
    let most = HELD_MOST.each_ref().map(|n| n.swap(0, Relaxed));
    tracing::debug!(
        "  texture events per frame, host slots made from a record of the registry (by what the slot showed: the \
         same texture/nothing/a texture, the record copied into the slot/another texture/the same texture in place, \
         at other levels or the same (dropped and loaded again)/at another address, at other levels or the same (a \
         fresh range's swap-in)): {}; of them and of the holds begun, written while a list that may run \
         before the new texture's copy was unfinished (the copy not sent, or sent behind a submission not finished: \
         a list could read the texture unfilled; the exposure without holds; the last two are held): {}; written \
         with the copy not sent and nothing running on the card (no list could read it early; the last two held all \
         the same): {}; holds begun again for a later texture {:.2}; \
         flips {:.1}, held for {:.1} submissions (the most {}) and {:.2} frames (the most {}) on average; binds that \
         found their slot held (the old texture shown, the record naming the new) {:.1}; given up: the slot made \
         null (its old texture released; made from its record then) {:.2}, its record copied or of another texture \
         now {:.2}, of a view not the registry's {:.2}, the texture left the registry {:.2}, its record written back \
         to the view shown {:.2}, nothing made at the drain {:.2} (expected 0); held now {}; {:.3} ms of the drain's \
         makings of due slots",
        by(SLOT_MADE, SHOWED),
        by(EXPOSED, SHOWED),
        by(IDLE, SHOWED),
        per(HELD_NEWER),
        per(FLIPS),
        c[HELD_SUBMISSIONS] as f64 / flips,
        most[0],
        c[HELD_FRAMES] as f64 / flips,
        most[1],
        per(HELD_BINDS),
        per(GIVEN_UP + GAVE_UP_NOTHING),
        per(GIVEN_UP + GAVE_UP_OTHER),
        per(GIVEN_UP + GAVE_UP_OTHER_VIEW),
        per(GIVEN_UP + GAVE_UP_NO_TEXTURE),
        per(GIVEN_UP + GAVE_UP_REVERTED),
        per(GIVEN_UP + GAVE_UP_NOT_MADE),
        HOLDING.load(Relaxed),
        c[FLIP_US] as f64 / 1e3 / frames,
    );
    let handles_waiting = with_registry(|r| r.waiting.values().map(Vec::len).sum::<usize>());
    tracing::debug!(
        "  texture events per frame, mip handles' textures exchanged before any drain sent them (waiting behind the \
         handle's entry, which makings show until the drain that sends them) {:.2}: made the entry by that drain \
         {:.2}, passed over for a later one {:.2}; makings judged on the entry while one waited {:.2}; waiting now \
         {handles_waiting}; makings of a volume's view judged the same texture at another residency {:.2}",
        per(HANDLE_WAITED),
        per(HANDLE_SENT),
        per(HANDLE_PASSED),
        per(HANDLE_MADE_WAITING),
        per(VOLUME_SAME),
    );
    tracing::debug!(
        "  texture events per frame, slots showing a texture whose memory the title released (the console's slot \
         names it until the title writes the slot): kept on it at the drain {:.2}; made from a record with a texture \
         while they showed it: at once (another texture) {:.2}, held on it until the new copy runs first (the same \
         texture) {:.2}; left on it by a record with no texture yet {:.2}; made null once the lists sent by then \
         had finished and two frames gone by {:.2}, of them with a record naming a mip handle the registry has a \
         texture for {:.2} (expected 0); showing one now {}",
        per(LINGER_BEGUN),
        per(LINGER_MADE),
        per(LINGER_MADE + 1),
        per(LINGER_KEPT),
        per(NULLED),
        per(NULLED_NAMING),
        LINGERING.load(Relaxed),
    );
    let ended = c[FREED_ENDED].max(1) as f64;
    let freed_most = FREED_MOST.each_ref().map(|n| n.swap(0, Relaxed));
    let freed_held_now = freed().len();
    tracing::debug!(
        "  texture events per frame, view slots the title freed while they showed a texture of the registry or a \
         released one (shown nothing of it from there on: the next record there is another view's) {:.2}; slots \
         freed while held on their old texture for a record (among the holds given up for a view not the \
         registry's) {:.2}; freed slots kept on what they showed until the title's pool has them back: begun \
         {:.2}, freed again while held {:.2} (expected 0), ended made null as the slot went back to the pool {:.2}, \
         held for {:.1} submissions (the most {}) and {:.2} frames (the most {}) on average; ended by a view \
         written there while held {:.2} (expected 0); binds that found their slot so held (the old texture shown) \
         {:.2}; held now {freed_held_now}",
        per(FREED_SHOWING),
        per(FREED_HELD),
        per(FREED_BEGUN),
        per(FREED_RENEWED),
        per(FREED_ENDED),
        c[FREED_SUBMISSIONS] as f64 / ended,
        freed_most[0],
        c[FREED_FRAMES] as f64 / ended,
        freed_most[1],
        per(FREED_WRITTEN),
        per(FREED_BINDS),
    );
    let kinds = |a: &[AtomicU64]| a.iter().map(|n| n.load(Relaxed).to_string()).collect::<Vec<_>>().join("/");
    let by_size = ALIVE_BY
        .iter()
        .map(|by| format!("{} ({:.0} MB)", by[0].load(Relaxed), by[1].load(Relaxed) as f64 / 1e6))
        .collect::<Vec<_>>()
        .join(", ");
    tracing::debug!(
        "  texture events per frame, releases: chunk releases {:.1}, pager unmaps {:.1}, mip handles released {:.1}; \
         entries removed by all {:.2}, entries meeting a released range from before it left {:.2}, queued uploads \
         dropped {:.2}, slots made null {:.2}; now {entries} entries (mip handles' among them), {slots} slots \
         showing entries, {} host textures alive ({:.1} MB; by what each takes of its heap, up to 16/32/64/128/256 \
         KiB/1/4 MiB/more: {by_size}), {waiting} uploads waiting ({mb_waiting:.1} MB); since \
         the start host textures made by new address/other levels/another texture/a mip handle {}, retired {}; made \
         by who needed them \
         first, the texture thread/a drain/a bind or copy making a slot/a mip handle's copies/the mip handles' \
         thread ahead {}, the host had no memory for {}, makes ahead the host had no memory for (left to the one \
         that needs the texture) {}, made with another description than their footprints' {} (expected 0)",
        per(RELEASES),
        per(UNMAPS),
        per(HANDLE_RELEASES),
        per(REMOVED),
        per(OVERLAP_LEFT),
        per(DROPPED),
        per(NULLED),
        ALIVE[0].load(Relaxed),
        ALIVE[1].load(Relaxed) as f64 / 1e6,
        kinds(&MADE),
        kinds(&RETIRED),
        kinds(&MADE_BY),
        NOT_MADE.load(Relaxed),
        AHEAD_FAILED.load(Relaxed),
        MADE_UNLIKE.load(Relaxed),
    );
    tracing::debug!(
        "  texture events per frame, video planes (tex_bink_writeback_frame_planes): write-backs {:.2}, of them of the \
         same set as the player's last {:.2}; planes uploaded {:.2}, into the textures placed views show {:.2} \
         ({:.2} MB) and into the title's own objects {:.2} ({:.2} MB), {:.2} ms in the write-backs; planes with no \
         texture at their address {:.2} (expected 0); textures at a plane not uploaded (no host copy yet, \
         no console layout, or written by the host): placed views' {:.2}, the title's objects' {:.2}; write-backs \
         that did nothing: no plane textures of its own (player+408) {:.2}, not playing (player+452) {:.2}, set \
         index past the sets {:.2}",
        per(VIDEO_WRITEBACKS),
        per(VIDEO_SAME_SET),
        per(VIDEO_PLANES),
        per(VIDEO_TEXTURES),
        mb(VIDEO_BYTES),
        per(VIDEO_TEXTURES + 1),
        mb(VIDEO_BYTES + 1),
        c[VIDEO_US] as f64 / 1e3 / frames,
        per(VIDEO_NO_TEXTURE),
        per(VIDEO_LEFT),
        per(VIDEO_LEFT + 1),
        per(VIDEO_SKIP_NO_TEXTURES),
        per(VIDEO_SKIP_NOT_PLAYING),
        per(VIDEO_SKIP_SET),
    );
    let four = |i: usize| format!("{:.2}/{:.2}/{:.2}/{:.2}", per(i), per(i + 1), per(i + 2), per(i + 3));
    tracing::debug!(
        "  texture events per frame, texture objects the title fills (created at an address/committed/in a \
         heap/for placed views at an object's memory): created {}; host copies made, filled from memory {} \
         ({:.2} into the title's objects, {:.2} MB; {:.2} for placed views, {:.2} MB; not filled: \
         the title's {:.2}, placed views' {:.2}; written by the host {:.2}); unmaps of textures {:.2}: of read \
         locks {:.2}, with no lock mode (not through tex_unlock) of title-filled textures {:.2} (taken as writes) \
         and of textures the host writes or wrote {:.2} (expected 0), not the last open map {:.2}; the last after \
         a lock that may write {:.2} (of them with older maps kept open {:.2}): of a texture the host writes or \
         wrote {:.2} (uploaded into its own host copy at the lock {:.2}, {:.2} MB; no host copy yet, its making \
         fills it {:.2}; not uploaded: no console layout or upload memory {:.2}, depth or multisampled {:.2}, no \
         lock mode stated: the count above; of them of a texture the host wrote by a copy {:.2}, of a texture a \
         list recorded in a write state since its last such upload {:.2}: a GPU writer's bytes the lock did not \
         write again are replaced), of one not \
         following events {:.2}, uploaded {:.2} into the title's objects ({:.2} MB) and {:.2} into the \
         textures placed views show ({:.2} MB), with no host copy (its making fills it) {:.2}; textures at its \
         memory not uploaded (no host copy yet: its making fills it; no console layout, written by the host, or \
         a texture for placed views that does not follow the object's events): the title's {:.2}, placed views' \
         {:.2}; uses of a texture served by its \
         events, video planes included {:.1}; events a fed texture missed \
         (no upload memory, not detiled) {:.2} (expected 0)",
        four(OBJECT_CREATED),
        four(OBJECT_MADE),
        per(MADE_TEXTURES + 1),
        mb(MADE_BYTES + 1),
        per(MADE_TEXTURES),
        mb(MADE_BYTES),
        per(MADE_LEFT + 1),
        per(MADE_LEFT),
        per(MADE_HOST_WROTE),
        per(UNMAPS_SEEN),
        per(UNMAP_READ),
        per(UNMAP_NO_MODE),
        per(UNMAP_NO_MODE + 1),
        per(UNMAP_NOT_LAST),
        per(UNMAPS_WRITTEN) + per(UNMAP_HOST) + per(UNMAP_NOT_EVENTED),
        per(UNMAP_KEPT_OPEN),
        per(UNMAP_HOST),
        per(LOCK_TEXTURES + 1),
        mb(LOCK_BYTES + 1),
        per(LOCK_NO_HOST),
        per(LOCK_LEFT + 1),
        per(LOCK_EXCLUDED),
        per(LOCK_OF_HOST_WROTE),
        per(LOCK_GPU_WROTE),
        per(UNMAP_NOT_EVENTED),
        per(UNMAP_TEXTURES + 1),
        mb(UNMAP_BYTES + 1),
        per(UNMAP_TEXTURES),
        mb(UNMAP_BYTES),
        per(UNMAP_NO_HOST),
        per(UNMAP_LEFT + 1),
        per(UNMAP_LEFT),
        per(SERVED),
        per(EVENT_LOST),
    );
    if check_on() {
        tracing::debug!(
            "  texture events checked per frame: {:.1} MB hashed again in {:.2} ms on the \
             submitting thread and at uses of fed textures (the check's own cost); video planes checked at a use \
             {:.2}, changed after their event {:.2} (expected 0; {} since the start, the first 16 named); other \
             texture objects checked at a use {:.2}, changed after their event {:.2} (expected 0: a writer with no \
             event; {} since the start, the first 16 named), not looked at with a map open {:.2}, over the bytes a \
             frame {:.2}",
            mb(CHECK_BYTES),
            c[CHECK_US] as f64 / 1e3 / frames,
            per(VIDEO_CHECKED),
            per(VIDEO_CHANGED),
            CHANGED_ALL[0].load(Relaxed),
            per(OBJECT_CHECKED),
            per(OBJECT_CHANGED),
            CHANGED_ALL[1].load(Relaxed),
            per(CHECK_MAPPED),
            per(CHECK_OVER),
        );
    }
    let f = |k: usize| {
        let n = |i: usize| FOLLOWED[k][i].load(Relaxed);
        let settled = n(SUPERSEDED) + n(LEFT);
        format!(
            "found {}, settled by a later event at the address {} or by a release {} (the longest after {} frames, \
             {:.1} on average), standing {} (expected 0), not followed {}",
            n(FOUND),
            n(SUPERSEDED),
            n(LEFT),
            n(LONGEST),
            if settled > 0 { n(TOOK) as f64 / settled as f64 } else { 0.0 },
            n(STANDING),
            n(UNFOLLOWED)
        )
    };
    let open = DOUBTED.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map_or(0, |d| d.open.len());
    tracing::debug!(
        "  texture events followed since the start (an entry doubted is settled by a later event at its address or \
         by its release, or stands after {WAIT} frames; the first 32 standing of each kind are logged): bytes changed \
         after the event (the check) {}; events naming memory another entry holds (settled when the two ranges no \
         longer meet, or one entry left) {}; writes of ours into an entry \
         {}; shown levels not there at the entry's read (zeros shown until it is settled) {}; {open} followed now",
        f(CHANGED),
        f(OVERLAP),
        f(OWN_WRITE),
        f(NOT_THERE),
    );
}

/// Diagnostics: mip streaming followed per mip slot, and the title's
/// stream-memory state, from the detours in `apps/larp` `hooks.rs`
/// (`mip_counts`). A mip slot is named by the title's index (the u16 at
/// texinfo+6, an index into `g_tex_mip_slots`). Read in the title's code.
/// A level here is a
/// level count, as the title keeps them (more is finer; 0 none).
#[cfg(feature = "diagnostics")]
pub mod mips {
    use std::collections::{HashMap, VecDeque};
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    /// A load then a drop of a slot, or the reverse, this many frames apart
    /// or fewer, is a reversal.
    const REVERSAL: u64 = 120;
    /// Events of a slot kept for its history.
    const HISTORY: usize = 12;

    /// The title's addresses (absolute) the counts read.
    #[derive(Clone, Copy, Debug)]
    pub struct Globals {
        /// `g_tex_mip_slots`: a pointer to the 16-byte slots.
        pub slots: usize,
        /// `g_tex_mip_class_table`: 56-byte classes.
        pub classes: usize,
        /// The three job limits (u32, 4 apart).
        pub limits: usize,
        /// `g_mem_stream_starved` (u8), `g_mem_stream_pressure` (u8),
        /// `g_mem_stream_pressure_reserve` (u64 bytes),
        /// `g_mem_stream_pool_used` (u64 bytes), `g_mem_stream_pool_budget`
        /// (u64 bytes), `g_frame_step_ms_q` (u32).
        pub starved: usize,
        pub pressure: usize,
        pub reserve: usize,
        pub used: usize,
        pub budget: usize,
        pub step: usize,
        /// The streaming tick's viewport (f32 field of view, f32 aspect,
        /// u32 width); four f32 (the projected scale at 3840x2160, the
        /// current viewport's, exp2(-mip bias) and its square); the
        /// samplers' global mip bias (f32).
        pub view: usize,
        pub scales: usize,
        pub mip_bias: usize,
        /// The streaming motion state (`tex_stream_motion_state_update_q`):
        /// +0x10 the speed (f32), +0x1D the byte that lets a rising band
        /// be lowered at speed, +0x30 the speed it is lowered from (f32).
        pub motion: usize,
    }

    static AT: std::sync::OnceLock<Globals> = std::sync::OnceLock::new();

    /// The detours are placed; `at` the title's addresses.
    pub fn hooked(at: Globals) {
        let _ = AT.set(at);
    }

    /// # Safety
    /// `at` is a title address of a live `T`.
    unsafe fn read<T: Copy>(at: usize) -> T {
        // SAFETY: as the caller says.
        unsafe { std::ptr::read_volatile(at as *const T) }
    }

    /// A slot's (texture, requested +12, last queued +13, resident +14).
    fn slot(at: &Globals, index: u16) -> Option<(usize, u8, u8, u8)> {
        // SAFETY: the title's slot array pointer and, when set, its slots
        // (the index is the title's own).
        unsafe {
            let base = read::<usize>(at.slots);
            if base == 0 {
                return None;
            }
            let s = base + 16 * usize::from(index);
            Some((read::<usize>(s), read::<u8>(s + 12), read::<u8>(s + 13), read::<u8>(s + 14)))
        }
    }

    #[derive(Default)]
    struct Slot {
        /// (frame, event): `+n` / `-n` a swap-in to n levels (a load, a
        /// drop), `=n` one with no change, `?n` asked for n.
        history: VecDeque<(u64, char, u8)>,
        /// The last swap-in's level, its direction (1 load, -1 drop) and
        /// frame.
        level: Option<u8>,
        direction: i8,
        changed: u64,
        /// Since the last line: swap-ins, reversals; since the start:
        /// reversals.
        swaps: u32,
        reversals: u32,
        reversals_all: u64,
        /// The texture's width, height, format (the title's code) and
        /// levels, from its `rage_tex_desc` at the last swap-in.
        shape: (u16, u16, u8, u8),
    }

    impl Slot {
        fn note(&mut self, frame: u64, what: char, level: u8) {
            if self.history.len() == HISTORY {
                self.history.pop_front();
            }
            self.history.push_back((frame, what, level));
        }
    }

    static SLOTS: Mutex<Option<HashMap<u16, Slot>>> = Mutex::new(None);

    fn with_slot<R>(index: u16, f: impl FnOnce(&mut Slot) -> R) -> R {
        let mut g = SLOTS.lock().unwrap_or_else(|e| e.into_inner());
        f(g.get_or_insert_with(HashMap::new).entry(index).or_default())
    }

    /// Counts since the last line.
    #[derive(Clone, Copy)]
    #[repr(usize)]
    enum N {
        /// `tex_mip_job_add_entry_q`: asked; added, refused for the job's
        /// pages, refused for its ring; asks for more levels than the
        /// slot's last queued, for fewer.
        Asked,
        Added,
        AskPages,
        AskRing,
        AskMore,
        AskFewer,
        /// `tex_mip_request_eligible_q`: calls; refusals unforced by the
        /// fresh-load limit, the entry limit, the page limit, one job per
        /// texture; refusals with force (one job per texture).
        Eligible,
        RefusedFresh,
        RefusedEntries,
        RefusedPages,
        RefusedOneJob,
        RefusedForced,
        /// Swap-ins: loads, drops, no change.
        Loads,
        Drops,
        Same,
        /// Reversals of a slot.
        Reversals,
        /// `tex_stream_budget_lower_caps`: calls with a shortfall, the
        /// shortfall's bytes, the bytes the lowered caps save.
        LowerCalls,
        LowerShortfall,
        LowerSaved,
        /// `tex_stream_handle_release` of a live handle inside
        /// `tex_stream_records_expire_q` (a record timed out); elsewhere;
        /// `tex_stream_record_init_q` calls (records made).
        Expired,
        ReleasedElsewhere,
        RecordsMade,
        /// `tex_stream_owner_set_band` changes: to a finer band, to a
        /// coarser one (band 4, none, the coarsest).
        BandFiner,
        BandCoarser,
        /// Frames sampled; of them with the starved byte set, with
        /// pressure.
        Frames,
        StarvedFrames,
        PressureFrames,
        Count,
    }

    static C: [AtomicU64; N::Count as usize] = [const { AtomicU64::new(0) }; N::Count as usize];
    /// The frame step's least and most over the frames sampled.
    static STEP: [AtomicU64; 2] = [AtomicU64::new(u64::MAX), AtomicU64::new(0)];
    /// Frames sampled in which the title's speed was at or over the one
    /// it lowers rising bands from, with the byte that lets it set; and
    /// the greatest speed sampled, in thousandths.
    static AT_SPEED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

    fn add(n: N, v: u64) {
        C[n as usize].fetch_add(v, Relaxed);
    }

    /// `tex_mip_job_add_entry_q(job, texinfo, target, prio)` returned
    /// `outcome`; `queued` is the slot's +13 byte before the call.
    pub fn asked(texinfo: usize, target: u8, queued: u8, outcome: u32) {
        add(N::Asked, 1);
        add(
            match outcome {
                0 => N::Added,
                1 => N::AskPages,
                _ => N::AskRing,
            },
            1,
        );
        if target > queued {
            add(N::AskMore, 1);
        } else if target < queued {
            add(N::AskFewer, 1);
        }
        // SAFETY: the title's texinfo, alive through its own call.
        let index = unsafe { read::<u16>(texinfo + 6) };
        let frame = crate::frame::current();
        with_slot(index, |s| s.note(frame, '?', target));
    }

    /// The slot's +13 byte (last queued), before `tex_mip_job_add_entry_q`.
    pub fn queued(texinfo: usize) -> u8 {
        let Some(at) = AT.get() else { return 0 };
        // SAFETY: the title's texinfo, alive through its own call.
        let index = unsafe { read::<u16>(texinfo + 6) };
        slot(at, index).map_or(0, |s| s.2)
    }

    /// `tex_mip_request_eligible_q(class, slot, job, target, force)`
    /// returned `passed`.
    pub fn eligible(class: u32, index: u16, job: usize, target: u8, force: bool, passed: bool) {
        add(N::Eligible, 1);
        if passed {
            return;
        }
        if force {
            add(N::RefusedForced, 1);
            return;
        }
        let Some(at) = AT.get() else { return };
        // SAFETY: the title's job, classes and limits, as the function
        // read them (`MipCounts::eligible`).
        let (fresh_n, entries, pages, limits, n) = unsafe {
            let job = |o: usize| read::<u32>(job + o);
            let limits = [read::<u32>(at.limits), read::<u32>(at.limits + 4), read::<u32>(at.limits + 8)];
            let n = (read::<u32>(at.classes + 56 * (class as usize & 0xFFF) + 4) >> 24) & 7;
            (job(0x90), job(0x70), job(0x74), limits, n)
        };
        let requested = slot(at, index).map_or(0, |s| s.1);
        let why = if (requested == 0 || n >= u32::from(target)) && fresh_n >= limits[0] {
            N::RefusedFresh
        } else if entries >= limits[1] {
            N::RefusedEntries
        } else if pages > limits[2] {
            N::RefusedPages
        } else {
            N::RefusedOneJob
        };
        add(why, 1);
    }

    /// `tex_mip_swap_in_levels(texinfo, entry)` returned: the slot's
    /// texture took `wanted` levels.
    pub fn swapped(texinfo: usize, wanted: u8) {
        let Some(at) = AT.get() else { return };
        // SAFETY: the title's texinfo, alive through its own call.
        let index = unsafe { read::<u16>(texinfo + 6) };
        let Some((texture, _, _, _)) = slot(at, index) else { return };
        // SAFETY: the slot's texture object (checked non-null), whose
        // `rage_tex_desc` is at +0x38.
        let shape = (texture != 0).then(|| unsafe {
            let d = texture + 0x38;
            (read::<u16>(d), read::<u16>(d + 2), read::<u8>(d + 7), read::<u8>(d + 10))
        });
        let frame = crate::frame::current();
        let reversed = with_slot(index, |s| {
            if let Some(shape) = shape {
                s.shape = shape;
            }
            s.swaps += 1;
            let direction: i8 = match s.level {
                Some(was) if wanted > was => 1,
                Some(was) if wanted < was => -1,
                _ => 0,
            };
            s.note(frame, ['-', '=', '+'][(direction + 1) as usize], wanted);
            s.level = Some(wanted);
            if direction == 0 {
                add(N::Same, 1);
                return false;
            }
            add(if direction > 0 { N::Loads } else { N::Drops }, 1);
            let reversed = s.direction == -direction && frame.saturating_sub(s.changed) <= REVERSAL;
            if reversed {
                s.reversals += 1;
                s.reversals_all += 1;
            }
            (s.direction, s.changed) = (direction, frame);
            reversed
        });
        if reversed {
            add(N::Reversals, 1);
        }
    }

    /// `tex_stream_budget_lower_caps(&saved, shortfall, lo, hi)`: `saved`
    /// moved by `delta` bytes.
    pub fn lowered(shortfall: i64, delta: i64) {
        if shortfall == 0 {
            return;
        }
        add(N::LowerCalls, 1);
        add(N::LowerShortfall, shortfall.unsigned_abs());
        add(N::LowerSaved, delta.unsigned_abs());
    }

    thread_local! {
        static EXPIRING: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    }

    /// The calling thread enters (true) or leaves `tex_stream_records_expire_q`.
    pub fn expiring(entering: bool) {
        EXPIRING.set(if entering { EXPIRING.get() + 1 } else { EXPIRING.get().saturating_sub(1) });
    }

    /// `tex_stream_handle_release(handle)` of a live handle.
    pub fn released() {
        add(if EXPIRING.get() > 0 { N::Expired } else { N::ReleasedElsewhere }, 1);
    }

    /// `tex_stream_record_init_q` was called.
    pub fn record_made() {
        add(N::RecordsMade, 1);
    }

    /// `tex_stream_owner_set_band(owner, band)` from band `old` (bands
    /// 0..3, 3 the finest; 4 none).
    pub fn band_set(old: u8, new: u8) {
        let rank = |b: u8| if b >= 4 { -1 } else { i32::from(b) };
        match rank(new).cmp(&rank(old)) {
            std::cmp::Ordering::Greater => add(N::BandFiner, 1),
            std::cmp::Ordering::Less => add(N::BandCoarser, 1),
            std::cmp::Ordering::Equal => {}
        }
    }

    /// Once a frame (the frame's first drain of the texture events): the
    /// starved and pressure bytes and the frame step, sampled.
    pub(crate) fn frame() {
        let Some(at) = AT.get() else { return };
        // SAFETY: the title's globals.
        let (starved, pressure, step) = unsafe { (read::<u8>(at.starved), read::<u8>(at.pressure), read::<u32>(at.step)) };
        add(N::Frames, 1);
        add(N::StarvedFrames, u64::from(starved != 0));
        add(N::PressureFrames, u64::from(pressure != 0));
        STEP[0].fetch_min(u64::from(step), Relaxed);
        STEP[1].fetch_max(u64::from(step), Relaxed);
        // SAFETY: the title's globals.
        let (speed, lets, from) =
            unsafe { (read::<f32>(at.motion + 0x10), read::<u8>(at.motion + 0x1D), read::<f32>(at.motion + 0x30)) };
        AT_SPEED[0].fetch_add(u64::from(lets == 1 && speed >= from), Relaxed);
        AT_SPEED[1].fetch_max((speed.max(0.0) * 1000.0) as u64, Relaxed);
    }

    /// The lines, at each report.
    pub(crate) fn report(frames: f64) {
        let Some(at) = AT.get() else { return };
        let c: [u64; N::Count as usize] = std::array::from_fn(|i| C[i].swap(0, Relaxed));
        let per = |n: N| c[n as usize] as f64 / frames;
        let step = [STEP[0].swap(u64::MAX, Relaxed), STEP[1].swap(0, Relaxed)];
        // SAFETY: the title's globals.
        let (starved, pressure, reserve, used, budget, step_now) = unsafe {
            (
                read::<u8>(at.starved),
                read::<u8>(at.pressure),
                read::<u64>(at.reserve),
                read::<u64>(at.used),
                read::<u64>(at.budget),
                read::<u32>(at.step),
            )
        };
        let mb = |b: u64| b as f64 / (1 << 20) as f64;
        let (changed, reversing, reversals, mut top) = {
            let mut g = SLOTS.lock().unwrap_or_else(|e| e.into_inner());
            let slots = g.get_or_insert_with(HashMap::new);
            let changed = slots.values().filter(|s| s.swaps > 0).count();
            let reversing = slots.values().filter(|s| s.reversals > 0).count();
            let reversals: u64 = slots.values().map(|s| u64::from(s.reversals)).sum();
            let mut top: Vec<(u16, u32, u64, (u16, u16, u8, u8), String)> = slots
                .iter()
                .filter(|(_, s)| s.reversals > 0)
                .map(|(&i, s)| {
                    let history: Vec<String> = s.history.iter().map(|&(f, w, l)| format!("{w}{l}@{f}")).collect();
                    (i, s.reversals, s.reversals_all, s.shape, history.join(" "))
                })
                .collect();
            for s in slots.values_mut() {
                s.swaps = 0;
                s.reversals = 0;
            }
            (changed, reversing, reversals, std::mem::take(&mut top))
        };
        top.sort_unstable_by(|a, b| b.1.cmp(&a.1).then(b.2.cmp(&a.2)).then(a.0.cmp(&b.0)));
        tracing::debug!(
            "  mip slots: changed {changed} (swap-ins per frame: loads {:.1}, drops {:.1}, no change {:.1}); reversed \
             within {REVERSAL} frames {reversing} slots, {reversals} times; asks per frame {:.1} (added {:.1}, refused \
             for the job's pages {:.2}, its ring {:.2}; for more levels than last queued {:.1}, fewer {:.1}); \
             eligibility per frame {:.1}, refused unforced by the fresh-load limit {:.2}, the entry limit {:.2}, the \
             page limit {:.2}, one job per texture {:.2}, forced {:.2}",
            per(N::Loads),
            per(N::Drops),
            per(N::Same),
            per(N::Asked),
            per(N::Added),
            per(N::AskPages),
            per(N::AskRing),
            per(N::AskMore),
            per(N::AskFewer),
            per(N::Eligible),
            per(N::RefusedFresh),
            per(N::RefusedEntries),
            per(N::RefusedPages),
            per(N::RefusedOneJob),
            per(N::RefusedForced),
        );
        // SAFETY: the title's globals.
        let (view, scales, bias) = unsafe {
            (read::<[f32; 2]>(at.view), read::<[f32; 4]>(at.scales), read::<f32>(at.mip_bias))
        };
        // SAFETY: the same.
        let width = unsafe { read::<u32>(at.view + 8) };
        tracing::debug!(
            "  mip stream scales, as the title holds them now: viewport {width} wide, aspect {:.3}, field of view \
             {:.2}; projected scale {:.4} against {:.4} at 3840x2160 (the scan's distance scale {:.3}); the \
             samplers' global mip bias {bias:.3}, so the bands' scale {:.3}; the title's speed at or over the \
             one it lowers rising bands from ({:.2}) in {} of {} frames, the greatest {:.2}",
            view[1],
            view[0],
            scales[1],
            scales[0],
            if scales[0] != 0.0 { scales[1] / scales[0] } else { 0.0 },
            scales[3],
            // SAFETY: the title's global.
            unsafe { read::<f32>(at.motion + 0x30) },
            AT_SPEED[0].swap(0, Relaxed),
            c[N::Frames as usize],
            AT_SPEED[1].swap(0, Relaxed) as f64 / 1000.0,
        );
        tracing::debug!(
            "  mip stream memory: starved now {starved}, in {} of {} frames; pressure now {pressure}, in {} frames; \
             reserve {:.1} MB; pool used {:.1} MB of a budget of {:.1} MB; frame step {step_now} ms (least {}, most \
             {}); budget lowering per frame {:.2} calls, shortfall {:.2} MB, saved {:.2} MB; records timed out per \
             frame {:.1}, other handle releases {:.1}, records made {:.1}; owner band changes per frame finer {:.1}, \
             coarser {:.1}",
            c[N::StarvedFrames as usize],
            c[N::Frames as usize],
            c[N::PressureFrames as usize],
            mb(reserve),
            mb(used),
            mb(budget),
            if step[0] == u64::MAX { 0 } else { step[0] },
            step[1],
            per(N::LowerCalls),
            mb(c[N::LowerShortfall as usize]) / frames,
            mb(c[N::LowerSaved as usize]) / frames,
            per(N::Expired),
            per(N::ReleasedElsewhere),
            per(N::RecordsMade),
            per(N::BandFiner),
            per(N::BandCoarser),
        );
        for (index, reversals, all, (w, h, format, levels), history) in top.iter().take(16) {
            tracing::debug!(
                "  mip slot {index} reversed {reversals} times ({all} since the start): {w}x{h} format {format} {levels} \
                 levels; last events (+n load to n levels, -n drop, =n no change, ?n asked, @frame) {history}"
            );
        }
    }
}

#[cfg(test)]
pub(crate) struct TestEntryGuard {
    address: u64,
}

#[cfg(test)]
impl Drop for TestEntryGuard {
    fn drop(&mut self) {
        with_registry(|r| r.remove_entry(self.address));
        with_queue(|q| q.pending.retain(|p| p.late.address != self.address));
    }
}

/// Registers a minimal GPU-free placed texture entry covering `[address, address + len)`
/// for unit tests of [`ours`]; removes the entry and any queued uploads on drop.
#[cfg(test)]
pub(crate) fn test_register_entry(address: u64, len: u64) -> TestEntryGuard {
    let layout = larp_formats::texture::Layout::new(&larp_formats::texture::Desc {
        dimension: larp_formats::texture::Dimension::Tex2d,
        width: 16,
        height: 16,
        depth: 1,
        mips: 1,
        element_bytes: 4,
        block: 1,
        samples: 1,
        swizzle: larp_formats::texture::Swizzle::LINEAR,
    })
    .expect("valid linear 2D test layout");
    let shape = Arc::new(Shape {
        layout,
        base: 0,
        held: 0,
        levels: 1,
        size: len as usize,
        runs: vec![(0, len)],
        len,
        desc: [0; 14],
        footprints: OnceLock::new(),
    });
    let hosted = Arc::new(Hosted {
        desc: D3D12_RESOURCE_DESC::default(),
        title: [0; 14],
        made: OnceLock::new(),
        making: HostedMaking::default(),
        ahead: OnceLock::new(),
        kind: NEW,
        ready: AtomicBool::new(false),
        sent: AtomicU64::new(0),
        placement: OnceLock::new(),
        #[cfg(test)]
        on_drop: None,
        queued: Default::default(),
        left: AtomicBool::new(false),
        entries: Default::default(),
        rest: SHADER_READ,
        viewed: Mutex::new(Vec::new()),
        first_view: OnceLock::new(),
        #[cfg(feature = "diagnostics")]
        present: std::sync::atomic::AtomicU32::new(crate::texlevels::NEVER_READ),
    });
    let serial = SERIAL.fetch_add(1, Relaxed);
    with_registry(|r| {
        hosted.enter();
        r.entries.insert(
            address,
            Entry {
                key: [0; 14],
                first: 0,
                serial,
                kind: NEW,
                shape,
                hosted,
                hash: None,
                frame: 0,
                #[cfg(feature = "diagnostics")]
                chain: Default::default(),
            },
        );
    });
    TestEntryGuard { address }
}

/// Number of queued [`ours`] uploads currently pending for `address`.
#[cfg(test)]
pub(crate) fn test_pending_count(address: u64) -> usize {
    with_queue(|q| q.pending.iter().filter(|p| p.late.address == address).count())
}

/// Drains queued uploads for `address` from the pending queue, returning the
/// drained count.
#[cfg(test)]
pub(crate) fn test_drain_pending(address: u64) -> usize {
    with_queue(|q| {
        let before = q.pending.len();
        q.pending.retain(|p| p.late.address != address);
        before - q.pending.len()
    })
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::collections::BTreeMap;
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::sync::atomic::Ordering::Relaxed;
    use std::sync::{Arc, Condvar, Mutex, mpsc};

    use super::{
        BOUND, Bytes, Entry, Flagged, HAS_OBJECTS, Hosted, Late, NEW, Pending, QUEUE, Queue, ReadUpload, Ready, Taken,
        WaitingFlag, drop_for_release, settle_miss, shape, take_objects, take_written, with_registry,
    };

    /// An upload at `address`, in `state`, of a texture that is not made:
    /// settled as one the host had no memory for if `unmade`.
    fn upload(address: u64, unmade: bool, state: Bytes) -> Arc<Late> {
        let hosted = Hosted::never_made();
        if unmade {
            let _ = hosted.made.set(None);
        }
        // A 2D texture, 256x256, one slice, one level, RGBA8.
        let key = [3, 0, 0, 0, 256, 0, 256, 0x1_0001, 28, 1, 0, 0, 0, 0];
        let shape = shape(&key, 0, false).expect("a plain texture has a layout");
        let late = Late::new(hosted, shape, address);
        *late.state() = state;
        late
    }

    fn panic_during_read(reading: super::Reading<'_, impl Fn(u64, u64)>) {
        let panic = catch_unwind(AssertUnwindSafe(move || {
            let _reading = reading;
            panic!("simulated texture read failure");
        }));
        assert!(panic.is_err());
    }

    #[test]
    fn a_worker_panic_wakes_the_drain_to_retry_the_read() {
        use std::time::Duration;

        const LIMIT: Duration = Duration::from_secs(10);
        // A cached host miss lets the drain finish without a device.
        let late = upload(0x7E57_0003_0000, true, Bytes::Waiting);
        let q = RefCell::new(Queue { bytes: 4096, ..Queue::default() });
        q.borrow_mut().pending.push(Pending { late: late.clone(), frame: 0 });
        let mut reading = late.begin_read(false, |epoch, n| q.borrow_mut().unreserve(epoch, n)).unwrap();
        reading.reserve(&mut q.borrow_mut(), 16384);
        assert_eq!(q.borrow().bytes, 20480);
        assert!(matches!(q.borrow_mut().take_read(1), Taken::Unread));
        let (waiting_tx, waiting) = mpsc::channel();
        let (done_tx, done) = mpsc::channel();
        let drain = Arc::clone(&late);
        let thread = std::thread::spawn(move || {
            // Signal under the state lock so the worker cannot notify before the wait.
            let state = drain.state();
            assert!(matches!(*state, Bytes::Reading));
            waiting_tx.send(()).unwrap();
            let state = drain.settled.wait_while(state, |s| matches!(s, Bytes::Reading)).unwrap();
            assert!(matches!(*state, Bytes::Waiting));
            drop(state);
            let _ = done_tx.send(super::read_late(&drain, true));
        });
        waiting.recv_timeout(LIMIT).expect("the drain waits for the worker");
        panic_during_read(reading);
        assert_eq!(done.recv_timeout(LIMIT), Ok(false), "the drain finishes the read");
        thread.join().unwrap();
        assert!(matches!(*late.state(), Bytes::Read(None, 0)));
        assert_eq!(q.borrow().bytes, 4096);
        assert!(matches!(q.borrow_mut().take_read(1), Taken::Drain(_)));
    }

    /// A read that finds no host texture: one the host had no memory for goes
    /// without a copy and its entry leaves the registry; one that could not be
    /// made yet waits again and keeps its entry.
    #[test]
    fn a_read_with_no_host_texture_waits_again_unless_the_host_had_no_memory() {
        // Addresses no other test places a texture at.
        for (address, unmade) in [(0x7E57_0000_0000, false), (0x7E57_0001_0000, true)] {
            let late = upload(address, unmade, Bytes::Waiting);
            let reading = late.begin_read(false, |_, _| unreachable!()).unwrap();
            late.hosted.enter();
            let entry = Entry {
                key: late.shape.desc,
                first: 0,
                serial: 1,
                kind: NEW,
                shape: late.shape.clone(),
                hosted: late.hosted.clone(),
                hash: None,
                frame: 0,
                #[cfg(feature = "diagnostics")]
                chain: Default::default(),
            };
            let before = with_registry(|r| r.entries.insert(address, entry));
            assert!(before.is_none());

            let again = settle_miss(reading);
            let state = std::mem::replace(&mut *late.state(), Bytes::Dropped);
            let placed = with_registry(|r| {
                let placed = r.entries.contains_key(&address);
                r.remove_entry(address);
                placed
            });
            assert_eq!(again, !unmade);
            assert_eq!(placed, !unmade, "the entry stays only with an upload that waits");
            if unmade {
                assert!(matches!(state, Bytes::Read(None, 0)));
            } else {
                assert!(matches!(state, Bytes::Waiting));
            }
        }
    }

    /// A release during the read wins over a miss: the upload stays dropped.
    #[test]
    fn a_miss_does_not_bring_back_a_released_upload() {
        let late = upload(0x7E57_0002_0000, false, Bytes::Waiting);
        let reading = late.begin_read(false, |_, _| unreachable!()).unwrap();
        drop_for_release(&late.state, &late.settled);
        assert!(!settle_miss(reading));
        assert!(matches!(*late.state(), Bytes::Dropped));
    }

    /// A drain goes without the uploads it left for a later one, and that one
    /// asks for them again; any other unread upload keeps the drain waiting.
    #[test]
    fn a_drain_leaves_what_it_could_not_make_to_the_next() {
        let queued = |late: &Arc<Late>| Pending { late: late.clone(), frame: 0 };
        let addresses = |pending: &[Pending]| pending.iter().map(|p| p.late.address).collect::<Vec<_>>();
        let ready = upload(0x1000, false, Bytes::Read(None, 0));
        let left = upload(0x2000, false, Bytes::Waiting);
        let mut q = Queue::default();
        q.pending.extend([queued(&left), queued(&ready)]);
        q.mirrors.push(7);
        assert!(matches!(q.take_read(5), Taken::Unread), "nobody has tried it yet");
        assert_eq!(addresses(&q.pending), [0x2000, 0x1000]);

        left.left_by.store(5, Relaxed);
        assert!(q.unread(5).is_empty());
        let Taken::Drain(Ready { pending, mirrors, unbind, later }) = q.take_read(5) else {
            panic!("the drain has the ready upload to send");
        };
        assert_eq!(addresses(&pending), [0x1000]);
        assert_eq!(mirrors, [7]);
        assert!(unbind.is_empty());
        assert_eq!(later, [0x2000]);
        assert_eq!(addresses(&q.pending), [0x2000]);
        // Nothing else for that drain, which ends.
        assert!(matches!(q.take_read(5), Taken::Nothing));

        // The next submission's drain asks again, waits for a texture worker
        // that is in it, and takes it once it is read.
        assert_eq!(q.unread(6).len(), 1);
        assert!(matches!(q.take_read(6), Taken::Unread));
        *left.state() = Bytes::Reading;
        assert!(matches!(q.take_read(5), Taken::Unread), "left by 5, but being read");
        *left.state() = Bytes::Read(None, 0);
        let Taken::Drain(Ready { pending, later, .. }) = q.take_read(6) else {
            panic!("the upload is read");
        };
        assert_eq!(addresses(&pending), [0x2000]);
        assert!(later.is_empty() && q.pending.is_empty());
    }

    /// The slots that wait with an upload are those whose own record views the
    /// texture at its address.
    #[test]
    fn only_the_slots_of_a_left_upload_wait_with_it() {
        // The record words of a view of placed memory: its kind in the two bits
        // on top, its address in the low 40.
        let placed = |address: u64| {
            (1..4u64)
                .map(|kind| kind << 62 | address)
                .find(|&key| crate::descriptor::placed_address(key as u32, (key >> 32) as u32) == Some(address))
                .expect("one kind of record names placed memory")
        };
        // (Slot 3's record is of another kind, with the same low bits.)
        let written = BTreeMap::from([(1, placed(0x2000)), (2, placed(0x3000)), (3, 0x2000)]);
        let mut mirrors = vec![1, 2, 3, 4];
        assert_eq!(take_written(&written, &mut mirrors, &[0x2000, 0x9000]), [1]);
        assert_eq!(mirrors, [2, 3, 4]);
    }

    /// With no object upload waiting, a submission's look does not take the
    /// queue's lock: it ends while another thread holds it.
    #[test]
    fn a_look_for_object_uploads_takes_no_lock_when_none_waits() {
        // (No test queues one: that takes a title texture with a host copy.)
        assert!(!HAS_OBJECTS.waiting());
        let (looked_tx, looked) = mpsc::channel();
        let held = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        std::thread::spawn(move || {
            let _ = looked_tx.send(take_objects(1).len());
        });
        let found = looked.recv_timeout(std::time::Duration::from_secs(60));
        drop(held);
        assert_eq!(found, Ok(0));
    }

    impl WaitingFlag for loom::sync::atomic::AtomicBool {
        fn say(&self, waiting: bool) {
            self.store(waiting, loom::sync::atomic::Ordering::Release);
        }

        fn waiting(&self) -> bool {
            self.load(loom::sync::atomic::Ordering::Acquire)
        }
    }

    /// Two pushes against a drain that looks at the flag first: whatever the
    /// first look finds, the one after the pushes has the rest, in order.
    #[test]
    fn a_flagged_list_gives_every_item_once_under_loom() {
        loom::model(|| {
            use loom::sync::atomic::AtomicBool;
            use loom::sync::{Arc, Mutex};

            let flag = Arc::new(AtomicBool::new(false));
            let list = Arc::new(Mutex::new(Flagged::<u32>::default()));
            let pusher = {
                let (flag, list) = (Arc::clone(&flag), Arc::clone(&list));
                loom::thread::spawn(move || {
                    for item in [1, 2] {
                        list.lock().expect("list lock").push(item, &*flag);
                    }
                })
            };
            let drain = || {
                if !flag.waiting() {
                    return Vec::new();
                }
                list.lock().expect("list lock").take(&*flag)
            };
            let mut got = drain();
            pusher.join().expect("pusher");
            got.extend(drain());
            assert_eq!(got, [1, 2]);
            assert!(!flag.waiting(), "a list drained empty says so");
        });
    }

    /// A release during a read wins even if the worker unwinds. A drain
    /// between the release and the unwinding owns the old reservation.
    #[test]
    fn a_release_across_a_drain_does_not_take_a_newer_reservation() {
        for (taken, panics) in [(false, true), (true, false), (true, true)] {
            let late = upload(0x1000, false, Bytes::Waiting);
            let q = RefCell::new(Queue { bytes: 4096, epoch: 7, ..Queue::default() });
            let mut reading = late.begin_read(false, |epoch, n| q.borrow_mut().unreserve(epoch, n)).unwrap();
            reading.reserve(&mut q.borrow_mut(), 16384);
            assert_eq!(drop_for_release(&late.state, &late.settled).map(|(b, _)| b), Some(0));
            if taken {
                q.borrow_mut().taken();
                assert_eq!(q.borrow().bytes, 0);
                q.borrow_mut().bytes = 8192;
            }
            if panics {
                panic_during_read(reading);
            } else {
                assert!(!reading.settle(Bytes::Read(None, 16384)));
            }
            assert!(matches!(*late.state(), Bytes::Dropped));
            assert_eq!(q.borrow().bytes, if taken { 8192 } else { 4096 });
        }
    }

    /// A read released while its host texture was made
    /// (`release -> upload_then`): no upload memory is cut for it and
    /// nothing is reserved, by a texture worker or a drain.
    #[test]
    fn a_dropped_read_reserves_nothing() {
        let q = Queue { bytes: 0, ..Queue::default() };
        for by_drain in [false, true] {
            assert!(!q.may_reserve(false, by_drain, 16384));
            assert!(q.may_reserve(true, by_drain, 16384));
        }
        let full = Queue { bytes: BOUND, ..Queue::default() };
        assert!(!full.may_reserve(true, false, 1));
        assert!(full.may_reserve(true, true, 1));
    }

    #[test]
    fn read_late_release_during_read_restores_queue_bytes_without_affecting_unrelated_uploads() {
        for (by_drain, released) in [(false, true), (true, true), (false, false)] {
            let late = upload(0x1000, false, Bytes::Waiting);
            let q = RefCell::new(Queue { bytes: 4096, ..Queue::default() });
            let mut reading = late.begin_read(by_drain, |epoch, n| q.borrow_mut().unreserve(epoch, n)).unwrap();
            reading.reserve(&mut q.borrow_mut(), 16384);
            if released {
                assert_eq!(drop_for_release(&late.state, &late.settled).map(|(b, _)| b), Some(0));
            }
            assert_eq!(q.borrow().bytes, if by_drain { 4096 } else { 20480 });
            let counted = reading.reserved;
            assert_eq!(reading.settle(Bytes::Read(None, counted)), !released);
            if !released {
                assert_eq!(q.borrow().bytes, 20480, "the published read keeps its bytes");
                let (freed, _) = drop_for_release(&late.state, &late.settled).unwrap();
                assert_eq!(freed, 16384);
                q.borrow_mut().bytes -= freed;
            }
            assert!(matches!(*late.state(), Bytes::Dropped));
            assert_eq!(q.borrow().bytes, 4096);
        }
    }

    #[test]
    fn drop_for_release_handles_waiting_and_is_idempotent_when_already_dropped() {
        let state = Mutex::<Bytes>::new(Bytes::Waiting);
        let settled = Condvar::new();
        assert_eq!(drop_for_release(&state, &settled).map(|(b, _)| b), Some(0));
        assert!(matches!(*state.lock().unwrap(), Bytes::Dropped));
        assert!(drop_for_release(&state, &settled).is_none());
    }

    #[test]
    fn drop_for_release_returns_resource_to_drop_outside_locks() {
        use std::sync::atomic::{AtomicBool, Ordering};

        struct DropProbe(std::sync::Arc<AtomicBool>);
        impl Drop for DropProbe {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Relaxed);
            }
        }

        let dropped = std::sync::Arc::new(AtomicBool::new(false));
        let state = Mutex::new(Bytes::Read(
            Some(ReadUpload {
                buffer: DropProbe(std::sync::Arc::clone(&dropped)),
                offset: 64,
                arena: Some(0),
                pin: None,
            }),
            4096,
        ));
        let settled = Condvar::new();

        let (freed, displaced) =
            drop_for_release(&state, &settled).expect("Read transitions to Dropped");
        assert_eq!(freed, 4096);
        assert!(matches!(*state.lock().unwrap(), Bytes::Dropped));
        assert!(
            !dropped.load(Ordering::Relaxed),
            "resource must stay alive until caller drops displaced Bytes"
        );
        drop(displaced);
        assert!(dropped.load(Ordering::Relaxed));
    }
}

#[cfg(test)]
#[cfg(feature = "diagnostics")]
mod drain_stats_tests {
    use super::DrainStats;

    #[test]
    fn drain_stats_since_an_earlier_snapshot_is_what_came_between() {
        let earlier = DrainStats {
            drains: 10,
            drain_ns: 4_000_000,
            made: 2,
            made_handles: 7,
            made_ahead: 100,
            ahead_no_place: 4,
            ahead_no_memory: 1,
        };
        let later = DrainStats {
            drains: 12,
            drain_ns: 9_500_000,
            made: 5,
            made_handles: 8,
            made_ahead: 160,
            ahead_no_place: 9,
            ahead_no_memory: 3,
        };
        // Each field is its own difference, worked out by hand.
        assert_eq!(
            later.since(earlier),
            DrainStats {
                drains: 2,
                drain_ns: 5_500_000,
                made: 3,
                made_handles: 1,
                made_ahead: 60,
                ahead_no_place: 5,
                ahead_no_memory: 2,
            }
        );
        // Two readers with their own snapshots each see their own interval.
        let first = DrainStats { drains: 11, ..earlier };
        assert_eq!(later.since(first).drains, 1);
        assert_eq!(later.since(earlier).drains, 2);
        // Nothing since: all zero; a snapshot taken "after" (out of order)
        // reads as nothing rather than wrapping to a huge count.
        assert_eq!(later.since(later), DrainStats::default());
        assert_eq!(earlier.since(later), DrainStats::default());
    }
}

/// The handles a drain sends as a batch, and the held slots a landing lets go.
#[cfg(test)]
mod landing_tests {
    use super::*;

    /// A 2D texture, 256x256, one slice, one level, RGBA8.
    const KEY: [u32; 14] = [3, 0, 0, 0, 256, 0, 256, 0x1_0001, 28, 1, 0, 0, 0, 0];

    /// A mip handle of an index and generation no other test uses.
    fn handle(n: u64) -> u64 {
        crate::mips::HANDLE | 0xfff1 << 24 | n
    }

    fn shows(handle: u64, hosted: &Arc<Hosted>) {
        handle_shows(handle, KEY, 0, handle_shape(&KEY, 0).expect("a plain texture has a layout"), hosted.clone());
    }

    #[test]
    fn placement_survives_registry_removal_until_unlock() {
        let _state = crate::host::test_retirement_state(0, 0);
        let handle = handle(0x50);
        let (shown, shown_refs) = Hosted::counted_mip();
        let (waiting, waiting_refs) = Hosted::counted_mip();
        shows(handle, &shown);
        shows(handle, &waiting);
        drop((shown, waiting));
        let locked = with_registry(|r| {
            r.remove_entry(handle);
            (shown_refs(), waiting_refs())
        });
        assert_eq!(locked, ([2, 1], [2, 1]), "made, ahead and placement must survive REGISTRY");
        assert_eq!((shown_refs(), waiting_refs()), ([0, 0], [0, 0]));
    }

    #[test]
    fn placement_survives_replacement_before_publication_of_made() {
        use crate::pieces::test_support::counted_resource;

        let _state = crate::host::test_retirement_state(0, 0);
        let handle = handle(0x51);
        let (ahead, resources) = counted_resource();
        let (piece, allocations) = counted_resource();
        let refs = || [resources.load(Relaxed), allocations.load(Relaxed)];
        let old = Hosted::never_made();
        assert!(old.ahead.set(Some((ahead, 1))).is_ok());
        assert!(old.placement.set(crate::texheap::Placement::test_piece(piece.into())).is_ok());
        shows(handle, &old);
        drop(old);
        let next = Hosted::never_made();
        shows(handle, &next);
        let submitted = Mutex::new([0u64; 2]);
        let guard = TextureLock::new(submitted.lock().unwrap());
        handle_sent_batch(&[(handle, &next)]);
        let locked = refs();
        drop(guard);
        handle_released(handle);
        assert_eq!(locked, [1, 1], "an unpublished make still owns a resource and its allocation");
        assert_eq!(refs(), [0, 0]);
    }

    /// The whole-level view of the handle's texture.
    fn view(handle: u64) -> View {
        let mut desc = [0; 16];
        desc[..8].copy_from_slice(&[28, 4, 0x1688, 0, 0, 1, 0, 0]);
        (desc[10], desc[11]) = (handle as u32, (handle >> 32) as u32);
        View::Placed(false, KEY, desc)
    }

    /// Five handles from `first` on, whose sent textures `send` is told of, and
    /// what the registry has for each then: which of its textures is the entry,
    /// which wait, and which have left.
    fn sent(first: u64, send: impl Fn(&[(u64, &Arc<Hosted>)])) -> Vec<(Option<usize>, Vec<usize>, Vec<bool>)> {
        let handles: Vec<u64> = (first..first + 5).map(handle).collect();
        // Each its entry, then those that wait behind it.
        let textures: Vec<Vec<Arc<Hosted>>> =
            [4, 2, 2, 1, 2].iter().map(|&n| (0..n).map(|_| Hosted::never_made()).collect()).collect();
        for (&handle, textures) in handles.iter().zip(&textures) {
            textures.iter().for_each(|hosted| shows(handle, hosted));
        }
        // The fifth is released before the drain sends its texture.
        handle_released(handles[4]);
        let stranger = Hosted::never_made();
        send(&[
            // The second that waits (the first is passed over), told twice, and
            // one passed over already; the third goes on waiting.
            (handles[0], &textures[0][2]),
            (handles[0], &textures[0][2]),
            (handles[0], &textures[0][1]),
            // No texture of the handle's, then the one that waits.
            (handles[1], &stranger),
            (handles[1], &textures[1][1]),
            // Another handle's texture; nothing waits; released; not known.
            (handles[2], &textures[1][1]),
            (handles[3], &textures[3][0]),
            (handles[4], &textures[4][1]),
            (handle(first + 5), &stranger),
        ]);
        let found = with_registry(|r| {
            let seen = |handle: &u64, textures: &Vec<Arc<Hosted>>| {
                let which = |e: &Entry| textures.iter().position(|t| Arc::ptr_eq(t, &e.hosted)).expect("one of the handle's");
                (
                    r.entries.get(handle).map(which),
                    r.waiting.get(handle).map_or_else(Vec::new, |waiting| waiting.iter().map(which).collect()),
                    textures.iter().map(|t| t.left.load(Relaxed)).collect(),
                )
            };
            handles.iter().zip(&textures).map(|(handle, textures)| seen(handle, textures)).collect()
        });
        handles.iter().for_each(|&handle| handle_released(handle));
        found
    }

    /// A drain's handles told as one batch leave the registry as told one by
    /// one.
    #[test]
    fn handles_sent_as_a_batch_are_as_sent_one_by_one() {
        let one_by_one = sent(0x10, |entries| entries.iter().for_each(|&(handle, hosted)| handle_sent(handle, hosted)));
        let batch = sent(0x20, handle_sent_batch);
        let in_parts = sent(0x30, |entries| entries.chunks(2).for_each(handle_sent_batch));
        assert_eq!(batch, one_by_one);
        assert_eq!(in_parts, one_by_one);
        // Worked out by hand.
        assert_eq!(
            one_by_one,
            [
                (Some(2), vec![3], vec![true, true, false, false]),
                (Some(1), vec![], vec![true, false]),
                (Some(0), vec![1], vec![false, false]),
                (Some(0), vec![], vec![false]),
                (None, vec![], vec![true, true]),
            ]
        );
        handle_sent_batch(&[]);
    }

    /// Of the held slots the worker gets those whose copy is sent and run
    /// before any reader, whose texture is in the registry still; it marks
    /// none, and the drain's look has those and the ones whose texture left.
    #[test]
    fn a_landing_lists_the_held_slots_whose_texture_is_copied() {
        if view_age() {
            eprintln!("view ages are held here, and these textures have no views; skipped");
            return;
        }
        let _holds = HOLDS_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        assert!(!any_held());
        // (Slots of no heap: a hold looks at none.)
        let slots = [0x7e57_1000u64, 0x7e57_1020, 0x7e57_1040];
        let [copied, left, uncopied] = slots;
        let textures: Vec<Arc<Hosted>> = slots.iter().map(|_| Hosted::never_made()).collect();
        for (n, (&slot, hosted)) in slots.iter().zip(&textures).enumerate() {
            let handle = handle(0x40 + n as u64);
            shows(handle, hosted);
            assert!(matches!(hold(slot, 1 + n as u64, &view(handle), By::Drain), Hold::Keep));
        }
        assert!(any_held());
        let mut listed = vec![7];
        held_copied(&mut listed);
        assert!(listed.is_empty(), "none is copied: {listed:x?}");

        textures[0].set_sent(1);
        textures[1].set_sent(1);
        handle_released(handle(0x41));
        held_copied(&mut listed);
        assert_eq!(listed, [copied]);
        assert_eq!(slots.map(test_hold), [Some(false); 3], "the worker marks none");
        assert_eq!(due(), [copied, left]);
        assert_eq!(slots.map(test_hold), [Some(true), Some(true), Some(false)]);

        slots.iter().for_each(|&slot| not_held(slot));
        for n in [0x40, 0x42] {
            handle_released(handle(n));
        }
        assert!(!any_held());
        assert_eq!(test_hold(uncopied), None);
    }
}

#[cfg(test)]
mod view_age_tests {
    use super::ViewNote::{Made, NoView};
    use super::{VIEW_AGE_COUNTED, VIEW_AGE_HELD, VIEW_AGE_UNWATCHED, note_view, view_age_mode_of, view_young_at, views_old_at};
    use std::ffi::OsStr;

    #[test]
    fn a_view_is_old_once_every_submission_started_before_it_has_finished() {
        let (a, b) = ([1u32; 10], [2u32; 10]);
        // No view noted: none of them keeps the texture's holds from
        // being tried again (`due`; a slot's own view is judged apart).
        assert!(views_old_at(&[], 0));
        // Made with 5 submissions started: young until the fifth finishes.
        assert!(!views_old_at(&[(a, Made(5))], 4));
        assert!(views_old_at(&[(a, Made(5))], 5));
        // Every view of the texture counts: the youngest decides.
        assert!(!views_old_at(&[(a, Made(5)), (b, Made(9))], 8));
        assert!(views_old_at(&[(a, Made(5)), (b, Made(9))], 9));
        // Words no view is made of have no view to be young.
        assert!(views_old_at(&[(a, NoView), (b, Made(9))], 9));
        assert!(!views_old_at(&[(a, NoView), (b, Made(9))], 8));
    }

    #[test]
    fn a_slot_waits_for_a_view_that_is_young_or_was_not_made_ahead() {
        // Not made ahead (the making failed, or the registry changed
        // after it): the slot's write would make it, so the slot waits,
        // however many submissions have finished.
        assert!(view_young_at(None, 0));
        assert!(view_young_at(None, u64::MAX));
        // Made with 5 submissions started: waits until the fifth finishes.
        assert!(view_young_at(Some(Made(5)), 4));
        assert!(!view_young_at(Some(Made(5)), 5));
        // Made before any submission: old at once, and not the note of
        // words no view is made of.
        assert!(!view_young_at(Some(Made(0)), 0));
        assert_ne!(Made(0), NoView);
        // Words no view is made of (the slot reads null): nothing to wait for.
        assert!(!view_young_at(Some(NoView), 0));
    }

    #[test]
    fn a_view_made_after_a_note_of_none_counts_from_its_making() {
        let (a, b) = ([1u32; 10], [2u32; 10]);
        let note = |viewed: &Vec<([u32; 10], super::ViewNote)>, w: &[u32; 10]| {
            viewed.iter().find(|(x, _)| x == w).map(|&(_, n)| n)
        };
        let mut viewed = Vec::new();
        // No texture yet for these words: nothing to wait for.
        note_view(&mut viewed, &a, NoView);
        assert_eq!(note(&viewed, &a), Some(NoView));
        assert!(!view_young_at(note(&viewed, &a), 0));
        // Then a view of them is made after all, with 7 submissions
        // started: it is young until the seventh finishes, never old by
        // the earlier note.
        note_view(&mut viewed, &a, Made(7));
        assert_eq!(note(&viewed, &a), Some(Made(7)));
        assert!(view_young_at(note(&viewed, &a), 6));
        assert!(!views_old_at(&viewed, 6));
        assert!(!view_young_at(note(&viewed, &a), 7));
        // The first making is kept: a later one, or a note of none, does
        // not move it.
        note_view(&mut viewed, &a, Made(12));
        note_view(&mut viewed, &a, NoView);
        assert_eq!(note(&viewed, &a), Some(Made(7)));
        // One entry per view words.
        note_view(&mut viewed, &b, NoView);
        note_view(&mut viewed, &b, NoView);
        assert_eq!(viewed.len(), 2);
    }

    #[test]
    fn held_under_wine_unwatched_on_windows_and_the_switch_decides_either_way() {
        let mode = |v: Option<&str>, wine| view_age_mode_of(v.map(OsStr::new), wine);
        assert_eq!(mode(None, true), VIEW_AGE_HELD);
        assert_eq!(mode(None, false), VIEW_AGE_UNWATCHED);
        assert_eq!(mode(Some("0"), true), VIEW_AGE_COUNTED);
        assert_eq!(mode(Some("0"), false), VIEW_AGE_COUNTED);
        assert_eq!(mode(Some("1"), false), VIEW_AGE_HELD);
        // The switch words, as cmd leaves them (`set LARP_VIEW_AGE=0 && ...`).
        assert_eq!(mode(Some("0 "), true), VIEW_AGE_COUNTED);
        assert_eq!(mode(Some("OFF"), true), VIEW_AGE_COUNTED);
        assert_eq!(mode(Some(" on"), false), VIEW_AGE_HELD);
        // Empty or no switch word: the platform's default.
        assert_eq!(mode(Some(""), true), VIEW_AGE_HELD);
        assert_eq!(mode(Some(""), false), VIEW_AGE_UNWATCHED);
        assert_eq!(mode(Some("maybe"), true), VIEW_AGE_HELD);
        assert_eq!(mode(Some("maybe"), false), VIEW_AGE_UNWATCHED);
    }
}

#[cfg(test)]
mod slots_showing_batch_tests {
    use std::collections::BTreeMap;

    use super::collect_slots_showing;

    #[test]
    fn collects_distinct_slots_across_addresses_and_skips_duplicates() {
        let mut by_address: BTreeMap<u64, Vec<(u64, ())>> = BTreeMap::new();
        by_address.insert(0x1000, vec![(11, ()), (12, ())]);
        by_address.insert(0x2000, vec![(12, ()), (13, ())]);
        by_address.insert(0x3000, vec![(14, ())]);

        // Duplicate address 0x1000 and shared slot 12 are each emitted once,
        // preserving first-seen order; missing address 0x9999 is ignored.
        let slots = collect_slots_showing(&[0x1000, 0x9999, 0x2000, 0x1000], &by_address);
        assert_eq!(slots, vec![11, 12, 13]);
        assert!(collect_slots_showing(&[], &by_address).is_empty());
    }
}

#[cfg(test)]
mod make_ahead_tests {
    use std::sync::{Arc, OnceLock, mpsc};
    use std::time::Duration;

    use super::{HostedMaking, HostedTurn, ahead_or_now, allocator_failure_is_permanent, try_ahead};

    /// How long a test waits for another thread before it fails: far past
    /// any scheduling delay, so a broken wait fails instead of hanging.
    const BOUND: Duration = Duration::from_secs(60);

    #[test]
    fn a_need_during_a_try_ahead_takes_its_value_and_makes_none() {
        let cell = OnceLock::<Option<u32>>::new();
        let (started_tx, started) = mpsc::channel();
        let (release, release_rx) = mpsc::channel::<()>();
        let (asking_tx, asking) = mpsc::channel();
        let cell = &cell;
        std::thread::scope(|s| {
            let trying = s.spawn(move || {
                let made = || {
                    started_tx.send(()).expect("the test waits");
                    release_rx.recv_timeout(BOUND).expect("the test releases the try");
                    Some(7)
                };
                try_ahead(cell, made).1
            });
            started.recv_timeout(BOUND).expect("the try ahead starts");
            let needing = s.spawn(move || {
                asking_tx.send(()).expect("the test waits");
                ahead_or_now(cell, || panic!("a second make while the first is in the air"))
            });
            asking.recv_timeout(BOUND).expect("the need asks");
            release.send(()).expect("the try waits");
            assert!(trying.join().expect("the try ends"), "the try ahead ran its make");
            assert_eq!(needing.join().expect("the need made nothing itself"), (Some(7), true));
        });
    }

    #[test]
    fn a_try_ahead_that_gave_nothing_leaves_the_make_to_the_need() {
        let cell = OnceLock::<Option<u32>>::new();
        assert_eq!(try_ahead(&cell, || None), (&None, true));
        // Not tried again ahead: the next make is the need's.
        assert_eq!(try_ahead(&cell, || panic!("tried ahead twice")), (&None, false));
        assert_eq!(ahead_or_now(&cell, || Some(3)), (Some(3), false));
    }

    #[test]
    fn a_need_that_comes_first_makes_it_and_no_try_ahead_follows() {
        let cell = OnceLock::<Option<u32>>::new();
        assert_eq!(ahead_or_now(&cell, || Some(1)), (Some(1), false));
        assert_eq!(try_ahead(&cell, || panic!("made ahead after the need")), (&None, false));
        // The host had no memory at the need: that is the need's to say.
        let none = OnceLock::<Option<u32>>::new();
        assert_eq!(ahead_or_now(&none, || None), (None, false));
    }

    #[test]
    fn a_value_made_ahead_is_the_one_a_later_need_gets() {
        let cell = OnceLock::<Option<u32>>::new();
        assert_eq!(try_ahead(&cell, || Some(9)), (&Some(9), true));
        assert_eq!(ahead_or_now(&cell, || panic!("made again")), (Some(9), true));
    }

    #[test]
    fn allocator_unavailability_does_not_settle_a_hosted_miss() {
        assert!(!allocator_failure_is_permanent(false, false));
        assert!(!allocator_failure_is_permanent(false, true));
        assert!(allocator_failure_is_permanent(true, true));
    }

    /// A texture to make: whose turn it is, and what a maker settled.
    #[derive(Default)]
    struct Shared {
        making: HostedMaking,
        made: OnceLock<u32>,
    }

    impl Shared {
        fn turn(&self) -> HostedTurn<'_, u32> {
            self.making.turn(|| self.made.get().copied())
        }
    }

    /// Asks for a turn on a thread of its own, told of on the first channel,
    /// and sends what it got on the second: the settled value, or none for a
    /// turn to make.
    fn ask(shared: &Arc<Shared>) -> (mpsc::Receiver<()>, mpsc::Receiver<Option<u32>>) {
        let (asking_tx, asking) = mpsc::channel();
        let (got_tx, got) = mpsc::channel();
        let shared = Arc::clone(shared);
        std::thread::spawn(move || {
            let _ = asking_tx.send(());
            let settled = match shared.turn() {
                HostedTurn::Settled(value) => Some(value),
                HostedTurn::Make(_making) => None,
            };
            let _ = got_tx.send(settled);
        });
        (asking, got)
    }

    #[test]
    fn a_need_during_a_make_waits_for_it_and_gets_its_texture() {
        let shared = Arc::new(Shared::default());
        let HostedTurn::Make(making) = shared.turn() else { panic!("nothing is made yet") };
        let (asking, got) = ask(&shared);
        asking.recv_timeout(BOUND).expect("the second need asks");
        // No answer while the make is in progress, whether it waits by now or
        // has yet to ask.
        assert_eq!(got.try_recv(), Err(mpsc::TryRecvError::Empty));
        shared.made.set(7).expect("made once");
        drop(making);
        assert_eq!(got.recv_timeout(BOUND), Ok(Some(7)));
        assert!(matches!(shared.turn(), HostedTurn::Settled(7)));
    }

    #[test]
    fn a_make_that_settles_nothing_gives_the_turn_to_a_need_that_waits() {
        let shared = Arc::new(Shared::default());
        let HostedTurn::Make(making) = shared.turn() else { panic!("nothing is made yet") };
        let (asking, got) = ask(&shared);
        asking.recv_timeout(BOUND).expect("the second need asks");
        drop(making);
        assert_eq!(got.recv_timeout(BOUND), Ok(None));
    }

    #[test]
    fn a_make_that_unwinds_releases_every_need_that_waits() {
        let shared = Arc::new(Shared::default());
        let mut waiting = Vec::new();
        let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let HostedTurn::Make(_making) = shared.turn() else { panic!("nothing is made yet") };
            waiting.extend([ask(&shared), ask(&shared)]);
            for (asking, _) in &waiting {
                asking.recv_timeout(BOUND).expect("a need asks");
            }
            panic!("injected hosted texture make panic");
        }));
        assert!(panic.is_err());
        // Each gets the turn, one after the other.
        for (_, got) in &waiting {
            assert_eq!(got.recv_timeout(BOUND), Ok(None));
        }
    }

    #[test]
    fn late_detile_pool_workers_caps_at_two_on_sixteen_or_fewer_cpus() {
        for (cpus, want) in [(4, 1), (8, 2), (12, 2), (16, 2), (24, 3), (32, 3)] {
            assert_eq!(super::late_pool_workers(cpus), want, "cpus={cpus}");
        }
    }
}

#[cfg(test)]
mod upload_ahead_tests {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Arc, Barrier, Mutex};
    use std::time::Duration;

    use super::{ARENA, AheadArenaSlot, ArenaUploadQueue, CutAttempt, upload_then_with};

    /// Deterministically proves the calling thread does NOT hold `mutex` by
    /// acquiring it on a probe thread with a bounded timeout (avoids racy `try_lock`).
    fn assert_mutex_unlocked<T: Send + 'static>(mutex: &Arc<Mutex<T>>, context: &str) {
        let m = Arc::clone(mutex);
        let (tx, rx) = std::sync::mpsc::channel();
        let probe = std::thread::spawn(move || {
            let guard = m.lock().unwrap_or_else(|e| e.into_inner());
            drop(guard);
            let _ = tx.send(());
        });
        assert!(
            rx.recv_timeout(Duration::from_secs(5)).is_ok(),
            "queue mutex was held by caller during {context}"
        );
        probe.join().unwrap();
    }

    #[test]
    fn arena_slot_triggers_past_75_percent_and_respects_existing_spares() {
        let allow_all = |full, spare, bytes| {
            crate::ahead::may_make_for(full, spare, 0, bytes, false)
        };
        let budget = crate::ahead::Budget::new(crate::ahead::MOST_HELD);
        let mut slot = AheadArenaSlot::<u32, crate::ahead::Reservation<'_>>::new();
        // No active arena yet: false.
        assert!(!slot.wants_ahead(None, false, 1_000, allow_all));
        // Exactly 75% (24 MiB of 32 MiB): false.
        assert!(!slot.wants_ahead(Some(24 << 20), false, 1_000, allow_all));
        // Past 75%: true when no spare exists.
        assert!(slot.wants_ahead(Some((24 << 20) + 512), false, 1_000, allow_all));
        // Reusable spare already present in PinnedStaging: false.
        assert!(!slot.wants_ahead(Some((24 << 20) + 512), true, 1_000, allow_all));

        // Refuses install if a reusable spare already exists and refunds budget on drop.
        let r1 = budget.try_reserve(ARENA).expect("reserve 32 MiB");
        let err = slot.install(1, 1_000, r1, true);
        assert!(err.is_err());
        drop(err);
        assert_eq!(budget.held(), 0);

        let r2 = budget.try_reserve(ARENA).expect("reserve 32 MiB");
        assert!(slot.install(2, 1_000, r2, false).is_ok());
        assert_eq!(budget.held(), ARENA);
        // With ahead spare installed, wants_ahead is false and second install is refused.
        assert!(!slot.wants_ahead(Some((24 << 20) + 512), false, 1_000, allow_all));
        let r3 = budget.try_reserve(ARENA).expect("reserve duplicate 32 MiB");
        let dup = slot.install(3, 1_000, r3, false);
        assert!(dup.is_err());
        drop(dup);
        assert_eq!(budget.held(), ARENA);

        let taken = slot.take_spare().expect("spare present");
        assert_eq!(taken.into_arena(), 2);
        assert_eq!(budget.held(), 0, "consuming spare must refund its RAII reservation");
    }

    #[test]
    fn unused_ahead_arena_evicts_after_60s_with_60s_cooldown() {
        const REST: u64 = crate::ahead::UNUSED_RECLAIM_MS;
        assert_eq!(REST, 60_000);
        let allow_all = |full, spare, bytes| {
            crate::ahead::may_make_for(full, spare, 0, bytes, false)
        };
        let budget = crate::ahead::Budget::new(crate::ahead::MOST_HELD);
        let mut slot = AheadArenaSlot::<u32, crate::ahead::Reservation<'_>>::new();
        let res = budget.try_reserve(ARENA).expect("reserve 32 MiB");
        assert!(slot.install(77, 1_000, res, false).is_ok());
        assert_eq!(budget.held(), ARENA);

        // 59,999 ms elapsed: still kept.
        assert!(slot.take_expired(1_000 + REST - 1, REST).is_none());
        assert_eq!(budget.held(), ARENA);
        // 60,000 ms elapsed: evicted and 60 s cooldown starts.
        let expired = slot.take_expired(1_000 + REST, REST).expect("evicted at 60 s");
        assert_eq!(expired.arena, 77);
        assert!(slot.take_spare().is_none());
        assert_eq!(budget.held(), ARENA, "reservation stays attached until drop");
        drop(expired);
        assert_eq!(budget.held(), 0, "dropping expired spare refunds budget");

        // During 60 s post-eviction cooldown: refuses even above 75%.
        assert!(!slot.wants_ahead(Some(28 << 20), false, 1_000 + REST, allow_all));
        assert!(!slot.wants_ahead(Some(28 << 20), false, 1_000 + 2 * REST - 1, allow_all));

        // Cooldown expired: allowed again.
        assert!(slot.wants_ahead(Some(28 << 20), false, 1_000 + 2 * REST, allow_all));
    }

    #[test]
    fn expired_ahead_arena_unwind_refunds_budget() {
        const REST: u64 = crate::ahead::UNUSED_RECLAIM_MS;
        let budget = crate::ahead::Budget::new(crate::ahead::MOST_HELD);
        let mut slot = AheadArenaSlot::<u32, crate::ahead::Reservation<'_>>::new();
        let res = budget.try_reserve(ARENA).expect("reserve 32 MiB");
        assert!(slot.install(55, 1_000, res, false).is_ok());
        assert_eq!(budget.held(), ARENA);

        let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let expired = slot.take_expired(1_000 + REST, REST);
            assert!(expired.is_some());
            panic!("simulated unwind after taking expired ahead arena");
        }));
        assert!(unwound.is_err());
        assert!(slot.take_spare().is_none());
        assert_eq!(
            budget.held(),
            0,
            "unwinding after taking an expired ahead arena must strictly refund the budget"
        );
    }

    struct LockCheckedArena {
        id: usize,
        queue_lock: Arc<Mutex<TestUploadQueue>>,
        drops_unlocked: Arc<AtomicUsize>,
    }

    impl Drop for LockCheckedArena {
        fn drop(&mut self) {
            assert_mutex_unlocked(&self.queue_lock, "arena drop");
            self.drops_unlocked.fetch_add(1, Ordering::Relaxed);
        }
    }

    struct TestUploadQueue {
        active: Option<(LockCheckedArena, u64)>,
        ahead: AheadArenaSlot<LockCheckedArena, ()>,
        wants_ahead_calls: AtomicUsize,
        wants_ahead_reply: bool,
    }

    impl TestUploadQueue {
        fn new() -> Self {
            Self {
                active: None,
                ahead: AheadArenaSlot::new(),
                wants_ahead_calls: AtomicUsize::new(0),
                wants_ahead_reply: false,
            }
        }
    }

    impl ArenaUploadQueue for TestUploadQueue {
        type Cut = (usize, u64);
        type Want = bool; // true = arena, false = own buffer
        type Made = LockCheckedArena;

        fn cut_or_use_ahead(
            &mut self,
            len: u64,
            _finished: u64,
        ) -> CutAttempt<Self::Cut, Self::Want, Self::Made> {
            if let Some((ref arena, ref mut used)) = self.active
                && *used + len <= ARENA
            {
                let offset = *used;
                *used += len;
                return CutAttempt::Ready((arena.id, offset), None);
            }
            if let Some(ahead) = self.ahead.take_spare() {
                let arena = ahead.into_arena();
                let id = arena.id;
                let displaced = self.active.replace((arena, len)).map(|(old, _)| old);
                return CutAttempt::Ready((id, 0), displaced);
            }
            CutAttempt::NeedMake(true)
        }

        fn cut_with_made(
            &mut self,
            len: u64,
            made: Self::Made,
            _finished: u64,
        ) -> Result<(Self::Cut, Option<Self::Made>), Self::Made> {
            if let Some((ref arena, ref mut used)) = self.active
                && *used + len <= ARENA
            {
                let offset = *used;
                *used += len;
                return Ok(((arena.id, offset), Some(made)));
            }
            let id = made.id;
            let displaced = self.active.replace((made, len)).map(|(old, _)| old);
            Ok(((id, 0), displaced))
        }

        fn want_is_arena(want: &Self::Want) -> bool {
            *want
        }

        fn wants_ahead(&self, _finished: u64, _now_ms: u64) -> bool {
            self.wants_ahead_calls.fetch_add(1, Ordering::Relaxed);
            self.wants_ahead_reply
        }
    }

    #[test]
    fn arena_creation_coalesces_and_drops_spares_off_lock() {
        const THREADS: usize = 6;
        const CUT: u64 = 1 << 20;

        let queue = Arc::new(Mutex::new(TestUploadQueue::new()));
        let drops_unlocked = Arc::new(AtomicUsize::new(0));
        let gate = Arc::new(crate::ahead::Gate::new());
        let created = Arc::new(AtomicUsize::new(0));

        // 1. 6 concurrent callers run the REAL production `upload_then_with` helper,
        //    deterministically coalescing behind one maker and allocating OFF-LOCK.
        let start = Arc::new(Barrier::new(THREADS));
        let threads: Vec<_> = (0..THREADS)
            .map(|_| {
                let queue = Arc::clone(&queue);
                let drops_unlocked = Arc::clone(&drops_unlocked);
                let gate = Arc::clone(&gate);
                let created = Arc::clone(&created);
                let start = Arc::clone(&start);
                std::thread::spawn(move || {
                    start.wait();
                    upload_then_with(
                        CUT,
                        true,
                        || queue.lock().unwrap(),
                        || 0,
                        || 1_000,
                        |_| true,
                        |_, cut| cut,
                        || gate.turn_with("test-arena-gate", Duration::from_secs(10), |_| {}),
                        |_want| {
                            assert!(
                                gate.wait_until_waiting(THREADS - 1, Duration::from_secs(5)),
                                "all sibling threads must park on coalescing gate"
                            );
                            assert_mutex_unlocked(&queue, "arena allocation");
                            let id = created.fetch_add(1, Ordering::Relaxed) + 1;
                            Some(LockCheckedArena {
                                id,
                                queue_lock: Arc::clone(&queue),
                                drops_unlocked: Arc::clone(&drops_unlocked),
                            })
                        },
                    )
                    .expect("coalesced upload cut must succeed")
                    .value
                })
            })
            .collect();
        let cuts: Vec<_> = threads.into_iter().map(|t| t.join().unwrap()).collect();
        assert_eq!(
            created.load(Ordering::Relaxed),
            1,
            "6 concurrent callers must coalesce into 1 arena allocation"
        );
        assert_eq!(gate.waits(), (THREADS - 1) as u64);
        assert!(cuts.iter().all(|&(id, _)| id == 1));

        // 2. Duplicate spare and 60 s expired spare are dropped OFF-LOCK.
        let spare1 = LockCheckedArena {
            id: 98,
            queue_lock: Arc::clone(&queue),
            drops_unlocked: Arc::clone(&drops_unlocked),
        };
        let dup = LockCheckedArena {
            id: 99,
            queue_lock: Arc::clone(&queue),
            drops_unlocked: Arc::clone(&drops_unlocked),
        };
        let discarded = {
            let mut q = queue.lock().unwrap();
            assert!(q.ahead.install(spare1, 1_000, (), false).is_ok());
            q.ahead.install(dup, 1_000, (), false).err()
        };
        assert!(discarded.is_some());
        drop(discarded); // Drop checks queue mutex is unlocked

        let expired = {
            let mut q = queue.lock().unwrap();
            q.ahead.take_expired(
                1_000 + crate::ahead::UNUSED_RECLAIM_MS,
                crate::ahead::UNUSED_RECLAIM_MS,
            )
        };
        assert!(expired.is_some());
        drop(expired); // Drop checks queue mutex is unlocked
        assert_eq!(drops_unlocked.load(Ordering::Relaxed), 2);

        // Drain active arena outside queue lock before `queue` drops.
        let active = {
            let mut q = queue.lock().unwrap();
            q.active.take()
        };
        drop(active);
    }

    #[test]
    fn arena_rechecks_queue_after_acquiring_ticket_before_allocating() {
        const CUT: u64 = 1 << 20;

        let queue = Arc::new(Mutex::new(TestUploadQueue::new()));
        let drops_unlocked = Arc::new(AtomicUsize::new(0));
        let gate = crate::ahead::Gate::new();
        let injected_spare = AtomicBool::new(false);
        let allocations = AtomicUsize::new(0);

        // Simulate another thread or the background worker installing an ahead
        // spare AFTER this caller's initial miss under `QUEUE` and BEFORE it
        // finishes acquiring the coalescing ticket from `turn_gate`.
        let result = upload_then_with(
            CUT,
            true,
            || queue.lock().unwrap(),
            || 0,
            || 1_000,
            |_| true,
            |_, cut| cut,
            || {
                assert!(
                    !injected_spare.swap(true, Ordering::Relaxed),
                    "turn_gate should only be consulted once"
                );
                let spare = LockCheckedArena {
                    id: 777,
                    queue_lock: Arc::clone(&queue),
                    drops_unlocked: Arc::clone(&drops_unlocked),
                };
                {
                    let mut q = queue.lock().unwrap();
                    assert!(q.ahead.install(spare, 1_000, (), false).is_ok());
                }
                gate.turn_with("test-arena-recheck", Duration::from_secs(5), |_| {})
            },
            |_want| {
                allocations.fetch_add(1, Ordering::Relaxed);
                panic!("must not allocate another 32 MiB arena when post-ticket re-check finds room");
            },
        )
        .expect("re-check after acquiring ticket must satisfy cut from installed spare");

        assert_eq!(result.value, (777, 0));
        assert_eq!(
            allocations.load(Ordering::Relaxed),
            0,
            "zero extra arenas allocated when spare arrived before ticket acquisition"
        );
        // Ticket must have been released so a subsequent caller can acquire immediately.
        assert!(matches!(
            gate.turn_with("test-arena-recheck", Duration::from_millis(10), |_| {}),
            crate::ahead::Turn::Make(Some(_))
        ));

        let active = {
            let mut q = queue.lock().unwrap();
            q.active.take()
        };
        drop(active);
    }

    #[test]
    fn upload_then_skips_clock_and_wants_ahead_when_ahead_is_off() {
        const CUT: u64 = 1 << 20;

        let queue = Arc::new(Mutex::new({
            let mut q = TestUploadQueue::new();
            q.wants_ahead_reply = true;
            q
        }));
        let drops_unlocked = Arc::new(AtomicUsize::new(0));
        let finished_calls = AtomicUsize::new(0);
        let now_calls = AtomicUsize::new(0);
        let created = AtomicUsize::new(0);

        // Negative control (ahead_on = false): both miss+make and hit cuts skip
        // `now_ms` and `wants_ahead`, returning `ask_ahead = false`.
        let miss = upload_then_with(
            CUT,
            false,
            || queue.lock().unwrap(),
            || {
                finished_calls.fetch_add(1, Ordering::Relaxed);
                0
            },
            || {
                now_calls.fetch_add(1, Ordering::Relaxed);
                1_000
            },
            |_| true,
            |_, cut| cut,
            || crate::ahead::Turn::Make(None),
            |_want| {
                let id = created.fetch_add(1, Ordering::Relaxed) + 1;
                Some(LockCheckedArena {
                    id,
                    queue_lock: Arc::clone(&queue),
                    drops_unlocked: Arc::clone(&drops_unlocked),
                })
            },
        )
        .expect("miss with ahead off must still allocate inline");
        assert_eq!(miss.value, (1, 0));
        assert!(!miss.ask_ahead);
        assert_eq!(now_calls.load(Ordering::Relaxed), 0);
        assert_eq!(queue.lock().unwrap().wants_ahead_calls.load(Ordering::Relaxed), 0);

        let hit = upload_then_with(
            CUT,
            false,
            || queue.lock().unwrap(),
            || {
                finished_calls.fetch_add(1, Ordering::Relaxed);
                0
            },
            || {
                now_calls.fetch_add(1, Ordering::Relaxed);
                1_000
            },
            |_| true,
            |_, cut| cut,
            || panic!("hit cut must not consult turn_gate"),
            |_want| panic!("hit cut must not allocate"),
        )
        .expect("hit cut with ahead off must succeed");
        assert_eq!(hit.value, (1, CUT));
        assert!(!hit.ask_ahead);
        assert_eq!(now_calls.load(Ordering::Relaxed), 0);
        assert_eq!(queue.lock().unwrap().wants_ahead_calls.load(Ordering::Relaxed), 0);
        assert!(finished_calls.load(Ordering::Relaxed) >= 2);

        // Positive control (ahead_on = true): calls `now_ms` and `wants_ahead` once.
        let on_hit = upload_then_with(
            CUT,
            true,
            || queue.lock().unwrap(),
            || {
                finished_calls.fetch_add(1, Ordering::Relaxed);
                0
            },
            || {
                now_calls.fetch_add(1, Ordering::Relaxed);
                1_000
            },
            |_| true,
            |_, cut| cut,
            || panic!("hit cut must not consult turn_gate"),
            |_want| panic!("hit cut must not allocate"),
        )
        .expect("hit cut with ahead on must succeed");
        assert_eq!(on_hit.value, (1, 2 * CUT));
        assert!(on_hit.ask_ahead);
        assert_eq!(now_calls.load(Ordering::Relaxed), 1);
        assert_eq!(queue.lock().unwrap().wants_ahead_calls.load(Ordering::Relaxed), 1);

        let active = {
            let mut q = queue.lock().unwrap();
            q.active.take()
        };
        drop(active);
    }
}
