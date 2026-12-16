//! Descriptor tables as the title describes them: what a table bound by
//! address holds, told where the title makes it.
//!
//! The title's unit is the fill. A flush that needs a table allocates it in
//! the context's transient page, fills it whole in one call
//! (`descriptor_table_fill`, `cctx_descriptor_table_fill_impl`: the table's
//! address and its layout) and binds it in the same call, on the same
//! thread. Nothing writes the table after the fill, and a table bound again
//! with no fill is the same table: the title forgets its cached tables at
//! every list begin and kick.
//! The front end detours both fill functions; after the
//! title's own fill each leaves a note for its thread ([`filled`]), which
//! the bind call of that very address takes ([`noted`]).
//!
//! The persistent tables of the title's global blocks are bound by address
//! with no fill before the bind. Each is a table object made once at the
//! title's init with its address and its layout (the same layout type), and
//! the objects stand in one array of the title's, read here once the title
//! has made them ([`persistent`]). Their entries are written only through
//! the device's `CopyDescriptorsSimple` (`crate::descriptor::copy_simple`),
//! which tells each write here ([`written`]): a table's count of writes is
//! what a list built from it stands under.
//!
//! A bind call's address is so described in one of two ways or not at all
//! ([`Described`]); the lists made from a description are `crate::draw`'s
//! (`State::table_lists`), which drops a draw that reads a table nothing
//! described: there is no derivation from title memory to fall back on.

use std::cell::Cell;
use std::sync::atomic::{
    AtomicU64, AtomicUsize,
    Ordering::{self, Relaxed},
};
use std::sync::{Mutex, OnceLock};

/// What describes a table bound by address.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Described {
    /// Nothing: not the table of the thread's last fill, not a persistent
    /// table.
    #[default]
    None,
    /// The table of a fill, with the layout the fill was given (title data,
    /// `rage_desc_table_layout`).
    Transient(u64),
    /// Persistent table `i` of the title's array.
    Persistent(u32),
}

/// An entry's class in a layout: its run of words (shader resource views,
/// unordered access views, constant buffer views), in the order the title
/// lays them out. An entry of [`LayoutCache::entries`] is its index in the
/// table with the class at [`CLASS_SHIFT`].
pub(crate) const SRV: u32 = 0;
pub(crate) const UAV: u32 = 1;
pub(crate) const CBV: u32 = 2;
pub(crate) const CLASS_SHIFT: u32 = 16;
/// The entry's index in the table.
pub(crate) const INDEX: u32 = 0xFFFF;

thread_local! {
    /// The thread's last fill no bind has taken: the table's address and
    /// its layout (0: none).
    static NOTE: Cell<(u64, u64)> = const { Cell::new((0, 0)) };
}

/// The title has filled the table at `table` (its CPU address, which is the
/// address its bind passes: the layer's heaps have one address for the CPU
/// and the GPU) whole, as `layout` lays it out. Called by the front end's
/// detour of each fill function after the function returned, on the thread
/// that filled; a fill with no bind after it (a table of no slots on a
/// compute flush) leaves a note the next fill replaces.
///
/// The transient fill reads the shader resource views' words by the count
/// at +11 and the unordered access views' by +13; the persistent tables'
/// writer adds +10 and +12 to those runs. A transient layout with either
/// set would be read in the wrong words by the title's own fill: counted,
/// and the first said.
pub fn filled(table: u64, layout: u64) {
    add(N::Fills, 1);
    if layout != 0 {
        // SAFETY: the layout the title's fill has just read, title data.
        let [a, b] = unsafe { [((layout + 10) as *const u8).read(), ((layout + 12) as *const u8).read()] };
        if a | b != 0 {
            add(N::OddLayouts, 1);
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| {
                tracing::warn!(
                    layout = format_args!("{layout:#x}"),
                    "descriptor tables: a transient table's layout has bytes +10 or +12 set, which its fill does not read \
                     (said once; counted)"
                )
            });
        }
    }
    NOTE.set((table, layout));
}

/// The layout of the calling thread's last fill, if it filled the table at
/// `table`, which the thread binds now: the note is taken. A table with a
/// note is a table just filled, whatever was bound at its address before.
pub(crate) fn noted(table: u64) -> Option<u64> {
    let (at, layout) = NOTE.get();
    (at == table && layout != 0).then(|| {
        NOTE.set((0, 0));
        layout
    })
}

/// What describes `table`, bound with no fill of the calling thread's
/// before it: the persistent table at that address, else nothing.
pub(crate) fn unfilled(table: u64) -> Described {
    persistent().and_then(|p| p.at(table)).map_or(Described::None, Described::Persistent)
}

/// Reads the 16-byte layout header (`layout + 8..layout + 24`), covering the
/// slot count (`+8..+10`), run counts (`+10..+16`), and trailing header words
/// (`+16..+24`).
///
/// # Safety
/// `layout` must be a non-null `rage_desc_table_layout` pointer valid for at
/// least 24 bytes.
unsafe fn read_layout_header(layout: u64) -> [u32; 4] {
    const _: () = assert!(cfg!(target_endian = "little"));
    // SAFETY: caller guarantees `layout` is a valid title layout of at least 24 bytes.
    unsafe { ((layout + 8) as *const [u32; 4]).read_unaligned() }
}

/// The `(class, count)` entry runs declared in `header` (`layout + 8..layout + 24`),
/// in the order the title's transient or persistent fill reads them.
fn layout_runs(persistent: bool, header: [u32; 4]) -> [(u32, u32); 3] {
    let b10 = (header[0] >> 16) & 0xFF;
    let b11 = (header[0] >> 24) & 0xFF;
    let b12 = header[1] & 0xFF;
    let b13 = (header[1] >> 8) & 0xFF;
    let b15 = (header[1] >> 24) & 0xFF;
    if persistent {
        [(SRV, b10 + b11), (UAV, b12 + b13), (CBV, b15)]
    } else {
        [(SRV, b11), (UAV, b13), (CBV, b15)]
    }
}

/// Total count of 32-bit entry words following the header for `header` under
/// `persistent` run rules (at most `5 * 255 = 1275` words / `5100` bytes).
fn layout_word_count(persistent: bool, header: [u32; 4]) -> usize {
    layout_runs(persistent, header).into_iter().map(|(_, n)| n as usize).sum()
}

/// Borrows the raw little-endian entry words (`word_count * 4` bytes) at
/// `layout + 24`.
///
/// # Safety
/// `layout` must be a non-null `rage_desc_table_layout` pointer whose entry
/// word array at `layout + 24` is valid for immutable reads of
/// `word_count * 4` bytes for lifetime `'a` (with `word_count * 4 <= isize::MAX as usize`),
/// matching the run counts declared in the layout's header.
unsafe fn read_layout_raw_bytes<'a>(layout: u64, word_count: usize) -> &'a [u8] {
    if word_count == 0 {
        return &[];
    }
    // SAFETY: caller guarantees `layout + 24` is valid for `word_count * 4`
    // readable bytes for `'a`; `u8` has alignment 1, so unaligned `layout` is
    // sound.
    unsafe { std::slice::from_raw_parts((layout + 24) as *const u8, word_count * 4) }
}

/// Parses a layout's entries from its already-read 16-byte header
/// (`layout + 8..layout + 24`) and raw little-endian entry bytes
/// (`layout + 24..`), returning the table's slot count and appending each
/// in-bounds entry (`k | class << CLASS_SHIFT`) to `out`. An entry at or
/// past the table's size is left out (said once).
fn parse_entries_from_bytes(
    layout: u64,
    persistent: bool,
    header: [u32; 4],
    raw_bytes: &[u8],
    out: &mut Vec<u32>,
) -> u32 {
    let count = header[0] & 0xFFFF;
    let runs = layout_runs(persistent, header);
    let word_count: usize = runs.iter().map(|&(_, n)| n as usize).sum();
    out.reserve(word_count);
    let mut words =
        raw_bytes.chunks_exact(4).map(|chunk| u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    for (class, n) in runs {
        for _ in 0..n {
            let Some(word) = words.next() else {
                return count;
            };
            let k = word >> 16 & 0x3FF;
            if k >= count {
                static ONCE: std::sync::Once = std::sync::Once::new();
                ONCE.call_once(|| {
                    tracing::warn!(
                        layout = format_args!("{layout:#x}"),
                        k,
                        count,
                        "descriptor tables: a layout names an entry past the table's size; left out (said once)"
                    )
                });
                continue;
            }
            out.push(k | class << CLASS_SHIFT);
        }
    }
    count
}

/// The size in slots of the table `described` describes, with its entries
/// put into `out` (each its index in the table, its class at
/// [`CLASS_SHIFT`]), read directly from its layout. None for no description
/// or no layout.
#[cfg(test)]
pub(crate) fn entries(described: Described, out: &mut Vec<u32>) -> Option<u32> {
    let (layout, persistent) = match described {
        Described::None => return None,
        Described::Transient(layout) => (layout, false),
        Described::Persistent(i) => (*persistent()?.layouts.get(i as usize)?, true),
    };
    if layout == 0 {
        return None;
    }
    // SAFETY: a layout the title's fill or table object names, title data
    // that lives as long as the program or the object using it.
    let header = unsafe { read_layout_header(layout) };
    let word_count = layout_word_count(persistent, header);
    // SAFETY: as above; `layout + 24` holds the `word_count` entry words
    // declared in `header`.
    let raw_bytes = unsafe { read_layout_raw_bytes(layout, word_count) };
    Some(parse_entries_from_bytes(layout, persistent, header, raw_bytes, out))
}

/// Direct-mapped slot count for [`LayoutCache`].
const LAYOUT_CACHE_SLOTS: usize = 64;
/// Max retained capacity per cached layout buffer across list resets.
const LAYOUT_ENTRY_KEEP_BYTES: usize = 4 << 10;

/// One cached parsed `rage_desc_table_layout`, verified by its 16-byte header
/// (`layout + 8..layout + 24`) and raw entry words (`layout + 24..`).
#[derive(Default)]
struct LayoutEntry {
    layout: u64,
    persistent: bool,
    header: [u32; 4],
    raw_bytes: Vec<u8>,
    count: u32,
    entries: Vec<u32>,
}

/// Per-list direct-mapped cache of parsed `rage_desc_table_layout` entries,
/// verified against the live 16-byte header and raw entry bytes on every
/// lookup so repeated fills with an unchanged layout skip re-parsing while
/// any header or body mutation invalidates and reparses cleanly.
#[derive(Default)]
pub(crate) struct LayoutCache {
    slots: Vec<LayoutEntry>,
    filled: usize,
}

impl LayoutCache {
    fn slot_index(layout: u64, persistent: bool) -> usize {
        const _: () = assert!(LAYOUT_CACHE_SLOTS.is_power_of_two());
        let h = (layout ^ (layout >> 17) ^ u64::from(persistent)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        (h >> (64 - LAYOUT_CACHE_SLOTS.trailing_zeros())) as usize
    }

    /// Invalidates all cached layouts while retaining bounded entry buffer
    /// capacity for recycled command lists.
    pub(crate) fn clear(&mut self) {
        if self.filled == 0 {
            return;
        }
        for slot in &mut self.slots {
            slot.layout = 0;
            if slot.entries.capacity().saturating_mul(std::mem::size_of::<u32>()) > LAYOUT_ENTRY_KEEP_BYTES {
                slot.entries = Vec::new();
            } else {
                slot.entries.clear();
            }
            if slot.raw_bytes.capacity() > LAYOUT_ENTRY_KEEP_BYTES {
                slot.raw_bytes = Vec::new();
            } else {
                slot.raw_bytes.clear();
            }
        }
        self.filled = 0;
    }

    /// Looks up or parses `layout` (under `persistent` run rules), verifying
    /// the 16-byte header at `layout + 8..layout + 24` and the raw entry words
    /// at `layout + 24..`. Appends parsed entries to `out` and returns
    /// `(count, hit)`.
    ///
    /// # Safety
    /// `layout` must be a non-null `rage_desc_table_layout` pointer valid for
    /// its header and declared entry words.
    pub(crate) unsafe fn entries_at(&mut self, layout: u64, persistent: bool, out: &mut Vec<u32>) -> (u32, bool) {
        // SAFETY: caller guarantees `layout` is a valid title layout.
        let header = unsafe { read_layout_header(layout) };
        let word_count = layout_word_count(persistent, header);
        // SAFETY: caller guarantees `layout + 24` is valid for the `word_count`
        // entry words declared in `header`.
        let live_raw = unsafe { read_layout_raw_bytes(layout, word_count) };
        if self.slots.is_empty() {
            self.slots.resize_with(LAYOUT_CACHE_SLOTS, LayoutEntry::default);
        }
        let slot = &mut self.slots[Self::slot_index(layout, persistent)];
        if slot.layout == layout && slot.persistent == persistent && slot.header == header {
            if slot.raw_bytes.as_slice() == live_raw {
                out.extend_from_slice(&slot.entries);
                return (slot.count, true);
            }
            #[cfg(feature = "diagnostics")]
            add(N::LayoutCacheMismatch, 1);
        }
        if slot.layout == 0 {
            self.filled += 1;
        }
        slot.raw_bytes.clear();
        slot.raw_bytes.extend_from_slice(live_raw);
        slot.entries.clear();
        let count = parse_entries_from_bytes(layout, persistent, header, &slot.raw_bytes, &mut slot.entries);
        slot.layout = layout;
        slot.persistent = persistent;
        slot.header = header;
        slot.count = count;
        out.extend_from_slice(&slot.entries);
        (count, false)
    }

    /// The size in slots of the table `described` describes, with its entries
    /// put into `out` (each its index in the table, its class at
    /// [`CLASS_SHIFT`]), served from this cache when the 16-byte header at
    /// `layout + 8..layout + 24` and the raw entry words at `layout + 24..`
    /// match and re-parsed on miss. None for no description or no layout.
    pub(crate) fn entries(&mut self, described: Described, out: &mut Vec<u32>) -> Option<u32> {
        let (layout, persistent) = match described {
            Described::None => return None,
            Described::Transient(layout) => (layout, false),
            Described::Persistent(i) => (*persistent()?.layouts.get(i as usize)?, true),
        };
        if layout == 0 {
            return None;
        }
        // SAFETY: a layout the title's fill or table object names, title data
        // that lives as long as the program or the object using it.
        let (count, hit) = unsafe { self.entries_at(layout, persistent, out) };
        add(if hit { N::LayoutCacheHits } else { N::LayoutCacheMisses }, 1);
        Some(count)
    }
}

/// The front end's place of the title's array of persistent table objects
/// ([`persistent_tables`]): the array's address, its count, the address of
/// the byte that says they are made, and in an object the offsets of the
/// layout pointer and of the table's address.
static OBJECTS: [AtomicUsize; 5] = [const { AtomicUsize::new(0) }; 5];

/// Where the title keeps its persistent tables: `count` pointers from
/// `array` to table objects, each with its layout pointer at `layout_at`
/// (the low two bits the table's root index) and its table's address at
/// `table_at`; an object is null for a block that has no layout. The title
/// makes them all in one call at its init and then sets the byte at `made`:
/// the array is read once that byte is set. Called by the front end before
/// the title runs.
pub fn persistent_tables(array: usize, count: usize, made: usize, layout_at: usize, table_at: usize) {
    for (slot, value) in OBJECTS.iter().zip([array, count, made, layout_at, table_at]) {
        slot.store(value, Relaxed);
    }
}

/// One persistent table.
struct Table {
    start: u64,
    end: u64,
    index: u32,
}

/// The persistent tables, by address, and by its index in the title's
/// array each one's layout (0: no table there) and count of writes.
struct Persistent {
    tables: Vec<Table>,
    layouts: Box<[u64]>,
    writes: Box<[AtomicU64]>,
    /// The first table's start and the last one's end.
    low: u64,
    high: u64,
}

impl Persistent {
    /// Index the given persistent descriptor `tables` alongside per-index `layouts`.
    fn from_tables(mut tables: Vec<Table>, layouts: Box<[u64]>) -> Self {
        tables.sort_by_key(|t| t.start);
        let (low, high) =
            (tables.first().map_or(0, |t| t.start), tables.iter().map(|t| t.end).max().unwrap_or(0));
        let writes = (0..layouts.len()).map(|_| AtomicU64::new(0)).collect();
        Self { tables, layouts, writes, low, high }
    }

    /// The index of the table that begins at `table`.
    fn at(&self, table: u64) -> Option<u32> {
        let i = self.tables.partition_point(|t| t.start < table);
        self.tables.get(i).filter(|t| t.start == table).map(|t| t.index)
    }

    /// The count of writes into persistent table `i` so far.
    fn writes(&self, i: u32) -> u64 {
        self.writes.get(i as usize).map_or(0, |w| w.load(Ordering::Acquire))
    }

    /// The device wrote the view descriptors `[dst, dst + len)` (bytes): each
    /// persistent table it meets has its count of writes moved.
    fn written(&self, dst: u64, len: u64) {
        if len == 0 {
            return;
        }
        let end = dst.saturating_add(len);
        if end <= self.low || dst >= self.high {
            return;
        }
        // Tables are disjoint: from the last that begins at or before `dst`.
        let from = self.tables.partition_point(|t| t.start <= dst).saturating_sub(1);
        for t in self.tables[from..].iter().take_while(|t| t.start < end) {
            if t.end > dst {
                // Release pairs with `Acquire` in `writes` so table readers
                // observe descriptor writes committed before the bump.
                self.writes[t.index as usize].fetch_add(1, Ordering::Release);
            }
        }
    }
}

static PERSISTENT: OnceLock<Persistent> = OnceLock::new();

/// The persistent tables, read from the title's array once the title has
/// made its objects; none before (or without the front end's place of it).
fn persistent() -> Option<&'static Persistent> {
    if let Some(p) = PERSISTENT.get() {
        return Some(p);
    }
    let [array, count, made, layout_at, table_at] = OBJECTS.each_ref().map(|a| a.load(Relaxed));
    // SAFETY: a byte of the title's image, which the front end placed.
    if array == 0 || count == 0 || made == 0 || unsafe { (made as *const u8).read_volatile() } == 0 {
        return None;
    }
    let mut tables = Vec::with_capacity(count);
    let mut layouts = vec![0u64; count].into_boxed_slice();
    for i in 0..count {
        // SAFETY: the title's array of `count` pointers, in its image.
        let object = unsafe { ((array + 8 * i) as *const usize).read_volatile() };
        if object == 0 {
            continue;
        }
        // SAFETY: a table object the title made, which lives until its
        // shutdown.
        let (layout, start) = unsafe {
            (((object + layout_at) as *const u64).read() & !3, ((object + table_at) as *const u64).read())
        };
        if layout == 0 || start == 0 {
            continue;
        }
        // SAFETY: the object's layout, title data.
        let slots = u64::from(unsafe { ((layout + 8) as *const u16).read_unaligned() });
        layouts[i] = layout;
        tables.push(Table {
            start,
            end: start.saturating_add(32u64.saturating_mul(slots)),
            index: i as u32,
        });
    }
    let p = PERSISTENT.get_or_init(|| Persistent::from_tables(tables, layouts));
    tracing::debug!(
        tables = p.tables.len(),
        "descriptor tables: the persistent ones read from the title's table objects, {:#x} to {:#x}",
        p.low,
        p.high
    );
    Some(p)
}

/// The count of writes into persistent table `i` so far.
pub(crate) fn writes(i: u32) -> u64 {
    PERSISTENT.get().map_or(0, |p| p.writes(i))
}

/// The device wrote the view descriptors `[dst, dst + len)` (bytes): each
/// persistent table it meets has its count of writes moved.
pub(crate) fn written(dst: u64, len: u64) {
    if let Some(p) = PERSISTENT.get() {
        p.written(dst, len);
    }
}

/// What is counted of tables' lists, since the start.
#[derive(Clone, Copy)]
#[repr(usize)]
pub(crate) enum N {
    /// Fills noted ([`filled`]).
    Fills,
    /// Lists built, of transient and of persistent tables, and the entries
    /// in them.
    BuiltTransient,
    BuiltPersistent,
    Entries,
    /// Of those entries, the ones named by their bytes' place in the heap
    /// view (`crate::draw`'s `bytes_word`); and the views made of such
    /// bytes at a bind, for a stage whose program takes the entry's word as
    /// a slot alone, and those of them for a program that takes every entry
    /// of the table so (a replacement shader, a table reached at a place
    /// the code computes).
    Bytes,
    ByteViews,
    ByteViewsEvery,
    /// Binds that found their table's list standing with nothing owed by
    /// the entries their stage reads, and of them those with no entry of
    /// the list owed (no entry read).
    Found,
    Skipped,
    /// Binds that made entries their stage reads readable, and those
    /// entries.
    Worked,
    WorkedEntries,
    /// Standing lists whose entries were taken again (a record's staged
    /// slot may have moved), whose entries' work became owed again (the
    /// host list's bits of buffer views or of texture views emptied), and
    /// whose entries of buffer objects' copies' work did (a write lock on
    /// an object opened).
    Retaken,
    Emptied,
    Opened,
    /// Lists copied forward into the scratch chunk a bind reads.
    Copied,
    /// Transient lists built from the list of the fill before at their
    /// root slot (`crate::draw`'s `State::stand`): those lists, the entries
    /// they carried from it, and the lists that kept its place (no word
    /// changed).
    Carries,
    Carried,
    CarriesInPlace,
    /// Diagnostics builds' check: carried entries
    /// whose word was found again as a build finds it, and those found
    /// another.
    #[cfg(feature = "diagnostics")]
    CarryCompared,
    #[cfg(feature = "diagnostics")]
    CarryDifferent,
    /// Of the carried words a build finds another for, not counted
    /// different: a slot of a set of views of per-frame memory that ended
    /// (the list's word shows the same view until the list ends).
    #[cfg(feature = "diagnostics")]
    CarrySetEnded,
    /// Root arguments at a bind (`crate::draw`'s `Sent`): tables, views and
    /// blocks of constants sent to the host list, and those not sent as the
    /// list had them.
    RootTables,
    RootTablesSame,
    RootViews,
    RootViewsSame,
    RootConstants,
    RootConstantsSame,
    /// Parsed layout cache hits and fallbacks (cold miss, collision, header
    /// change, or entry-word change triggering a full layout parse).
    LayoutCacheHits,
    LayoutCacheMisses,
    /// Diagnostics builds' counter: header-matched lookups whose raw entry
    /// words changed and triggered a cache invalidation and reparse.
    #[cfg(feature = "diagnostics")]
    LayoutCacheMismatch,
    /// Draws and dispatches dropped for a table nothing described.
    Dropped,
    /// Fills whose layout has +10 or +12 set.
    OddLayouts,
}

const COUNTS: usize = N::OddLayouts as usize + 1;

static TOTAL: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];

/// A thread's counts not yet in [`TOTAL`], and how many were added since
/// they last went there.
struct Local {
    counts: [Cell<u64>; COUNTS],
    adds: Cell<u32>,
}

thread_local! {
    static LOCAL: Local = const { Local { counts: [const { Cell::new(0) }; COUNTS], adds: Cell::new(0) } };
}

/// A thread's counts go to the total after this many additions.
const TOGETHER: u32 = 256;

/// Counts `by` of `n`. The recording threads count at every bind of every
/// table, so each counts for itself and adds to the total [`TOGETHER`] at a
/// time (a report is short of what its threads still hold: under that many
/// additions each); and only where a report is printed (a diagnostics
/// build, or with the card's time). What is rare and says a premise is
/// wrong is counted at once, always.
pub(crate) fn add(n: N, by: u64) {
    #[cfg(feature = "diagnostics")]
    if matches!(n, N::LayoutCacheMismatch) {
        TOTAL[n as usize].fetch_add(by, Relaxed);
        return;
    }
    if matches!(n, N::Dropped | N::OddLayouts) {
        TOTAL[n as usize].fetch_add(by, Relaxed);
        return;
    }
    if !(cfg!(feature = "diagnostics") || crate::cardzones::times()) {
        return;
    }
    LOCAL.with(|l| {
        let c = &l.counts[n as usize];
        c.set(c.get() + by);
        l.adds.set(l.adds.get() + 1);
        if l.adds.get() == TOGETHER {
            l.adds.set(0);
            for (total, mine) in TOTAL.iter().zip(&l.counts) {
                match mine.replace(0) {
                    0 => {}
                    v => {
                        total.fetch_add(v, Relaxed);
                    }
                }
            }
        }
    });
}

/// The counts since the last call with `seen`, per frame.
fn since(seen: &Mutex<[u64; COUNTS]>, frames: f64) -> [f64; COUNTS] {
    let mut seen = seen.lock().unwrap_or_else(|e| e.into_inner());
    std::array::from_fn(|i| {
        let now = TOTAL[i].load(Relaxed);
        let n = now.wrapping_sub(seen[i]);
        seen[i] = now;
        n as f64 / frames
    })
}

/// The counts as a report's text.
fn text(v: &[f64; COUNTS]) -> String {
    let at = |n: N| v[n as usize];
    format!(
        "{:.0} fills noted; lists built {:.0} of transient tables, {:.0} of persistent ones ({:.0} entries, {:.0} of \
         them views named by their bytes' place in the heap view; {:.1} views made of such bytes for a stage whose program \
         takes the entry as a slot alone, {:.1} of them for a program that takes every entry of the table so); binds of a standing list: {:.0} with nothing owed by the entries their stage reads ({:.0} of them with no entry of the \
         list owed: none read), {:.0} that made {:.0} entries readable; {:.0} standing lists taken again (a staged slot \
         may have moved), {:.0} with their entries' work owed again (bits emptied), {:.0} with their buffer objects' \
         entries' work owed again (a write lock on an object opened); {:.1} lists copied forward into a bind's scratch \
         chunk; {:.1} draws or dispatches dropped for a table nothing described; {:.1} fills whose layout has +10 or +12 \
         set; {:.0} transient lists built from the list of the fill before at their root slot, {:.0} entries carried \
         from it, {:.0} of those lists in its place (no word changed); root arguments at a bind, sent and not sent as \
         the host list had them: tables {:.0} and {:.0}, views {:.0} and {:.0}, blocks of constants {:.0} and {:.0}; \
         layout cache: {:.0} hits, {:.0} fallbacks{}",
        at(N::Fills),
        at(N::BuiltTransient),
        at(N::BuiltPersistent),
        at(N::Entries),
        at(N::Bytes),
        at(N::ByteViews),
        at(N::ByteViewsEvery),
        at(N::Found),
        at(N::Skipped),
        at(N::Worked),
        at(N::WorkedEntries),
        at(N::Retaken),
        at(N::Emptied),
        at(N::Opened),
        at(N::Copied),
        at(N::Dropped),
        at(N::OddLayouts),
        at(N::Carries),
        at(N::Carried),
        at(N::CarriesInPlace),
        at(N::RootTables),
        at(N::RootTablesSame),
        at(N::RootViews),
        at(N::RootViewsSame),
        at(N::RootConstants),
        at(N::RootConstantsSame),
        at(N::LayoutCacheHits),
        at(N::LayoutCacheMisses),
        carry_check_text(v),
    )
}

/// The check's counts, for [`text`].
fn carry_check_text(_v: &[f64; COUNTS]) -> String {
    #[cfg(feature = "diagnostics")]
    return format!(
        "; check: {:.0} carried words compared with the word a build finds, {:.3} different, {:.3} more a slot of \
         an ended set of views of per-frame memory, {:.3} layout cache body-change invalidations",
        _v[N::CarryCompared as usize],
        _v[N::CarryDifferent as usize],
        _v[N::CarrySetEnded as usize],
        _v[N::LayoutCacheMismatch as usize],
    );
    #[cfg(not(feature = "diagnostics"))]
    String::new()
}

/// The diagnostics report's line (`crate::descriptor::host::drawstat`).
#[cfg(feature = "diagnostics")]
pub(crate) fn line(frames: f64) {
    static SEEN: Mutex<[u64; COUNTS]> = Mutex::new([0; COUNTS]);
    tracing::debug!("  descriptor tables from the title's fills per frame: {}", text(&since(&SEEN, frames)));
}

/// Behind the report of the card's time (`LARP_CARD_TIMES`): the counts
/// since the last report, `frames` being the frames of that time.
pub(crate) fn report(frames: f64) {
    static SEEN: Mutex<[u64; COUNTS]> = Mutex::new([0; COUNTS]);
    tracing::info!(
        "descriptor tables from the title's fills (LARP_CARD_TIMES), per frame over {frames:.0} frames: {}",
        text(&since(&SEEN, frames))
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::thread;

    fn sample_persistent() -> Persistent {
        Persistent::from_tables(
            vec![Table { start: 0x2000, end: 0x2200, index: 2 }, Table { start: 0x1000, end: 0x1200, index: 0 }],
            vec![0xdead_0001, 0, 0xdead_0002, 0].into_boxed_slice(),
        )
    }

    #[test]
    fn written_ignores_zero_length_copies_even_inside_table() {
        let p = sample_persistent();
        p.written(0x1000, 0);
        p.written(0x1080, 0);
        p.written(0x11ff, 0);
        p.written(0x1200, 0);
        p.written(0x2100, 0);

        assert_eq!(p.writes(0), 0);
        assert_eq!(p.writes(2), 0);
    }

    #[test]
    fn written_tracks_overlaps_and_respects_half_open_bounds() {
        let p = sample_persistent();

        assert_eq!(p.at(0x1000), Some(0));
        assert_eq!(p.at(0x2000), Some(2));
        assert_eq!(p.at(0x1100), None);
        assert_eq!(p.writes(99), 0);

        // Touching exact boundaries or lying strictly in the gap must not invalidate.
        p.written(0x0e00, 0x200);
        p.written(0x1200, 0x800);
        p.written(0x2200, 0x200);
        assert_eq!(p.writes(0), 0);
        assert_eq!(p.writes(2), 0);

        // Partial overlap at start of table 0.
        p.written(0x0f00, 0x101);
        assert_eq!(p.writes(0), 1);
        assert_eq!(p.writes(2), 0);

        // Span crossing end of table 0 and start of table 2.
        p.written(0x11f0, 0x0e20);
        assert_eq!(p.writes(0), 2);
        assert_eq!(p.writes(1), 0);
        assert_eq!(p.writes(2), 1);
    }

    #[test]
    fn written_saturates_near_u64_max_without_wrapping_or_panicking() {
        let empty = Persistent::from_tables(Vec::new(), Box::new([]));
        empty.written(0, u64::MAX);
        assert_eq!(empty.writes(0), 0);

        let p = Persistent::from_tables(
            vec![
                Table { start: 0x1000, end: 0x1100, index: 1 },
                Table { start: u64::MAX - 0x40, end: u64::MAX - 0x10, index: 0 },
            ],
            vec![0xdead_0001, 0xdead_0002].into_boxed_slice(),
        );

        p.written(u64::MAX - 0x20, 0x100);
        assert_eq!(p.writes(0), 1);
        assert_eq!(p.writes(1), 0);

        // Starting at or after `high` must not invalidate the top table.
        p.written(u64::MAX - 0x10, 0x100);
        assert_eq!(p.writes(0), 1);
    }

    #[test]
    fn written_and_writes_publish_descriptor_payload_with_release_acquire() {
        let p = Arc::new(Persistent::from_tables(
            vec![Table { start: 0x4000, end: 0x4200, index: 0 }],
            vec![0xdead_0001].into_boxed_slice(),
        ));
        let descriptor = Arc::new(AtomicU64::new(0));
        let p_writer = Arc::clone(&p);
        let descriptor_writer = Arc::clone(&descriptor);

        let writer = thread::spawn(move || {
            for seq in 1..=64u64 {
                descriptor_writer.store(seq, Relaxed);
                p_writer.written(0x4000, 32);
                thread::yield_now();
            }
        });

        let mut observed = 0u64;
        while observed < 64 {
            let writes = p.writes(0);
            if writes > observed {
                let value = descriptor.load(Relaxed);
                assert!(value >= writes, "observed stale descriptor {value} for write generation {writes}");
                observed = writes;
            } else {
                thread::yield_now();
            }
        }

        writer.join().expect("writer thread completed");
    }

    #[repr(C)]
    struct FakeLayout<const N: usize> {
        prefix: [u8; 8],
        header: [u32; 4],
        words: [u32; N],
    }

    fn make_header(count: u16, b10: u8, b11: u8, b12: u8, b13: u8, b14: u8, b15: u8, h2: u32, h3: u32) -> [u32; 4] {
        [
            u32::from(count) | u32::from(b10) << 16 | u32::from(b11) << 24,
            u32::from(b12) | u32::from(b13) << 8 | u32::from(b14) << 16 | u32::from(b15) << 24,
            h2,
            h3,
        ]
    }

    fn slot_word(slot: u32) -> u32 {
        (slot & 0x3FF) << 16
    }

    #[test]
    fn layout_cache_hits_on_unchanged_header_and_matches_direct_parse() {
        let layout = FakeLayout {
            prefix: [0; 8],
            // count=8, transient SRV=2 (+11), UAV=1 (+13), CBV=2 (+15)
            header: make_header(8, 0, 2, 0, 1, 0, 2, 0x1122_3344, 0x5566_7788),
            // Include an out-of-bounds decoy slot (slot 9 >= count 8) that must be dropped.
            words: [slot_word(1), slot_word(9), slot_word(4), slot_word(0), slot_word(7)],
        };
        let ptr = std::ptr::from_ref(&layout) as u64;

        let mut direct = Vec::new();
        let direct_count = entries(Described::Transient(ptr), &mut direct).expect("valid transient layout");
        assert_eq!(direct_count, 8);
        assert_eq!(
            direct,
            vec![1 | SRV << CLASS_SHIFT, 4 | UAV << CLASS_SHIFT, 0 | CBV << CLASS_SHIFT, 7 | CBV << CLASS_SHIFT]
        );

        let mut cache = LayoutCache::default();
        let mut out = Vec::new();
        // SAFETY: `layout` is a valid local FakeLayout for the duration of the test.
        let (count1, hit1) = unsafe { cache.entries_at(ptr, false, &mut out) };
        assert!(!hit1, "first lookup must miss and populate the cache");
        assert_eq!(count1, direct_count);
        assert_eq!(out, direct);

        out.clear();
        // SAFETY: as above.
        let (count2, hit2) = unsafe { cache.entries_at(ptr, false, &mut out) };
        assert!(hit2, "second lookup with unchanged 16-byte header must hit");
        assert_eq!(count2, direct_count);
        assert_eq!(out, direct);

        // High-level `entries()` wrapper returns identical results and handles None/null.
        out.clear();
        assert_eq!(cache.entries(Described::Transient(ptr), &mut out), Some(direct_count));
        assert_eq!(out, direct);
        out.clear();
        assert_eq!(cache.entries(Described::None, &mut out), None);
        assert_eq!(cache.entries(Described::Transient(0), &mut out), None);
    }

    #[test]
    fn layout_cache_invalidates_when_any_header_word_changes() {
        let mut layout = FakeLayout {
            prefix: [0; 8],
            header: make_header(6, 0, 1, 0, 1, 0, 1, 0xAAAA_0001, 0xBBBB_0002),
            words: [slot_word(0), slot_word(2), slot_word(5), slot_word(3)],
        };
        let mut cache = LayoutCache::default();
        let mut out = Vec::new();

        // Populate cache.
        let ptr = std::ptr::from_ref(&layout) as u64;
        // SAFETY: `layout` is a valid local FakeLayout.
        let (c0, hit0) = unsafe { cache.entries_at(ptr, false, &mut out) };
        assert!(!hit0);
        assert_eq!(c0, 6);
        assert_eq!(out, vec![0 | SRV << CLASS_SHIFT, 2 | UAV << CLASS_SHIFT, 5 | CBV << CLASS_SHIFT]);

        // Mutate header[0] (slot count 6 -> 10, SRV run 1 -> 2).
        layout.header = make_header(10, 0, 2, 0, 1, 0, 1, 0xAAAA_0001, 0xBBBB_0002);
        let ptr = std::ptr::from_ref(&layout) as u64;
        out.clear();
        // SAFETY: `layout` has 4 words, matching 2 + 1 + 1.
        let (c1, hit1) = unsafe { cache.entries_at(ptr, false, &mut out) };
        assert!(!hit1, "changing header[0] must invalidate the cache");
        assert_eq!(c1, 10);
        assert_eq!(
            out,
            vec![0 | SRV << CLASS_SHIFT, 2 | SRV << CLASS_SHIFT, 5 | UAV << CLASS_SHIFT, 3 | CBV << CLASS_SHIFT]
        );

        // Mutate header[1] (reserved byte +14).
        layout.header = make_header(10, 0, 2, 0, 1, 1, 1, 0xAAAA_0001, 0xBBBB_0002);
        let ptr = std::ptr::from_ref(&layout) as u64;
        out.clear();
        // SAFETY: as above.
        let (_, hit2) = unsafe { cache.entries_at(ptr, false, &mut out) };
        assert!(!hit2, "changing header[1] must invalidate the cache");

        // Mutate header[2] (+16..+20) and change entry words alongside it.
        layout.header = make_header(10, 0, 2, 0, 1, 1, 1, 0xAAAA_0002, 0xBBBB_0002);
        layout.words[0] = slot_word(9);
        let ptr = std::ptr::from_ref(&layout) as u64;
        out.clear();
        // SAFETY: as above.
        let (_, hit3) = unsafe { cache.entries_at(ptr, false, &mut out) };
        assert!(!hit3, "changing header[2] must invalidate the cache");
        assert_eq!(out[0], 9 | SRV << CLASS_SHIFT);

        // Mutate header[3] (+20..+24) and change entry words alongside it.
        layout.header = make_header(10, 0, 2, 0, 1, 1, 1, 0xAAAA_0002, 0xBBBB_0003);
        layout.words[3] = slot_word(8);
        let ptr = std::ptr::from_ref(&layout) as u64;
        out.clear();
        // SAFETY: as above.
        let (_, hit4) = unsafe { cache.entries_at(ptr, false, &mut out) };
        assert!(!hit4, "changing header[3] must invalidate the cache");
        assert_eq!(out[3], 8 | CBV << CLASS_SHIFT);

        // Next lookup with unchanged header hits again; clear() forces a miss.
        out.clear();
        // SAFETY: as above.
        let (_, hit5) = unsafe { cache.entries_at(ptr, false, &mut out) };
        assert!(hit5);
        cache.clear();
        out.clear();
        // SAFETY: as above.
        let (_, hit6) = unsafe { cache.entries_at(ptr, false, &mut out) };
        assert!(!hit6, "clear() must invalidate cached layouts");
    }

    #[test]
    fn layout_cache_distinguishes_transient_and_persistent_modes() {
        let layout = FakeLayout {
            prefix: [0; 8],
            // +10=1, +11=1 (transient SRV=1, persistent SRV=2), +12=1, +13=0 (transient UAV=0, persistent UAV=1), +15=1
            header: make_header(8, 1, 1, 1, 0, 0, 1, 0, 0),
            words: [slot_word(0), slot_word(1), slot_word(2), slot_word(3)],
        };
        let ptr = std::ptr::from_ref(&layout) as u64;
        let mut cache = LayoutCache::default();
        let mut transient = Vec::new();
        let mut persistent = Vec::new();

        // SAFETY: `layout` has 4 entry words, covering both transient (2) and persistent (4) runs.
        let (tc, thit) = unsafe { cache.entries_at(ptr, false, &mut transient) };
        let (pc, phit) = unsafe { cache.entries_at(ptr, true, &mut persistent) };
        assert!(!thit && !phit);
        assert_eq!(tc, 8);
        assert_eq!(pc, 8);
        assert_eq!(transient, vec![0 | SRV << CLASS_SHIFT, 1 | CBV << CLASS_SHIFT]);
        assert_eq!(
            persistent,
            vec![
                0 | SRV << CLASS_SHIFT,
                1 | SRV << CLASS_SHIFT,
                2 | UAV << CLASS_SHIFT,
                3 | CBV << CLASS_SHIFT,
            ]
        );
    }

    #[test]
    fn layout_cache_invalidates_when_body_changes_under_same_header() {
        let mut layout = FakeLayout {
            prefix: [0; 8],
            header: make_header(8, 0, 1, 0, 0, 0, 1, 0x1, 0x2),
            words: [slot_word(1), slot_word(2)],
        };
        let mut cache = LayoutCache::default();
        let mut out = Vec::new();
        let ptr = std::ptr::from_ref(&layout) as u64;
        // SAFETY: valid local layout.
        let (count1, hit1) = unsafe { cache.entries_at(ptr, false, &mut out) };
        assert!(!hit1, "cold lookup must miss");
        assert_eq!(count1, 8);
        assert_eq!(out, vec![1 | SRV << CLASS_SHIFT, 2 | CBV << CLASS_SHIFT]);

        out.clear();
        // SAFETY: valid local layout.
        let (count2, hit2) = unsafe { cache.entries_at(ptr, false, &mut out) };
        assert!(hit2, "unchanged layout must hit");
        assert_eq!(count2, 8);
        assert_eq!(out, vec![1 | SRV << CLASS_SHIFT, 2 | CBV << CLASS_SHIFT]);

        #[cfg(feature = "diagnostics")]
        let before = TOTAL[N::LayoutCacheMismatch as usize].load(Relaxed);

        // Mutate an entry word without changing the 16-byte header.
        layout.words[0] = slot_word(5);
        let ptr = std::ptr::from_ref(&layout) as u64;
        out.clear();
        // SAFETY: valid local layout; raw-byte verification must invalidate and reparse cleanly.
        let (count3, hit3) = unsafe { cache.entries_at(ptr, false, &mut out) };
        assert!(!hit3, "mutating entry words under an unchanged header must invalidate the cache");
        assert_eq!(count3, 8);
        assert_eq!(out, vec![5 | SRV << CLASS_SHIFT, 2 | CBV << CLASS_SHIFT]);

        #[cfg(feature = "diagnostics")]
        assert!(
            TOTAL[N::LayoutCacheMismatch as usize].load(Relaxed) > before,
            "body-change invalidation must increment LayoutCacheMismatch"
        );

        // Subsequent lookup with the updated body must hit and serve the updated entries.
        out.clear();
        // SAFETY: valid local layout.
        let (count4, hit4) = unsafe { cache.entries_at(ptr, false, &mut out) };
        assert!(hit4, "subsequent lookup after reparse must hit");
        assert_eq!(count4, 8);
        assert_eq!(out, vec![5 | SRV << CLASS_SHIFT, 2 | CBV << CLASS_SHIFT]);
    }

    #[test]
    fn layout_cache_handles_empty_runs() {
        let layout = FakeLayout::<0> {
            prefix: [0; 8],
            header: make_header(4, 0, 0, 0, 0, 0, 0, 0x1234, 0x5678),
            words: [],
        };
        let ptr = std::ptr::from_ref(&layout) as u64;
        assert_eq!(layout_word_count(false, layout.header), 0);
        assert_eq!(layout_word_count(true, layout.header), 0);

        let mut direct = Vec::new();
        assert_eq!(entries(Described::Transient(ptr), &mut direct), Some(4));
        assert!(direct.is_empty());

        let mut cache = LayoutCache::default();
        let mut out = Vec::new();
        // SAFETY: valid local layout with zero declared entry words.
        let (c1, hit1) = unsafe { cache.entries_at(ptr, false, &mut out) };
        assert!(!hit1);
        assert_eq!(c1, 4);
        assert!(out.is_empty());

        // SAFETY: as above.
        let (c2, hit2) = unsafe { cache.entries_at(ptr, false, &mut out) };
        assert!(hit2);
        assert_eq!(c2, 4);
        assert!(out.is_empty());

        // SAFETY: as above, persistent mode with zero declared entry words.
        let (c3, hit3) = unsafe { cache.entries_at(ptr, true, &mut out) };
        assert!(!hit3);
        assert_eq!(c3, 4);
        assert!(out.is_empty());

        // SAFETY: as above.
        let (c4, hit4) = unsafe { cache.entries_at(ptr, true, &mut out) };
        assert!(hit4);
        assert_eq!(c4, 4);
        assert!(out.is_empty());
    }

    #[test]
    fn layout_cache_clear_trims_oversized_raw_bytes_capacity() {
        // 1100 words = 4400 bytes > LAYOUT_ENTRY_KEEP_BYTES (4096).
        let big = FakeLayout {
            prefix: [0; 8],
            header: make_header(1200, 255, 255, 255, 255, 0, 80, 0, 0),
            words: std::array::from_fn::<u32, 1100, _>(|i| slot_word((i % 1024) as u32)),
        };
        let big_ptr = std::ptr::from_ref(&big) as u64;
        assert_eq!(layout_word_count(true, big.header), 1100);

        let mut cache = LayoutCache::default();
        let mut out = Vec::new();
        // SAFETY: valid local layout with 1100 entry words.
        let (count, hit) = unsafe { cache.entries_at(big_ptr, true, &mut out) };
        assert!(!hit);
        assert_eq!(count, 1200);
        assert_eq!(out.len(), 1100);

        let big_slot = LayoutCache::slot_index(big_ptr, true);
        assert!(cache.slots[big_slot].raw_bytes.capacity() > LAYOUT_ENTRY_KEEP_BYTES);
        assert!(cache.slots[big_slot].entries.capacity() * std::mem::size_of::<u32>() > LAYOUT_ENTRY_KEEP_BYTES);

        cache.clear();
        assert_eq!(cache.filled, 0);
        assert_eq!(cache.slots[big_slot].layout, 0);
        assert_eq!(cache.slots[big_slot].raw_bytes.capacity(), 0);
        assert_eq!(cache.slots[big_slot].entries.capacity(), 0);

        // Positive control: small layout buffers stay retained across clear().
        let small = FakeLayout {
            prefix: [0; 8],
            header: make_header(8, 0, 1, 0, 0, 0, 1, 0, 0),
            words: [slot_word(1), slot_word(2)],
        };
        let small_ptr = std::ptr::from_ref(&small) as u64;
        out.clear();
        // SAFETY: valid local layout with 2 entry words.
        let (_, hit_small) = unsafe { cache.entries_at(small_ptr, false, &mut out) };
        assert!(!hit_small);

        let small_slot = LayoutCache::slot_index(small_ptr, false);
        let raw_cap = cache.slots[small_slot].raw_bytes.capacity();
        let ent_cap = cache.slots[small_slot].entries.capacity();
        assert!(raw_cap >= 8 && raw_cap <= LAYOUT_ENTRY_KEEP_BYTES);
        assert!(ent_cap >= 2 && ent_cap * std::mem::size_of::<u32>() <= LAYOUT_ENTRY_KEEP_BYTES);

        cache.clear();
        assert_eq!(cache.slots[small_slot].layout, 0);
        assert!(cache.slots[small_slot].raw_bytes.is_empty());
        assert_eq!(cache.slots[small_slot].raw_bytes.capacity(), raw_cap);
        assert!(cache.slots[small_slot].entries.is_empty());
        assert_eq!(cache.slots[small_slot].entries.capacity(), ent_cap);
    }

    #[test]
    fn report_text_includes_layout_cache_hits_and_fallbacks() {
        let mut counts = [0.0; COUNTS];
        counts[N::LayoutCacheHits as usize] = 123.0;
        counts[N::LayoutCacheMisses as usize] = 7.0;
        let line = text(&counts);
        assert!(line.contains("layout cache: 123 hits, 7 fallbacks"), "{line}");
    }
}
