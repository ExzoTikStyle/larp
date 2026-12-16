//! What every console graphics object starts with: a function table
//! pointer, bookkeeping bits and a reference count. Tables begin with
//! IUnknown's three slots. Our objects are static and never destroyed.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};

pub type HRESULT = i32;
pub const S_OK: HRESULT = 0;
pub(crate) const S_FALSE: HRESULT = 1;
pub(crate) const E_NOTIMPL: HRESULT = 0x8000_4001_u32 as i32;
pub(crate) const E_NOINTERFACE: HRESULT = 0x8000_4002_u32 as i32;
pub(crate) const E_POINTER: HRESULT = 0x8000_4003_u32 as i32;
pub(crate) const E_INVALIDARG: HRESULT = 0x8007_0057_u32 as i32;
pub(crate) const E_OUTOFMEMORY: HRESULT = 0x8007_000E_u32 as i32;
/// What D3D and DXGI return for a missing item (adapter, output, private
/// data).
pub(crate) const NOT_FOUND: HRESULT = 0x887A_0002_u32 as i32;
pub(crate) const MORE_DATA: HRESULT = 0x887A_0003_u32 as i32;

pub type Iid = [u8; 16];

/// An interface id from its text form's fields, in memory order.
pub const fn guid(a: u32, b: u16, c: u16, d: [u8; 8]) -> Iid {
    let (a, b, c) = (a.to_le_bytes(), b.to_le_bytes(), c.to_le_bytes());
    [
        a[0], a[1], a[2], a[3], b[0], b[1], c[0], c[1], d[0], d[1], d[2], d[3], d[4], d[5], d[6],
        d[7],
    ]
}

pub fn guid_text(g: &Iid) -> String {
    let a = u32::from_le_bytes([g[0], g[1], g[2], g[3]]);
    let b = u16::from_le_bytes([g[4], g[5]]);
    let c = u16::from_le_bytes([g[6], g[7]]);
    let d: String = g[8..].iter().map(|x| format!("{x:02x}")).collect();
    format!("{a:08x}-{b:04x}-{c:04x}-{}-{}", &d[..4], &d[4..])
}

#[repr(C)]
pub struct Object {
    functions: *const *const (),
    /// Device index (bits 0-2) and bookkeeping bits; all zero.
    bits: u32,
    refs: AtomicU32,
}
// SAFETY: the table is static and immutable; the count is atomic.
unsafe impl Sync for Object {}

impl Object {
    pub(crate) const fn new<const N: usize>(table: &'static Table<N>) -> Self {
        Object {
            functions: table.0.as_ptr(),
            bits: 0,
            refs: AtomicU32::new(0),
        }
    }

    /// The object's function table: which kind of object it is.
    pub(crate) fn table(&self) -> *const *const () {
        self.functions
    }
}

pub(crate) type This = *const Object;

#[repr(transparent)]
pub(crate) struct Table<const N: usize>(pub [*const (); N]);
// SAFETY: function addresses only.
unsafe impl<const N: usize> Sync for Table<N> {}

pub(crate) extern "system" fn add_ref(this: This) -> u32 {
    // SAFETY: `this` is one of our objects.
    unsafe { &*this }.refs.fetch_add(1, Ordering::Relaxed) + 1
}

pub(crate) extern "system" fn release(this: This) -> u32 {
    // SAFETY: `this` is one of our objects.
    let refs = &unsafe { &*this }.refs;
    let _ = refs.try_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_sub(1));
    refs.load(Ordering::Relaxed)
}

/// Takes a reference to an object the title may be releasing on another
/// thread: one more, and `true`, while any is left; `false`, and the count
/// left at 0, once the last is gone.
///
/// The caller found `this` in a table and still holds that table's lock,
/// and the object's release takes it off the table under the same lock
/// before the object is dropped ([`release_boxed_after`]): so the count is
/// readable here, whichever the answer. After `false` the object is not
/// touched again; after `true` the reference is the caller's to give back,
/// through the object's own release.
pub(crate) fn add_ref_alive(this: This) -> bool {
    // SAFETY: the object is not freed while the caller holds its table's
    // lock (above). The reference made is to the count alone, an atomic:
    // none to the object, which its last release is about to own.
    let refs = unsafe { &(*this).refs };
    // Relaxed, as in `add_ref`: the count's own order decides alone between
    // this and the last release's decrement (that one frees only if it took
    // the count from 1 to 0, and this one adds only to a count above 0);
    // what is read of the object is ordered by the table's lock.
    refs.try_update(Ordering::Relaxed, Ordering::Relaxed, |n| if n == 0 { None } else { n.checked_add(1) }).is_ok()
}

/// Answers an interface query (or any call handing out an object): a new
/// reference to `found`, or null and `E_NOINTERFACE`.
pub(crate) fn answer(kind: usize, iid: *const Iid, found: Option<This>, out: *mut This) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    let hr = match found {
        Some(object) => {
            add_ref(object);
            // SAFETY: checked non-null; the title passes room for a pointer.
            unsafe { out.write(object) };
            return S_OK;
        }
        None => E_NOINTERFACE,
    };
    // SAFETY: the title passes an interface id (null is tolerated).
    let iid = unsafe { iid.as_ref() }.map(guid_text).unwrap_or_default();
    tracing::warn!(object = KINDS[kind], %iid, "interface: not known, none is given");
    // SAFETY: checked non-null.
    unsafe { out.write(std::ptr::null()) };
    hr
}

/// Whether `iid` is one of `known`.
pub(crate) fn is(iid: *const Iid, known: &[Iid]) -> bool {
    // SAFETY: the title passes an interface id (null is tolerated).
    unsafe { iid.as_ref() }.is_some_and(|i| known.contains(i))
}

/// Hands a new object to the title as one of `known`, or drops it. `T`
/// starts with its `Object`; its table's release slot is
/// [`release_boxed::<T>`].
pub(crate) fn hand_out<T>(
    kind: usize,
    object: Box<T>,
    iid: *const Iid,
    known: &[Iid],
    out: *mut This,
) -> HRESULT {
    if !is(iid, known) {
        return answer(kind, iid, None, out);
    }
    if out.is_null() {
        // Asked only whether creation would succeed.
        return S_FALSE;
    }
    answer(kind, iid, Some(Box::into_raw(object).cast()), out)
}

/// Release for objects made by [`hand_out`]: the last reference frees it.
pub(crate) fn release_boxed<T>(this: This) -> u32 {
    release_boxed_held::<T, ()>(this, || ())
}

/// [`release_boxed`] for an object that others find by its address in a
/// list of their own: at the last reference, and only then, `hold` is
/// called before the object is freed and what it returns is dropped after
/// (the locks under which those others read the object, the object taken
/// off their list under them).
pub(crate) fn release_boxed_held<T, G>(this: This, hold: impl FnOnce() -> G) -> u32 {
    // SAFETY: `this` is the header of a boxed `T`.
    let refs = &unsafe { &*this }.refs;
    match refs.try_update(Ordering::AcqRel, Ordering::Acquire, |n| n.checked_sub(1)) {
        Ok(1) => {
            let held = hold();
            let addr = this as usize;
            if PRIVATE_LEN.load(Ordering::Acquire) != 0 {
                remove_private_data(addr);
            }
            if NAMED_LEN.load(Ordering::Acquire) != 0 {
                remove_title_name(addr);
            }
            // SAFETY: that was the last reference to a `Box<T>`.
            drop(unsafe { Box::from_raw(this.cast_mut().cast::<T>()) });
            drop(held);
            0
        }
        Ok(n) => n - 1,
        Err(_) => 0,
    }
}

/// [`release_boxed`] for an object that others find by its address in a
/// table: at the last reference, and only then, `before_drop` is called with
/// it, to take it off that table under the table's lock, before the box that
/// owns it exists again. From the box on nothing else may refer to the
/// object, not even to read its count, so leaving the table in `T`'s own
/// drop would be too late. ([`release_boxed_held`] also keeps the locks
/// until the object is freed.)
pub(crate) fn release_boxed_after<T>(this: This, before_drop: impl FnOnce(This)) -> u32 {
    release_boxed_held::<T, ()>(this, || before_drop(this))
}

/// Private data of every object, by object address and id.
static PRIVATE: Mutex<BTreeMap<(usize, Iid), Vec<u8>>> = Mutex::new(BTreeMap::new());
static PRIVATE_LEN: AtomicUsize = AtomicUsize::new(0);

fn private_data() -> std::sync::MutexGuard<'static, BTreeMap<(usize, Iid), Vec<u8>>> {
    PRIVATE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Removes all private-data entries belonging to `addr` in O(log N + k)
/// without scanning unrelated objects or allocating.
fn remove_private_data_from(map: &mut BTreeMap<(usize, Iid), Vec<u8>>, addr: usize) -> usize {
    let mut removed = 0usize;
    let range = (addr, [0u8; 16])..=(addr, [u8::MAX; 16]);
    while let Some(key) = map.range(range.clone()).next().map(|(&k, _)| k) {
        map.remove(&key);
        removed += 1;
    }
    removed
}

fn remove_private_data(addr: usize) {
    let mut map = private_data();
    if remove_private_data_from(&mut map, addr) != 0 {
        PRIVATE_LEN.store(map.len(), Ordering::Release);
    }
}

extern "system" fn get_private_data(
    this: This,
    id: *const Iid,
    size: *mut u32,
    data: *mut u8,
) -> HRESULT {
    // SAFETY: the title passes an id and its buffer size (null is tolerated).
    let (Some(id), Some(size)) = (unsafe { (id.as_ref(), size.as_mut()) }) else {
        return E_INVALIDARG;
    };
    if PRIVATE_LEN.load(Ordering::Acquire) == 0 {
        *size = 0;
        return NOT_FOUND;
    }
    let map = private_data();
    let Some(value) = map.get(&(this as usize, *id)) else {
        *size = 0;
        return NOT_FOUND;
    };
    let len = value.len() as u32;
    let room = std::mem::replace(size, len);
    if data.is_null() {
        return S_OK;
    }
    if room < len {
        return MORE_DATA;
    }
    // SAFETY: the buffer holds `room` >= `len` bytes.
    unsafe { data.copy_from_nonoverlapping(value.as_ptr(), value.len()) };
    S_OK
}

/// Null data removes the entry.
extern "system" fn set_private_data(
    this: This,
    id: *const Iid,
    size: u32,
    data: *const u8,
) -> HRESULT {
    // SAFETY: the title passes an id (null is tolerated).
    let Some(&id) = (unsafe { id.as_ref() }) else {
        return E_INVALIDARG;
    };
    let mut map = private_data();
    if data.is_null() {
        map.remove(&(this as usize, id));
    } else {
        // SAFETY: the title passes `size` bytes.
        let value = unsafe { std::slice::from_raw_parts(data, size as usize) };
        map.insert((this as usize, id), value.to_vec());
    }
    PRIVATE_LEN.store(map.len(), Ordering::Release);
    S_OK
}

/// Fills a D3D12 table's object methods: private data and name (setting
/// an interface as private data stays unwritten).
pub(crate) const fn d3d12_object<const N: usize>(mut f: [*const (); N]) -> [*const (); N] {
    f[3] = get_private_data as *const (); // 0x18
    f[4] = set_private_data as *const (); // 0x20
    f[6] = set_name as *const (); // 0x30
    f
}

/// The names the title gave its objects, by object, while host objects are
/// named (`crate::host::names_on`): each is taken by the naming of the
/// object's host copy ([`title_name`]) or cleared when the object is released.
static NAMED: std::sync::Mutex<Option<std::collections::HashMap<usize, String>>> = std::sync::Mutex::new(None);
static NAMED_LEN: AtomicUsize = AtomicUsize::new(0);

fn remove_title_name(addr: usize) -> Option<String> {
    let mut named = NAMED.lock().unwrap_or_else(|e| e.into_inner());
    let map = named.as_mut()?;
    let removed = map.remove(&addr);
    if removed.is_some() {
        NAMED_LEN.store(map.len(), Ordering::Release);
    }
    removed
}

/// The name the title gave object `this`, once: for the name of its host
/// copy. (Taken, not read: an object that ends with its name still here
/// is also cleared on release so it cannot alias a new object at the same
/// address.)
pub(crate) fn title_name(this: This) -> Option<String> {
    if NAMED_LEN.load(Ordering::Acquire) == 0 {
        return None;
    }
    remove_title_name(this as usize)
}

/// The object methods' name setter: names reach our log, and the host copy
/// made after it where host objects are named.
pub(crate) extern "system" fn set_name(this: This, name: *const u16) -> HRESULT {
    let names_on = crate::host::names_on();
    if !names_on && !tracing::enabled!(tracing::Level::TRACE) {
        return S_OK;
    }
    let name = if name.is_null() {
        String::new()
    } else {
        // SAFETY: a non-null name is NUL-terminated UTF-16.
        let len = (0..).take_while(|&i| unsafe { *name.add(i) } != 0).count();
        // SAFETY: `len` units were just read.
        String::from_utf16_lossy(unsafe { std::slice::from_raw_parts(name, len) })
    };
    tracing::trace!(object = ?this, %name, "object: named");
    if names_on && !name.is_empty() {
        static COUNTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !COUNTED.swap(true, std::sync::atomic::Ordering::Relaxed) {
            tracing::debug!(%name, "object names: the title names its objects, the first");
        }
        let mut named = NAMED.lock().unwrap_or_else(|e| e.into_inner());
        let map = named.get_or_insert_default();
        map.insert(this as usize, name);
        NAMED_LEN.store(map.len(), Ordering::Release);
    }
    S_OK
}

/// The device-child method: the device that made the object, as any of
/// the interfaces the device itself answers to.
pub(crate) extern "system" fn parent_device(_: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let device = crate::device::device();
    answer(
        DEVICE,
        iid,
        crate::device::is_device(iid).then_some(device),
        out,
    )
}

pub(crate) const DEVICE: usize = 0;
pub(crate) const DXGI_DEVICE: usize = 1;
pub(crate) const ADAPTER: usize = 2;
pub(crate) const FACTORY: usize = 3;
pub(crate) const OUTPUT: usize = 4;
pub(crate) const HEAP: usize = 5;
pub(crate) const RESOURCE: usize = 6;
pub(crate) const FENCE: usize = 7;
pub(crate) const QUEUE: usize = 8;
pub(crate) const ALLOCATOR: usize = 9;
pub(crate) const LIST: usize = 10;
pub(crate) const DESCRIPTOR_HEAP: usize = 11;
pub(crate) const ROOT_SIGNATURE: usize = 12;
pub(crate) const QUERY_HEAP: usize = 13;
pub(crate) const COMMAND_SIGNATURE: usize = 14;
pub(crate) const PIPELINE: usize = 15;
const KINDS: [&str; 16] = [
    "device",
    "DXGI device",
    "adapter",
    "factory",
    "output",
    "heap",
    "resource",
    "fence",
    "command queue",
    "command allocator",
    "command list",
    "descriptor heap",
    "root signature",
    "query heap",
    "command signature",
    "pipeline state",
];

const MAX_SLOTS: usize = 160;

/// Which unwritten slots have been reported; each is logged once.
static REPORTED: [[AtomicBool; MAX_SLOTS]; KINDS.len()] =
    [const { [const { AtomicBool::new(false) }; MAX_SLOTS] }; KINDS.len()];

/// Logged once per slot, with the caller's offset in its module (the title
/// image for title calls). Wrong for a slot that returns a value instead of
/// an `HRESULT`.
extern "system" fn missing<const KIND: usize, const SLOT: usize>() -> HRESULT {
    if !REPORTED[KIND][SLOT].swap(true, Ordering::Relaxed) {
        tracing::warn!(
            object = KINDS[KIND],
            slot = format_args!("{:#x}", SLOT * 8),
            caller = caller(),
            "method: not implemented"
        );
    }
    E_NOTIMPL
}

/// The return address of whoever called our caller, as `+offset` into its
/// module.
#[inline(never)]
fn caller() -> String {
    use windows_sys::Win32::System::Diagnostics::Debug::RtlCaptureStackBackTrace;
    use windows_sys::Win32::System::LibraryLoader::{
        GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
        GetModuleHandleExW,
    };
    let mut frame = std::ptr::null_mut();
    // SAFETY: room for one frame; skips this function and its caller.
    if unsafe { RtlCaptureStackBackTrace(2, 1, &mut frame, std::ptr::null_mut()) } == 1 {
        let mut module = std::ptr::null_mut();
        // SAFETY: looks up the module holding the address, no reference.
        let found = unsafe {
            GetModuleHandleExW(
                GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS
                    | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                frame as *const u16,
                &mut module,
            )
        };
        if found != 0 {
            return format!("+{:#x}", frame as usize - module as usize);
        }
        return format!("{frame:?}");
    }
    String::new()
}

/// Accepts and ignores (debug-only settings).
pub(crate) extern "system" fn ignore() -> HRESULT {
    S_OK
}

macro_rules! missing {
    ($kind:ident; $($slot:literal)*) => { [$(missing::<$kind, $slot> as *const ()),*] };
}

/// A table of `N` slots that log and fail; callers fill in what they have.
/// Tables are made longer than the interfaces we know, so that a method a
/// newer title adds logs instead of jumping into whatever follows the table.
pub(crate) const fn missing_table<const KIND: usize, const N: usize>() -> [*const (); N] {
    let all = missing!(KIND;
        0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31
        32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 48 49 50 51 52 53 54 55 56 57 58 59 60
        61 62 63 64 65 66 67 68 69 70 71 72 73 74 75 76 77 78 79 80 81 82 83 84 85 86 87 88 89
        90 91 92 93 94 95 96 97 98 99 100 101 102 103 104 105 106 107 108 109 110 111 112 113
        114 115 116 117 118 119 120 121 122 123 124 125 126 127 128 129 130 131 132 133 134 135
        136 137 138 139 140 141 142 143 144 145 146 147 148 149 150 151 152 153 154 155 156 157
        158 159
    );
    assert!(N <= all.len());
    let mut table = [std::ptr::null(); N];
    let mut i = 0;
    while i < N {
        table[i] = all[i];
        i += 1;
    }
    table[1] = add_ref as *const ();
    table[2] = release as *const ();
    table
}

#[cfg(test)]
mod tests {
    use super::*;

    #[repr(C)]
    struct Dummy {
        header: Object,
        value: u64,
    }

    static DUMMY_TABLE: Table<8> = Table([std::ptr::null(); 8]);

    #[test]
    fn remove_private_data_from_removes_only_target_object_entries() {
        let mut map = BTreeMap::new();
        let id_a = guid(1, 2, 3, [4; 8]);
        let id_b = guid(5, 6, 7, [8; 8]);
        let id_max = [u8::MAX; 16];
        let id_zero = [0u8; 16];

        map.insert((0x1000, id_a), vec![1]);
        map.insert((0x2000, id_zero), vec![2]);
        map.insert((0x2000, id_a), vec![3]);
        map.insert((0x2000, id_b), vec![4]);
        map.insert((0x2000, id_max), vec![5]);
        map.insert((0x3000, id_a), vec![6]);

        assert_eq!(remove_private_data_from(&mut map, 0x2000), 4);
        assert_eq!(map.len(), 2);
        assert_eq!(map.get(&(0x1000, id_a)).map(Vec::as_slice), Some(&[1][..]));
        assert_eq!(map.get(&(0x3000, id_a)).map(Vec::as_slice), Some(&[6][..]));
        assert_eq!(remove_private_data_from(&mut map, 0x2000), 0);
    }

    #[test]
    fn release_boxed_cleans_up_private_data_and_stale_title_name() {
        let obj = Box::into_raw(Box::new(Dummy {
            header: Object::new(&DUMMY_TABLE),
            value: 0xDEAD_BEEF,
        }));
        let this = obj.cast::<Object>() as This;
        assert_eq!(add_ref(this), 1);

        let id1 = guid(0x11, 0x22, 0x33, [0x44; 8]);
        let id2 = guid(0x55, 0x66, 0x77, [0x88; 8]);
        let payload = [1u8, 2, 3, 4];
        assert_eq!(set_private_data(this, &id1, payload.len() as u32, payload.as_ptr()), S_OK);
        assert_eq!(set_private_data(this, &id2, payload.len() as u32, payload.as_ptr()), S_OK);

        // Insert a name directly into NAMED to verify release removes it even if host naming was off.
        {
            let mut named = NAMED.lock().unwrap_or_else(|e| e.into_inner());
            let map = named.get_or_insert_default();
            map.insert(this as usize, String::from("transient_obj"));
            NAMED_LEN.store(map.len(), Ordering::Release);
        }

        let mut len = 4u32;
        let mut out = [0u8; 4];
        assert_eq!(get_private_data(this, &id1, &mut len, out.as_mut_ptr()), S_OK);
        assert_eq!(out, payload);

        // Last release frees the object and removes both private data and stale title name.
        assert_eq!(release_boxed::<Dummy>(this), 0);
        assert_eq!(title_name(this), None);

        let mut check_len = 4u32;
        assert_eq!(get_private_data(this, &id1, &mut check_len, out.as_mut_ptr()), NOT_FOUND);
        assert_eq!(check_len, 0);
        assert_eq!(get_private_data(this, &id2, &mut check_len, out.as_mut_ptr()), NOT_FOUND);
    }

    /// A reference is taken only while one is left: none once the count is
    /// 0 (the last release frees the object then), and one more on a live
    /// object. The count is read back through `add_ref` and `release`.
    #[test]
    fn add_ref_alive_refuses_a_released_object() {
        let object = Object::new(&DUMMY_TABLE);
        let this: This = &object;
        assert!(!add_ref_alive(this), "a count of 0 is refused");
        assert_eq!(add_ref(this), 1, "the refused call left the count at 0");
        assert!(add_ref_alive(this), "a count of 1 takes one more");
        assert_eq!(release(this), 1, "the count was 2");
        assert_eq!(release(this), 0);
        assert!(!add_ref_alive(this), "released again, it is refused again");
        // A full count is refused too, not wrapped to 0.
        object.refs.store(u32::MAX, Ordering::Relaxed);
        assert!(!add_ref_alive(this));
        assert_eq!(object.refs.load(Ordering::Relaxed), u32::MAX);
    }

    /// The last release calls `before_drop` with the object still whole and
    /// its count at 0, then drops it; a release that leaves a reference
    /// calls neither.
    #[test]
    fn release_boxed_after_calls_back_before_the_object_is_dropped() {
        use std::cell::RefCell;
        thread_local! {
            static SEEN: RefCell<Vec<&'static str>> = const { RefCell::new(Vec::new()) };
        }
        #[repr(C)]
        struct Told {
            header: Object,
            value: u64,
        }
        impl Drop for Told {
            fn drop(&mut self) {
                SEEN.with_borrow_mut(|s| s.push("dropped"));
            }
        }
        let boxed = Box::into_raw(Box::new(Told { header: Object::new(&DUMMY_TABLE), value: 0xDEAD_BEEF }));
        let this: This = boxed.cast_const().cast();
        assert_eq!((add_ref(this), add_ref(this)), (1, 2));
        let last = |dead: This| {
            assert!(std::ptr::eq(dead, this));
            assert!(!add_ref_alive(dead), "the count is 0: no one takes a reference now");
            // SAFETY: not yet dropped, which this test is about.
            assert_eq!(unsafe { (*dead.cast::<Told>()).value }, 0xDEAD_BEEF);
            SEEN.with_borrow_mut(|s| s.push("before"));
        };
        assert_eq!(release_boxed_after::<Told>(this, last), 1);
        assert!(SEEN.with_borrow(Vec::is_empty), "a reference is left");
        assert_eq!(release_boxed_after::<Told>(this, last), 0);
        assert_eq!(SEEN.take(), ["before", "dropped"]);
    }

    #[test]
    #[ignore]
    fn bench_release_private_data_and_set_name() {
        use std::hint::black_box;
        use std::time::Instant;

        // 1. O(N) retain vs O(log N + k) range removal when PRIVATE has 4,096 unrelated entries.
        const ENTRIES: usize = 4_096;
        const RELEASES: usize = 20_000;
        let id = guid(0xAA, 0xBB, 0xCC, [0xDD; 8]);
        let mut map_old = BTreeMap::new();
        let mut map_new = BTreeMap::new();
        for i in 0..ENTRIES {
            let addr = 0x1000_0000 + i * 0x100;
            map_old.insert((addr, id), vec![1u8; 8]);
            map_new.insert((addr, id), vec![1u8; 8]);
        }

        let t0 = Instant::now();
        for i in 0..RELEASES {
            let miss_addr = 0x8000_0000 + i * 0x100;
            map_old.retain(|&(object, _), _| object != miss_addr);
        }
        let retain_ms = t0.elapsed().as_secs_f64() * 1000.0;
        black_box(map_old.len());

        let t0 = Instant::now();
        for i in 0..RELEASES {
            let miss_addr = 0x8000_0000 + i * 0x100;
            black_box(remove_private_data_from(&mut map_new, miss_addr));
        }
        let range_ms = t0.elapsed().as_secs_f64() * 1000.0;
        black_box(map_new.len());

        // 2. set_name fast-path vs UTF-16 walk + String allocation.
        let utf16: Vec<u16> = "StreamingTexture_WorldChunk_0042_Mip0\0".encode_utf16().collect();
        const SET_ITERS: usize = 500_000;

        let t0 = Instant::now();
        let mut sum = 0usize;
        for _ in 0..SET_ITERS {
            let p = utf16.as_ptr();
            let len = (0..).take_while(|&i| unsafe { *p.add(i) } != 0).count();
            let s = String::from_utf16_lossy(unsafe { std::slice::from_raw_parts(p, len) });
            sum = sum.wrapping_add(s.len());
        }
        let alloc_ms = t0.elapsed().as_secs_f64() * 1000.0;
        black_box(sum);

        let t0 = Instant::now();
        let mut hr_sum = 0i32;
        for _ in 0..SET_ITERS {
            hr_sum = hr_sum.wrapping_add(set_name(std::ptr::null(), utf16.as_ptr()));
        }
        let fast_ms = t0.elapsed().as_secs_f64() * 1000.0;
        black_box(hr_sum);

        eprintln!(
            "PRIVATE cleanup ({RELEASES} releases, {ENTRIES} entries): retain {retain_ms:.2} ms -> range {range_ms:.2} ms ({:.1}x)",
            retain_ms / range_ms.max(0.001)
        );
        eprintln!(
            "set_name ({SET_ITERS} calls, names_on=false): UTF-16+String {alloc_ms:.2} ms -> fast-path {fast_ms:.2} ms ({:.1}x)",
            alloc_ms / fast_ms.max(0.001)
        );
    }
}
