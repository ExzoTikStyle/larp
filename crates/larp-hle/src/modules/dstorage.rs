//! The console's DirectStorage (`XCRDAPI.dll`): a factory that opens files
//! and creates request queues and status arrays the title polls. Its
//! interfaces have grown since 2020 (new interface ids, new slots); the
//! slots here are the ones the title calls, read from its call
//! sites. Slots nobody has needed yet log their offset.
//!
//! Submitted requests of every queue run on one pool of workers, as the
//! console's hardware runs them: in parallel, started in queue order,
//! queues served by weighted round robin over their priorities (about 10x
//! per level, counted in bytes), with at most the staging buffer's worth of
//! compressed source in flight. Each request reads its source (a file or
//! memory), inflates zlib data and/or unpacks BCPack data, and writes the
//! destination, an address (a request whose destination is physical pages
//! fails, [`execute`]). Completion is what stays
//! in order: a status entry is written once every request enqueued before
//! it on its queue has finished, with the first failure (in queue order)
//! since the previous status entry, or success.
//!
//! A BCPack request from a file is served from the decoded-result store
//! when it holds the same request's bytes, and its decoded bytes are kept
//! there when not ([`store`]); every other request is decoded.
//! Diagnostics builds count the requests and their time ([`stats`]).
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::ffi::{CStr, CString, OsString, c_char, c_void};
use std::os::windows::ffi::{OsStrExt, OsStringExt};
use std::os::windows::fs::FileExt;
use std::os::windows::io::{AsRawHandle, FromRawHandle};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, RwLock};

use larp_formats::bcpack::{self, Tables};
use larp_gpu::mips::Destination;

mod destinations;
mod stats;
mod store;

use stats::{Phase, Served, Stamp};

use super::xasync::{E_INVALIDARG, E_NOTIMPL, E_PENDING};
use super::xgameruntime::{Guid, HRESULT, Methods, Object, S_OK, add_ref, missing, put};
use crate::{HleModule, hle_export};

const IID_IUNKNOWN: Guid = Guid::new(
    0x0000_0000,
    0x0000,
    0x0000,
    [0xc0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46],
);
/// `IDStorageFactoryX` (`dstorage_xs.h`).
const IID_IDSTORAGE_FACTORY_X: Guid = Guid::new(
    0xfb3b_54ac,
    0xbf82,
    0x463a,
    [0xb7, 0x77, 0x73, 0x19, 0x58, 0x37, 0x86, 0x4d],
);
/// `IDStorageFactoryX1` (`dstorage_xs.h`).
const IID_IDSTORAGE_FACTORY_X1: Guid = Guid::new(
    0xc74c_2a5b,
    0x1e43,
    0x46a5,
    [0xa2, 0x24, 0x91, 0x16, 0x35, 0x8e, 0x11, 0x18],
);
/// `IDStorageFactoryX2` (`dstorage_xs.h`).
const IID_IDSTORAGE_FACTORY_X2: Guid = Guid::new(
    0x6295_9d11,
    0xd45f,
    0x4884,
    [0xa0, 0xa3, 0xf7, 0x86, 0x2e, 0xa2, 0x43, 0xae],
);
/// `IDStorageFileX` (`dstorage_xs.h`).
const IID_IDSTORAGE_FILE_X: Guid = Guid::new(
    0x4370_4f9f,
    0x27c6,
    0x4a9f,
    [0x88, 0x15, 0xd1, 0x65, 0x27, 0x89, 0x4d, 0xf4],
);
/// `IDStorageStatusArrayX` (`dstorage_xs.h`).
const IID_IDSTORAGE_STATUS_ARRAY_X: Guid = Guid::new(
    0xcd66_d752,
    0x2786,
    0x44f7,
    [0x90, 0x70, 0xe2, 0xa6, 0xfd, 0xad, 0x3f, 0x1b],
);
/// `IDStorageQueueX` (`dstorage_xs.h`).
const IID_IDSTORAGE_QUEUE_X: Guid = Guid::new(
    0xa3f6_649a,
    0x8c2c,
    0x4b3a,
    [0x8b, 0x6e, 0x10, 0x18, 0x6a, 0x04, 0xb9, 0xbc],
);
/// `IDStorageQueueX1` (`dstorage_xs.h`).
const IID_IDSTORAGE_QUEUE_X1: Guid = Guid::new(
    0x3c02_cb0c,
    0xc050,
    0x4195,
    [0x99, 0xa1, 0xa1, 0xce, 0x94, 0xba, 0x33, 0xc5],
);
/// `IDStorageQueueX2` (`dstorage_xs.h`).
const IID_IDSTORAGE_QUEUE_X2: Guid = Guid::new(
    0x3af5_c948,
    0x6297,
    0x426c,
    [0xbf, 0xfc, 0x8f, 0x18, 0x95, 0x9f, 0xb8, 0x7b],
);

const FACTORY_IIDS: [Guid; 3] = [
    IID_IDSTORAGE_FACTORY_X,
    IID_IDSTORAGE_FACTORY_X1,
    IID_IDSTORAGE_FACTORY_X2,
];
const FILE_IIDS: [Guid; 1] = [IID_IDSTORAGE_FILE_X];
const STATUS_IIDS: [Guid; 1] = [IID_IDSTORAGE_STATUS_ARRAY_X];
const QUEUE_IIDS: [Guid; 3] = [
    IID_IDSTORAGE_QUEUE_X,
    IID_IDSTORAGE_QUEUE_X1,
    IID_IDSTORAGE_QUEUE_X2,
];

const E_NOINTERFACE: HRESULT = 0x8000_4002_u32 as i32;
const E_POINTER: HRESULT = 0x8000_4003_u32 as i32;
const E_OUTOFMEMORY: HRESULT = 0x8007_000E_u32 as i32;
/// `HRESULT_FROM_WIN32(ERROR_HANDLE_EOF)`: the source ends early.
const END_OF_FILE: HRESULT = 0x8007_0026_u32 as i32;
/// `HRESULT_FROM_WIN32(ERROR_INVALID_DATA)`: a bad compressed stream.
const INVALID_DATA: HRESULT = 0x8007_000D_u32 as i32;
/// `dstorageerr.h` codes.
const E_DSTORAGE_FILE_NOT_OPEN: HRESULT = 0x8924_000B_u32 as i32;
const E_DSTORAGE_RESERVED_FIELDS: HRESULT = 0x8924_000C_u32 as i32;
const E_DSTORAGE_INVALID_BCPACK_MODE: HRESULT = 0x8924_000D_u32 as i32;
const E_DSTORAGE_INVALID_SWIZZLE_MODE: HRESULT = 0x8924_000E_u32 as i32;
const E_DSTORAGE_INVALID_QUEUE_PRIORITY: HRESULT = 0x8924_0013_u32 as i32;
const E_DSTORAGE_INDEX_BOUND: HRESULT = 0x8924_0015_u32 as i32;
const E_DSTORAGE_INVALID_SOURCE_TYPE: HRESULT = 0x8924_001B_u32 as i32;
const E_DSTORAGE_INVALID_MEMORY_QUEUE_PRIORITY: HRESULT = 0x8924_0024_u32 as i32;

// `dstorage_xs.h` constants and enum values.
const DSTORAGE_PRIORITY_LOW: i8 = -1;
const DSTORAGE_PRIORITY_REALTIME: i8 = 2;
const DSTORAGE_PRIORITY_COUNT: usize = 4;

const DSTORAGE_REQUEST_SOURCE_FILE: u64 = 0;
const DSTORAGE_REQUEST_SOURCE_MEMORY: u64 = 1;

const DSTORAGE_QUEUE_OPTION_AUTO_SUBMIT_DISABLED: u64 = 1;
const DSTORAGE_QUEUE_OPTION_RESERVED: u64 = !DSTORAGE_QUEUE_OPTION_AUTO_SUBMIT_DISABLED;

const DSTORAGE_BCPACK_MODE_MAX: u8 = 7;
const DSTORAGE_SWIZZLE_MODE_MAX: u64 = 5;
const DSTORAGE_REQUEST_MAX_NAME: usize = 64;
const MAX_PATH_WCHARS: usize = 260;

const DSTORAGE_COMMAND_TYPE_NONE: i32 = -1;
const DSTORAGE_COMMAND_TYPE_REQUEST: i32 = 0;

type Out = *mut *mut c_void;

static FACTORY_OBJECT: Object = Object::new("dstorage factory", &FACTORY_VTABLE);

fn matches_iid(iid: *const Guid, supported: &[Guid]) -> bool {
    // SAFETY: the title passes an interface ID (null tolerated).
    unsafe { iid.as_ref() }.is_some_and(|id| *id == IID_IUNKNOWN || supported.contains(id))
}

fn check_out_iid(iid: *const Guid, out: Out, supported: &[Guid], site: &str) -> Result<(), HRESULT> {
    if out.is_null() {
        return Err(E_INVALIDARG);
    }
    if !matches_iid(iid, supported) {
        tracing::warn!(iid = iid_text(iid), "{site}: unknown interface");
        // SAFETY: checked non-null.
        unsafe { out.write(std::ptr::null_mut()) };
        return Err(E_NOINTERFACE);
    }
    Ok(())
}

fn query_static(this: *mut c_void, iid: *const Guid, out: Out, supported: &[Guid]) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    if matches_iid(iid, supported) {
        // SAFETY: checked non-null.
        unsafe { out.write(this) };
        S_OK
    } else {
        // SAFETY: checked non-null.
        unsafe { out.write(std::ptr::null_mut()) };
        E_NOINTERFACE
    }
}

fn query_instance<T>(
    this: *mut Instance<T>,
    iid: *const Guid,
    out: Out,
    supported: &[Guid],
) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    if matches_iid(iid, supported) {
        add_ref_instance(this);
        // SAFETY: checked non-null.
        unsafe { out.write(this.cast()) };
        S_OK
    } else {
        // SAFETY: checked non-null.
        unsafe { out.write(std::ptr::null_mut()) };
        E_NOINTERFACE
    }
}

pub extern "system" fn DStorageGetFactory(iid: *const Guid, out: Out) -> HRESULT {
    if let Err(hr) = check_out_iid(iid, out, &FACTORY_IIDS, "DStorageGetFactory") {
        return hr;
    }
    put(out, std::ptr::from_ref(&FACTORY_OBJECT).cast_mut().cast())
}

/// One of our objects with state: the runtime's object header (method
/// table first), a reference count, then `T`.
#[repr(C)]
struct Instance<T> {
    base: Object,
    refs: AtomicU32,
    state: T,
}

impl<T> Instance<T> {
    fn create(base: Object, state: T) -> *mut c_void {
        Box::into_raw(Box::new(Instance {
            base,
            refs: AtomicU32::new(1),
            state,
        }))
        .cast()
    }
}

extern "system" fn add_ref_instance<T>(this: *const Instance<T>) -> u32 {
    // SAFETY: an instance we created and the title still holds.
    unsafe { &*this }.refs.fetch_add(1, Ordering::Relaxed) + 1
}

extern "system" fn release<T>(this: *mut Instance<T>) -> u32 {
    // SAFETY: as above.
    let left = unsafe { &*this }.refs.fetch_sub(1, Ordering::AcqRel) - 1;
    if left == 0 {
        // SAFETY: the last reference; created by `Instance::create`.
        drop(unsafe { Box::from_raw(this) });
    }
    left
}

fn iid_text(iid: *const Guid) -> String {
    // SAFETY: the title passes a GUID (null tolerated).
    unsafe { iid.as_ref() }.map_or_else(|| "null".into(), Guid::to_string)
}

/// `HRESULT_FROM_WIN32` of a host error.
fn from_win32(error: &std::io::Error) -> HRESULT {
    error
        .raw_os_error()
        .map_or(E_INVALIDARG, |e| (0x8007_0000 | (e as u32 & 0xffff)) as i32)
}

// The factory.

type Factory = *const Object;

extern "system" fn factory_query_interface(this: *mut c_void, iid: *const Guid, out: Out) -> HRESULT {
    query_static(this, iid, out, &FACTORY_IIDS)
}

/// Opens `path` for reading; the file object owns the handle.
extern "system" fn open_file(_: Factory, path: *const u16, iid: *const Guid, out: Out) -> HRESULT {
    const GENERIC_READ: u32 = 0x8000_0000;
    const FILE_SHARE_READ: u32 = 1;
    const OPEN_EXISTING: u32 = 3;
    if path.is_null() {
        return E_INVALIDARG;
    }
    if let Err(hr) = check_out_iid(iid, out, &FILE_IIDS, "dstorage: OpenFile") {
        return hr;
    }
    // Goes through `files`, so paths on our virtual drives work too.
    let handle = super::files::CreateFileW(
        path,
        GENERIC_READ,
        FILE_SHARE_READ,
        std::ptr::null(),
        OPEN_EXISTING,
        0,
        std::ptr::null_mut(),
    );
    // SAFETY: the title passes a NUL-terminated path.
    let path_slice = unsafe {
        let len = (0..).take_while(|&i| *path.add(i) != 0).count();
        std::slice::from_raw_parts(path, len)
    };
    let path_buf = PathBuf::from(OsString::from_wide(path_slice));
    let name = String::from_utf16_lossy(path_slice);
    if handle as isize == -1 {
        let error = std::io::Error::last_os_error();
        tracing::warn!(path = name, %error, "dstorage: opening a file failed");
        return from_win32(&error);
    }
    tracing::debug!(path = name, iid = iid_text(iid), "dstorage: file opened");
    // SAFETY: a handle we just opened and nobody else owns.
    let file = unsafe { std::fs::File::from_raw_handle(handle) };
    let id = store::FileId::of(&name, &file);
    let file = Instance::create(
        Object::new("dstorage file", &FILE_VTABLE),
        File {
            file: RwLock::new(Some(file)),
            path: path_buf,
            id,
        },
    );
    put(out, file)
}

/// `(capacity, name, iid, out)`.
extern "system" fn create_status_array(
    _: Factory,
    capacity: u32,
    name: *const c_char,
    iid: *const Guid,
    out: Out,
) -> HRESULT {
    if let Err(hr) = check_out_iid(iid, out, &STATUS_IIDS, "dstorage: CreateStatusArray") {
        return hr;
    }
    tracing::debug!(
        capacity,
        name = text(name),
        iid = iid_text(iid),
        "dstorage: status array"
    );
    let entries = (0..capacity).map(|_| AtomicI32::new(S_OK)).collect();
    let array = Instance::create(
        Object::new("dstorage status array", &STATUS_VTABLE),
        StatusArray { entries },
    );
    put(out, array)
}

/// `DSTORAGE_QUEUE_DESC`: original `IDStorageFactoryX::CreateQueue` descriptor (0x18 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
struct QueueDesc {
    source_type: u64,
    capacity: u16,
    priority: i8,
    name: *const c_char,
}

/// `DSTORAGE_QUEUE_DESC1`: `IDStorageFactoryX2::CreateQueue1` descriptor (0x20 bytes),
/// extending `DSTORAGE_QUEUE_DESC` with `DSTORAGE_QUEUE_OPTIONS` (bit 0: `AutoSubmitDisabled`).
#[repr(C)]
#[derive(Clone, Copy)]
struct QueueDesc1 {
    source_type: u64,
    capacity: u16,
    priority: i8,
    name: *const c_char,
    options: u64,
}

/// `DSTORAGE_QUEUE_INFO` (0x20 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
struct QueueInfo {
    desc: QueueDesc,
    empty_slot_count: u16,
    request_count_until_auto_submit: u16,
}

/// `DSTORAGE_QUEUE_INFO1` (0x28 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
struct QueueInfo1 {
    desc: QueueDesc1,
    empty_slot_count: u16,
    request_count_until_auto_submit: u16,
}

/// `DSTORAGE_PRIORITY_STATS` (0x30 bytes).
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct PriorityStats {
    current_queue_count: u32,
    max_queue_count: u32,
    cumulative_queue_count: u32,
    total_status_count: u32,
    total_fence_count: u32,
    pending_request_count: u32,
    total_request_count: u32,
    total_request_source_byte_count: u64,
    total_request_destination_byte_count: u64,
}

/// `DSTORAGE_STATS` (0x100 bytes).
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Stats {
    low_priority_stats: PriorityStats,
    normal_priority_stats: PriorityStats,
    high_priority_stats: PriorityStats,
    realtime_priority_stats: PriorityStats,
    current_open_virtual_disk_count: u8,
    max_open_virtual_disk_count: u8,
    cumulative_open_virtual_disk_count: u32,
    pending_storage_request_count: u32,
    total_storage_request_count: u32,
    storage_retries: u32,
    storage_errors: u32,
    pending_decompression_request_count: u32,
    total_decompression_request_count: u32,
    decompression_errors: u32,
    staging_buffer_stall_count: u32,
    current_open_file_count: u32,
    max_open_file_count: u32,
    cumulative_open_file_count: u32,
    current_title_memory_usage_bytes: u32,
    max_title_memory_usage_bytes: u32,
    error_count: u32,
}

fn create_queue_with_desc(desc: QueueDesc1, iid: *const Guid, out: Out) -> HRESULT {
    if let Err(hr) = check_out_iid(iid, out, &QUEUE_IIDS, "dstorage: CreateQueue") {
        return hr;
    }
    if desc.source_type > DSTORAGE_REQUEST_SOURCE_MEMORY {
        return E_DSTORAGE_INVALID_SOURCE_TYPE;
    }
    if !(DSTORAGE_PRIORITY_LOW..=DSTORAGE_PRIORITY_REALTIME).contains(&desc.priority) {
        return E_DSTORAGE_INVALID_QUEUE_PRIORITY;
    }
    if desc.source_type == DSTORAGE_REQUEST_SOURCE_MEMORY
        && desc.priority != DSTORAGE_PRIORITY_REALTIME
    {
        return E_DSTORAGE_INVALID_MEMORY_QUEUE_PRIORITY;
    }
    if desc.options & DSTORAGE_QUEUE_OPTION_RESERVED != 0 {
        return E_DSTORAGE_RESERVED_FIELDS;
    }
    let name_str = text(desc.name);
    let owned_name = if desc.name.is_null() {
        None
    } else {
        // SAFETY: checked non-null; NUL-terminated string from the title.
        Some(unsafe { CStr::from_ptr(desc.name) }.to_owned())
    };
    tracing::debug!(
        source = desc.source_type,
        capacity = desc.capacity,
        priority = desc.priority,
        name = name_str,
        options = desc.options,
        iid = iid_text(iid),
        "dstorage: queue"
    );
    let Some(scheduler) = scheduler() else {
        return E_OUTOFMEMORY;
    };
    let error = Arc::new(Mutex::new(ErrorState::default()));
    let mut lanes = scheduler.lock();
    let id = lanes.next_id;
    lanes.next_id += 1;
    let mut lane = Lane::new(desc.priority, desc.capacity, Arc::clone(&error));
    lane.source_type = desc.source_type;
    lanes.lanes.insert(id, lane);
    drop(lanes);
    put(
        out,
        Instance::create(
            Object::new("dstorage queue", &QUEUE_VTABLE),
            Queue {
                id,
                source_type: desc.source_type,
                capacity: desc.capacity,
                priority: desc.priority,
                options: desc.options,
                name: owned_name,
                error_event: AtomicUsize::new(0),
                error,
            },
        ),
    )
}

extern "system" fn create_queue(
    _: Factory,
    desc: *const QueueDesc,
    iid: *const Guid,
    out: Out,
) -> HRESULT {
    // SAFETY: the title passes its description (null tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    create_queue_with_desc(
        QueueDesc1 {
            source_type: desc.source_type,
            capacity: desc.capacity,
            priority: desc.priority,
            name: desc.name,
            options: 0,
        },
        iid,
        out,
    )
}

extern "system" fn create_queue1(
    _: Factory,
    desc: *const QueueDesc1,
    iid: *const Guid,
    out: Out,
) -> HRESULT {
    // SAFETY: the title passes its description (null tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    create_queue_with_desc(desc, iid, out)
}

extern "system" fn set_cpu_affinity(_: Factory, affinity: u64) -> HRESULT {
    tracing::debug!(affinity = format_args!("{affinity:#x}"), "dstorage: CPU affinity");
    S_OK
}

extern "system" fn set_debug_flags(_: Factory, flags: u32) {
    tracing::debug!(flags = format_args!("{flags:#x}"), "dstorage: debug flags");
}

extern "system" fn get_stats(_: Factory, stats: *mut Stats) {
    if stats.is_null() {
        return;
    }
    // SAFETY: caller provides room for `DSTORAGE_STATS`.
    unsafe { stats.write(Stats::default()) };
}

fn staging_override() -> Option<u64> {
    static BYTES: OnceLock<Option<u64>> = OnceLock::new();
    *BYTES.get_or_init(|| {
        std::env::var("LARP_DSTORAGE_STAGING_MB")
            .or_else(|_| std::env::var("DARNER_DSTORAGE_STAGING_MB"))
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .map(|mb| mb.clamp(16, 512) << 20)
    })
}

/// The title asks for 32 MiB and stops if this fails.
extern "system" fn set_staging_buffer_size(_: Factory, size: u32) -> HRESULT {
    let effective = staging_override().unwrap_or_else(|| u64::from(size));
    tracing::debug!(requested = size, effective, "dstorage: staging buffer size");
    if let Some(scheduler) = scheduler() {
        scheduler.lock().staging = effective;
    }
    S_OK
}

fn text(name: *const c_char) -> String {
    if name.is_null() {
        return String::new();
    }
    // SAFETY: a NUL-terminated name from the title.
    unsafe { CStr::from_ptr(name) }
        .to_string_lossy()
        .into_owned()
}

static FACTORY_VTABLE: Methods<16> = Methods([
    factory_query_interface as *const (), // 0x00
    add_ref as *const (),                 // 0x08
    add_ref as *const (),                 // 0x10
    create_queue as *const (),            // 0x18 (IDStorageFactoryX::CreateQueue)
    open_file as *const (),               // 0x20
    create_status_array as *const (),     // 0x28
    set_cpu_affinity as *const (),        // 0x30
    set_debug_flags as *const (),         // 0x38
    set_staging_buffer_size as *const (), // 0x40
    get_stats as *const (),               // 0x48 (IDStorageFactoryX1::GetStats)
    create_queue1 as *const (),           // 0x50 (IDStorageFactoryX2::CreateQueue1)
    missing::<11> as *const (),
    missing::<12> as *const (),
    missing::<13> as *const (),
    missing::<14> as *const (),
    missing::<15> as *const (),
]);

// Files.

struct File {
    file: RwLock<Option<std::fs::File>>,
    path: PathBuf,
    /// What the decoded-result store knows it by (`None`: its size and
    /// time could not be read; nothing of it is stored).
    id: Option<store::FileId>,
}

type FilePtr = *mut Instance<File>;

/// RAII reference on an `IDStorageFileX` held by queued and in-flight reads so
/// `Close()` + `Release()` while a request is pending cannot UAF the instance.
struct FileRef(*mut Instance<File>);

// SAFETY: `Instance<File>` uses atomic refcounting and `Send + Sync` interior state.
unsafe impl Send for FileRef {}

impl FileRef {
    fn retain(ptr: *mut Instance<File>) -> Self {
        add_ref_instance(ptr);
        Self(ptr)
    }

    fn state(&self) -> &File {
        // SAFETY: `FileRef` owns a live COM reference until `Drop`.
        &unsafe { &*self.0 }.state
    }
}

impl Drop for FileRef {
    fn drop(&mut self) {
        release(self.0);
    }
}

extern "system" fn file_query_interface(this: FilePtr, iid: *const Guid, out: Out) -> HRESULT {
    query_instance(this, iid, out, &FILE_IIDS)
}

extern "system" fn file_close(this: FilePtr) {
    // SAFETY: a file object we created and the title still holds.
    let file = unsafe { &*this };
    file.state
        .file
        .write()
        .unwrap_or_else(|e| e.into_inner())
        .take();
}

extern "system" fn file_get_handle(this: FilePtr) -> *mut c_void {
    use windows_sys::Win32::Foundation::{DUPLICATE_SAME_ACCESS, DuplicateHandle, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    // SAFETY: a file object we created and the title still holds.
    let guard = unsafe { &*this }
        .state
        .file
        .read()
        .unwrap_or_else(|e| e.into_inner());
    let Some(file) = guard.as_ref() else {
        return INVALID_HANDLE_VALUE;
    };
    let mut dup = INVALID_HANDLE_VALUE;
    // SAFETY: duplicates our live handle for the caller, who closes it with CloseHandle.
    let ok = unsafe {
        let proc = GetCurrentProcess();
        DuplicateHandle(
            proc,
            file.as_raw_handle(),
            proc,
            &mut dup,
            0,
            0,
            DUPLICATE_SAME_ACCESS,
        )
    };
    if ok != 0 { dup } else { INVALID_HANDLE_VALUE }
}

static FILE_VTABLE: Methods<8> = Methods([
    file_query_interface as *const (),  // 0x00
    add_ref_instance::<File> as *const (),
    release::<File> as *const (),
    file_close as *const (),            // 0x18 (IDStorageFileX::Close)
    file_get_handle as *const (),       // 0x20 (IDStorageFileX::GetHandle)
    missing::<5> as *const (),
    missing::<6> as *const (),
    missing::<7> as *const (),
]);

// Status arrays.

struct StatusArray {
    entries: Box<[AtomicI32]>,
}

type Array = *mut Instance<StatusArray>;

extern "system" fn status_query_interface(this: Array, iid: *const Guid, out: Out) -> HRESULT {
    query_instance(this, iid, out, &STATUS_IIDS)
}

/// The result of the requests before entry `index`: pending, the first
/// failure, or success.
extern "system" fn status_result(this: Array, index: u32) -> HRESULT {
    // SAFETY: an array we created and the title still holds.
    let entries = &unsafe { &*this }.state.entries;
    entries
        .get(index as usize)
        .map_or(E_DSTORAGE_INDEX_BOUND, |e| e.load(Ordering::Acquire))
}

/// The title polls this (entry 0, a `Sleep(1)` loop) and never
/// reads the result itself.
extern "system" fn is_complete(this: Array, index: u32) -> bool {
    status_result(this, index) != E_PENDING
}

static STATUS_VTABLE: Methods<5> = Methods([
    status_query_interface as *const (), // 0x00
    add_ref_instance::<StatusArray> as *const (),
    release::<StatusArray> as *const (),
    is_complete as *const (),   // 0x18
    status_result as *const (), // 0x20
]);

// Queues.

/// A queue object: its lane in the scheduler and metadata for `Query`/`Query1`.
struct Queue {
    id: u64,
    source_type: u64,
    capacity: u16,
    priority: i8,
    options: u64,
    name: Option<CString>,
    error_event: AtomicUsize,
    error: Arc<Mutex<ErrorState>>,
}

impl Drop for Queue {
    fn drop(&mut self) {
        close_lane(self.id);
        let handle = self.error_event.swap(0, Ordering::AcqRel);
        if handle != 0 {
            // SAFETY: event handle created lazily by `get_error_event`.
            unsafe { windows_sys::Win32::Foundation::CloseHandle(handle as *mut c_void) };
        }
    }
}

type QueueRef = *const Instance<Queue>;

/// `DSTORAGE_ERROR_RECORD::FirstFailure::Request` (0x280 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
struct ErrorRequest {
    options: u64,
    destination: *mut c_void,
    destination_size: u32,
    filename: [u16; MAX_PATH_WCHARS],
    file_offset: u64,
    source: *mut c_void,
    source_size: u32,
    cancellation_tag: u64,
    name: [u8; DSTORAGE_REQUEST_MAX_NAME],
}

/// `DSTORAGE_ERROR_RECORD::FirstFailure::Status` (0x10 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
struct ErrorStatus {
    status_array: *mut c_void,
    index: u32,
}

/// `DSTORAGE_ERROR_RECORD::FirstFailure::Signal` (0x10 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
struct ErrorSignal {
    fence: *mut c_void,
    value: u64,
}

/// `DSTORAGE_ERROR_RECORD::FirstFailure::Event` (0x08 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
struct ErrorEvent {
    handle: *mut c_void,
}

#[repr(C)]
#[derive(Clone, Copy)]
union ErrorUnion {
    request: ErrorRequest,
    status: ErrorStatus,
    signal: ErrorSignal,
    event: ErrorEvent,
}

/// `DSTORAGE_ERROR_RECORD::FirstFailure` (0x288 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
struct ErrorFailure {
    hresult: HRESULT,
    command_type: i32,
    details: ErrorUnion,
}

/// `DSTORAGE_ERROR_RECORD` (0x290 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
struct ErrorRecord {
    failure_count: u32,
    first_failure: ErrorFailure,
}

impl Default for ErrorRecord {
    fn default() -> Self {
        // SAFETY: all fields are plain scalars, pointers, or byte/u16 arrays;
        // zeroed union is valid, then `command_type` is set to `NONE`.
        let mut record: Self = unsafe { std::mem::zeroed() };
        record.first_failure.command_type = DSTORAGE_COMMAND_TYPE_NONE;
        record
    }
}

#[derive(Default)]
struct ErrorState {
    record: ErrorRecord,
    event: usize,
}

// SAFETY: `ErrorRecord` contains raw pointers copied for title diagnostics only
// (never dereferenced asynchronously from `ErrorState`).
unsafe impl Send for ErrorState {}

impl ErrorState {
    fn record_request_failure(
        &mut self,
        hr: HRESULT,
        request: &Request,
        file: Option<&FileRef>,
    ) -> usize {
        self.record.failure_count = self.record.failure_count.saturating_add(1);
        if self.record.failure_count == 1 {
            let mut name = [0u8; DSTORAGE_REQUEST_MAX_NAME];
            if !request.name.is_null() {
                // SAFETY: caller provides NUL-terminated ASCII/UTF-8 debug name.
                let bytes = unsafe { CStr::from_ptr(request.name) }.to_bytes();
                let copy = bytes.len().min(DSTORAGE_REQUEST_MAX_NAME - 1);
                name[..copy].copy_from_slice(&bytes[..copy]);
            }
            let mut filename = [0u16; MAX_PATH_WCHARS];
            if let Some(file) = file {
                for (dst, ch) in filename[..MAX_PATH_WCHARS - 1]
                    .iter_mut()
                    .zip(file.state().path.as_os_str().encode_wide())
                {
                    *dst = ch;
                }
            }
            self.record.first_failure = ErrorFailure {
                hresult: hr,
                command_type: DSTORAGE_COMMAND_TYPE_REQUEST,
                details: ErrorUnion {
                    request: ErrorRequest {
                        options: request.options,
                        destination: request.destination,
                        destination_size: request.destination_size,
                        filename,
                        file_offset: if request.options & MEMORY_SOURCE == 0 {
                            request.offset
                        } else {
                            0
                        },
                        source: if request.options & MEMORY_SOURCE != 0 {
                            request.source.cast_mut()
                        } else {
                            std::ptr::null_mut()
                        },
                        source_size: request.source_size,
                        cancellation_tag: request.tag,
                        name,
                    },
                },
            };
        }
        self.event
    }
}

/// Every queue's requests, run by a pool of workers.
struct Scheduler {
    lanes: Mutex<Lanes>,
    /// Requests to start, or staging space freed.
    work: Condvar,
    /// A request finished (for full queues and `close`).
    finished: Condvar,
}

/// Priority weights per class (low, normal, high and real-time), as the
/// console's: about 10x per level, counted against request sizes.
const COST: [u64; DSTORAGE_PRIORITY_COUNT] = [1000, 100, 10, 1];
/// The console's default staging buffer.
const STAGING: u64 = 32 << 20;
/// Maximum smaller requests that may bypass a blocked minimum-virtual-time
/// winner before `Lanes::start` pauses bypasses so in-flight staging drains.
const MAX_HOL_BYPASS: usize = 4;

#[derive(Clone, Copy)]
struct BlockedWinner {
    lane: u64,
    seq: u64,
    bypasses: usize,
}

struct Lanes {
    lanes: HashMap<u64, Lane>,
    destinations: destinations::Destinations,
    next_id: u64,
    /// Submission order over all queues.
    next_seq: u64,
    /// Bytes of staging held by running requests, and the limit.
    staged: u64,
    staging: u64,
    /// A start waited for staging space since the last finish.
    starved: bool,
    /// Blocked minimum-virtual-time winner and its bypass count for HoL fairness.
    blocked: Option<BlockedWinner>,
    /// Weighted round robin: each class's virtual time (bytes × cost), and
    /// the time of the last start; within a class, the lane clock of the
    /// last start.
    clock: [u64; DSTORAGE_PRIORITY_COUNT],
    now: u64,
    lane_now: [u64; DSTORAGE_PRIORITY_COUNT],
}

/// A queue's requests in the scheduler.
struct Lane {
    class: usize,
    source_type: u64,
    capacity: usize,
    /// Bytes started, for round robin among the lanes of a class.
    clock: u64,
    /// Enqueued, not yet submitted.
    unsubmitted: Vec<Command>,
    /// Submitted, by sequence number: reads not started (with when they
    /// were submitted, and their destination: [`Command::Read`]), completion
    /// barriers not flushed, reads running, and failures not yet reported.
    reads: VecDeque<(u64, Request, Option<FileRef>, Stamp, Option<Destination>)>,
    statuses: VecDeque<(u64, Completion)>,
    /// Reads running, each with its destination range if it names an
    /// address ([`Request::address_destination`]).
    running: BTreeMap<u64, Option<(usize, usize)>>,
    failures: BTreeMap<u64, HRESULT>,
    error: Arc<Mutex<ErrorState>>,
    closed: bool,
}

// SAFETY: requests point into title memory and our own objects, which stay
// valid until the title has seen them complete; status arrays and files count
// their references atomically.
unsafe impl Send for Lane {}

/// A read a worker runs.
struct Job {
    lane: u64,
    seq: u64,
    source_type: u64,
    request: Request,
    file: Option<FileRef>,
    /// Its destination ([`Command::Read`]), taken when it has run.
    into: Option<Destination>,
    staging: u64,
    queued: Stamp,
}

// SAFETY: as for `Lane`.
unsafe impl Send for Job {}

#[cfg(windows)]
fn total_ram_gib() -> Option<u64> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut mem = MEMORYSTATUSEX {
        dwLength: size_of::<MEMORYSTATUSEX>() as u32,
        ..Default::default()
    };
    // SAFETY: `dwLength` is initialized to the struct size and Windows fills the buffer.
    (unsafe { GlobalMemoryStatusEx(&mut mem) } != 0).then_some(mem.ullTotalPhys >> 30)
}

#[cfg(not(windows))]
fn total_ram_gib() -> Option<u64> {
    None
}

/// Physical-RAM worker tiers matching `larp_gpu::pipeline::make::memory_cap`.
///
/// Unset `LARP_DSTORAGE_WORKERS` shares system RAM with concurrent host
/// D3D12 pipeline compilation (~400–600 MiB working set per compile worker,
/// capped by the same tiers) and DirectStorage staging (`STAGING` = 32 MiB
/// default, plus per-worker decode allocations and thread stacks). Bounding
/// default decompression workers to `memory_cap(ram_gib)` (4 at <=16 GiB,
/// 6 at <=24 GiB, 12 at <=32 GiB, 16 at <=64 GiB, 24 above, 8 if unknown;
/// `GlobalMemoryStatusEx` rounds `ullTotalPhys >> 30` down, so 16/24/32/64 GiB
/// hosts typically report 15/23/31/63 GiB) prevents thread/allocator pressure
/// on high-core-count, 16–32 GiB PCs while workers run at
/// `THREAD_PRIORITY_BELOW_NORMAL`. Explicit `LARP_DSTORAGE_WORKERS` /
/// `DARNER_DSTORAGE_WORKERS` stays uncapped by RAM (`clamp(1, 64)`).
fn memory_cap(ram_gib: Option<u64>) -> usize {
    match ram_gib {
        Some(gb) if gb <= 16 => 4,
        Some(gb) if gb <= 24 => 6,
        Some(gb) if gb <= 32 => 12,
        Some(gb) if gb <= 64 => 16,
        Some(_) => 24,
        None => 8,
    }
}

fn dstorage_workers_for(ram_gib: Option<u64>, parallelism: usize) -> usize {
    parallelism.max(1).min(memory_cap(ram_gib))
}

/// The scheduler, with its workers started on first use; `None` if not
/// even one worker could start.
fn scheduler() -> Option<&'static Scheduler> {
    static SCHEDULER: OnceLock<Option<Scheduler>> = OnceLock::new();
    static STARTED: std::sync::Once = std::sync::Once::new();
    let scheduler = SCHEDULER
        .get_or_init(|| {
            Some(Scheduler {
                lanes: Mutex::new(Lanes {
                    lanes: HashMap::new(),
                    destinations: Default::default(),
                    next_id: 0,
                    next_seq: 0,
                    staged: 0,
                    staging: staging_override().unwrap_or(STAGING),
                    starved: false,
                    blocked: None,
                    clock: [0; DSTORAGE_PRIORITY_COUNT],
                    now: 0,
                    lane_now: [0; DSTORAGE_PRIORITY_COUNT],
                }),
                work: Condvar::new(),
                finished: Condvar::new(),
            })
        })
        .as_ref()?;
    STARTED.call_once(|| {
        let parallelism = std::thread::available_parallelism().map_or(4, |n| n.get());
        let default_workers = dstorage_workers_for(total_ram_gib(), parallelism);
        let workers = std::env::var("LARP_DSTORAGE_WORKERS")
            .or_else(|_| std::env::var("DARNER_DSTORAGE_WORKERS"))
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .map(|n| n.clamp(1, 64))
            .unwrap_or(default_workers);
        let started = (0..workers)
            .filter(|i| {
                std::thread::Builder::new()
                    .name(format!("dstorage {i}"))
                    .spawn(|| work(scheduler))
                    .is_ok()
            })
            .count();
        tracing::debug!(workers = started, "dstorage: workers");
        #[cfg(feature = "diagnostics")]
        larp_gpu::on_report(stats::report);
    });
    Some(scheduler)
}

impl Scheduler {
    fn lock(&self) -> MutexGuard<'_, Lanes> {
        self.lanes.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// Keeps BCPack requests' decoded bytes in `dir` (a folder of the cache)
/// across runs ([`store`]).
pub fn use_cache(dir: std::path::PathBuf) {
    store::open(dir);
}

/// Requests waiting for a worker and running, over every queue.
#[cfg(feature = "diagnostics")]
fn depth_now() -> (usize, usize) {
    let Some(scheduler) = scheduler() else {
        return (0, 0);
    };
    let lanes = scheduler.lock();
    lanes
        .lanes
        .values()
        .fold((0, 0), |(w, r), l| (w + l.reads.len(), r + l.running.len()))
}

/// A worker: runs the next read of the most deserving queue.
fn work(scheduler: &'static Scheduler) {
    #[cfg(windows)]
    // SAFETY: pseudo-handle is valid for the current thread; keep decompression below title threads.
    unsafe {
        windows_sys::Win32::System::Threading::SetThreadPriority(
            windows_sys::Win32::System::Threading::GetCurrentThread(),
            windows_sys::Win32::System::Threading::THREAD_PRIORITY_BELOW_NORMAL,
        );
    }
    let mut lanes = scheduler.lock();
    loop {
        let Some(mut job) = lanes.start() else {
            lanes = scheduler.work.wait(lanes).unwrap_or_else(|e| e.into_inner());
            continue;
        };
        drop(lanes);
        stats::started(job.queued);
        let result = execute(&job.request, job.into.as_ref(), job.source_type);
        // Release source staging budget before synchronous mip landing so another
        // queued read can enter staging without waiting on GPU upload scheduling.
        if matches!(job.into, Some(Destination::Buffer(_))) && job.staging > 0 {
            let mut lanes = scheduler.lock();
            lanes.release_staging(&mut job);
            if std::mem::take(&mut lanes.starved) {
                scheduler.work.notify_all();
            }
        }
        // A read into a mip handle's transient buffer: its bytes are in
        // (or failed), and the buffer it completes is detiled and its copy
        // queued here, before the status entry after it is written
        // (`Lanes::finish`): a view the title writes after the status never
        // names a level whose copy is not queued. Its hold on the buffer's
        // memory goes with it.
        if let Some(into) = job.into.take() {
            larp_gpu::mips::landed(into, result.is_ok());
        }
        stats::finished(&job.request, *result.as_ref().unwrap_or(&Served::Failed));
        lanes = scheduler.lock();
        lanes.finish(&job, result.map(drop));
        if std::mem::take(&mut lanes.starved) {
            scheduler.work.notify_all();
        }
        scheduler.finished.notify_all();
    }
}

impl Lanes {
    /// Starts the next read of the class with the least virtual time, from
    /// its lane that has started the fewest bytes, if the staging buffer
    /// has room for it (or nothing else holds any). If the winning lane's
    /// front request exceeds remaining staging, allows up to `MAX_HOL_BYPASS`
    /// smaller front requests from other lanes to bypass, then pauses bypasses
    /// until in-flight staging drains enough for the blocked winner (or
    /// `staged == 0` for oversized requests).
    fn start(&mut self) -> Option<Job> {
        if let Some(blocked) = self.blocked {
            let still_front = self
                .lanes
                .get(&blocked.lane)
                .and_then(|l| l.reads.front())
                .is_some_and(|(seq, ..)| *seq == blocked.seq);
            if !still_front {
                self.blocked = None;
            }
        }

        let clock = self.clock;
        let staged = self.staged;
        let staging = self.staging;
        let key = |l: &Lane, seq: u64| (clock[l.class], std::cmp::Reverse(l.class), l.clock, seq);
        let fits = |bytes: u64| staged == 0 || staged.saturating_add(bytes) <= staging;

        let (_, winner_id, winner_seq, winner_staging) = self
            .lanes
            .iter()
            .filter_map(|(&id, l)| {
                let (seq, req, ..) = l.reads.front()?;
                Some((key(l, *seq), id, *seq, staging_bytes(req)))
            })
            .min_by_key(|&(k, _, _, _)| k)?;

        let id = if fits(winner_staging) {
            if self.blocked.is_some_and(|b| b.seq == winner_seq) {
                self.blocked = None;
            }
            winner_id
        } else {
            // Preserve accumulated bypasses if another blocked leader takes
            // over while `staged > 0` so alternating leaders cannot starve.
            let bypasses = self.blocked.map_or(0, |b| b.bypasses);
            if self.blocked.is_none_or(|b| b.seq != winner_seq) {
                self.blocked = Some(BlockedWinner {
                    lane: winner_id,
                    seq: winner_seq,
                    bypasses,
                });
            }
            if bypasses >= MAX_HOL_BYPASS {
                self.starved = true;
                stats::refused();
                return None;
            }
            let Some(bypass_id) = self
                .lanes
                .iter()
                .filter_map(|(&id, l)| {
                    let (seq, req, ..) = l.reads.front()?;
                    fits(staging_bytes(req)).then_some((key(l, *seq), id))
                })
                .min_by_key(|&(k, _)| k)
                .map(|(_, id)| id)
            else {
                self.starved = true;
                stats::refused();
                return None;
            };
            if let Some(blocked) = &mut self.blocked {
                blocked.bypasses += 1;
            }
            bypass_id
        };
        let lane = self.lanes.get_mut(&id)?;
        let class = lane.class;
        let source_type = lane.source_type;
        let (seq, request, file, queued, into) = lane.reads.pop_front()?;
        let staging = staging_bytes(&request);
        lane.running.insert(seq, request.address_destination());
        self.staged += staging;
        let size = u64::from(request.destination_size.max(request.source_size)).max(1);
        self.now = self.clock[class];
        self.clock[class] += size * COST[class];
        self.lane_now[class] = lane.clock;
        lane.clock += size;
        Some(Job {
            lane: id,
            seq,
            source_type,
            request,
            file,
            into,
            staging,
            queued,
        })
    }

    fn release_staging(&mut self, job: &mut Job) {
        self.staged -= std::mem::take(&mut job.staging);
    }

    fn finish(&mut self, job: &Job, result: Result<(), HRESULT>) {
        self.staged -= job.staging;
        if let Some(lane) = self.lanes.get_mut(&job.lane) {
            if let Some(dest) = lane.running.remove(&job.seq) {
                self.destinations.remove(dest);
            }
            let mut error_event = 0;
            if let Err(hr) = result {
                lane.failures.insert(job.seq, hr);
                error_event = lane
                    .error
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .record_request_failure(hr, &job.request, job.file.as_ref());
            }
            lane.flush();
            if error_event != 0 {
                // SAFETY: Win32 event handle created by `get_error_event`.
                unsafe {
                    windows_sys::Win32::System::Threading::SetEvent(error_event as *mut c_void);
                }
            }
        }
    }

    /// Moves a queue's enqueued commands to the workers (on the title's
    /// Submit, or because the queue fills).
    fn submit(&mut self, id: u64) {
        let Some(class) = self.lanes.get(&id).map(|l| l.class) else {
            return;
        };
        // A class that had nothing waiting starts from now, not from the
        // credit it left behind.
        if !self
            .lanes
            .values()
            .any(|l| l.class == class && !l.reads.is_empty())
        {
            self.clock[class] = self.clock[class].max(self.now);
        }
        let Some(lane) = self.lanes.get_mut(&id) else {
            return;
        };
        if lane.reads.is_empty() {
            lane.clock = lane.clock.max(self.lane_now[class]);
        }
        let now = Stamp::now();
        for command in std::mem::take(&mut lane.unsubmitted) {
            let seq = self.next_seq;
            self.next_seq += 1;
            match command {
                Command::Read(request, file, into) => {
                    lane.reads.push_back((seq, request, file, now, into));
                }
                Command::Status(mut status) => {
                    status.submitted = now;
                    lane.statuses.push_back((seq, Completion::Status(status)));
                }
                Command::Signal(signal) => lane.statuses.push_back((seq, Completion::Signal(signal))),
                Command::Event(event) => lane.statuses.push_back((seq, Completion::Event(event))),
            }
        }
        lane.flush();
        stats::depth(self.lanes.values().map(|l| l.reads.len()).sum());
    }
}

impl Lane {
    fn new(priority: i8, capacity: u16, error: Arc<Mutex<ErrorState>>) -> Lane {
        Lane {
            class: priority
                .clamp(DSTORAGE_PRIORITY_LOW, DSTORAGE_PRIORITY_REALTIME)
                .wrapping_add(1) as usize,
            source_type: DSTORAGE_REQUEST_SOURCE_FILE,
            capacity: usize::from(capacity),
            clock: 0,
            unsubmitted: Vec::new(),
            reads: VecDeque::new(),
            statuses: VecDeque::new(),
            running: BTreeMap::new(),
            failures: BTreeMap::new(),
            error,
            closed: false,
        }
    }

    /// Requests and status/signal/event entries held, submitted or not.
    fn entries(&self) -> usize {
        self.unsubmitted.len() + self.reads.len() + self.statuses.len() + self.running.len()
    }

    /// Flushes completion barriers whose earlier reads have all finished.
    fn flush(&mut self) {
        while let Some(&(seq, _)) = self.statuses.front() {
            let waiting = self.reads.front().map(|r| r.0);
            if waiting.into_iter().chain(self.running.first_key_value().map(|r| *r.0)).any(|s| s < seq) {
                return;
            }
            let Some((_, completion)) = self.statuses.pop_front() else {
                return;
            };
            match completion {
                Completion::Status(status) => {
                    let later = self.failures.split_off(&seq);
                    let first = std::mem::replace(&mut self.failures, later)
                        .into_values()
                        .next();
                    status
                        .entry()
                        .store(first.unwrap_or(S_OK), Ordering::Release);
                    stats::status_written(status.submitted);
                }
                Completion::Signal(signal) => signal.fire(),
                Completion::Event(event) => event.fire(),
            }
        }
    }
}

/// Staging bytes a request holds while it runs: what it buffers between
/// the file and the destination. Plain file reads have a bounce buffer too;
/// zlib before BCPack also holds the inflated source alongside the input.
fn staging_bytes(request: &Request) -> u64 {
    let file = request.options & MEMORY_SOURCE == 0;
    let two_stages = request.options & ZLIB != 0 && request.options & BCPACK != 0;
    u64::from(file) * u64::from(request.source_size)
        + u64::from(two_stages) * u64::from(request.intermediate_size)
}

/// Ends a queue: what was not started is dropped, and this waits for the
/// reads already running (they write title memory).
fn close_lane(id: u64) {
    let Some(scheduler) = scheduler() else {
        return;
    };
    let mut lanes = scheduler.lock();
    let Lanes { lanes: queues, destinations, .. } = &mut *lanes;
    let Some(lane) = queues.get_mut(&id) else {
        return;
    };
    lane.closed = true;
    for command in lane.unsubmitted.drain(..) {
        if let Command::Read(r, ..) = command {
            destinations.remove(r.address_destination());
        }
    }
    for (_, r, ..) in lane.reads.drain(..) {
        destinations.remove(r.address_destination());
    }
    lane.statuses.clear(); // releases their arrays
    while lanes.lanes.get(&id).is_some_and(|l| !l.running.is_empty()) {
        lanes = scheduler
            .finished
            .wait(lanes)
            .unwrap_or_else(|e| e.into_inner());
    }
    lanes.lanes.remove(&id);
    scheduler.finished.notify_all();
}

/// A read request as the title builds it, 0x48 bytes (`DSTORAGE_REQUEST`).
#[repr(C)]
#[derive(Clone, Copy)]
struct Request {
    options: u64,
    /// An address, or with `PAGE_DESTINATION` an array of 64 KiB page
    /// numbers (such a request fails, [`execute`]).
    destination: *mut c_void,
    /// With `PAGE_DESTINATION`, the low 16 bits are `UINT16 DestinationPageOffset`
    /// (followed by 6 bytes of struct padding in `DSTORAGE_REQUEST`).
    _page_offset: u64,
    destination_size: u32,
    /// Our file object, or with `MEMORY_SOURCE` an address.
    source: *const c_void,
    offset: u64,
    source_size: u32,
    /// Compressed size between two decompression stages; unused here.
    intermediate_size: u32,
    /// Matched by cancellation; the title leaves it 0.
    tag: u64,
    name: *const c_char,
}

impl Request {
    /// The range of title memory the read writes, if it names it by address
    /// (not with `PAGE_DESTINATION`).
    fn address_destination(&self) -> Option<(usize, usize)> {
        (self.options & PAGE_DESTINATION == 0).then_some((self.destination as usize, self.destination_size as usize))
    }
}

/// Whether a read the layer serves, enqueued and not finished or dropped,
/// writes title memory in `[at, at + len)` by address: the streaming
/// allocator's question before it hands a released block out again
/// (`larp_gpu::pager` `install`).
pub fn destination_in_flight(at: usize, len: usize) -> bool {
    let Some(scheduler) = scheduler() else {
        return false;
    };
    scheduler.lock().destinations.meets(at, len)
}

// Request options (`DSTORAGE_REQUEST_OPTIONS` bitfields).
/// Bit 0: Inflate zlib (RFC 1950) data.
const ZLIB: u64 = 1;
/// Bits 1-4: decode BCPack data (`DSTORAGE_BCPACK_MODE`, 0..=7).
const BCPACK: u64 = 0xf << 1;
/// Bits 5-20: hardware texture swizzle mode (`DSTORAGE_SWIZZLE_MODE`, 0..5).
const SWIZZLE_MASK: u64 = 0xffff << 5;
/// Bit 21: `DestinationIsPhysicalPages`.
const PAGE_DESTINATION: u64 = 1 << 21;
/// Bit 22: `SourceType` (`0` = file, `1` = memory).
const MEMORY_SOURCE: u64 = 1 << 22;
/// Bit 23: `SourceIsPhysicalPages`.
const PAGE_SOURCE: u64 = 1 << 23;
/// Bits 24-63: `Reserved` (must be 0).
const RESERVED_OPTIONS: u64 = !((1u64 << 24) - 1);

enum Command {
    /// A read, with its retained file reference (when file-backed) and where
    /// its address destination lies, asked at its enqueue
    /// (`larp_gpu::mips::destination`; none for page destinations): from then
    /// on the request names that memory, and one in a mip handle's transient
    /// buffer holds the buffer's memory until the request has run
    /// (`larp_gpu::mips::landed`) or is dropped unrun (a queue closed).
    Read(Request, Option<FileRef>, Option<Destination>),
    Status(Status),
    Signal(FenceSignal),
    Event(EventSignal),
}

enum Completion {
    Status(Status),
    Signal(FenceSignal),
    Event(EventSignal),
}

/// A status entry to write, holding a reference on its array.
struct Status {
    array: Array,
    index: u32,
    /// When the title submitted it.
    submitted: Stamp,
}

impl Drop for Status {
    fn drop(&mut self) {
        release(self.array);
    }
}

impl Status {
    fn entry(&self) -> &AtomicI32 {
        // SAFETY: we hold a reference; the index was checked when enqueued.
        &unsafe { &*self.array }.state.entries[self.index as usize]
    }
}

/// A fence signal to emit when prior reads finish, holding an `AddRef` on `ID3D12Fence`.
struct FenceSignal {
    fence: usize,
    value: u64,
}

impl FenceSignal {
    unsafe fn com_slot(fence: *const c_void, slot: usize) -> *const () {
        // SAFETY: COM object vtable pointer followed by slot entries.
        unsafe { *(*fence.cast::<*const *const ()>()).add(slot) }
    }

    fn new(fence: *const c_void, value: u64) -> Self {
        // SAFETY: `IUnknown::AddRef` is slot 1 on `ID3D12Fence`.
        unsafe {
            let add_ref_fn: extern "system" fn(*const c_void) -> u32 =
                std::mem::transmute(Self::com_slot(fence, 1));
            add_ref_fn(fence);
        }
        Self {
            fence: fence as usize,
            value,
        }
    }

    fn fire(&self) {
        let fence = self.fence as *const c_void;
        // SAFETY: `ID3D12Fence::Signal` is slot 10 (`0x50`) on `ID3D12Fence`.
        unsafe {
            let signal_fn: extern "system" fn(*const c_void, u64) -> HRESULT =
                std::mem::transmute(Self::com_slot(fence, 10));
            let _ = signal_fn(fence, self.value);
        }
    }
}

impl Drop for FenceSignal {
    fn drop(&mut self) {
        let fence = self.fence as *const c_void;
        // SAFETY: `IUnknown::Release` is slot 2 on `ID3D12Fence`.
        unsafe {
            let release_fn: extern "system" fn(*const c_void) -> u32 =
                std::mem::transmute(Self::com_slot(fence, 2));
            release_fn(fence);
        }
    }
}

/// An OS event handle to signal when prior reads finish.
struct EventSignal {
    handle: usize,
}

impl EventSignal {
    fn fire(&self) {
        // SAFETY: Win32 event handle supplied by `EnqueueSetEvent`.
        unsafe { windows_sys::Win32::System::Threading::SetEvent(self.handle as *mut c_void) };
    }
}

extern "system" fn queue_query_interface(
    this: *mut Instance<Queue>,
    iid: *const Guid,
    out: Out,
) -> HRESULT {
    query_instance(this, iid, out, &QUEUE_IIDS)
}

extern "system" fn enqueue_request(this: QueueRef, request: *const Request) {
    // SAFETY: the title passes its request (null tolerated).
    let Some(&request) = (unsafe { request.as_ref() }) else {
        return;
    };
    // SAFETY: a queue we created and the title still holds.
    let queue_source_type = unsafe { &*this }.state.source_type;
    let file = (queue_source_type == DSTORAGE_REQUEST_SOURCE_FILE
        && request.options & (MEMORY_SOURCE | PAGE_SOURCE) == 0
        && !request.source.is_null())
    .then(|| FileRef::retain(request.source.cast::<Instance<File>>().cast_mut()));
    let into = request
        .address_destination()
        .map(|(at, len)| larp_gpu::mips::destination(at, len));
    queue(this, Command::Read(request, file, into));
}

extern "system" fn enqueue_status(this: QueueRef, array: Array, index: u32) {
    // SAFETY: the title passes an array we created (null tolerated).
    let Some(entries) = (unsafe { array.as_ref() }).map(|a| &a.state.entries) else {
        return;
    };
    let Some(entry) = entries.get(index as usize) else {
        tracing::warn!(index, "dstorage: status entry out of range");
        return;
    };
    entry.store(E_PENDING, Ordering::Release);
    add_ref_instance(array);
    queue(
        this,
        Command::Status(Status {
            array,
            index,
            submitted: Stamp::now(),
        }),
    );
}

extern "system" fn enqueue_signal(this: QueueRef, fence: *const c_void, value: u64) {
    if fence.is_null() {
        return;
    }
    queue(this, Command::Signal(FenceSignal::new(fence, value)));
}

extern "system" fn enqueue_set_event(this: QueueRef, handle: *mut c_void) {
    if handle.is_null() || handle as isize == -1 {
        return;
    }
    queue(
        this,
        Command::Event(EventSignal {
            handle: handle as usize,
        }),
    );
}

extern "system" fn cancel_requests_with_tag(this: QueueRef, mask: u64, value: u64) {
    // SAFETY: a queue we created and the title still holds.
    let id = unsafe { &*this }.state.id;
    let Some(scheduler) = scheduler() else {
        return;
    };
    let mut lanes = scheduler.lock();
    let Lanes {
        lanes: queues,
        destinations,
        ..
    } = &mut *lanes;
    let Some(lane) = queues.get_mut(&id) else {
        return;
    };
    lane.unsubmitted.retain(|command| {
        if let Command::Read(r, ..) = command
            && (r.tag & mask) == value
        {
            destinations.remove(r.address_destination());
            return false;
        }
        true
    });
    lane.reads.retain(|(_, r, ..)| {
        if (r.tag & mask) == value {
            destinations.remove(r.address_destination());
            return false;
        }
        true
    });
}

extern "system" fn get_error_event(this: QueueRef) -> *mut c_void {
    // SAFETY: a queue we created and the title still holds.
    let queue = &unsafe { &*this }.state;
    let existing = queue.error_event.load(Ordering::Acquire);
    if existing != 0 {
        return existing as *mut c_void;
    }
    let mut error = queue.error.lock().unwrap_or_else(|e| e.into_inner());
    let existing = queue.error_event.load(Ordering::Acquire);
    if existing != 0 {
        return existing as *mut c_void;
    }
    let initial = i32::from(error.record.failure_count > 0);
    // SAFETY: creates an unnamed manual-reset event for `GetErrorEvent`.
    let handle = unsafe {
        windows_sys::Win32::System::Threading::CreateEventW(
            std::ptr::null(),
            1,
            initial,
            std::ptr::null(),
        )
    };
    if !handle.is_null() {
        error.event = handle as usize;
        queue.error_event.store(handle as usize, Ordering::Release);
    }
    handle
}

extern "system" fn retrieve_error_record(this: QueueRef, record: *mut ErrorRecord) {
    if record.is_null() {
        return;
    }
    // SAFETY: a queue we created and the title still holds.
    let queue = &unsafe { &*this }.state;
    let mut error = queue.error.lock().unwrap_or_else(|e| e.into_inner());
    let out = std::mem::take(&mut error.record);
    if error.event != 0 {
        // SAFETY: Win32 event handle created by `get_error_event`.
        unsafe { windows_sys::Win32::System::Threading::ResetEvent(error.event as *mut c_void) };
    }
    drop(error);
    // SAFETY: caller provides room for `DSTORAGE_ERROR_RECORD`.
    unsafe { record.write(out) };
}

fn queue_info1(this: QueueRef) -> QueueInfo1 {
    // SAFETY: a queue we created and the title still holds.
    let queue = &unsafe { &*this }.state;
    let (entries, unsubmitted) = scheduler()
        .and_then(|s| s.lock().lanes.get(&queue.id).map(|l| (l.entries(), l.unsubmitted.len())))
        .unwrap_or((0, 0));
    let empty_slot_count = queue
        .capacity
        .max(2)
        .saturating_sub(1)
        .saturating_sub(entries.min(usize::from(u16::MAX)) as u16);
    let request_count_until_auto_submit =
        if queue.options & DSTORAGE_QUEUE_OPTION_AUTO_SUBMIT_DISABLED != 0 {
            0
        } else {
            (queue.capacity / 2).saturating_sub(unsubmitted.min(usize::from(u16::MAX)) as u16)
        };
    QueueInfo1 {
        desc: QueueDesc1 {
            source_type: queue.source_type,
            capacity: queue.capacity,
            priority: queue.priority,
            name: queue.name.as_ref().map_or(std::ptr::null(), |s| s.as_ptr()),
            options: queue.options,
        },
        empty_slot_count,
        request_count_until_auto_submit,
    }
}

extern "system" fn query_queue(this: QueueRef, info: *mut QueueInfo) {
    if info.is_null() {
        return;
    }
    let full = queue_info1(this);
    // SAFETY: caller provides room for `DSTORAGE_QUEUE_INFO`.
    unsafe {
        info.write(QueueInfo {
            desc: QueueDesc {
                source_type: full.desc.source_type,
                capacity: full.desc.capacity,
                priority: full.desc.priority,
                name: full.desc.name,
            },
            empty_slot_count: full.empty_slot_count,
            request_count_until_auto_submit: full.request_count_until_auto_submit,
        });
    }
}

extern "system" fn query_queue1(this: QueueRef, info: *mut QueueInfo1) {
    if info.is_null() {
        return;
    }
    let full = queue_info1(this);
    // SAFETY: caller provides room for `DSTORAGE_QUEUE_INFO1`.
    unsafe { info.write(full) };
}

/// Adds a command to the queue; blocks while the queue is full. A queue's
/// requests start at the title's Submit and not before.
///
/// The title fills a batch of up to 4,095 requests into a queue of 4,159
/// (`g_xmem_stream_batch_request_limit` 4095, set by sub_1428CB7D0; the
/// queue line in the log says its capacity) and only at its own Submit
/// (`xmem_pager_submit_vfn` 0x1400E88F0) makes their destinations: first
/// `xmem_pager_flush` 0x140F2C470 maps the batch's pages in its CPU window
/// (`XMemMapPhysicalPagesScatter`) and its GPU window (the page-mapping
/// copies) and writes each mapped page's physical frame into
/// `g_xmem_pager_page_frames` (`xmem_pager_set_page_frame` 0x1455AA6A0,
/// called only there), the array a page-destination request names; then
/// it enqueues the status entry and submits. A request started before
/// that reads the page array of the last mapping of those pages (no code
/// clears an entry when a page is unmapped: `xmem_pager_take_page_frame`
/// 0x14221BA60 leaves it) or zeros (`filled`), and an address destination
/// in the CPU window is written before its pages are mapped there: the
/// bytes go to the pages of the range's previous owner, and the pages the
/// title's resource gets keep what they held. The title sees the request
/// complete all the same and places the resource.
///
/// A queue submits on its own only when it is full and the title could
/// otherwise wait for room forever (never with the title's batches, which
/// fit).
fn queue(this: QueueRef, command: Command) {
    // SAFETY: a queue we created and the title still holds.
    let id = unsafe { &*this }.state.id;
    let Some(scheduler) = scheduler() else {
        return;
    };
    let mut lanes = scheduler.lock();
    loop {
        let Some(lane) = lanes.lanes.get(&id).filter(|l| !l.closed) else {
            return; // closed: dropped (a status releases its array)
        };
        // One slot stays free, as the console's count of empty slots says.
        if lane.entries() + 1 < lane.capacity.max(2) {
            break;
        }
        // Full with commands the title has not submitted: nothing would
        // ever make room. They go now.
        if !lane.unsubmitted.is_empty() {
            lanes.submit(id);
            scheduler.work.notify_all();
            continue;
        }
        lanes = scheduler
            .finished
            .wait(lanes)
            .unwrap_or_else(|e| e.into_inner());
    }
    let Lanes { lanes: queues, destinations, .. } = &mut *lanes;
    let Some(lane) = queues.get_mut(&id) else {
        return;
    };
    if let Command::Read(r, ..) = &command {
        destinations.add(r.address_destination());
    }
    lane.unsubmitted.push(command);
}

extern "system" fn submit(this: QueueRef) {
    let _zone = larp_tracy::zone!("dstorage: the title submits");
    // SAFETY: as above.
    let id = unsafe { &*this }.state.id;
    let Some(scheduler) = scheduler() else {
        return;
    };
    let mut lanes = scheduler.lock();
    let pending = lanes.lanes.get(&id).map_or(0, |l| l.unsubmitted.len());
    tracing::trace!(commands = pending, "dstorage: submit");
    lanes.submit(id);
    scheduler.work.notify_all();
}

/// Ends the queue whatever its reference count: what was not started never
/// completes, and this returns once the reads already running have
/// finished. The title calls this, not `Release`.
extern "system" fn close(this: QueueRef) {
    // SAFETY: as above.
    close_lane(unsafe { &*this }.state.id);
}

/// Says why a request failed; its result.
fn fail(request: &Request, hr: HRESULT, why: &str) -> HRESULT {
    tracing::warn!(
        options = format_args!("{:#x}", request.options),
        offset = request.offset,
        source_size = request.source_size,
        destination_size = request.destination_size,
        intermediate_size = request.intermediate_size,
        tag = request.tag,
        name = text(request.name),
        hr = format_args!("{:#010x}", hr as u32),
        "dstorage: request failed: {why}"
    );
    hr
}

/// Reads, inflates and/or unpacks, and writes one request; how it was
/// served.
fn execute(
    request: &Request,
    into: Option<&Destination>,
    queue_source_type: u64,
) -> Result<Served, HRESULT> {
    let _zone = larp_tracy::zone!("dstorage: request", "{} B", request.destination_size);
    let options = request.options;
    let fail = |hr: HRESULT, why: &str| fail(request, hr, why);
    if options & PAGE_DESTINATION != 0 {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::error!(
                options = format_args!("{options:#x}"),
                destination_size = request.destination_size,
                name = text(request.name),
                "dstorage: requests that name their destination by physical pages are not supported: they fail \
                 with their destinations unwritten"
            );
        });
        return Err(E_NOTIMPL);
    }
    if options & RESERVED_OPTIONS != 0 {
        return Err(fail(E_DSTORAGE_RESERVED_FIELDS, "reserved options set"));
    }
    let swizzle = (options & SWIZZLE_MASK) >> 5;
    if swizzle >= DSTORAGE_SWIZZLE_MODE_MAX {
        return Err(fail(E_DSTORAGE_INVALID_SWIZZLE_MODE, "invalid swizzle mode"));
    }
    let bc = ((options & BCPACK) >> 1) as u8;
    if bc > DSTORAGE_BCPACK_MODE_MAX {
        return Err(fail(E_DSTORAGE_INVALID_BCPACK_MODE, "invalid BCPack mode"));
    }
    if u64::from(options & MEMORY_SOURCE != 0) != queue_source_type {
        return Err(fail(
            E_DSTORAGE_INVALID_SOURCE_TYPE,
            "request source type does not match queue",
        ));
    }
    if options & !(ZLIB | BCPACK | MEMORY_SOURCE) != 0 {
        debug_assert!(swizzle != 0 || options & PAGE_SOURCE != 0);
        return Err(fail(E_NOTIMPL, "unsupported options"));
    }
    if request.source.is_null() || request.destination.is_null() {
        return Err(fail(E_INVALIDARG, "no source or destination"));
    }
    if options & MEMORY_SOURCE == 0 {
        // SAFETY: validated file source above; queued jobs hold a `FileRef` until completion.
        let file = unsafe { &*request.source.cast::<Instance<File>>() };
        if file
            .state
            .file
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .is_none()
        {
            return Err(fail(E_DSTORAGE_FILE_NOT_OPEN, "file is closed"));
        }
    }
    let size = request.destination_size as usize;
    if options & (ZLIB | BCPACK) == 0 {
        if request.source_size > request.destination_size {
            return Err(fail(E_INVALIDARG, "source larger than destination"));
        }
        let size = request.source_size as usize;
        if !matches!(into, Some(Destination::Title | Destination::Buffer(_))) {
            return Err(fail(E_INVALIDARG, "copying"));
        }
        // A file read into a title address is the kernel's write, and the
        // kernel does not fault into the GPU side's guard: a block guarded
        // again between `kernel_write_begins` and the read (the guard over all
        // the views of a page protects other views from other threads) made
        // the read fail with ERROR_INVALID_USER_BUFFER, and the title stops
        // at the failed request (runs amd-C and amd-C2, seconds after the
        // world's first frame). It is read beside and copied in: our copy
        // faults into the guard like the title's own writes.
        // Opening title pages before file I/O leaves them exposed throughout
        // the disk wait, and reports a write even if no bytes could be read.
        let bytes = if options & MEMORY_SOURCE == 0 {
            let mut data = vec![0; size];
            read_into(request, &mut data).map_err(|hr| fail(hr, "reading the plain source"))?;
            Some(data)
        } else { None };
        return stats::timed(Phase::Write, || {
            into_destination(request, into, size, |out| {
                if let Some(data) = &bytes { out.copy_from_slice(data); }
                else { read_into(request, out)?; }
                Ok(size)
            })
        })
        .map(|()| Served::Plain)
        .map_err(|hr| fail(hr, "copying"));
    }
    let tables = if bc != 0 { Some(bcpack_tables()?) } else { None };
    // The store: a BCPack request from a file it holds is written from
    // there, through the same destination path as a decode.
    let wanted = store::wanted(request, file_id(request));
    let stored = wanted.as_ref().and_then(|w| stats::timed(Phase::Store, || w.get()));
    if let (Some(wanted), Some(stored)) = (&wanted, stored) {
        let bytes = stored.bytes();
        if store::check() {
            let mut decoded = vec![0; size];
            let n = unpacked_source(request, bc)
                .and_then(|source| unpack(request, bc, tables, &source, &mut decoded))
                .ok();
            wanted.checked(request, bytes, n.map(|n| &decoded[..n]));
        }
        let n = bytes.len().min(size);
        stats::timed(Phase::Write, || {
            into_destination(request, into, size, |out| {
                out[..n].copy_from_slice(&bytes[..n]);
                Ok(n)
            })
        })?;
        return Ok(Served::Stored);
    }
    let source = unpacked_source(request, bc)?;
    let mut kept = None;
    stats::timed(Phase::Write, || {
        into_destination(request, into, size, |out| {
            let n = unpack(request, bc, tables, &source, out)?;
            if let Some(wanted) = &wanted {
                kept = stats::timed(Phase::Store, || wanted.keep(&out[..n]));
            }
            Ok(n)
        })
    })?;
    if let (Some(wanted), Some(kept)) = (wanted, kept) {
        wanted.put(kept);
    }
    tracing::trace!(
        options = format_args!("{options:#x}"),
        offset = request.offset,
        size,
        "dstorage: request done"
    );
    Ok(Served::Decoded)
}

/// The store's name for a request's file (none for a memory source).
fn file_id(request: &Request) -> Option<&store::FileId> {
    if request.options & MEMORY_SOURCE != 0 {
        return None;
    }
    // SAFETY: a file object we created; the title keeps it open until the
    // request completes.
    unsafe { &*request.source.cast::<Instance<File>>() }
        .state
        .id
        .as_ref()
}

/// A compressed request's source as the last stage takes it: read, and
/// with zlib before BCPack (the console's order) inflated.
fn unpacked_source(request: &Request, bc: u8) -> Result<Cow<'static, [u8]>, HRESULT> {
    let source = read_source(request).map_err(|hr| fail(request, hr, "reading the source"))?;
    if bc != 0 && request.options & ZLIB != 0 {
        let mut packed = vec![0; request.intermediate_size as usize];
        let n = inflate(&source, &mut packed).map_err(|hr| fail(request, hr, "zlib"))?;
        packed.truncate(n);
        return Ok(Cow::Owned(packed));
    }
    Ok(source)
}

/// The last stage into `out` (the destination's size): BCPack with
/// `tables`, else zlib. Returns the bytes it produced.
fn unpack(request: &Request, bc: u8, tables: Option<&Tables>, source: &[u8], out: &mut [u8]) -> Result<usize, HRESULT> {
    match tables {
        Some(tables) => stats::timed(Phase::Unpack, || bcpack::decode(bc, source, out, tables))
            .map(|()| out.len())
            .map_err(|e| fail(request, INVALID_DATA, &e.to_string())),
        None => inflate(source, out).map_err(|hr| fail(request, hr, "zlib")),
    }
}

/// Inflates a zlib stream into `out`, returning the bytes written. A stream
/// that ends short of `out` passes: the title's chunks fill it exactly, and
/// nothing says that is required.
fn inflate(source: &[u8], out: &mut [u8]) -> Result<usize, HRESULT> {
    let _zone = larp_tracy::zone!("dstorage: inflate");
    stats::timed(Phase::Inflate, || inflate_into(source, out))
}

fn inflate_into(source: &[u8], out: &mut [u8]) -> Result<usize, HRESULT> {
    thread_local! {
        static INFLATE: std::cell::RefCell<zlib_rs::Inflate> =
            std::cell::RefCell::new(zlib_rs::Inflate::new(true, 15));
    }
    INFLATE.with_borrow_mut(|state| {
        state.reset(true);
        // `Inflate::decompress` cannot distinguish a valid empty stream from
        // an insufficient buffer when `avail_out == 0`, so use a 1-byte scratch
        // destination and verify `written <= out_len` afterward.
        let out_len = out.len();
        let mut scratch = [0u8; 1];
        let dest = if out_len == 0 { &mut scratch[..] } else { out };
        let (mut in_pos, mut out_pos) = (0usize, 0usize);
        let status = loop {
            match state.decompress(
                &source[in_pos..],
                &mut dest[out_pos..],
                zlib_rs::InflateFlush::NoFlush,
            ) {
                Ok(zlib_rs::Status::StreamEnd) => break Ok(zlib_rs::Status::StreamEnd),
                Ok(zlib_rs::Status::Ok) => {
                    let next_in = state.total_in() as usize;
                    let next_out = state.total_out() as usize;
                    if next_in == in_pos && next_out == out_pos {
                        break Ok(zlib_rs::Status::BufError);
                    }
                    in_pos = next_in;
                    out_pos = next_out;
                }
                other => break other,
            }
        };
        let written = state.total_out() as usize;
        match status {
            Ok(zlib_rs::Status::StreamEnd) if written <= out_len => Ok(written),
            other => {
                tracing::debug!(?other, "dstorage: zlib stream");
                Err(INVALID_DATA)
            }
        }
    })
}

/// The BCPack format's constant tables, parsed once for the process. If
/// they do not parse every BCPack request fails: one warning, then debug.
fn bcpack_tables() -> Result<&'static Tables, HRESULT> {
    static TABLES: OnceLock<Result<Tables, String>> = OnceLock::new();
    static WARNED: AtomicBool = AtomicBool::new(false);
    match TABLES.get_or_init(load_bcpack_tables) {
        Ok(tables) => Ok(tables),
        Err(why) if !WARNED.swap(true, Ordering::Relaxed) => {
            tracing::warn!("dstorage: BCPack requests fail: {why}");
            Err(E_NOTIMPL)
        }
        Err(_) => {
            tracing::trace!("dstorage: BCPack request failed: no tables");
            Err(E_NOTIMPL)
        }
    }
}

/// The tables larp ships with.
fn load_bcpack_tables() -> Result<Tables, String> {
    Tables::builtin().map_err(|e| format!("the built-in BCPack tables: {e}"))
}

/// A compressed request's source: borrowed from memory, or read from the
/// file.
fn read_source(request: &Request) -> Result<Cow<'static, [u8]>, HRESULT> {
    let _zone = larp_tracy::zone!("dstorage: read the source");
    let size = request.source_size as usize;
    if request.options & MEMORY_SOURCE != 0 {
        // SAFETY: the title's source holds `size` bytes until completion.
        let bytes = unsafe { std::slice::from_raw_parts(request.source.cast(), size) };
        return Ok(Cow::Borrowed(bytes));
    }
    let mut bytes = vec![0; size];
    read_into(request, &mut bytes)?;
    Ok(Cow::Owned(bytes))
}

/// Fills `out` (the source size) from the request's file or memory.
fn read_into(request: &Request, out: &mut [u8]) -> Result<(), HRESULT> {
    let _zone = larp_tracy::zone!("dstorage: read");
    stats::timed(Phase::Read, || read_from(request, out))
}

fn read_from(request: &Request, out: &mut [u8]) -> Result<(), HRESULT> {
    if request.options & MEMORY_SOURCE != 0 {
        // SAFETY: the title's source holds `out.len()` bytes until completion.
        out.copy_from_slice(unsafe { std::slice::from_raw_parts(request.source.cast(), out.len()) });
        return Ok(());
    }
    // SAFETY: a file object we created; the title keeps it until completion.
    let guard = unsafe { &*request.source.cast::<Instance<File>>() }
        .state
        .file
        .read()
        .unwrap_or_else(|e| e.into_inner());
    let Some(file) = guard.as_ref() else {
        return Err(E_DSTORAGE_FILE_NOT_OPEN);
    };
    let mut done = 0;
    loop {
        if done == out.len() {
            break Ok(());
        }
        match file.seek_read(&mut out[done..], request.offset + done as u64) {
            Ok(0) => break Err(END_OF_FILE),
            Ok(n) => done += n,
            Err(error) => break Err(from_win32(&error)),
        }
    }
}

/// Runs `fill` on the destination's first `len` bytes; `fill` returns how
/// many it produced. GPU-visible destinations are host memory like the
/// rest (GPU address = CPU address), so the address is written in place.
/// `into` is where the destination lies, asked at the request's enqueue
/// ([`Command::Read`]). One inside a mip handle's transient buffer
/// (`larp_gpu::mips::read_into`) is the layer's own memory: written
/// there, with nothing announced. One that is a handle, or that runs past
/// such a buffer, is no memory to write: the request fails.
fn into_destination(
    request: &Request,
    into: Option<&Destination>,
    len: usize,
    fill: impl FnOnce(&mut [u8]) -> Result<usize, HRESULT>,
) -> Result<(), HRESULT> {
    let _zone = larp_tracy::zone!("dstorage: into the destination");
    match into {
        Some(Destination::Title) => {}
        Some(Destination::Buffer(_)) => {
            // SAFETY: the buffer holds the request's `destination_size`
            // bytes, at least `len`, and the request's hold keeps them until
            // it has run.
            let out = unsafe { std::slice::from_raw_parts_mut(request.destination.cast::<u8>(), len) };
            return fill(out).map(drop);
        }
        // (None: a page destination, which `execute` fails before.)
        Some(Destination::Refused) | None => return Err(E_INVALIDARG),
    }
    // Opens the guarded blocks. `fill` writes from user mode (a file read is
    // read beside first, see `execute`), so a block guarded again meanwhile
    // faults into the guard instead of failing the write.
    larp_gpu::kernel_write_begins(request.destination as usize, len);
    // SAFETY: the title's destination holds `destination_size` bytes, at
    // least `len`, and nothing else writes it until completion.
    let out = unsafe { std::slice::from_raw_parts_mut(request.destination.cast::<u8>(), len) };
    let done = fill(out);
    // The GPU side is told the bytes changed once they are in: `fill` reads
    // the file and decodes, and told before it a submission or a texture
    // drain that began meanwhile took the destination half written, with
    // nothing to tell it again. (After a failure too: part may be written.)
    larp_gpu::kernel_wrote(request.destination as usize, len);
    done.map(drop)
}

/// Slots by the 2020 order, which the argument shapes at
/// the title's call sites match (0x18, 0x20, 0x30 and 0x40 are called).
/// Spare slots follow, as on the factory: a method a newer interface adds
/// logs its offset instead of jumping into whatever lies past the table.
static QUEUE_VTABLE: Methods<16> = Methods([
    queue_query_interface as *const (),   // 0x00
    add_ref_instance::<Queue> as *const (),
    release::<Queue> as *const (),
    enqueue_request as *const (),          // 0x18
    enqueue_status as *const (),           // 0x20
    enqueue_signal as *const (),           // 0x28
    submit as *const (),                   // 0x30
    cancel_requests_with_tag as *const (), // 0x38
    close as *const (),                    // 0x40
    get_error_event as *const (),          // 0x48
    retrieve_error_record as *const (),    // 0x50
    query_queue as *const (),              // 0x58
    enqueue_set_event as *const (),        // 0x60 (IDStorageQueueX1::EnqueueSetEvent)
    query_queue1 as *const (),             // 0x68 (IDStorageQueueX2::Query1)
    missing::<14> as *const (),
    missing::<15> as *const (),
]);

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "dstorage",
        dlls: &["xcrdapi.dll"],
        exports: vec![hle_export!(DStorageGetFactory)],
    }
}

#[cfg(test)]
mod queue_tests {
    use super::*;

    /// Verifies all DirectStorage structs match `dstorage_xs.h` (`#pragma pack(push, 16)` on x64).
    #[test]
    fn dstorage_struct_layouts_match_gdk() {
        assert_layout!(QueueDesc, 0x18, {
            source_type: 0x00,
            capacity: 0x08,
            priority: 0x0a,
            name: 0x10,
        });
        assert_layout!(QueueDesc1, 0x20, {
            source_type: 0x00,
            capacity: 0x08,
            priority: 0x0a,
            name: 0x10,
            options: 0x18,
        });
        assert_layout!(QueueInfo, 0x20, {
            desc: 0x00,
            empty_slot_count: 0x18,
            request_count_until_auto_submit: 0x1a,
        });
        assert_layout!(QueueInfo1, 0x28, {
            desc: 0x00,
            empty_slot_count: 0x20,
            request_count_until_auto_submit: 0x22,
        });
        assert_layout!(Request, 0x48, {
            options: 0x00,
            destination: 0x08,
            _page_offset: 0x10,
            destination_size: 0x18,
            source: 0x20,
            offset: 0x28,
            source_size: 0x30,
            intermediate_size: 0x34,
            tag: 0x38,
            name: 0x40,
        });
        assert_layout!(ErrorRecord, 0x290, {
            failure_count: 0x00,
            first_failure: 0x08,
        });
        assert_layout!(ErrorFailure, 0x288, {
            hresult: 0x00,
            command_type: 0x04,
            details: 0x08,
        });
        assert_layout!(ErrorRequest, 0x280, {
            options: 0x00,
            destination: 0x08,
            destination_size: 0x10,
            filename: 0x14,
            file_offset: 0x220,
            source: 0x228,
            source_size: 0x230,
            cancellation_tag: 0x238,
            name: 0x240,
        });
        assert_layout!(PriorityStats, 0x30, {
            current_queue_count: 0x00,
            pending_request_count: 0x14,
            total_request_source_byte_count: 0x20,
            total_request_destination_byte_count: 0x28,
        });
        assert_layout!(Stats, 0x100, {
            low_priority_stats: 0x00,
            normal_priority_stats: 0x30,
            high_priority_stats: 0x60,
            realtime_priority_stats: 0x90,
            current_open_virtual_disk_count: 0xc0,
            error_count: 0xfc,
        });
    }

    /// The queue's table has spare slots past the 2020 ones, each its own
    /// logging stub, so a newer method never jumps past the table.
    #[test]
    fn the_queue_table_has_room_after_its_last_method() {
        let table = &QUEUE_VTABLE.0;
        assert!(table.len() >= 16, "{} slots", table.len());
        let spares = &table[12..];
        assert!(spares.iter().all(|f| !f.is_null()));
        for (i, f) in spares.iter().enumerate() {
            assert!(!spares[..i].contains(f), "spare slot {} repeats", 12 + i);
        }
    }

    #[test]
    fn the_staging_gate_charges_plain_files_and_the_overlapping_decode_buffers() {
        let base = Request {
            options: 0, destination: std::ptr::null_mut(), _page_offset: 0, destination_size: 64 << 20,
            source: std::ptr::null(), offset: 0, source_size: 8 << 20, intermediate_size: 24 << 20,
            tag: 0, name: std::ptr::null(),
        };
        let size = |options| staging_bytes(&Request { options, ..base });
        assert_eq!(size(0) * 4, STAGING);
        assert_eq!(size(MEMORY_SOURCE), 0);
        assert_eq!(size(ZLIB), 8 << 20);
        assert_eq!(size(ZLIB | 2), STAGING);
        assert_eq!(size(MEMORY_SOURCE | ZLIB | 2), 24 << 20);
    }

    fn queue_for_test() -> *mut Instance<Queue> {
        let desc = QueueDesc1 {
            source_type: DSTORAGE_REQUEST_SOURCE_MEMORY,
            capacity: 8,
            priority: DSTORAGE_PRIORITY_REALTIME,
            name: std::ptr::null(),
            options: DSTORAGE_QUEUE_OPTION_AUTO_SUBMIT_DISABLED,
        };
        let mut raw = std::ptr::null_mut();
        assert_eq!(create_queue1(std::ptr::null(), &desc, &IID_IDSTORAGE_QUEUE_X2, &mut raw), S_OK);
        raw.cast()
    }

    #[test]
    fn factory_iids_and_queue_desc_variants_work() {
        for iid in [
            IID_IUNKNOWN,
            IID_IDSTORAGE_FACTORY_X,
            IID_IDSTORAGE_FACTORY_X1,
            IID_IDSTORAGE_FACTORY_X2,
        ] {
            let mut out = std::ptr::null_mut();
            assert_eq!(DStorageGetFactory(&iid, &mut out), S_OK);
            assert!(!out.is_null());
            let mut qi_out = std::ptr::null_mut();
            assert_eq!(factory_query_interface(out, &IID_IDSTORAGE_FACTORY_X1, &mut qi_out), S_OK);
            assert_eq!(qi_out, out);
        }

        let bogus = Guid::new(1, 2, 3, [4; 8]);
        let mut out = std::ptr::dangling_mut::<c_void>();
        assert_eq!(DStorageGetFactory(&bogus, &mut out), E_NOINTERFACE);
        assert!(out.is_null());

        // `IDStorageFactoryX::CreateQueue` reads 24-byte `DSTORAGE_QUEUE_DESC`.
        let qname = c"test-v0";
        let desc0 = QueueDesc {
            source_type: DSTORAGE_REQUEST_SOURCE_MEMORY,
            capacity: 128,
            priority: DSTORAGE_PRIORITY_REALTIME,
            name: qname.as_ptr(),
        };
        let mut q0 = std::ptr::null_mut();
        assert_eq!(create_queue(std::ptr::null(), &desc0, &IID_IDSTORAGE_QUEUE_X, &mut q0), S_OK);
        let q0: *mut Instance<Queue> = q0.cast();

        let mut info = unsafe { std::mem::zeroed::<QueueInfo>() };
        query_queue(q0, &mut info);
        assert_eq!(info.desc.source_type, DSTORAGE_REQUEST_SOURCE_MEMORY);
        assert_eq!(info.desc.capacity, 128);
        assert_eq!(info.desc.priority, DSTORAGE_PRIORITY_REALTIME);
        assert_eq!(info.empty_slot_count, 127);
        assert_eq!(info.request_count_until_auto_submit, 64);

        // `CreateQueue1` reads 32-byte `DSTORAGE_QUEUE_DESC1` with `AutoSubmitDisabled`.
        let desc1 = QueueDesc1 {
            source_type: 0,
            capacity: 128,
            priority: 1,
            name: std::ptr::null(),
            options: DSTORAGE_QUEUE_OPTION_AUTO_SUBMIT_DISABLED,
        };
        let mut q1 = std::ptr::null_mut();
        assert_eq!(create_queue1(std::ptr::null(), &desc1, &IID_IDSTORAGE_QUEUE_X2, &mut q1), S_OK);
        let q1: *mut Instance<Queue> = q1.cast();
        let mut info1 = unsafe { std::mem::zeroed::<QueueInfo1>() };
        query_queue1(q1, &mut info1);
        assert_eq!(info1.desc.options, DSTORAGE_QUEUE_OPTION_AUTO_SUBMIT_DISABLED);
        assert_eq!(info1.request_count_until_auto_submit, 0);

        // Bad source type / priority / reserved option bits fail cleanly.
        let mut bad = std::ptr::null_mut();
        assert_eq!(
            create_queue1(
                std::ptr::null(),
                &QueueDesc1 { source_type: 2, ..desc1 },
                &IID_IDSTORAGE_QUEUE_X2,
                &mut bad,
            ),
            E_DSTORAGE_INVALID_SOURCE_TYPE
        );
        assert_eq!(
            create_queue1(
                std::ptr::null(),
                &QueueDesc1 { priority: 3, ..desc1 },
                &IID_IDSTORAGE_QUEUE_X2,
                &mut bad,
            ),
            E_DSTORAGE_INVALID_QUEUE_PRIORITY
        );
        assert_eq!(
            create_queue1(
                std::ptr::null(),
                &QueueDesc1 { options: 2, ..desc1 },
                &IID_IDSTORAGE_QUEUE_X2,
                &mut bad,
            ),
            E_DSTORAGE_RESERVED_FIELDS
        );
        for non_rt_prio in [DSTORAGE_PRIORITY_LOW, 0, 1] {
            assert_eq!(
                create_queue1(
                    std::ptr::null(),
                    &QueueDesc1 {
                        source_type: DSTORAGE_REQUEST_SOURCE_MEMORY,
                        priority: non_rt_prio,
                        ..desc1
                    },
                    &IID_IDSTORAGE_QUEUE_X2,
                    &mut bad,
                ),
                E_DSTORAGE_INVALID_MEMORY_QUEUE_PRIORITY
            );
            assert_eq!(
                create_queue(
                    std::ptr::null(),
                    &QueueDesc {
                        source_type: DSTORAGE_REQUEST_SOURCE_MEMORY,
                        priority: non_rt_prio,
                        ..desc0
                    },
                    &IID_IDSTORAGE_QUEUE_X,
                    &mut bad,
                ),
                E_DSTORAGE_INVALID_MEMORY_QUEUE_PRIORITY
            );
        }

        // `Factory` methods: SetCpuAffinity, SetDebugFlags, GetStats.
        assert_eq!(set_cpu_affinity(std::ptr::null(), 0xff), S_OK);
        set_debug_flags(std::ptr::null(), 0x7);
        let mut stats = Stats { error_count: 99, ..Default::default() };
        get_stats(std::ptr::null(), &mut stats);
        assert_eq!(stats.error_count, 0);

        // `DSTORAGE_PRIORITY_REALTIME` (2) maps to its own highest class (class 3, lowest cost).
        let rt_lane = Lane::new(DSTORAGE_PRIORITY_REALTIME, 128, Arc::default());
        let hi_lane = Lane::new(1, 128, Arc::default());
        assert_eq!(rt_lane.class, 3);
        assert_eq!(hi_lane.class, 2);
        assert!(COST[rt_lane.class] < COST[hi_lane.class]);

        // `Queue` QueryInterface accepts IUnknown, IDStorageQueueX, X1, X2.
        for q_iid in [IID_IUNKNOWN, IID_IDSTORAGE_QUEUE_X, IID_IDSTORAGE_QUEUE_X1, IID_IDSTORAGE_QUEUE_X2] {
            let mut q_qi = std::ptr::null_mut();
            assert_eq!(queue_query_interface(q1, &q_iid, &mut q_qi), S_OK);
            assert_eq!(q_qi, q1.cast());
            assert_eq!(release::<Queue>(q_qi.cast()), 1);
        }
        let mut q_bad = std::ptr::dangling_mut::<c_void>();
        assert_eq!(queue_query_interface(q1, &bogus, &mut q_bad), E_NOINTERFACE);
        assert!(q_bad.is_null());

        release(q0);
        release(q1);
    }

    #[test]
    fn request_options_validate_bcpack_swizzle_and_reserved_bits() {
        let mut dst = [0u8; 16];
        let src = [0u8; 16];
        let base = Request {
            options: MEMORY_SOURCE,
            destination: dst.as_mut_ptr().cast(),
            _page_offset: 0,
            destination_size: 16,
            source: src.as_ptr().cast(),
            offset: 0,
            source_size: 16,
            intermediate_size: 0,
            tag: 0,
            name: std::ptr::null(),
        };
        // Invalid BCPack mode (8 > BC7=7)
        assert_eq!(
            execute(
                &Request {
                    options: MEMORY_SOURCE | (8 << 1),
                    ..base
                },
                Some(&Destination::Title),
                DSTORAGE_REQUEST_SOURCE_MEMORY,
            )
            .err(),
            Some(E_DSTORAGE_INVALID_BCPACK_MODE)
        );
        // Invalid swizzle mode (5 == DSTORAGE_SWIZZLE_MODE_MAX)
        assert_eq!(
            execute(
                &Request {
                    options: MEMORY_SOURCE | (5 << 5),
                    ..base
                },
                Some(&Destination::Title),
                DSTORAGE_REQUEST_SOURCE_MEMORY,
            )
            .err(),
            Some(E_DSTORAGE_INVALID_SWIZZLE_MODE)
        );
        // Valid swizzle mode (1..4) is unsupported -> E_NOTIMPL
        assert_eq!(
            execute(
                &Request {
                    options: MEMORY_SOURCE | (1 << 5),
                    ..base
                },
                Some(&Destination::Title),
                DSTORAGE_REQUEST_SOURCE_MEMORY,
            )
            .err(),
            Some(E_NOTIMPL)
        );
        // Reserved high bit set
        assert_eq!(
            execute(
                &Request {
                    options: MEMORY_SOURCE | (1 << 24),
                    ..base
                },
                Some(&Destination::Title),
                DSTORAGE_REQUEST_SOURCE_MEMORY,
            )
            .err(),
            Some(E_DSTORAGE_RESERVED_FIELDS)
        );
        // Mismatched request `MEMORY_SOURCE` vs `queue_source_type`
        assert_eq!(
            execute(
                &base,
                Some(&Destination::Title),
                DSTORAGE_REQUEST_SOURCE_FILE
            )
            .err(),
            Some(E_DSTORAGE_INVALID_SOURCE_TYPE)
        );
        assert_eq!(
            execute(
                &Request { options: 0, ..base },
                Some(&Destination::Title),
                DSTORAGE_REQUEST_SOURCE_MEMORY,
            )
            .err(),
            Some(E_DSTORAGE_INVALID_SOURCE_TYPE)
        );
    }

    #[test]
    fn status_signal_event_cancel_and_error_record_work() {
        use windows_sys::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
        use windows_sys::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

        #[repr(C)]
        struct MockFence {
            vtable: *const [*const (); 11],
            refs: AtomicU32,
            signaled: AtomicU32,
        }
        extern "system" fn mock_qi(_: *const c_void, _: *const Guid, _: Out) -> HRESULT {
            E_NOINTERFACE
        }
        extern "system" fn mock_add_ref(this: *const MockFence) -> u32 {
            unsafe { &*this }.refs.fetch_add(1, Ordering::Relaxed) + 1
        }
        extern "system" fn mock_release(this: *const MockFence) -> u32 {
            unsafe { &*this }.refs.fetch_sub(1, Ordering::AcqRel) - 1
        }
        extern "system" fn mock_unused() -> HRESULT {
            E_NOTIMPL
        }
        extern "system" fn mock_signal(this: *const MockFence, value: u64) -> HRESULT {
            unsafe { &*this }.signaled.store(value as u32, Ordering::Release);
            S_OK
        }
        static MOCK_VT: Methods<11> = Methods([
            mock_qi as *const (),
            mock_add_ref as *const (),
            mock_release as *const (),
            mock_unused as *const (),
            mock_unused as *const (),
            mock_unused as *const (),
            mock_unused as *const (),
            mock_unused as *const (),
            mock_unused as *const (),
            mock_unused as *const (),
            mock_signal as *const (),
        ]);

        let q = queue_for_test();
        let mut status_raw = std::ptr::null_mut();
        assert_eq!(
            create_status_array(std::ptr::null(), 2, std::ptr::null(), &IID_IDSTORAGE_STATUS_ARRAY_X, &mut status_raw),
            S_OK
        );
        let status_arr: Array = status_raw.cast();
        assert_eq!(status_result(status_arr, 2), E_DSTORAGE_INDEX_BOUND);

        let fence = MockFence {
            vtable: &MOCK_VT.0,
            refs: AtomicU32::new(1),
            signaled: AtomicU32::new(0),
        };
        let event = unsafe { CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()) };
        assert!(!event.is_null());

        let mut dst = [0u8; 16];
        let src = [0x5Au8; 16];
        let req_ok = Request {
            options: MEMORY_SOURCE,
            destination: dst.as_mut_ptr().cast(),
            _page_offset: 0,
            destination_size: 16,
            source: src.as_ptr().cast(),
            offset: 0,
            source_size: 16,
            intermediate_size: 0,
            tag: 0x10,
            name: std::ptr::null(),
        };
        let req_cancel = Request {
            tag: 0x20,
            destination: dst[8..].as_mut_ptr().cast(),
            destination_size: 8,
            source_size: 8,
            ..req_ok
        };
        enqueue_request(q, &req_ok);
        enqueue_request(q, &req_cancel);
        cancel_requests_with_tag(q, 0xff, 0x20);
        enqueue_status(q, status_arr, 0);
        enqueue_signal(q, std::ptr::from_ref(&fence).cast(), 42);
        enqueue_set_event(q, event);
        assert!(!is_complete(status_arr, 0));

        submit(q);
        assert_eq!(unsafe { WaitForSingleObject(event, 5_000) }, WAIT_OBJECT_0);
        assert!(is_complete(status_arr, 0));
        assert_eq!(status_result(status_arr, 0), S_OK);
        assert_eq!(dst, src);
        assert_eq!(fence.signaled.load(Ordering::Acquire), 42);
        assert_eq!(fence.refs.load(Ordering::Acquire), 1);

        // Trigger a failing request and verify `GetErrorEvent` / `RetrieveErrorRecord`.
        let err_event = get_error_event(q);
        assert!(!err_event.is_null());
        let bad_req = Request {
            options: MEMORY_SOURCE | (8 << 1),
            name: c"bad-req".as_ptr(),
            tag: 0xABCD,
            ..req_ok
        };
        enqueue_request(q, &bad_req);
        enqueue_status(q, status_arr, 1);
        submit(q);
        assert_eq!(unsafe { WaitForSingleObject(err_event, 5_000) }, WAIT_OBJECT_0);
        assert!(is_complete(status_arr, 1));
        assert_eq!(status_result(status_arr, 1), E_DSTORAGE_INVALID_BCPACK_MODE);

        let mut rec = ErrorRecord::default();
        retrieve_error_record(q, &mut rec);
        assert_eq!(rec.failure_count, 1);
        assert_eq!(rec.first_failure.hresult, E_DSTORAGE_INVALID_BCPACK_MODE);
        assert_eq!(rec.first_failure.command_type, DSTORAGE_COMMAND_TYPE_REQUEST);
        unsafe {
            assert_eq!(rec.first_failure.details.request.cancellation_tag, 0xABCD);
            assert_eq!(&rec.first_failure.details.request.name[..8], b"bad-req\0");
        }

        // Subsequent retrieval sees cleared state.
        retrieve_error_record(q, &mut rec);
        assert_eq!(rec.failure_count, 0);
        assert_eq!(rec.first_failure.command_type, DSTORAGE_COMMAND_TYPE_NONE);

        unsafe { CloseHandle(event) };
        release(status_arr);
        release(q);
    }

    #[test]
    fn file_close_and_get_handle_respect_lifetime() {
        use std::io::Write;
        use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};

        let dir = std::env::temp_dir().join(format!("larp-dstorage-file-test-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("sample.bin");
        let mut f = std::fs::File::create(&path).unwrap();
        f.write_all(b"hello dstorage").unwrap();
        drop(f);

        let wide: Vec<u16> = path.to_string_lossy().encode_utf16().chain(Some(0)).collect();
        let mut file_raw = std::ptr::null_mut();
        assert_eq!(
            open_file(std::ptr::null(), wide.as_ptr(), &IID_IDSTORAGE_FILE_X, &mut file_raw),
            S_OK
        );
        let file: FilePtr = file_raw.cast();

        let dup = file_get_handle(file);
        assert_ne!(dup, INVALID_HANDLE_VALUE);
        assert!(!dup.is_null());
        unsafe { CloseHandle(dup) };

        file_close(file);
        assert_eq!(file_get_handle(file), INVALID_HANDLE_VALUE);

        let mut dst = [0u8; 8];
        let req = Request {
            options: 0,
            destination: dst.as_mut_ptr().cast(),
            _page_offset: 0,
            destination_size: 8,
            source: file.cast(),
            offset: 0,
            source_size: 8,
            intermediate_size: 0,
            tag: 0,
            name: std::ptr::null(),
        };
        assert_eq!(
            execute(
                &req,
                Some(&Destination::Title),
                DSTORAGE_REQUEST_SOURCE_FILE
            )
            .err(),
            Some(E_DSTORAGE_FILE_NOT_OPEN)
        );

        release(file);
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_dir(&dir);
    }

    #[test]
    fn cancelling_a_queue_leaves_an_overlapping_running_read_protected() {
        let (a, b) = (queue_for_test(), queue_for_test());
        let mut bytes = [0u8; 96];
        let source = [1u8; 32];
        let at = bytes.as_ptr() as usize;
        let r = Request {
            options: MEMORY_SOURCE, destination: bytes.as_mut_ptr().cast(), _page_offset: 0, destination_size: 32,
            source: source.as_ptr().cast(), offset: 0, source_size: 32, intermediate_size: 0, tag: 0, name: std::ptr::null(),
        };
        enqueue_request(a, &r);
        enqueue_request(b, &r);
        enqueue_request(b, &Request { destination: bytes[64..].as_mut_ptr().cast(), ..r });
        assert!(destination_in_flight(at + 64, 32));

        let scheduler = scheduler().unwrap();
        let job = {
            let mut lanes = scheduler.lock();
            // SAFETY: the test holds its newly created queue until `release`.
            let id = unsafe { (*a).state.id };
            lanes.submit(id);
            assert!(lanes.destinations.meets(at, 32));
            let job = lanes.start().expect("the submitted read");
            assert_eq!(job.lane, id);
            job
        };
        close(b);
        assert!(!destination_in_flight(at + 64, 32));
        assert!(destination_in_flight(at + 31, 1));
        scheduler.lock().finish(&job, Err(E_INVALIDARG));
        assert!(!destination_in_flight(at, 32));
        release(a);
        release(b);
    }

    #[test]
    fn dstorage_workers_are_capped_by_installed_memory() {
        assert_eq!(dstorage_workers_for(Some(15), 16), 4);
        assert_eq!(dstorage_workers_for(Some(16), 16), 4);
        assert_eq!(dstorage_workers_for(Some(17), 16), 6);
        assert_eq!(dstorage_workers_for(Some(23), 16), 6);
        assert_eq!(dstorage_workers_for(Some(24), 16), 6);
        assert_eq!(dstorage_workers_for(Some(25), 16), 12);
        assert_eq!(dstorage_workers_for(Some(31), 24), 12);
        assert_eq!(dstorage_workers_for(Some(32), 16), 12);
        assert_eq!(dstorage_workers_for(Some(33), 32), 16);
        assert_eq!(dstorage_workers_for(Some(63), 32), 16);
        assert_eq!(dstorage_workers_for(Some(64), 32), 16);
        assert_eq!(dstorage_workers_for(Some(65), 32), 24);
        assert_eq!(dstorage_workers_for(Some(128), 32), 24);
        assert_eq!(dstorage_workers_for(None, 12), 8);
        assert_eq!(dstorage_workers_for(Some(32), 4), 4);
        assert_eq!(dstorage_workers_for(Some(16), 0), 1);
    }

    fn test_lanes(staging: u64) -> Lanes {
        Lanes {
            lanes: HashMap::new(),
            destinations: Default::default(),
            next_id: 0,
            next_seq: 0,
            staged: 0,
            staging,
            starved: false,
            blocked: None,
            clock: [0; DSTORAGE_PRIORITY_COUNT],
            now: 0,
            lane_now: [0; DSTORAGE_PRIORITY_COUNT],
        }
    }

    fn test_req(source_size: u32, options: u64) -> Request {
        Request {
            options,
            destination: std::ptr::null_mut(),
            _page_offset: 0,
            destination_size: source_size,
            source: std::ptr::null(),
            offset: 0,
            source_size,
            intermediate_size: 0,
            tag: 0,
            name: std::ptr::null(),
        }
    }

    fn push_read(lanes: &mut Lanes, id: u64, source_size: u32) {
        lanes
            .lanes
            .get_mut(&id)
            .unwrap()
            .unsubmitted
            .push(Command::Read(test_req(source_size, 0), None, None));
        lanes.submit(id);
    }

    #[test]
    fn start_bypasses_head_of_line_blocking_across_lanes_and_allows_first_large_request() {
        let mut lanes = test_lanes(16 << 20);
        lanes.lanes.insert(1, Lane::new(1, 8, Arc::default()));
        lanes.lanes.insert(2, Lane::new(0, 8, Arc::default()));

        // First large request (> staging) is still allowed when staged == 0.
        push_read(&mut lanes, 1, 20 << 20);
        let mut large = lanes.start().expect("first large request allowed");
        assert_eq!(large.lane, 1);
        assert_eq!(lanes.staged, 20 << 20);
        lanes.release_staging(&mut large);
        assert_eq!(lanes.staged, 0);
        assert_eq!(large.staging, 0);
        lanes.finish(&large, Ok(()));
        assert_eq!(lanes.staged, 0);

        // Hold 10 MiB in flight; high-priority lane 1 wants 12 MiB (doesn't fit),
        // normal-priority lane 2 wants 4 MiB (fits) -> lane 2 starts instead of HoL blocking.
        push_read(&mut lanes, 2, 10 << 20);
        let hold = lanes.start().expect("10 MiB request fits");
        assert_eq!(lanes.staged, 10 << 20);

        push_read(&mut lanes, 1, 12 << 20);
        push_read(&mut lanes, 2, 4 << 20);

        let small = lanes.start().expect("smaller lane 2 request bypasses HoL");
        assert_eq!(small.lane, 2);
        assert_eq!(lanes.staged, 14 << 20);
        assert!(!lanes.starved);

        // Now only lane 1's 12 MiB remains and doesn't fit -> starved.
        assert!(lanes.start().is_none());
        assert!(lanes.starved);

        lanes.finish(&hold, Ok(()));
        lanes.finish(&small, Ok(()));
        assert_eq!(lanes.staged, 0);
        let now_fits = lanes.start().expect("lane 1 fits once staging freed");
        assert_eq!(now_fits.lane, 1);
        lanes.finish(&now_fits, Ok(()));
    }

    #[test]
    fn start_prevents_hol_starvation_under_sustained_small_requests() {
        // 1. Sustained stream of small requests while a holding job keeps staging > 0.
        let mut lanes = test_lanes(16 << 20);
        lanes.lanes.insert(1, Lane::new(1, 32, Arc::default()));
        lanes.lanes.insert(2, Lane::new(0, 64, Arc::default()));

        push_read(&mut lanes, 2, 10 << 20);
        let hold = lanes.start().expect("10 MiB hold starts");
        assert_eq!(lanes.staged, 10 << 20);

        push_read(&mut lanes, 1, 12 << 20);
        for _ in 0..8 {
            push_read(&mut lanes, 2, 2 << 20);
        }

        let mut bypasses = 0usize;
        for _ in 0..(MAX_HOL_BYPASS + 4) {
            if let Some(job) = lanes.start() {
                assert_eq!(job.lane, 2, "only small fitting requests may bypass hold");
                bypasses += 1;
                lanes.finish(&job, Ok(()));
                push_read(&mut lanes, 2, 2 << 20);
            } else {
                assert!(lanes.starved);
                break;
            }
        }
        assert_eq!(bypasses, MAX_HOL_BYPASS);

        lanes.finish(&hold, Ok(()));
        assert_eq!(lanes.staged, 0);
        let large = lanes
            .start()
            .expect("blocked large winner starts immediately after drain");
        assert_eq!(large.lane, 1);
        assert_eq!(large.staging, 12 << 20);
        lanes.finish(&large, Ok(()));

        // 2. Partial drain where hold finishes while a 6 MiB bypass stays in flight:
        //    subsequent 6 MiB requests cannot keep staged >= 6 MiB forever.
        let mut lanes = test_lanes(16 << 20);
        lanes.lanes.insert(1, Lane::new(1, 32, Arc::default()));
        lanes.lanes.insert(2, Lane::new(0, 64, Arc::default()));

        push_read(&mut lanes, 2, 8 << 20);
        let hold = lanes.start().expect("8 MiB hold starts");
        push_read(&mut lanes, 1, 12 << 20);
        push_read(&mut lanes, 2, 6 << 20);
        push_read(&mut lanes, 2, 6 << 20);

        let mut in_flight = lanes.start().expect("first 6 MiB bypasses hold");
        assert_eq!(in_flight.lane, 2);
        lanes.finish(&hold, Ok(()));
        assert_eq!(lanes.staged, 6 << 20);

        let mut total_bypasses = 1usize;
        for _ in 0..MAX_HOL_BYPASS {
            push_read(&mut lanes, 2, 6 << 20);
            if let Some(next) = lanes.start() {
                assert_eq!(next.lane, 2);
                total_bypasses += 1;
                lanes.finish(&in_flight, Ok(()));
                in_flight = next;
            } else {
                assert!(lanes.starved);
                break;
            }
        }
        assert_eq!(total_bypasses, MAX_HOL_BYPASS);
        assert!(lanes.start().is_none());
        assert!(lanes.starved);

        lanes.finish(&in_flight, Ok(()));
        assert_eq!(lanes.staged, 0);
        let large = lanes
            .start()
            .expect("12 MiB winner starts once remaining bypass drains");
        assert_eq!(large.lane, 1);
        lanes.finish(&large, Ok(()));

        // 3. Oversized winner (> staging) still starts at staged == 0 even with small stream.
        let mut lanes = test_lanes(16 << 20);
        lanes.lanes.insert(1, Lane::new(1, 32, Arc::default()));
        lanes.lanes.insert(2, Lane::new(0, 64, Arc::default()));

        push_read(&mut lanes, 2, 10 << 20);
        let hold = lanes.start().expect("10 MiB hold starts");
        push_read(&mut lanes, 1, 20 << 20);
        for _ in 0..8 {
            push_read(&mut lanes, 2, 2 << 20);
        }

        for _ in 0..MAX_HOL_BYPASS {
            let job = lanes.start().expect("bypass within budget");
            assert_eq!(job.lane, 2);
            lanes.finish(&job, Ok(()));
            push_read(&mut lanes, 2, 2 << 20);
        }
        assert!(lanes.start().is_none());
        assert!(lanes.starved);

        lanes.finish(&hold, Ok(()));
        assert_eq!(lanes.staged, 0);
        let oversized = lanes
            .start()
            .expect("oversized request starts when staged == 0");
        assert_eq!(oversized.lane, 1);
        assert_eq!(lanes.staged, 20 << 20);
        lanes.finish(&oversized, Ok(()));

        let resumed = lanes
            .start()
            .expect("small stream resumes once oversized finishes");
        assert_eq!(resumed.lane, 2);
        lanes.finish(&resumed, Ok(()));
    }

    #[test]
    fn start_orders_priorities_realtime_high_normal_low() {
        let mut lanes = test_lanes(32 << 20);
        // Insert in LOW..REALTIME order so sequence numbers oppose priority.
        lanes
            .lanes
            .insert(10, Lane::new(DSTORAGE_PRIORITY_LOW, 16, Arc::default()));
        lanes.lanes.insert(11, Lane::new(0, 16, Arc::default()));
        lanes.lanes.insert(12, Lane::new(1, 16, Arc::default()));
        lanes.lanes.insert(
            13,
            Lane::new(DSTORAGE_PRIORITY_REALTIME, 16, Arc::default()),
        );

        for id in [10, 11, 12, 13] {
            push_read(&mut lanes, id, 1024);
        }

        let order: Vec<u64> = (0..4)
            .map(|_| {
                let job = lanes.start().expect("queued read");
                let lane = job.lane;
                lanes.finish(&job, Ok(()));
                lane
            })
            .collect();
        assert_eq!(order, vec![13, 12, 11, 10]);

        // Also check non-zero virtual-time tie-breaking: 10 x 1 KiB at REALTIME
        // (cost 1 -> clock 10_240) ties 1 x 1 KiB at HIGH (cost 10 -> clock 10_240),
        // and REALTIME still wins the tie.
        for _ in 0..9 {
            push_read(&mut lanes, 13, 1024);
            let job = lanes.start().unwrap();
            assert_eq!(job.lane, 13);
            lanes.finish(&job, Ok(()));
        }
        assert_eq!(lanes.clock[3], lanes.clock[2]);
        push_read(&mut lanes, 12, 1024);
        push_read(&mut lanes, 13, 1024);
        let winner = lanes.start().unwrap();
        assert_eq!(winner.lane, 13);
        lanes.finish(&winner, Ok(()));
        let next = lanes.start().unwrap();
        assert_eq!(next.lane, 12);
        lanes.finish(&next, Ok(()));
    }

    #[test]
    fn finish_records_error_record_before_flushing_completion_barriers() {
        #[repr(C)]
        struct ObserverFence {
            vtable: *const [*const (); 11],
            refs: AtomicU32,
            error: Arc<Mutex<ErrorState>>,
            name_buf: *mut u8,
            name_len: usize,
            observed_failures: AtomicU32,
            observed_hr: AtomicI32,
            observed_name_ok: AtomicBool,
        }
        extern "system" fn obs_qi(_: *const c_void, _: *const Guid, _: Out) -> HRESULT {
            E_NOINTERFACE
        }
        extern "system" fn obs_add_ref(this: *const ObserverFence) -> u32 {
            unsafe { &*this }.refs.fetch_add(1, Ordering::Relaxed) + 1
        }
        extern "system" fn obs_release(this: *const ObserverFence) -> u32 {
            unsafe { &*this }.refs.fetch_sub(1, Ordering::AcqRel) - 1
        }
        extern "system" fn obs_unused() -> HRESULT {
            E_NOTIMPL
        }
        extern "system" fn obs_signal(this: *const ObserverFence, _value: u64) -> HRESULT {
            let f = unsafe { &*this };
            // Simulate title immediately reusing/scrubbing `request.Name` once notified.
            unsafe { std::ptr::write_bytes(f.name_buf, b'X', f.name_len - 1) };
            let rec = f.error.lock().unwrap().record;
            f.observed_failures
                .store(rec.failure_count, Ordering::Release);
            f.observed_hr
                .store(rec.first_failure.hresult, Ordering::Release);
            let ok = unsafe { &rec.first_failure.details.request.name[..11] == b"before-free" };
            f.observed_name_ok.store(ok, Ordering::Release);
            S_OK
        }
        static OBS_VT: Methods<11> = Methods([
            obs_qi as *const (),
            obs_add_ref as *const (),
            obs_release as *const (),
            obs_unused as *const (),
            obs_unused as *const (),
            obs_unused as *const (),
            obs_unused as *const (),
            obs_unused as *const (),
            obs_unused as *const (),
            obs_unused as *const (),
            obs_signal as *const (),
        ]);

        let error = Arc::new(Mutex::new(ErrorState::default()));
        let mut lanes = test_lanes(16 << 20);
        lanes.lanes.insert(1, Lane::new(0, 8, Arc::clone(&error)));

        let mut name_bytes = b"before-free\0".to_vec();
        let fence = ObserverFence {
            vtable: &OBS_VT.0,
            refs: AtomicU32::new(1),
            error: Arc::clone(&error),
            name_buf: name_bytes.as_mut_ptr(),
            name_len: name_bytes.len(),
            observed_failures: AtomicU32::new(0),
            observed_hr: AtomicI32::new(0),
            observed_name_ok: AtomicBool::new(false),
        };

        let mut req = test_req(16, MEMORY_SOURCE);
        req.name = name_bytes.as_ptr().cast();
        {
            let lane = lanes.lanes.get_mut(&1).unwrap();
            lane.unsubmitted.push(Command::Read(req, None, None));
            lane.unsubmitted.push(Command::Signal(FenceSignal::new(
                std::ptr::from_ref(&fence).cast(),
                1,
            )));
        }
        lanes.submit(1);
        let job = lanes.start().expect("job started");
        lanes.finish(&job, Err(E_DSTORAGE_INVALID_SOURCE_TYPE));

        assert_eq!(fence.observed_failures.load(Ordering::Acquire), 1);
        assert_eq!(
            fence.observed_hr.load(Ordering::Acquire),
            E_DSTORAGE_INVALID_SOURCE_TYPE
        );
        assert!(fence.observed_name_ok.load(Ordering::Acquire));
    }

    #[test]
    fn closed_file_rejects_store_cache_hit_and_retains_ref_while_queued() {
        use std::io::Write;
        use windows_sys::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
        use windows_sys::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let base_dir = std::env::temp_dir().join(format!(
            "larp-dstorage-closed-cache-{}-{stamp}",
            std::process::id()
        ));
        let cache_dir = base_dir.join("cache");
        let _ = std::fs::create_dir_all(&cache_dir);
        use_cache(cache_dir);

        let path = base_dir.join("cached.bin");
        let mut f = std::fs::File::create(&path).unwrap();
        f.write_all(&[0x11u8; 32]).unwrap();
        drop(f);

        let wide: Vec<u16> = path.as_os_str().encode_wide().chain(Some(0)).collect();
        let mut file_raw = std::ptr::null_mut();
        assert_eq!(
            open_file(
                std::ptr::null(),
                wide.as_ptr(),
                &IID_IDSTORAGE_FILE_X,
                &mut file_raw
            ),
            S_OK
        );
        let file: FilePtr = file_raw.cast();

        // 1. Seed the decoded-result store for a BC1 file request, verify `Served::Stored`
        //    while open, then verify `Close()` rejects the cache hit with
        //    `E_DSTORAGE_FILE_NOT_OPEN`.
        let mut dst = [0u8; 16];
        let bc_req = Request {
            options: 1 << 1, // BC1, file source
            destination: dst.as_mut_ptr().cast(),
            _page_offset: 0,
            destination_size: 16,
            source: file.cast(),
            offset: 0,
            source_size: 8,
            intermediate_size: 0,
            tag: 0,
            name: std::ptr::null(),
        };
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        let seeded = loop {
            if let Some(w) = store::wanted(&bc_req, file_id(&bc_req)) {
                if w.get().is_some() {
                    break true;
                }
                if let Some(kept) = w.keep(&[0xA5u8; 16]) {
                    w.put(kept);
                }
            }
            if std::time::Instant::now() >= deadline {
                break false;
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        };
        assert!(seeded, "store must publish seeded BC1 entry");

        assert!(matches!(
            execute(
                &bc_req,
                Some(&Destination::Title),
                DSTORAGE_REQUEST_SOURCE_FILE
            ),
            Ok(Served::Stored)
        ));
        assert_eq!(dst, [0xA5u8; 16]);

        file_close(file);
        dst.fill(0);
        assert_eq!(
            execute(
                &bc_req,
                Some(&Destination::Title),
                DSTORAGE_REQUEST_SOURCE_FILE
            )
            .err(),
            Some(E_DSTORAGE_FILE_NOT_OPEN)
        );
        assert_eq!(dst, [0u8; 16]);
        release(file);

        // 2. Verify `FileRef` keeps `Instance<File>` alive across cancel, queue close,
        //    and `Close()` + `Release()` before worker execution, and populates
        //    `ErrorRequest::filename`.
        let mut file2_raw = std::ptr::null_mut();
        assert_eq!(
            open_file(
                std::ptr::null(),
                wide.as_ptr(),
                &IID_IDSTORAGE_FILE_X,
                &mut file2_raw
            ),
            S_OK
        );
        let file2: FilePtr = file2_raw.cast();

        let fdesc = QueueDesc1 {
            source_type: DSTORAGE_REQUEST_SOURCE_FILE,
            capacity: 8,
            priority: 0,
            name: std::ptr::null(),
            options: DSTORAGE_QUEUE_OPTION_AUTO_SUBMIT_DISABLED,
        };
        let (mut q1_raw, mut q2_raw) = (std::ptr::null_mut(), std::ptr::null_mut());
        assert_eq!(
            create_queue1(
                std::ptr::null(),
                &fdesc,
                &IID_IDSTORAGE_QUEUE_X2,
                &mut q1_raw
            ),
            S_OK
        );
        assert_eq!(
            create_queue1(
                std::ptr::null(),
                &fdesc,
                &IID_IDSTORAGE_QUEUE_X2,
                &mut q2_raw
            ),
            S_OK
        );
        let (q1, q2): (*mut Instance<Queue>, *mut Instance<Queue>) = (q1_raw.cast(), q2_raw.cast());

        let file_req = Request {
            options: 0,
            destination: dst.as_mut_ptr().cast(),
            _page_offset: 0,
            destination_size: 16,
            source: file2.cast(),
            offset: 0,
            source_size: 16,
            intermediate_size: 0,
            tag: 0x1,
            name: c"closed-file-req".as_ptr(),
        };
        enqueue_request(q1, &file_req);
        enqueue_request(
            q1,
            &Request {
                tag: 0x2,
                ..file_req
            },
        );
        enqueue_request(q2, &file_req);
        assert_eq!(unsafe { &*file2 }.refs.load(Ordering::Acquire), 4);

        cancel_requests_with_tag(q1, 0xff, 0x2);
        assert_eq!(unsafe { &*file2 }.refs.load(Ordering::Acquire), 3);

        close(q2);
        assert_eq!(unsafe { &*file2 }.refs.load(Ordering::Acquire), 2);

        // Title closes AND releases its own reference while `q1` still holds a queued request!
        file_close(file2);
        assert_eq!(release(file2), 1);

        let mut status_raw = std::ptr::null_mut();
        assert_eq!(
            create_status_array(
                std::ptr::null(),
                1,
                std::ptr::null(),
                &IID_IDSTORAGE_STATUS_ARRAY_X,
                &mut status_raw,
            ),
            S_OK
        );
        let status_arr: Array = status_raw.cast();
        let done_event = unsafe { CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()) };
        assert!(!done_event.is_null());

        enqueue_status(q1, status_arr, 0);
        enqueue_set_event(q1, done_event);
        submit(q1);
        assert_eq!(
            unsafe { WaitForSingleObject(done_event, 5_000) },
            WAIT_OBJECT_0
        );
        assert_eq!(status_result(status_arr, 0), E_DSTORAGE_FILE_NOT_OPEN);

        let mut rec = ErrorRecord::default();
        retrieve_error_record(q1, &mut rec);
        assert_eq!(rec.failure_count, 1);
        assert_eq!(rec.first_failure.hresult, E_DSTORAGE_FILE_NOT_OPEN);
        unsafe {
            let fname = &rec.first_failure.details.request.filename;
            let len = fname.iter().take_while(|&&c| c != 0).count();
            assert_eq!(fname[..len], wide[..wide.len() - 1]);
        }

        // Also verify submitting a file-marked request on a memory queue fails with
        // `E_DSTORAGE_INVALID_SOURCE_TYPE` without touching `source` as an `Instance<File>`.
        let mem_q = queue_for_test();
        let raw_buf = [0x77u8; 32];
        let bad_src_req = Request {
            options: 0, // missing MEMORY_SOURCE on a memory queue
            destination: dst.as_mut_ptr().cast(),
            _page_offset: 0,
            destination_size: 16,
            source: raw_buf.as_ptr().cast(),
            offset: 0,
            source_size: 16,
            intermediate_size: 0,
            tag: 0,
            name: std::ptr::null(),
        };
        let done_event2 = unsafe { CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()) };
        enqueue_request(mem_q, &bad_src_req);
        enqueue_status(mem_q, status_arr, 0);
        enqueue_set_event(mem_q, done_event2);
        submit(mem_q);
        assert_eq!(
            unsafe { WaitForSingleObject(done_event2, 5_000) },
            WAIT_OBJECT_0
        );
        assert_eq!(status_result(status_arr, 0), E_DSTORAGE_INVALID_SOURCE_TYPE);
        assert_eq!(raw_buf, [0x77u8; 32]);

        unsafe {
            CloseHandle(done_event);
            CloseHandle(done_event2);
        }
        release(status_arr);
        release(q1);
        release(q2);
        release(mem_q);
        let _ = std::fs::remove_file(&path);
    }
}
