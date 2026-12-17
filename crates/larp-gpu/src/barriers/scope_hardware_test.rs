use std::ptr::{from_ref, null};
use std::sync::atomic::{AtomicI32, Ordering::Relaxed};
use std::sync::{Arc, Mutex};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT, DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R16G16B16A16_FLOAT,
    DXGI_FORMAT_R16G16B16A16_TYPELESS, DXGI_SAMPLE_DESC,
};
use windows::core::{IUnknown, Interface, PCSTR};

use super::{
    ACCESS_COPY_DEST, ACCESS_COPY_SOURCE, ACCESS_DEPTH_STENCIL_WRITE, ACCESS_NO_ACCESS,
    ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE, ACCESS_UNORDERED_ACCESS, GROUP_TEXTURE, Group,
    LAYOUT_COPY_DEST, LAYOUT_COPY_SOURCE, LAYOUT_DEPTH_STENCIL_READ, LAYOUT_DEPTH_STENCIL_WRITE,
    LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE, LAYOUT_UNDEFINED, LAYOUT_UNORDERED_ACCESS,
    SYNC_ALL_SHADING, SYNC_COMPUTE_SHADING, SYNC_COPY, SYNC_DEPTH_STENCIL, SYNC_NONE,
    SYNC_RENDER_TARGET, TextureRecord, WHOLE, title_groups, title_transition,
};
use crate::copyback::{self, buffers};
use crate::host::{Host, HostList, host, transition, wait_test_support};
use crate::object::{S_OK, This};
use crate::resource::{self, HostTexture};

struct TitleTexture(IUnknown, Arc<HostTexture>);

impl TitleTexture {
    fn new(
        format: DXGI_FORMAT,
        flags: D3D12_RESOURCE_FLAGS,
        mips: u16,
        initial: D3D12_RESOURCE_STATES,
    ) -> Self {
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            CreationNodeMask: 1,
            VisibleNodeMask: 1,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 64,
            Height: 4,
            DepthOrArraySize: 1,
            MipLevels: mips,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Flags: flags,
            ..Default::default()
        };
        let mut raw = null();
        assert_eq!(
            resource::create_committed(
                null(),
                from_ref(&heap).cast(),
                0,
                from_ref(&desc).cast(),
                initial.0 as u32,
                null(),
                &resource::PAGEABLE_IIDS[0],
                &mut raw
            ),
            S_OK
        );
        assert!(!raw.is_null());
        // The returned guest interface owns one reference and has the IUnknown release slot.
        let owner = unsafe { IUnknown::from_raw(raw.cast_mut().cast()) };
        Self(owner, resource::host_copy(raw).expect("host texture"))
    }

    fn guest(&self) -> This {
        self.0.as_raw().cast()
    }
    fn key(&self) -> usize {
        Arc::as_ptr(&self.1) as usize
    }

    fn copy_from(&self, list: &HostList, src: &Self) {
        list.uses(
            src.guest(),
            &src.1,
            D3D12_RESOURCE_STATE_COPY_SOURCE.0 as u32,
        );
        list.uses(
            self.guest(),
            &self.1,
            D3D12_RESOURCE_STATE_COPY_DEST.0 as u32,
        );
        // Both textures have identical descriptions and outlive the synchronous submission.
        unsafe { list.list.CopyResource(&self.1.texture, &src.1.texture) };
    }
}

fn mip_one_barrier(list: &HostList, texture: This, from_undefined: bool) {
    let mut sync = [SYNC_NONE, SYNC_COPY];
    let mut access = [ACCESS_NO_ACCESS, ACCESS_COPY_DEST];
    let mut layout = [LAYOUT_UNDEFINED, LAYOUT_COPY_DEST];
    if !from_undefined {
        sync.reverse();
        access.reverse();
        layout.reverse();
    }
    title_barrier(
        list,
        TextureRecord {
            sync,
            access,
            layout,
            resource: texture as usize,
            sub: [1, 0, 0, 0, 0, 0],
            flags: 0,
            _pad: 0,
        },
    );
}

/// The title gives up what its render target `texture` holds, in no layout from
/// here on, or (`back`) takes it up again as one.
pub(crate) fn discard_target(list: &HostList, texture: This, back: bool) {
    let mut sync = [SYNC_RENDER_TARGET, SYNC_NONE];
    let mut access = [ACCESS_RENDER_TARGET, ACCESS_NO_ACCESS];
    let mut layout = [LAYOUT_RENDER_TARGET, LAYOUT_UNDEFINED];
    if back {
        sync.reverse();
        access.reverse();
        layout.reverse();
    }
    title_barrier(
        list,
        TextureRecord {
            sync,
            access,
            layout,
            resource: texture as usize,
            sub: WHOLE,
            flags: 0,
            _pad: 0,
        },
    );
}

fn title_barrier(list: &HostList, entry: TextureRecord) {
    title_barriers(list, &[entry]);
}

fn title_barriers(list: &HostList, entries: &[TextureRecord]) {
    let group = Group {
        kind: GROUP_TEXTURE,
        count: entries.len() as u32,
        records: entries.as_ptr().cast(),
    };
    title_groups(list, 1, from_ref(&group).cast());
}

// Host::execute drains its info queue before returning; observe messages as emitted.
unsafe extern "system" fn message(
    _: D3D12_MESSAGE_CATEGORY,
    severity: D3D12_MESSAGE_SEVERITY,
    id: D3D12_MESSAGE_ID,
    description: PCSTR,
    context: *mut std::ffi::c_void,
) {
    if severity.0 <= D3D12_MESSAGE_SEVERITY_ERROR.0 || id == D3D12_MESSAGE_ID_INVALID_BARRIER_ACCESS
    {
        // Each registration passes its own static AtomicI32, valid even during teardown.
        let error = unsafe { &*context.cast::<AtomicI32>() };
        if error.compare_exchange(-1, id.0, Relaxed, Relaxed).is_ok() && !description.is_null() {
            use std::io::Write;
            // The info queue supplies a NUL-terminated description for this callback.
            let text = unsafe { std::ffi::CStr::from_ptr(description.as_ptr().cast()) };
            let _ = writeln!(
                std::io::stderr().lock(),
                "D3D12 ID {}: {}",
                id.0,
                text.to_string_lossy()
            );
        }
    }
}
/// Listens for the debug layer's errors from its making until it is dropped;
/// the static keeps the first one's number.
pub(crate) struct Callback<T: 'static = AtomicI32>(ID3D12InfoQueue1, u32, &'static T);
impl<T> Callback<T> {
    /// `handler` is given `state` with each message; `None` where the debug
    /// layer is not there.
    fn register(host: &Host, handler: D3D12MessageFunc, state: &'static T) -> Option<Self> {
        let queue = host.device.cast::<ID3D12InfoQueue1>().ok()?;
        let mut cookie = 0;
        unsafe {
            queue.RegisterMessageCallback(
                handler,
                D3D12_MESSAGE_CALLBACK_FLAG_NONE,
                from_ref(state).cast_mut().cast(),
                &mut cookie,
            )
        }
        .unwrap();
        Some(Self(queue, cookie, state))
    }
}
impl Callback {
    pub(crate) fn listen(host: &Host, error: &'static AtomicI32) -> Option<Self> {
        error.store(-1, Relaxed);
        Self::register(host, Some(message), error)
    }

    pub(crate) fn assert_clean(&self) {
        assert_eq!(self.2.load(Relaxed), -1, "D3D12 validation message ID");
    }
}
impl<T> Drop for Callback<T> {
    fn drop(&mut self) {
        let _ = unsafe { self.0.UnregisterMessageCallback(self.1) };
    }
}

// As `message`, of every message that is a warning or worse: its number.
unsafe extern "system" fn warned(
    _: D3D12_MESSAGE_CATEGORY,
    severity: D3D12_MESSAGE_SEVERITY,
    id: D3D12_MESSAGE_ID,
    description: PCSTR,
    context: *mut std::ffi::c_void,
) {
    if severity.0 > D3D12_MESSAGE_SEVERITY_WARNING.0 {
        return;
    }
    // The registration passes its own static, valid even during teardown.
    let seen = unsafe { &*context.cast::<Mutex<Vec<i32>>>() };
    seen.lock().unwrap_or_else(|e| e.into_inner()).push(id.0);
    if !description.is_null() {
        use std::io::Write;
        // The info queue supplies a NUL-terminated description for this callback.
        let text = unsafe { std::ffi::CStr::from_ptr(description.as_ptr().cast()) };
        let _ = writeln!(
            std::io::stderr().lock(),
            "D3D12 ID {}: {}",
            id.0,
            text.to_string_lossy()
        );
    }
}

#[test]
#[ignore = "requires a hardware D3D12 adapter with enhanced barriers; run in isolation with GPU timing off"]
fn generated_copyback_scopes_on_hardware() {
    let host = host().expect("D3D12 host with enhanced barriers");
    eprintln!("D3D12 adapter: {}", wait_test_support::adapter_name(host));
    static ERROR: AtomicI32 = AtomicI32::new(-1);
    let callback = Callback::listen(host, &ERROR);
    assert!(
        !larp_core::switch::on("LARP_D3D12_DEBUG") || callback.is_some(),
        "install Windows Graphics Tools for debug validation"
    );

    let [plain, mixed] = std::array::from_fn(|_| {
        TitleTexture::new(
            DXGI_FORMAT_R8G8B8A8_UNORM,
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            2,
            D3D12_RESOURCE_STATE_COMMON,
        )
    });
    let bytes = buffers::texture_buffer(plain.guest() as usize, buffers::Case::ReadMap).unwrap();
    buffers::texture_buffer(mixed.guest() as usize, buffers::Case::ReadMap).unwrap();

    let mut read = host.new_list().unwrap();
    read.mark_title();
    plain.copy_from(&read, &mixed); // mixed is read without a barrier in this list.
    let target = D3D12_RESOURCE_STATE_RENDER_TARGET.0 as u32;
    title_transition(&read, plain.guest() as usize, u32::MAX, 0, target);
    read.uses(plain.guest(), &plain.1, target);
    let rtv = host.rtv(0, Some(&plain.1.texture), None);
    unsafe {
        read.list
            .ClearRenderTargetView(rtv, &[1.0, 0.0, 0.0, 1.0], None)
    };
    title_transition(&read, plain.guest() as usize, u32::MAX, target, 0);
    read.close();

    let mut discard = host.new_list().unwrap();
    discard.mark_title();
    mip_one_barrier(&discard, mixed.guest(), true);
    mixed.copy_from(&discard, &plain);
    // Mip zero also needs a bracket, but only the second bracket has NONE sides.
    title_transition(&discard, mixed.guest() as usize, 0, 0, target);
    mip_one_barrier(&discard, mixed.guest(), false);
    discard.close();

    let runs = [&read, &discard];
    let fence = || wait_test_support::queue_state(host, crate::queues::GRAPHICS).signalled;
    let before = fence();
    host.execute(&runs);
    assert_eq!(
        fence() - before,
        1,
        "scope cuts must not add fences (LARP_GPU_TIMING=0)"
    );
    // The readback is mapped and the submission has completed. Only plain's defined mip zero is checked.
    assert_eq!(
        unsafe { (bytes as *const [u8; 4]).read() },
        [255, 0, 0, 255],
        "production copyback did not land"
    );

    // Re-record the producer after the writer has finished, with its real submitted layouts.
    let mut moved = Vec::new();
    let mut behind = copyback::behind(host, &runs, crate::host::finished() + 1, &mut moved)
        .expect("generated texture copyback");
    behind.sources.sort_unstable();
    let mut expected = [(plain.key(), false, false), (mixed.key(), true, true)];
    expected.sort_unstable();
    assert_eq!(behind.sources, expected);
    assert_eq!(moved, [mixed.key()]);

    // Submit the inspected list separately and balance the producer's readback bookkeeping.
    let done: ID3D12Fence = unsafe { host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
    host.run_own(&behind.list.cast().unwrap(), &done, 1, None)
        .unwrap();
    unsafe { done.SetEventOnCompletion(1, Default::default()) }.unwrap(); // null event waits synchronously
    discard.land_readbacks_for_test();
    unsafe { host.device.GetDeviceRemovedReason() }.unwrap();
    if let Some(callback) = callback {
        callback.assert_clean();
    }
}

fn read_twin_texel(host: &Host, depth: &TitleTexture) -> u32 {
    let (_, twin) = resource::host_side(depth.guest()).expect("host depth texture");
    let twin = twin.expect("D32 colour twin");
    let texture = &twin.colour.texture;
    let (rest, source) = (
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    );
    let mut texel = [0u8; 4];
    let probe = host.new_list().unwrap();
    // Only the native twin is named in this separate submission. Return it to its resting state.
    unsafe {
        probe
            .list
            .ResourceBarrier(&[transition(texture, rest, source)])
    };
    let (buffer, _) = crate::capture::read_back(&host.device, &probe.list, texture)
        .expect("copy twin to readback");
    unsafe {
        probe
            .list
            .ResourceBarrier(&[transition(texture, source, rest)])
    };
    probe.defer_read_back(buffer, texel.as_mut_ptr(), [4, 1, 4]);
    probe.close();
    host.execute(&[&probe]);
    u32::from_le_bytes(texel)
}

#[test]
#[ignore = "requires hardware D3D12 enhanced barriers and LARP_D3D12_DEBUG=1; run in isolation"]
fn terminal_depth_uav_twin_copy_on_hardware() {
    const CLEAR: f32 = 0.25;
    let host = host().expect("D3D12 host with enhanced barriers");
    eprintln!("D3D12 adapter: {}", wait_test_support::adapter_name(host));
    static ERROR: AtomicI32 = AtomicI32::new(-1);
    let callback = Callback::listen(host, &ERROR)
        .expect("enable LARP_D3D12_DEBUG=1 with Windows Graphics Tools installed");
    for (extra_flag, after, inbound) in [
        (
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            LAYOUT_UNORDERED_ACCESS,
            true,
        ),
        (D3D12_RESOURCE_FLAG_NONE, LAYOUT_DEPTH_STENCIL_READ, false),
    ] {
        eprintln!("Terminal depth barrier: guest layout {after}, inbound twin copy {inbound}");
        let depth = TitleTexture::new(
            DXGI_FORMAT_D32_FLOAT,
            D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL | extra_flag,
            1,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
        );
        let mut list = host.new_list().unwrap();
        list.mark_title();
        list.uses(
            depth.guest(),
            &depth.1,
            D3D12_RESOURCE_STATE_DEPTH_WRITE.0 as u32,
        );
        let view = D3D12_DEPTH_STENCIL_VIEW_DESC {
            Format: DXGI_FORMAT_D32_FLOAT,
            ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2D,
            ..Default::default()
        };
        let dsv = host.dsv(&depth.1.texture, Some(&view));
        unsafe {
            list.list
                .ClearDepthStencilView(dsv, D3D12_CLEAR_FLAG_DEPTH, CLEAR, 0, None)
        };

        // The inbound counter advances inside record_twin_copy, not at submission or readback.
        let copies = || resource::TWINS[3].load(Relaxed);
        let before = copies();
        title_barrier(
            &list,
            TextureRecord {
                sync: [SYNC_DEPTH_STENCIL, SYNC_NONE],
                access: [ACCESS_DEPTH_STENCIL_WRITE, ACCESS_NO_ACCESS],
                layout: [LAYOUT_DEPTH_STENCIL_WRITE, after],
                resource: depth.guest() as usize,
                sub: WHOLE,
                flags: 0,
                _pad: 0,
            },
        );
        assert_eq!(
            copies(),
            before + u64::from(inbound),
            "inbound copies recorded by the final title barrier (layout {after})"
        );
        callback.assert_clean();
        list.close();
        host.execute(&[&list]);
        callback.assert_clean();
        if inbound {
            assert_eq!(
                read_twin_texel(host, &depth),
                CLEAR.to_bits(),
                "depth bits in the native twin"
            );
            callback.assert_clean();
        }
    }
}

/// A pool of parts of `POOL_PART` bytes that show the same pages.
static POOL_PART: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static POOL_AT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn parts_share(from: usize, to: usize, out: &mut Vec<(usize, [usize; 2])>) -> bool {
    let (base, part) = (POOL_AT.load(Relaxed), POOL_PART.load(Relaxed));
    out.extend(
        (from..to)
            .step_by(64 << 10)
            .map(|at| (at, [1, (at - base) % part])),
    );
    true
}

impl TitleTexture {
    /// The title's objects of `descs` at `addresses` of its alias pool, in
    /// no layout: all made before the first has a host copy, as the title
    /// does.
    fn in_pool<const N: usize>(members: [(usize, &D3D12_RESOURCE_DESC1); N]) -> [Self; N] {
        members
            .map(|(address, desc)| Self::made_in_pool(address, desc))
            .map(|owner| {
                let copy = resource::host_copy(owner.as_raw().cast()).expect("host texture");
                Self(owner, copy)
            })
    }

    /// The title's object of `desc` at `address` of its alias pool, with no
    /// host copy.
    fn made_in_pool(address: usize, desc: &D3D12_RESOURCE_DESC1) -> IUnknown {
        Self::made_in_pool_for(address, desc, None)
    }

    /// [`Self::made_in_pool`], given a clear value as the title gives one.
    fn made_in_pool_for(
        address: usize,
        desc: &D3D12_RESOURCE_DESC1,
        clear: Option<&D3D12_CLEAR_VALUE>,
    ) -> IUnknown {
        let mut raw = null();
        let device = std::ptr::without_provenance::<u8>(8); // Only compared with null.
        let made = resource::create_at_address(
            device.cast(),
            address as u64,
            from_ref(desc).cast(),
            LAYOUT_UNDEFINED,
            clear.map_or(null(), |c| from_ref(c).cast()),
            &resource::PAGEABLE_IIDS[0],
            &mut raw,
        );
        assert_eq!(made, S_OK);
        // As in `new`.
        unsafe { IUnknown::from_raw(raw.cast_mut().cast()) }
    }

    fn entry(&self, from: (u32, u32, u32), to: (u32, u32, u32), flags: u32) -> TextureRecord {
        TextureRecord {
            sync: [from.0, to.0],
            access: [from.1, to.1],
            layout: [from.2, to.2],
            resource: self.guest() as usize,
            sub: WHOLE,
            flags,
            _pad: 0,
        }
    }
}

/// The title places its pool at `base`, of `parts` parts.
fn place_pool(base: usize, parts: usize) {
    let (kind, flags, protect) = crate::regions::POOL;
    let len = parts * POOL_PART.load(Relaxed);
    crate::regions::reserved(base, len, kind, flags, protect, false);
}

/// Whether a pool shares by what it needs is decided once for a placement
/// of it, before a host copy of any member is made; a placement after one
/// that shares does too.
#[test]
#[ignore = "requires a discrete NVIDIA card with a budget of 10 GiB to under 16 GiB on Windows; run in isolation without LARP_ALIAS_SHARE"]
fn a_placement_of_the_pool_shares_by_its_need_on_hardware() {
    if host().is_none() {
        eprintln!("skipped: no D3D12 host with enhanced barriers here");
        return;
    }
    let Some(budget) = crate::cardmem::figures().map(|f| f.budget) else {
        eprintln!("skipped: the card gives no memory figures");
        return;
    };
    // Under 10 GiB the pool shares by the card alone; from 16 GiB on, on
    // another vendor's card, under Wine or with LARP_ALIAS_SHARE set, it
    // never shares by its need.
    if !crate::cardmem::may_share_by_need() || !(10 << 30..16 << 30).contains(&budget) {
        eprintln!(
            "skipped: needs a discrete NVIDIA card with a budget of 10 GiB to under 16 GiB on Windows, \
             without LARP_ALIAS_SHARE (budget here: {} MB)",
            budget >> 20
        );
        return;
    }
    // Keep this budget-only probe independent of the live commit threshold
    // (128 GiB keeps both the < 3 GiB floor and > 50% pool share clear).
    let _commit_headroom = crate::cardmem::test_commit_headroom(128 << 30);
    // 512 MiB at 8 bytes a texel, as many as come to about a third of the budget.
    const PART: usize = 1 << 30;
    let member = |side: u32| D3D12_RESOURCE_DESC1 {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(side),
        Height: side,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_R16G16B16A16_FLOAT,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let (small, large) = (member(64), member(8192));
    let many = (budget / 3).div_ceil(512 << 20) as usize;
    // Addresses no one else has; nothing reads or writes them.
    let base = 0x7000_0000_0000usize;
    POOL_AT.store(base, Relaxed);
    POOL_PART.store(PART, Relaxed);
    crate::regions::mapped_pages_from(parts_share);

    place_pool(base, many + 2);
    let [first] = TitleTexture::in_pool([(base, &small)]);
    assert!(!first.1.pooled() && !crate::cardmem::share_pool());
    assert_eq!(crate::cardmem::share_pool_why(), None);
    // Members made later do not change what was decided for this placement.
    let late: Vec<_> = (2..many + 2)
        .map(|part| TitleTexture::made_in_pool(base + part * PART, &large))
        .collect();
    let [second] = TitleTexture::in_pool([(base + PART, &small)]);
    assert!(!second.1.pooled() && !crate::cardmem::share_pool());
    assert_eq!(crate::cardmem::share_pool_why(), None);
    drop((first, second));

    // The next placement holds the large ones from the start.
    place_pool(base, many + 2);
    let [first] = TitleTexture::in_pool([(base, &small)]);
    assert!(first.1.pooled() && crate::cardmem::share_pool());
    assert_eq!(
        crate::cardmem::share_pool_why(),
        Some("memory of their own each would take too much of the card's budget")
    );
    drop((first, late));

    // One with little in it, after it.
    place_pool(base, many + 2);
    let [first] = TitleTexture::in_pool([(base, &small)]);
    assert!(first.1.pooled() && crate::cardmem::share_pool());
    assert_eq!(
        crate::cardmem::share_pool_why(),
        Some("memory of their own each would take too much of the card's budget")
    );

    // Exercise live commit pressure in a fresh process because the card-budget
    // decision above is intentionally latched once for this process.
    let child = std::process::Command::new(std::env::current_exe().expect("test executable"))
        .args([
            "--exact",
            "barriers::scope_hardware_test::tight_commit_headroom_shares_in_a_fresh_process",
            "--ignored",
            "--test-threads=1",
            "--nocapture",
        ])
        .output()
        .expect("run isolated commit-headroom probe");
    let stdout = String::from_utf8_lossy(&child.stdout);
    let stderr = String::from_utf8_lossy(&child.stderr);
    assert!(
        child.status.success()
            && stdout.contains("1 passed;")
            && !stderr.contains("skipped:"),
        "{stdout}\n{stderr}"
    );
}

#[test]
#[ignore = "requires a native non-UMA Windows D3D12 host with a budget of at least 10 GiB and no LARP_ALIAS_SHARE; run in a fresh process"]
fn tight_commit_headroom_shares_in_a_fresh_process() {
    let _commit_headroom = crate::cardmem::test_commit_headroom(2 << 30);
    let Some(host) = host() else {
        eprintln!("skipped: no D3D12 host with enhanced barriers here");
        return;
    };
    let Some(budget) = crate::cardmem::figures().map(|f| f.budget) else {
        eprintln!("skipped: the card gives no memory figures");
        return;
    };
    if host.is_uma()
        || !crate::cardmem::may_share_by_commit()
        || budget < 10 << 30
    {
        eprintln!(
            "skipped: needs a native non-UMA Windows host with a budget of at least 10 GiB and no LARP_ALIAS_SHARE \
             (uma={}, wine={}, budget={} MB)",
            host.is_uma(),
            crate::host::on_wine(),
            budget >> 20
        );
        return;
    }
    assert!(crate::cardmem::share_pool());
    assert_eq!(
        crate::cardmem::share_pool_why(),
        Some("live system commit headroom is under 3 GiB")
    );
}

/// The title's members of a pool that shares memory, through the calls the
/// title makes: one is filled, another of the same pages is discarded into
/// a layout shaders read, part of it is written, and the rest must be zero.
/// With no discard it holds the first one's texels, which shows the two do
/// share memory here.
#[test]
#[ignore = "requires hardware D3D12 enhanced barriers and LARP_D3D12_DEBUG=1; run in isolation"]
fn a_pooled_texture_discarded_for_shaders_reads_zero_on_hardware() {
    // Read once, at the first host copy in a pool. (Run in isolation.)
    unsafe { std::env::set_var("LARP_ALIAS_SHARE", "1") };
    let host = host().expect("D3D12 host with enhanced barriers");
    eprintln!("D3D12 adapter: {}", wait_test_support::adapter_name(host));
    static ERROR: AtomicI32 = AtomicI32::new(-1);
    let callback = Callback::listen(host, &ERROR)
        .expect("enable LARP_D3D12_DEBUG=1 with Windows Graphics Tools installed");
    const HALF: usize = 64 << 20;
    // Never given back: the title's memory outlives its resources.
    let room = std::alloc::Layout::from_size_align(2 * HALF, 64 << 10).unwrap();
    let base = unsafe { std::alloc::alloc_zeroed(room) } as usize;
    assert_ne!(base, 0);
    POOL_AT.store(base, Relaxed);
    POOL_PART.store(HALF, Relaxed);
    crate::regions::mapped_pages_from(parts_share);

    const NOTHING: (u32, u32, u32) = (SYNC_NONE, ACCESS_NO_ACCESS, LAYOUT_UNDEFINED);
    const TARGET: (u32, u32, u32) = (
        SYNC_RENDER_TARGET,
        ACCESS_RENDER_TARGET,
        LAYOUT_RENDER_TARGET,
    );
    const UNORDERED: (u32, u32, u32) = (
        SYNC_COMPUTE_SHADING,
        ACCESS_UNORDERED_ACCESS,
        LAYOUT_UNORDERED_ACCESS,
    );
    const READ: (u32, u32, u32) = (
        SYNC_ALL_SHADING,
        ACCESS_SHADER_RESOURCE,
        LAYOUT_SHADER_RESOURCE,
    );
    const COPY_TO: (u32, u32, u32) = (SYNC_COPY, ACCESS_COPY_DEST, LAYOUT_COPY_DEST);
    const COPY_FROM: (u32, u32, u32) = (SYNC_COPY, ACCESS_COPY_SOURCE, LAYOUT_COPY_SOURCE);
    let (rt, ua) = (
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    );
    let (typed, typeless) = (
        DXGI_FORMAT_R16G16B16A16_FLOAT,
        DXGI_FORMAT_R16G16B16A16_TYPELESS,
    );
    // 8 bytes a texel: 16 MiB flat, past one copy of zeros; 16 MiB deep.
    let shaped = |deep: bool, format, flags| D3D12_RESOURCE_DESC1 {
        Dimension: if deep {
            D3D12_RESOURCE_DIMENSION_TEXTURE3D
        } else {
            D3D12_RESOURCE_DIMENSION_TEXTURE2D
        },
        Width: if deep { 256 } else { 2048 },
        Height: if deep { 256 } else { 1024 },
        DepthOrArraySize: if deep { 32 } else { 1 },
        MipLevels: 1,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Flags: flags,
        ..Default::default()
    };
    let filler = D3D12_RESOURCE_DESC1 {
        Height: 3072,
        ..shaped(false, typed, rt | ua)
    };
    const DISCARD: u32 = 1;
    const WRITTEN: usize = 512;
    for (what, desc, to, flags, zero) in [
        // Non-renderable (typeless) so #6604 does not add ALLOW_RENDER_TARGET,
        // which forbids CopyTextureRegion on an uninitialized placed RT without Discard (ID 1422).
        ("no discard", shaped(false, typeless, ua), UNORDERED, 0, false),
        (
            "target, unordered",
            shaped(false, typed, rt | ua),
            UNORDERED,
            DISCARD,
            true,
        ),
        (
            "target, read",
            shaped(false, typed, rt | ua),
            READ,
            DISCARD,
            true,
        ),
        (
            "unordered only",
            shaped(false, typed, ua),
            UNORDERED,
            DISCARD,
            true,
        ),
        (
            "volume, unordered only",
            shaped(true, typed, ua),
            UNORDERED,
            DISCARD,
            true,
        ),
        (
            "typeless, unordered only",
            shaped(false, typeless, ua),
            UNORDERED,
            DISCARD,
            true,
        ),
    ] {
        // The title's pool is placed anew, and its members made, before one is used.
        place_pool(base, 2);
        let [first, second] = TitleTexture::in_pool([(base, &filler), (base + HALF, &desc)]);
        assert!(
            first.1.pooled() && second.1.pooled(),
            "placed in the pool's heap"
        );

        let mut list = host.new_list().unwrap();
        list.mark_title();
        title_barrier(&list, first.entry(NOTHING, TARGET, DISCARD));
        let rtv = host.rtv(0, Some(&first.1.texture), None);
        unsafe { list.list.ClearRenderTargetView(rtv, &[0.75; 4], None) };
        // One is let go and the other taken into use in one call, with no
        // wait for the first's draws but its own.
        title_barriers(
            &list,
            &[
                first.entry(TARGET, NOTHING, 0),
                second.entry(NOTHING, to, flags),
            ],
        );
        callback.assert_clean();
        // What the title writes then stands: a run of texels of the first's.
        title_barriers(&list, &[second.entry(to, COPY_TO, 0)]);
        let written = [0x3Cu8; WRITTEN];
        let (source, bytes) = list.upload(host, WRITTEN as u64).unwrap();
        unsafe { bytes.copy_from(written.as_ptr(), WRITTEN) };
        let at = D3D12_TEXTURE_COPY_LOCATION {
            pResource: unsafe { std::mem::transmute_copy(&second.1.texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: 0,
            },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            pResource: unsafe { std::mem::transmute_copy(&source) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: desc.Format,
                        Width: (WRITTEN / 8) as u32,
                        Height: 1,
                        Depth: 1,
                        RowPitch: WRITTEN as u32,
                    },
                },
            },
        };
        // Both are borrowed, and outlive the synchronous submission.
        unsafe { list.list.CopyTextureRegion(&at, 0, 0, 0, &from, None) };
        title_barrier(&list, second.entry(COPY_TO, COPY_FROM, 0));
        let (buffer, placed) =
            crate::capture::read_back(&host.device, &list.list, &second.1.texture).unwrap();
        let shape = placed.Footprint;
        let rows = (shape.Height * shape.Depth) as usize;
        let (row, pitch) = (shape.Width as usize * 8, shape.RowPitch as usize);
        let mut texels = vec![0xAAu8; row * rows];
        list.defer_read_back(buffer, texels.as_mut_ptr(), [row, rows, pitch]);
        list.close();
        host.execute(&[&list]);
        callback.assert_clean();
        assert_eq!(texels[..WRITTEN], written, "{what}: what the title wrote");
        let stale = texels[WRITTEN..].iter().filter(|&&b| b != 0).count();
        eprintln!("{what}: {stale} of {} bytes not zero", texels.len());
        if zero {
            assert_eq!(stale, 0, "{what}: bytes that hold another member's texels");
        } else {
            assert_ne!(stale, 0, "{what}: the two members do not share memory");
        }
    }
}

/// The layer's clears to zero of pooled textures, through the calls the title
/// makes, are the clears the host made those textures for: the debug layer
/// says nothing, of the creation, the clear or the submission. A clear value
/// of the title's own stands, and a texture outside the pool is given none,
/// which shows the layer does report such a clear here.
#[test]
#[ignore = "requires hardware D3D12 enhanced barriers and the debug layer (Graphics Tools)"]
fn a_pooled_textures_zero_clear_is_the_one_it_is_made_for_on_hardware() {
    crate::host::alone_in_process::alone(
        module_path!(),
        "a_pooled_textures_zero_clear_is_the_one_it_is_made_for_on_hardware",
        &[("LARP_D3D12_DEBUG", "1"), ("LARP_ALIAS_SHARE", "1")],
        pooled_zero_clears,
    );
}

fn pooled_zero_clears() {
    let Some(host) = host() else {
        eprintln!("skipped: no host GPU here");
        return;
    };
    eprintln!("D3D12 adapter: {}", wait_test_support::adapter_name(host));
    static SEEN: Mutex<Vec<i32>> = Mutex::new(Vec::new());
    let Some(_callback) = Callback::register(host, Some(warned), &SEEN) else {
        eprintln!("skipped: no D3D12 debug layer here (Windows Graphics Tools)");
        return;
    };
    let said = || std::mem::take(&mut *SEEN.lock().unwrap_or_else(|e| e.into_inner()));
    const PART: usize = 64 << 20;
    // Never given back: the title's memory outlives its resources.
    let room = std::alloc::Layout::from_size_align(PART, 64 << 10).unwrap();
    let base = unsafe { std::alloc::alloc_zeroed(room) } as usize;
    assert_ne!(base, 0);
    POOL_AT.store(base, Relaxed);
    POOL_PART.store(PART, Relaxed);
    crate::regions::mapped_pages_from(parts_share);

    const NOTHING: (u32, u32, u32) = (SYNC_NONE, ACCESS_NO_ACCESS, LAYOUT_UNDEFINED);
    const TARGET: (u32, u32, u32) = (
        SYNC_RENDER_TARGET,
        ACCESS_RENDER_TARGET,
        LAYOUT_RENDER_TARGET,
    );
    const READ: (u32, u32, u32) = (
        SYNC_ALL_SHADING,
        ACCESS_SHADER_RESOURCE,
        LAYOUT_SHADER_RESOURCE,
    );
    const DISCARD: u32 = 1;
    const MISMATCH: i32 = D3D12_MESSAGE_ID_CLEARRENDERTARGETVIEW_MISMATCHINGCLEARVALUE.0;
    let (rt, ua) = (
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    );
    let typed = DXGI_FORMAT_R16G16B16A16_FLOAT;
    let flat = |format, flags| D3D12_RESOURCE_DESC1 {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: 256,
        Height: 256,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Flags: flags,
        ..Default::default()
    };
    let made = |desc: &D3D12_RESOURCE_DESC1, clear: Option<&D3D12_CLEAR_VALUE>| {
        place_pool(base, 1);
        let owner = TitleTexture::made_in_pool_for(base, desc, clear);
        let copy = resource::host_copy(owner.as_raw().cast()).expect("host texture");
        let texture = TitleTexture(owner, copy);
        assert!(texture.1.pooled(), "placed in the pool's heap");
        texture
    };
    // The layer's own device work until here is not what is asked about.
    said();

    // Control: outside the pool the texture has no clear value.
    let plain = TitleTexture::new(typed, rt | ua, 1, D3D12_RESOURCE_STATE_COMMON);
    let mut list = host.new_list().unwrap();
    list.mark_title();
    title_barrier(&list, plain.entry(NOTHING, TARGET, DISCARD));
    let rtv = host.rtv(0, Some(&plain.1.texture), None);
    unsafe { list.list.ClearRenderTargetView(rtv, &[0.0; 4], None) };
    list.close();
    host.execute(&[&list]);
    assert_eq!(
        said(),
        [MISMATCH],
        "the debug layer reports a clear the texture was not made for"
    );

    for (what, desc, target) in [
        ("unordered only", flat(typed, ua), true),
        (
            "unordered only, another format",
            flat(DXGI_FORMAT_R8G8B8A8_UNORM, ua),
            true,
        ),
        ("the title's target", flat(typed, rt), true),
        ("the title's target, unordered", flat(typed, rt | ua), true),
        (
            "levels and slices",
            D3D12_RESOURCE_DESC1 {
                MipLevels: 3,
                DepthOrArraySize: 2,
                ..flat(typed, ua)
            },
            true,
        ),
        (
            "volume",
            D3D12_RESOURCE_DESC1 {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE3D,
                DepthOrArraySize: 8,
                ..flat(typed, ua)
            },
            true,
        ),
        // Given zeros by a copy: no target, and no clear value.
        (
            "typeless",
            flat(DXGI_FORMAT_R16G16B16A16_TYPELESS, ua),
            false,
        ),
    ] {
        let texture = made(&desc, None);
        let flags = unsafe { texture.1.texture.GetDesc() }.Flags;
        assert_eq!(
            flags.contains(rt),
            target,
            "{what}: made as a render target"
        );
        let mut list = host.new_list().unwrap();
        list.mark_title();
        title_barrier(&list, texture.entry(NOTHING, READ, DISCARD));
        list.close();
        host.execute(&[&list]);
        assert_eq!(said(), [], "{what}");
    }

    // The title's clear value: its own clear matches, one to zero does not.
    let colour = [0.25, 0.5, 0.75, 1.0];
    let clear = D3D12_CLEAR_VALUE {
        Format: typed,
        Anonymous: D3D12_CLEAR_VALUE_0 { Color: colour },
    };
    let texture = made(&flat(typed, rt | ua), Some(&clear));
    let mut list = host.new_list().unwrap();
    list.mark_title();
    title_barrier(&list, texture.entry(NOTHING, TARGET, DISCARD));
    let rtv = host.rtv(0, Some(&texture.1.texture), None);
    unsafe { list.list.ClearRenderTargetView(rtv, &colour, None) };
    assert_eq!(
        said(),
        [],
        "the title's clear value is the one the texture has"
    );
    unsafe { list.list.ClearRenderTargetView(rtv, &[0.0; 4], None) };
    assert_eq!(
        said(),
        [MISMATCH],
        "the title's clear value is not replaced by zero"
    );
    list.close();
    host.execute(&[&list]);
    assert_eq!(said(), []);
}

/// The title places its pool again while view slots still show members of
/// the one before: a slot whose view has ended lets go of its resource, one
/// whose view is live goes on showing it, and the old heap goes with the
/// last of them. Slots that show anything else are left as they are.
#[test]
#[ignore = "requires hardware D3D12 enhanced barriers and LARP_D3D12_DEBUG=1; run in isolation"]
fn a_replaced_pool_goes_once_no_live_view_shows_it_on_hardware() {
    use crate::{descriptor, hostmem};
    // Read once, at the first host copy in a pool. (Run in isolation.)
    unsafe { std::env::set_var("LARP_ALIAS_SHARE", "1") };
    let host = host().expect("D3D12 host with enhanced barriers");
    const HALF: usize = 64 << 20;
    // Never given back: the title's memory outlives its resources.
    let room = std::alloc::Layout::from_size_align(2 * HALF, 64 << 10).unwrap();
    let base = unsafe { std::alloc::alloc_zeroed(room) } as usize;
    assert_ne!(base, 0);
    POOL_AT.store(base, Relaxed);
    POOL_PART.store(HALF, Relaxed);
    crate::regions::mapped_pages_from(parts_share);
    let member = D3D12_RESOURCE_DESC1 {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: 256,
        Height: 256,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_R16G16B16A16_FLOAT,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        ..Default::default()
    };
    // Two members with pages of their own, in either placement.
    let members = [(base, &member), (base + (16 << 20), &member)];

    // The title's description is followed by words of its own (zeros here).
    let desc = [descriptor::HeapDesc::views(8); 2];
    let mut views = null();
    let made = descriptor::create_heap(
        null(),
        desc.as_ptr(),
        &resource::PAGEABLE_IIDS[0],
        &mut views,
    );
    assert_eq!(made, S_OK);
    // As in `TitleTexture::new`.
    let _views = unsafe { IUnknown::from_raw(views.cast_mut().cast()) };
    let views = descriptor::heap(views);
    let slots = views.host().expect("a host view heap");
    // Listened to from here: the layer reports the size of the host's view
    // heap, past what D3D12 promises and taken by the driver.
    static ERROR: AtomicI32 = AtomicI32::new(-1);
    let callback = Callback::listen(host, &ERROR)
        .expect("enable LARP_D3D12_DEBUG=1 with Windows Graphics Tools installed");
    let show = |slot: u32, texture: &TitleTexture| {
        descriptor::create_srv(null(), texture.guest(), null(), views.handle(slot).unwrap());
        assert_eq!(
            slots.kept_by(slot).as_ref(),
            Some(&texture.1.texture),
            "slot {slot}"
        );
    };
    const ENDED: u32 = 1;
    const LIVE: u32 = 2;
    const ALONE: u32 = 3;
    const NEXT: u32 = 4;

    place_pool(base, 2);
    let [ended, live] = TitleTexture::in_pool(members);
    let alone = TitleTexture::new(
        DXGI_FORMAT_R16G16B16A16_FLOAT,
        D3D12_RESOURCE_FLAG_NONE,
        1,
        D3D12_RESOURCE_STATE_COMMON,
    );
    show(ENDED, &ended);
    show(LIVE, &live);
    show(ALONE, &alone);
    let at = crate::poolheap::heap_of(&live.1.texture).expect("placed in the pool's heap");
    assert_eq!(crate::poolheap::heap_of(&ended.1.texture), Some(at));
    assert_eq!(crate::poolheap::heap_of(&alone.1.texture), None);
    // The memory report's figure for the pool's heaps: one counts until the
    // host destroys it.
    let shared = || {
        let held = hostmem::now().largest(hostmem::Place::Card);
        let pool = |p: &&(hostmem::Pool, u64)| matches!(p.0, hostmem::Pool::AliasPool);
        held.iter().find(pool).map_or(0, |p| p.1)
    };
    let one = shared();
    assert_ne!(one, 0);

    // The live one has texels to be found after the pool is placed again.
    const NOTHING: (u32, u32, u32) = (SYNC_NONE, ACCESS_NO_ACCESS, LAYOUT_UNDEFINED);
    const TARGET: (u32, u32, u32) = (
        SYNC_RENDER_TARGET,
        ACCESS_RENDER_TARGET,
        LAYOUT_RENDER_TARGET,
    );
    const COPY_FROM: (u32, u32, u32) = (SYNC_COPY, ACCESS_COPY_SOURCE, LAYOUT_COPY_SOURCE);
    let mut list = host.new_list().unwrap();
    list.mark_title();
    title_barrier(&list, live.entry(NOTHING, TARGET, 1));
    let rtv = host.rtv(0, Some(&live.1.texture), None);
    unsafe { list.list.ClearRenderTargetView(rtv, &[1.0; 4], None) };
    title_barrier(&list, live.entry(TARGET, COPY_FROM, 0));
    list.close();
    host.execute(&[&list]);
    drop(list);
    callback.assert_clean();

    drop(ended);
    place_pool(base, 2);
    let [next, _other] = TitleTexture::in_pool(members);
    show(NEXT, &next);
    assert_ne!(crate::poolheap::heap_of(&next.1.texture), Some(at));
    assert_eq!(shared(), 2 * one);

    // A submission looks at the slots.
    let mut list = host.new_list().unwrap();
    list.mark_title();
    let (buffer, placed) =
        crate::capture::read_back(&host.device, &list.list, &live.1.texture).unwrap();
    let shape = placed.Footprint;
    let (row, rows) = (shape.Width as usize * 8, shape.Height as usize);
    let mut texels = vec![0u16; row / 2 * rows];
    list.defer_read_back(
        buffer,
        texels.as_mut_ptr().cast(),
        [row, rows, shape.RowPitch as usize],
    );
    list.close();
    host.execute(&[&list]);
    drop(list);
    callback.assert_clean();
    let white = 0x3C00;
    assert!(
        texels.iter().all(|&t| t == white),
        "the live member's texels"
    );
    assert_eq!(slots.kept_by(ENDED), None);
    let still = |slot: u32, texture: &TitleTexture| {
        assert_eq!(
            slots.kept_by(slot).as_ref(),
            Some(&texture.1.texture),
            "slot {slot}"
        );
    };
    still(LIVE, &live);
    still(ALONE, &alone);
    still(NEXT, &next);

    // The next look changes nothing while the live one is there.
    let later = crate::host::now_ms() + 10_000;
    host.let_replaced_pools_go_at(later);
    still(LIVE, &live);
    assert_eq!(shared(), 2 * one);

    // The title releases it: its view ends, and the heap goes.
    drop(live);
    host.let_replaced_pools_go_at(later + 10_000);
    assert_eq!(slots.kept_by(LIVE), None);
    host.let_replaced_pools_go_at(later + 20_000);
    assert_eq!(shared(), one);
    still(ALONE, &alone);
    still(NEXT, &next);
    assert!(next.1.pooled());
    callback.assert_clean();
}
