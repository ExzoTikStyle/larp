use std::ptr::{from_ref, null};
use std::sync::Arc;
use std::sync::atomic::AtomicI32;

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::{IUnknown, Interface};

use super::*;
use crate::barriers::scope_hardware_test::Callback;
use crate::object::S_OK;
use crate::resource::HostTexture;

const RENDER: [u32; 2] = [72, 40];
const FRAME: u64 = 5;
const TARGET: u32 = D3D12_RESOURCE_STATE_RENDER_TARGET.0 as u32;
const COPY_DEST: u32 = D3D12_RESOURCE_STATE_COPY_DEST.0 as u32;
const UNORDERED: u32 = D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0 as u32;
const READABLE: u32 = NON_PIXEL_SHADER_RESOURCE;

/// The `D3D12_BARRIER_LAYOUT` of each of those states.
fn layout(state: u32) -> u32 {
    match state {
        0 => 0,
        READABLE => 1,
        TARGET => 2,
        UNORDERED => 3,
        COPY_DEST => 8,
        _ => panic!("state {state:#x} is none of the test's"),
    }
}

/// A title render target, its one reference ours.
struct TitleTarget(IUnknown, Arc<HostTexture>);

impl TitleTarget {
    /// One of [`RENDER`] pixels.
    fn new() -> TitleTarget {
        Self::sized(RENDER)
    }

    fn sized(size: [u32; 2]) -> TitleTarget {
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            CreationNodeMask: 1,
            VisibleNodeMask: 1,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: u64::from(size[0]),
            Height: size[1],
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_TYPELESS,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET
                | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut raw = null();
        let made = crate::resource::create_committed(
            null(),
            from_ref(&heap).cast(),
            0,
            from_ref(&desc).cast(),
            0,
            null(),
            &crate::resource::PAGEABLE_IIDS[0],
            &mut raw,
        );
        assert_eq!(made, S_OK);
        // SAFETY: the title object just made, whose one reference this takes.
        let owner = unsafe { IUnknown::from_raw(raw.cast_mut().cast()) };
        TitleTarget(
            owner,
            crate::resource::host_copy(raw).expect("host texture"),
        )
    }

    fn title(&self) -> usize {
        self.0.as_raw() as usize
    }

    fn move_to(&self, list: &HostList, from: u32, to: u32) {
        if from != to {
            crate::barriers::title_transition(list, self.title(), u32::MAX, from, to);
        }
    }

    /// Clears it through a view of `format`, from state `from` to state
    /// `then`.
    fn fill(&self, list: &HostList, format: u32, colour: [f32; 4], [from, then]: [u32; 2]) {
        self.move_to(list, from, TARGET);
        list.uses(self.title() as crate::object::This, &self.1, TARGET);
        let view = D3D12_RENDER_TARGET_VIEW_DESC {
            Format: DXGI_FORMAT(format as i32),
            ViewDimension: D3D12_RTV_DIMENSION_TEXTURE2D,
            Anonymous: D3D12_RENDER_TARGET_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_RTV::default(),
            },
        };
        let rtv = crate::host::host()
            .unwrap()
            .rtv(0, Some(&self.1.texture), Some(&view));
        // SAFETY: an open list and a view of a live texture in its layout.
        unsafe { list.list.ClearRenderTargetView(rtv, &colour, None) };
        self.move_to(list, TARGET, then);
    }
}

/// A half float that is no infinity or NaN.
fn half(bits: u16) -> f32 {
    let (sign, exponent, fraction) = (
        bits >> 15,
        i32::from(bits >> 10 & 0x1f),
        f32::from(bits & 0x3ff) / 1024.0,
    );
    let value = if exponent == 0 {
        fraction * 2f32.powi(-14)
    } else {
        (1.0 + fraction) * 2f32.powi(exponent - 15)
    };
    if sign == 1 { -value } else { value }
}

/// Gloss 0.75; the normal's bytes 0xff, 0x0f, 0x80: +X.
const NORMAL: [f32; 4] = [0.75, 1.0, 15.0 / 255.0, 128.0 / 255.0];
const SPECULAR_COLOUR: [f32; 4] = [0.5, 0.5, 0.5, 1.0];

/// A list of the title's graphics queue.
fn title_list(host: &crate::host::Host) -> HostList {
    let mut list = host.new_list().expect("a host list");
    list.mark_title();
    list.rr.records_for(0);
    list
}

/// What the upscaler's dispatch in `list` is given (with a fresh history token).
fn ask(list: &HostList) -> Result<Guides, Fallback> {
    ask_at_with(list, RENDER, &HistoryToken::new())
}

/// What the upscaler's dispatch in `list` is given, sharing `history` with any
/// deferred prelude.
fn ask_with(list: &HostList, history: &HistoryToken) -> Result<Guides, Fallback> {
    ask_at_with(list, RENDER, history)
}

/// As [`ask_with`], for a render of `size` pixels.
fn ask_at_with(list: &HostList, size: [u32; 2], history: &HistoryToken) -> Result<Guides, Fallback> {
    let mut state = Box::<crate::draw::State>::default();
    let sources = preflight(list, Some(0), size, FRAME, None)?;
    gather(list, &mut state, &sources, None, history)
}

/// The G-buffer's targets (albedo, normals, specular), each drawn to in
/// `list` from state `from` and left in its one of `then`, the albedo in
/// `colour`.
fn draw_gbuffer(
    list: &HostList,
    targets: &[TitleTarget; 3],
    colour: [f32; 4],
    from: u32,
    then: [u32; 3],
) {
    let [albedo, normals, specular] = targets;
    albedo.fill(list, RGBA8_SRGB, colour, [from, then[0]]);
    normals.fill(list, RGBA8, NORMAL, [from, then[1]]);
    specular.fill(list, RGBA8, SPECULAR_COLOUR, [from, then[2]]);
    draw_pass(list, [albedo, normals, specular]);
}

/// The title's bind of a G-buffer pass with these targets in `list`, drawn in
/// [`FRAME`].
fn draw_pass(list: &HostList, [albedo, normals, specular]: [&TitleTarget; 3]) {
    let mut bind = gbuffer::Bind::default();
    for (i, t) in [albedo, normals, specular, specular, specular, specular]
        .into_iter()
        .enumerate()
    {
        // SAFETY: a plain query on a live texture.
        let desc = unsafe { t.1.texture.GetDesc() };
        bind.push(gbuffer::Target {
            title: t.title(),
            host: t.1.texture.as_raw() as usize,
            format: PASS.formats[i],
            size: [desc.Width as u32, desc.Height],
        });
    }
    let pass = gbuffer::note_bind(list, &bind).expect("the G-buffer pass");
    list.rr.note_gbuffer(pass, FRAME, list.id());
}

/// Records the guides' read back into `list`: their texels (diffuse albedo,
/// specular albedo, normals) once it has run.
fn read_back(host: &crate::host::Host, list: &HostList, guides: &Guides) -> [Vec<u16>; 3] {
    [
        &guides.diffuse_albedo,
        &guides.specular_albedo,
        &guides.normals_roughness,
    ]
    .map(|guide| {
        let (buffer, placed) =
            crate::capture::read_back(&host.device, &list.list, guide).expect("a read back");
        let (row, rows) = (
            placed.Footprint.Width as usize * 8,
            placed.Footprint.Height as usize,
        );
        let mut texels = vec![0u16; row / 2 * rows];
        list.defer_read_back(buffer, texels.as_mut_ptr().cast(), [row, rows, row]);
        texels
    })
}

/// The guides' texels are those of an albedo of `albedo`, [`NORMAL`] and a
/// grey specular.
fn assert_converted(case: &str, landed: [Vec<u16>; 3], albedo: [f32; 4]) {
    let [diffuse, spec, normal] = landed.map(|texels| {
        assert_eq!(texels.len(), (RENDER[0] * RENDER[1] * 4) as usize);
        let first: [u16; 4] = texels[..4].try_into().unwrap();
        assert!(
            texels.chunks(4).all(|t| t == first),
            "{case}: one colour in, one out"
        );
        first.map(half)
    });
    let near = |got: [f32; 4], want: [f32; 4]| {
        assert!(
            got.iter().zip(want).all(|(g, w)| (g - w).abs() < 0.005),
            "{case}: {got:?}, not {want:?}"
        );
    };
    // (Linear 0.5 and 0.25 as 8 bits of sRGB keep them, to 0.003.)
    near(diffuse, albedo);
    near(normal, [1.0, 0.0, 0.0, 0.25]);
    // (The fit passes 1 by less than a hundredth for a mirror.)
    assert!(
        spec[..3].iter().all(|&s| s > 0.0 && s <= 1.01) && spec[3] == 1.0,
        "{case}: {spec:?}"
    );
}

/// The guides' texels are their defaults, bit for bit: no surface.
fn assert_neutral(case: &str, landed: &[Vec<u16>; 3], size: [u32; 2]) {
    // Half floats: 0.5 is 0x3800, 1 is 0x3c00.
    const DEFAULTS: [[u16; 4]; 3] = [
        [0x3800, 0x3800, 0x3800, 0x3c00],
        [0, 0, 0, 0x3c00],
        [0, 0, 0, 0],
    ];
    for ((texels, want), guide) in landed
        .iter()
        .zip(DEFAULTS)
        .zip(["albedo", "specular", "normals"])
    {
        assert_eq!(texels.len(), (size[0] * size[1] * 4) as usize, "{case}");
        let other = texels.chunks(4).position(|t| t != want);
        assert_eq!(
            other, None,
            "{case}: the first texel of {guide} not {want:x?}"
        );
    }
}

/// `list` binds the G-buffer pass at [`RENDER`] without its textures: the
/// passes before it are not the latest once it is submitted.
fn bind_without_textures(list: &HostList) {
    let mut bind = gbuffer::Bind::default();
    for format in PASS.formats {
        bind.push(gbuffer::Target {
            format,
            size: RENDER,
            ..Default::default()
        });
    }
    assert_eq!(gbuffer::note_bind(list, &bind), None);
}

/// From the title's bind to the guides' texels on the card, the debug layer
/// judging: the targets in a layout each that a compute shader does not
/// read (a render target's), does read, and may read as any other use (the
/// common one); the albedo read through its sRGB view and decoded by the
/// pass; and two targets that stand for one host texture. Each target is
/// back in the layout the title left it in: the title's own next barrier,
/// which says so, is clean.
#[test]
#[ignore = "requires hardware D3D12 enhanced barriers and LARP_D3D12_DEBUG=1; run in isolation"]
fn the_guides_are_the_titles_targets_decoded_and_leave_their_layouts_alone() {
    let alone = Alone::new();
    alone.active();
    let host = crate::host::host().expect("D3D12 host with enhanced barriers");
    static ERROR: AtomicI32 = AtomicI32::new(-1);
    let layer = Callback::listen(host, &ERROR)
        .expect("LARP_D3D12_DEBUG=1 with Windows Graphics Tools installed");
    let targets: [TitleTarget; 3] = std::array::from_fn(|_| TitleTarget::new());
    let [albedo, normals, specular] = &targets;

    for (encoded, shared) in [(false, false), (true, false), (false, true)] {
        let case = format!(
            "albedo decoded by the pass {encoded}, specular in the normals' texture {shared}"
        );
        let list = title_list(host);
        let mut state = Box::<crate::draw::State>::default();
        let colour = [0.5, 0.25, 0.0, 1.0];
        albedo.fill(&list, RGBA8_SRGB, colour, [0, TARGET]);
        // Shared, it has to be moved for the read: once, not once a target.
        let normals_in = if shared { TARGET } else { READABLE };
        normals.fill(&list, RGBA8, NORMAL, [0, normals_in]);
        if !shared {
            specular.fill(&list, RGBA8, SPECULAR_COLOUR, [0, 0]);
        }
        let third = if shared { normals } else { specular };
        draw_pass(&list, [albedo, normals, third]);

        let mut sources = preflight(&list, Some(0), RENDER, FRAME, None)
            .unwrap_or_else(|why| panic!("{case}: {why:?}"));
        assert!(
            !sources.reads.decode_srgb,
            "a typeless texture takes the sRGB view"
        );
        if encoded {
            sources.reads.views[ALBEDO].Format = DXGI_FORMAT(RGBA8 as i32);
            sources.reads.decode_srgb = true;
        }
        let guides = gather(&list, &mut state, &sources, None, &HistoryToken::new())
            .unwrap_or_else(|why| panic!("{case}: {why:?}"));
        albedo.move_to(&list, TARGET, 0);
        normals.move_to(&list, normals_in, 0);

        let landed = read_back(host, &list, &guides);
        list.close();
        host.execute(&[&list]);
        drop(list);
        eprintln!("{case}");
        layer.assert_clean();
        assert_converted(&case, landed, colour);
    }

    // Drawn into without a barrier of the list's: it finds them render
    // targets, and has no other word of their layout than its draws.
    let ahead = title_list(host);
    for t in &targets {
        t.move_to(&ahead, 0, TARGET);
    }
    let list = title_list(host);
    let colour = [0.0, 0.5, 0.25, 1.0];
    draw_gbuffer(&list, &targets, colour, TARGET, [TARGET; 3]);
    for t in &targets {
        assert_eq!(list.own_layout_of(&t.1, 0), None);
    }
    let guides = ask(&list).unwrap_or_else(|why| panic!("no barrier of the list's: {why:?}"));
    for t in &targets {
        t.move_to(&list, TARGET, READABLE);
    }
    let landed = read_back(host, &list, &guides);
    ahead.close();
    list.close();
    host.execute(&[&ahead, &list]);
    layer.assert_clean();
    assert_converted("no barrier of the list's", landed, colour);
}

/// The title records its lists side by side and submits them in order: the
/// conversion of another list's pass runs at the dispatch's submission, from
/// the layouts the lists ahead of it left, whatever the recording of the
/// dispatch could know. The guides hold the texels drawn right ahead of it,
/// and the title's next commands find every target as it was left: both its
/// next barrier and a clear without one are clean.
#[test]
#[ignore = "requires hardware D3D12 enhanced barriers and LARP_D3D12_DEBUG=1; run in isolation"]
fn another_lists_pass_is_read_as_the_lists_submitted_ahead_leave_it() {
    let alone = Alone::new();
    alone.active();
    let host = crate::host::host().expect("D3D12 host with enhanced barriers");
    static ERROR: AtomicI32 = AtomicI32::new(-1);
    let layer = Callback::listen(host, &ERROR)
        .expect("LARP_D3D12_DEBUG=1 with Windows Graphics Tools installed");
    let targets: [TitleTarget; 3] = std::array::from_fn(|_| TitleTarget::new());
    let skipped = PRELUDES_SKIPPED.load(Relaxed);

    #[derive(Clone, Copy, PartialEq)]
    enum Draws {
        /// Submitted before the dispatch is recorded.
        Submitted,
        /// Recorded ahead of the dispatch, in one submission with it.
        Ahead,
        /// Recorded behind it, in one submission with it, ahead of it.
        Behind,
    }
    // The first finds the targets as they were made, the others as render
    // targets. A colour each: the pass reads its own frame's.
    for (i, (case, draws_are, then, colour)) in [
        (
            "submitted",
            Draws::Submitted,
            [READABLE; 3],
            [0.5, 0.25, 0.0, 1.0],
        ),
        (
            "in the submission",
            Draws::Ahead,
            [READABLE; 3],
            [0.0, 0.5, 0.25, 1.0],
        ),
        (
            "recorded behind",
            Draws::Behind,
            [READABLE; 3],
            [0.25, 0.0, 0.5, 1.0],
        ),
        (
            "left render targets",
            Draws::Ahead,
            [TARGET; 3],
            [0.5, 0.0, 0.25, 1.0],
        ),
        (
            "left in layouts for writes",
            Draws::Behind,
            [COPY_DEST, TARGET, UNORDERED],
            [0.25, 0.5, 0.0, 1.0],
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let from = if i == 0 { 0 } else { TARGET };
        let [draws, dispatch, next] = std::array::from_fn(|_| title_list(host));
        let draw = || {
            draw_gbuffer(&draws, &targets, colour, from, then);
            draws.close();
        };
        match draws_are {
            Draws::Submitted => {
                draw();
                host.execute(&[&draws]);
            }
            Draws::Ahead => draw(),
            Draws::Behind => {}
        }
        let guides = ask(&dispatch).unwrap_or_else(|why| panic!("{case}: {why:?}"));
        for t in &targets {
            assert_eq!(
                dispatch.own_layout_of(&t.1, 0),
                None,
                "{case}: the list moves no target"
            );
        }
        assert_eq!(
            ask(&dispatch).err(),
            Some(Fallback::Layout),
            "{case}: one conversion a list"
        );
        let landed = read_back(host, &dispatch, &guides);
        for (t, then) in targets.iter().zip(then) {
            t.move_to(&next, then, TARGET);
            t.fill(&next, RGBA8, [0.0; 4], [TARGET, TARGET]);
        }
        dispatch.close();
        next.close();
        if draws_are == Draws::Behind {
            draw();
        }
        eprintln!("{case}");
        if draws_are == Draws::Submitted {
            host.execute(&[&dispatch]);
        } else {
            host.execute(&[&draws, &dispatch]);
        }
        for (t, then) in targets.iter().zip(then) {
            assert_eq!(t.1.layout_of(0), Some(layout(then)), "{case}");
        }
        host.execute(&[&next]);
        layer.assert_clean();
        assert_converted(case, landed, colour);
    }
    assert_eq!(PRELUDES_SKIPPED.load(Relaxed), skipped);
}

/// A pass is there for another list only once the list that draws it is
/// submitted, and ahead of that other one: one given up leaves nothing, and
/// one submitted behind the dispatch leaves it what was there before.
#[test]
#[ignore = "requires hardware D3D12 enhanced barriers and LARP_D3D12_DEBUG=1; run in isolation"]
fn a_pass_not_submitted_ahead_of_the_dispatch_feeds_no_guides() {
    // Drop evicted buffers after Alone releases the test lock, even on unwind.
    let mut evicted = crate::host::RecycledBindBuffers::default();
    let alone = Alone::new();
    alone.active();
    let host = crate::host::host().expect("D3D12 host with enhanced barriers");
    static ERROR: AtomicI32 = AtomicI32::new(-1);
    let layer = Callback::listen(host, &ERROR)
        .expect("LARP_D3D12_DEBUG=1 with Windows Graphics Tools installed");
    let targets: [TitleTarget; 3] = std::array::from_fn(|_| TitleTarget::new());
    let first = [0.5, 0.25, 0.0, 1.0];

    // Given up by a reset, and by the list's end.
    let abandoned = title_list(host);
    draw_gbuffer(&abandoned, &targets, first, 0, [READABLE; 3]);
    assert!(
        abandoned.rr.own_gbuffer(RENDER).is_some(),
        "positive control"
    );
    abandoned.close();
    abandoned.reset(&mut evicted);
    abandoned.close();
    let dropped = title_list(host);
    draw_gbuffer(&dropped, &targets, first, 0, [READABLE; 3]);
    dropped.close();
    drop(dropped);
    let dispatch = title_list(host);
    assert_eq!(ask(&dispatch).err(), Some(Fallback::NoGbuffer), "given up");
    dispatch.close();
    host.execute(&[&abandoned, &dispatch]);
    layer.assert_clean();

    // Submitted behind the dispatch, with no pass before it.
    let [dispatch, draws] = std::array::from_fn(|_| title_list(host));
    draw_gbuffer(&draws, &targets, first, 0, [READABLE; 3]);
    assert_eq!(ask(&dispatch).err(), Some(Fallback::NoGbuffer), "behind");
    for list in [&dispatch, &draws] {
        list.close();
    }
    host.execute(&[&dispatch, &draws]);
    layer.assert_clean();

    // And with that one before it: the dispatch reads that one's texels.
    let [dispatch, draws] = std::array::from_fn(|_| title_list(host));
    draw_gbuffer(
        &draws,
        &targets,
        [0.0, 0.5, 0.25, 1.0],
        READABLE,
        [READABLE; 3],
    );
    let guides = ask(&dispatch).unwrap_or_else(|why| panic!("the pass before: {why:?}"));
    let landed = read_back(host, &dispatch, &guides);
    for list in [&dispatch, &draws] {
        list.close();
    }
    host.execute(&[&dispatch, &draws]);
    layer.assert_clean();
    assert_converted("the pass before", landed, first);
}

/// A list recorded beside the dispatch's gives up what a target holds, and is
/// submitted ahead of it: the conversion finds that at the submission and
/// reads nothing. The guides get their defaults, not the frame's before, and
/// the next evaluation starts a new history.
#[test]
#[ignore = "requires hardware D3D12 enhanced barriers and LARP_D3D12_DEBUG=1; run in isolation"]
fn a_target_given_up_since_the_dispatch_was_recorded_is_not_read() {
    let alone = Alone::new();
    alone.active();
    let host = crate::host::host().expect("D3D12 host with enhanced barriers");
    static ERROR: AtomicI32 = AtomicI32::new(-1);
    let layer = Callback::listen(host, &ERROR)
        .expect("LARP_D3D12_DEBUG=1 with Windows Graphics Tools installed");
    let targets: [TitleTarget; 3] = std::array::from_fn(|_| TitleTarget::new());
    let before = [0.5, 0.25, 0.0, 1.0];
    let skipped = || PRELUDES_SKIPPED.load(Relaxed);
    let counted = skipped();

    let [draws, dispatch] = std::array::from_fn(|_| title_list(host));
    draw_gbuffer(&draws, &targets, before, 0, [TARGET; 3]);
    draws.close();
    host.execute(&[&draws]);
    let history = HistoryToken::new();
    let guides = ask_with(&dispatch, &history).unwrap_or_else(|why| panic!("{why:?}"));
    let landed = read_back(host, &dispatch, &guides);
    dispatch.close();
    host.execute(&[&dispatch]);
    layer.assert_clean();
    assert_converted("positive control", landed, before);
    assert_eq!(skipped(), counted);
    assert!(!history.take_dirty());

    let [draws, dispatch, next] = std::array::from_fn(|_| title_list(host));
    let guides = ask_with(&dispatch, &history).unwrap_or_else(|why| panic!("{why:?}"));
    draw_gbuffer(&draws, &targets, [0.0, 0.5, 0.25, 1.0], TARGET, [TARGET; 3]);
    let normals = targets[NORMALS].title() as crate::object::This;
    crate::barriers::scope_hardware_test::discard_target(&draws, normals, false);
    let landed = read_back(host, &dispatch, &guides);
    crate::barriers::scope_hardware_test::discard_target(&next, normals, true);
    targets[NORMALS].fill(&next, RGBA8, NORMAL, [TARGET, TARGET]);
    for list in [&draws, &dispatch, &next] {
        list.close();
    }
    host.execute(&[&draws, &dispatch, &next]);
    layer.assert_clean();
    assert_eq!(skipped(), counted + 1);
    assert_neutral("not read", &landed, RENDER);
    assert!(history.take_dirty());
}

/// As [`a_target_given_up_since_the_dispatch_was_recorded_is_not_read`], for
/// guides no pass wrote yet: the first ever, those made after the card took
/// the ones before, and those of another render size.
#[test]
#[ignore = "requires hardware D3D12 enhanced barriers and LARP_D3D12_DEBUG=1; run in isolation"]
fn guides_just_made_hold_their_defaults_where_nothing_can_be_read() {
    let alone = Alone::new();
    alone.active();
    let host = crate::host::host().expect("D3D12 host with enhanced barriers");
    static ERROR: AtomicI32 = AtomicI32::new(-1);
    let layer = Callback::listen(host, &ERROR)
        .expect("LARP_D3D12_DEBUG=1 with Windows Graphics Tools installed");
    let colour = [0.5, 0.25, 0.0, 1.0];
    release_targets();

    let resized = [RENDER[1], RENDER[0]];
    let mut before: Option<Guides> = None;
    for (case, size) in [
        ("the first", RENDER),
        ("made again", RENDER),
        ("of another size", resized),
    ] {
        let targets: [TitleTarget; 3] = std::array::from_fn(|_| TitleTarget::sized(size));
        let [draws, dispatch, gives_up, next] = std::array::from_fn(|_| title_list(host));
        draw_gbuffer(&draws, &targets, colour, 0, [TARGET; 3]);
        draws.close();
        host.execute(&[&draws]);

        let history = HistoryToken::new();
        let guides = ask_at_with(&dispatch, size, &history)
            .unwrap_or_else(|why| panic!("{case}: {why:?}"));
        // (Those before are alive: no new one has their address.)
        if let Some(before) = &before {
            assert_ne!(before.diffuse_albedo, guides.diffuse_albedo, "{case}");
        }
        let normals = targets[NORMALS].title() as crate::object::This;
        crate::barriers::scope_hardware_test::discard_target(&gives_up, normals, false);
        let landed = read_back(host, &dispatch, &guides);
        crate::barriers::scope_hardware_test::discard_target(&next, normals, true);
        targets[NORMALS].fill(&next, RGBA8, NORMAL, [TARGET, TARGET]);
        for list in [&gives_up, &dispatch, &next] {
            list.close();
        }
        assert!(!history.take_dirty(), "{case}");
        host.execute(&[&gives_up, &dispatch, &next]);
        eprintln!("{case}");
        layer.assert_clean();
        assert_neutral(case, &landed, size);
        assert!(history.take_dirty(), "{case}");

        // Positive control, in the same guides: with every target there they
        // hold the pass.
        if size == RENDER {
            let dispatch = title_list(host);
            let again = ask_with(&dispatch, &history).unwrap_or_else(|why| panic!("{case}: {why:?}"));
            assert_eq!(again.diffuse_albedo, guides.diffuse_albedo, "{case}");
            let landed = read_back(host, &dispatch, &again);
            dispatch.close();
            host.execute(&[&dispatch]);
            layer.assert_clean();
            assert_converted(case, landed, colour);
            assert!(!history.take_dirty(), "{case}");
        }
        before = Some(guides);
        // As the card's running out of room does.
        release_targets();
    }
}

/// The pass submitted last ahead of the dispatch is the one its guides are
/// made from, whatever its recording found: another pass's targets, in the
/// layouts that pass left them in. Where that one cannot be read, or a list
/// bound the pass without its targets, nothing older stands in: the guides
/// get their defaults.
#[test]
#[ignore = "requires hardware D3D12 enhanced barriers and LARP_D3D12_DEBUG=1; run in isolation"]
fn the_pass_submitted_last_ahead_of_the_dispatch_feeds_its_guides() {
    let alone = Alone::new();
    alone.active();
    let host = crate::host::host().expect("D3D12 host with enhanced barriers");
    static ERROR: AtomicI32 = AtomicI32::new(-1);
    let layer = Callback::listen(host, &ERROR)
        .expect("LARP_D3D12_DEBUG=1 with Windows Graphics Tools installed");
    let picked: [TitleTarget; 3] = std::array::from_fn(|_| TitleTarget::new());
    let other: [TitleTarget; 3] = std::array::from_fn(|_| TitleTarget::new());
    let (first, colour) = ([0.5, 0.25, 0.0, 1.0], [0.0, 0.5, 0.25, 1.0]);

    #[derive(Clone, Copy, PartialEq)]
    enum Since {
        /// Another pass is drawn, its targets left in these states.
        Drawn([u32; 3]),
        /// Another pass is drawn and its normals are given up.
        GivenUp,
        /// The pass is bound without its textures.
        Unbound,
    }
    for (i, (case, since)) in [
        ("readable", Since::Drawn([READABLE; 3])),
        ("left render targets", Since::Drawn([TARGET; 3])),
        (
            "left in layouts for writes",
            Since::Drawn([COPY_DEST, TARGET, UNORDERED]),
        ),
        ("given up", Since::GivenUp),
        ("bound without its textures", Since::Unbound),
    ]
    .into_iter()
    .enumerate()
    {
        let from = if i == 0 { 0 } else { TARGET };
        let skipped = PRELUDES_SKIPPED.load(Relaxed);
        let [draws, dispatch, behind, next] = std::array::from_fn(|_| title_list(host));
        draw_gbuffer(&draws, &picked, first, from, [TARGET; 3]);
        draws.close();
        host.execute(&[&draws]);
        let history = HistoryToken::new();
        let guides = ask_with(&dispatch, &history).unwrap_or_else(|why| panic!("{case}: {why:?}"));
        let landed = read_back(host, &dispatch, &guides);

        let normals = other[NORMALS].title() as crate::object::This;
        match since {
            Since::Drawn(then) => {
                draw_gbuffer(&behind, &other, colour, from, then);
                for (t, then) in other.iter().zip(then) {
                    t.fill(&next, RGBA8, [0.0; 4], [then, TARGET]);
                }
            }
            Since::GivenUp => {
                draw_gbuffer(&behind, &other, colour, from, [TARGET; 3]);
                crate::barriers::scope_hardware_test::discard_target(&behind, normals, false);
                crate::barriers::scope_hardware_test::discard_target(&next, normals, true);
                other[NORMALS].fill(&next, RGBA8, NORMAL, [TARGET, TARGET]);
            }
            Since::Unbound => bind_without_textures(&behind),
        }
        for list in [&behind, &dispatch, &next] {
            list.close();
        }
        host.execute(&[&behind, &dispatch]);
        eprintln!("{case}");
        if let Since::Drawn(then) = since {
            for (t, then) in other.iter().zip(then) {
                assert_eq!(t.1.layout_of(0), Some(layout(then)), "{case}");
            }
        }
        for t in &picked {
            assert_eq!(t.1.layout_of(0), Some(layout(TARGET)), "{case}");
        }
        host.execute(&[&next]);
        layer.assert_clean();
        let converted = matches!(since, Since::Drawn(_));
        if converted {
            assert_converted(case, landed, colour);
        } else {
            assert_neutral(case, &landed, RENDER);
        }
        assert_eq!(
            PRELUDES_SKIPPED.load(Relaxed) - skipped,
            u64::from(!converted),
            "{case}"
        );
        assert_eq!(history.take_dirty(), !converted, "{case}");
    }

    // Replacement-target local interference regression: pass A is submitted,
    // dispatch list D clears or transitions one of pass B's targets *before*
    // `ask_with` (leaving pass A untouched, so D reserves a prelude), and a
    // sibling list drawing pass B is submitted ahead of D. `settle()` must
    // reject pass B with `Fallback::Layout` -> neutral guides + exactly one
    // owning-feature history invalidation, while post-eval writes to pass B
    // (or untouched pass B) still convert cleanly.
    for (case, action) in [
        ("replacement cleared before eval", 0u8),
        ("replacement transitioned before eval", 1u8),
        ("replacement cleared only after eval (positive control)", 2u8),
    ] {
        let skipped = PRELUDES_SKIPPED.load(Relaxed);
        let [draws_a, draws_b, dispatch] = std::array::from_fn(|_| title_list(host));
        draw_gbuffer(&draws_a, &picked, first, TARGET, [TARGET; 3]);
        draws_a.close();
        host.execute(&[&draws_a]);

        if action == 0 {
            other[ALBEDO].fill(&dispatch, RGBA8_SRGB, first, [TARGET, TARGET]);
        } else if action == 1 {
            other[NORMALS].move_to(&dispatch, TARGET, READABLE);
            other[NORMALS].move_to(&dispatch, READABLE, TARGET);
        }
        let history = HistoryToken::new();
        let unrelated = HistoryToken::new();
        let guides = ask_with(&dispatch, &history).unwrap_or_else(|why| panic!("{case}: {why:?}"));
        let landed = read_back(host, &dispatch, &guides);
        if action == 2 {
            other[ALBEDO].fill(&dispatch, RGBA8_SRGB, first, [TARGET, TARGET]);
        }
        draw_gbuffer(&draws_b, &other, colour, TARGET, [TARGET; 3]);
        for list in [&draws_b, &dispatch] {
            list.close();
        }
        host.execute(&[&draws_b, &dispatch]);
        eprintln!("{case}");
        layer.assert_clean();
        let interfered = action != 2;
        if interfered {
            assert_neutral(case, &landed, RENDER);
            assert_eq!(PRELUDES_SKIPPED.load(Relaxed) - skipped, 1, "{case}");
            assert!(history.take_dirty(), "{case}: owning feature must reset");
            assert!(!history.take_dirty(), "{case}: exactly one invalidation");
        } else {
            assert_converted(case, landed, colour);
            assert_eq!(PRELUDES_SKIPPED.load(Relaxed) - skipped, 0, "{case}");
            assert!(!history.take_dirty(), "{case}: post-eval write must not invalidate");
        }
        assert!(!unrelated.take_dirty(), "{case}: unrelated feature stays clean");
    }
}

/// A list that draws the pass and a dispatch list may each be submitted again
/// once its previous execution has completed: neither loses its G-buffer
/// events nor its conversion prelude, and each re-settles against the latest
/// submitted pass.
#[test]
#[ignore = "requires hardware D3D12 enhanced barriers and LARP_D3D12_DEBUG=1; run in isolation"]
fn a_list_submitted_again_draws_and_converts_the_latest_pass_again() {
    let alone = Alone::new();
    alone.active();
    let host = crate::host::host().expect("D3D12 host with enhanced barriers");
    static ERROR: AtomicI32 = AtomicI32::new(-1);
    let layer = Callback::listen(host, &ERROR)
        .expect("LARP_D3D12_DEBUG=1 with Windows Graphics Tools installed");
    let [a, b]: [[TitleTarget; 3]; 2] =
        std::array::from_fn(|_| std::array::from_fn(|_| TitleTarget::new()));
    let (colour_a, colour_b) = ([0.5, 0.25, 0.0, 1.0], [0.0, 0.5, 0.25, 1.0]);

    // First, re-submit a producer list across completed submissions: A, then B,
    // then A again. `draws_a` must republish pass A on its second submission.
    let [first, draws_a, draws_b, dispatch] = std::array::from_fn(|_| title_list(host));
    draw_gbuffer(&first, &a, colour_b, 0, [TARGET; 3]);
    for t in &b {
        t.move_to(&first, 0, TARGET);
    }
    draw_gbuffer(&draws_a, &a, colour_a, TARGET, [TARGET; 3]);
    draw_gbuffer(&draws_b, &b, colour_b, TARGET, [TARGET; 3]);
    for list in [&first, &draws_a, &draws_b] {
        list.close();
    }
    host.execute(&[&first]);
    let history = HistoryToken::new();
    let guides = ask_with(&dispatch, &history).unwrap_or_else(|why| panic!("{why:?}"));
    let landed = read_back(host, &dispatch, &guides);
    dispatch.close();

    host.execute(&[&draws_a]);
    host.execute(&[&draws_b]);
    host.execute(&[&draws_a, &dispatch]);
    layer.assert_clean();
    let latest = gbuffer::latest_submitted_for(RENDER)
        .pass()
        .expect("a pass");
    assert_eq!(latest.targets[ALBEDO].title, a[ALBEDO].title());
    assert_converted("producer re-submitted", landed.clone(), colour_a);
    assert!(!history.take_dirty());

    // Now re-submit the same `dispatch` list twice more without resetting it:
    // once behind pass B (re-settles to B) and once behind an unbound pass
    // (clears guides to neutral defaults and flags a history reset).
    let unbind = title_list(host);
    bind_without_textures(&unbind);
    unbind.close();

    host.execute(&[&draws_b, &dispatch]);
    layer.assert_clean();
    assert_converted("dispatch re-submitted for B", landed.clone(), colour_b);
    assert!(!history.take_dirty());

    host.execute(&[&unbind, &dispatch]);
    layer.assert_clean();
    assert_neutral("dispatch re-submitted after unbind", &landed, RENDER);
    assert!(history.take_dirty());
}

/// Two distinct ray-reconstruction dispatches in a single submission (both
/// prelude+prelude and inline+inline) cut `ExecuteCommandLists` between the
/// first dispatch's legacy guide read and the second dispatch's enhanced
/// barrier so the shared guides decay back to `COMMON` with zero D3D12
/// barrier-interop errors (#1350).
#[test]
#[ignore = "requires hardware D3D12 enhanced barriers and LARP_D3D12_DEBUG=1; run in isolation"]
fn two_dispatches_in_one_submission_get_their_own_guides() {
    let alone = Alone::new();
    alone.active();
    let host = crate::host::host().expect("D3D12 host with enhanced barriers");
    static ERROR: AtomicI32 = AtomicI32::new(-1);
    let layer = Callback::listen(host, &ERROR)
        .expect("LARP_D3D12_DEBUG=1 with Windows Graphics Tools installed");
    let [a, b]: [[TitleTarget; 3]; 2] =
        std::array::from_fn(|_| std::array::from_fn(|_| TitleTarget::new()));
    let (colour_a, colour_b) = ([0.5, 0.25, 0.0, 1.0], [0.0, 0.5, 0.25, 1.0]);

    let init = title_list(host);
    draw_gbuffer(&init, &a, colour_b, 0, [TARGET; 3]);
    for t in &b {
        t.move_to(&init, 0, TARGET);
    }
    init.close();
    host.execute(&[&init]);

    // Prelude + prelude (both another pass and no pass) in one submission.
    for (case, draws) in [("prelude+prelude another pass", true), ("prelude+prelude no pass", false)]
    {
        let [draws_a, dispatch_1, between, dispatch_2] = std::array::from_fn(|_| title_list(host));
        let history_1 = HistoryToken::new();
        let history_2 = HistoryToken::new();
        draw_gbuffer(&draws_a, &a, colour_a, TARGET, [TARGET; 3]);
        let guides_1 = ask_with(&dispatch_1, &history_1).unwrap_or_else(|why| panic!("{case}: {why:?}"));
        let made_first = read_back(host, &dispatch_1, &guides_1);
        if draws {
            draw_gbuffer(&between, &b, colour_b, TARGET, [TARGET; 3]);
        } else {
            bind_without_textures(&between);
        }
        let guides_2 = ask_with(&dispatch_2, &history_2).unwrap_or_else(|why| panic!("{case}: {why:?}"));
        let made_second = read_back(host, &dispatch_2, &guides_2);
        for list in [&draws_a, &dispatch_1, &between, &dispatch_2] {
            list.close();
        }
        host.execute(&[&draws_a, &dispatch_1, &between, &dispatch_2]);
        eprintln!("{case}");
        layer.assert_clean();
        assert_converted(case, made_first, colour_a);
        if draws {
            assert_converted(case, made_second, colour_b);
        } else {
            assert_neutral(case, &made_second, RENDER);
        }
        assert!(!history_1.take_dirty(), "{case}: dispatch 1 succeeded");
        assert_eq!(history_2.take_dirty(), !draws, "{case}");
    }

    // Inline + inline in one submission: second inline list must also start a
    // fresh ExecuteCommandLists scope before its enhanced barriers on guides.
    {
        let [inline_1, inline_2] = std::array::from_fn(|_| title_list(host));
        let history_1 = HistoryToken::new();
        let history_2 = HistoryToken::new();
        draw_gbuffer(&inline_1, &a, colour_a, TARGET, [TARGET; 3]);
        let guides_1 = ask_with(&inline_1, &history_1).unwrap_or_else(|why| panic!("inline_1: {why:?}"));
        let made_first = read_back(host, &inline_1, &guides_1);
        draw_gbuffer(&inline_2, &b, colour_b, TARGET, [TARGET; 3]);
        let guides_2 = ask_with(&inline_2, &history_2).unwrap_or_else(|why| panic!("inline_2: {why:?}"));
        let made_second = read_back(host, &inline_2, &guides_2);
        for list in [&inline_1, &inline_2] {
            list.close();
        }
        host.execute(&[&inline_1, &inline_2]);
        eprintln!("inline+inline");
        layer.assert_clean();
        assert_converted("inline+inline first", made_first, colour_a);
        assert_converted("inline+inline second", made_second, colour_b);
        assert!(!history_1.take_dirty());
        assert!(!history_2.take_dirty());
    }
}

/// Repeating the same producer or dispatch `HostList` inside a single
/// production `host.execute(...)` call splits across fence-waited chunks so
/// the native command list never runs concurrently with itself (no D3D12
/// `COMMAND_LIST_SYNC` #553, no `BARRIER_INTEROP` #1350) and each occurrence
/// sees the exact latest G-buffer state.
#[test]
#[ignore = "requires hardware D3D12 enhanced barriers and LARP_D3D12_DEBUG=1; run in isolation"]
fn a_repeated_list_in_one_submission_runs_cleanly_through_host_execute() {
    let alone = Alone::new();
    alone.active();
    let host = crate::host::host().expect("D3D12 host with enhanced barriers");
    static ERROR: AtomicI32 = AtomicI32::new(-1);
    let layer = Callback::listen(host, &ERROR)
        .expect("LARP_D3D12_DEBUG=1 with Windows Graphics Tools installed");
    let [a, b]: [[TitleTarget; 3]; 2] =
        std::array::from_fn(|_| std::array::from_fn(|_| TitleTarget::new()));
    let (colour_a, colour_b) = ([0.5, 0.25, 0.0, 1.0], [0.0, 0.5, 0.25, 1.0]);

    let init = title_list(host);
    draw_gbuffer(&init, &a, colour_b, 0, [TARGET; 3]);
    for t in &b {
        t.move_to(&init, 0, TARGET);
    }
    init.close();
    host.execute(&[&init]);

    // 1. Repeated producer list inside one `host.execute`: `[A, B, A, dispatch]`.
    {
        let [draws_a, draws_b, dispatch] = std::array::from_fn(|_| title_list(host));
        draw_gbuffer(&draws_a, &a, colour_a, TARGET, [TARGET; 3]);
        draw_gbuffer(&draws_b, &b, colour_b, TARGET, [TARGET; 3]);
        let history = HistoryToken::new();
        let guides = ask_with(&dispatch, &history).unwrap_or_else(|why| panic!("producer repeat: {why:?}"));
        let landed = read_back(host, &dispatch, &guides);
        for list in [&draws_a, &draws_b, &dispatch] {
            list.close();
        }
        host.execute(&[&draws_a, &draws_b, &draws_a, &dispatch]);
        layer.assert_clean();
        let latest = gbuffer::latest_submitted_for(RENDER).pass().expect("a pass");
        assert_eq!(latest.targets[ALBEDO].title, a[ALBEDO].title());
        assert_converted("repeated producer in one submit", landed, colour_a);
        assert!(!history.take_dirty());
    }

    // 2. Repeated RR dispatch list inside one `host.execute`:
    // `[draws_a, dispatch, read_first, between, dispatch, read_second]`.
    for (case, draws) in [("repeated dispatch -> another pass", true), ("repeated dispatch -> no pass", false)] {
        let [draws_a, dispatch, read_first, between, read_second] =
            std::array::from_fn(|_| title_list(host));
        draw_gbuffer(&draws_a, &a, colour_a, TARGET, [TARGET; 3]);
        let history = HistoryToken::new();
        let guides = ask_with(&dispatch, &history).unwrap_or_else(|why| panic!("{case}: {why:?}"));
        let made_first = read_back(host, &read_first, &guides);
        if draws {
            draw_gbuffer(&between, &b, colour_b, TARGET, [TARGET; 3]);
        } else {
            bind_without_textures(&between);
        }
        let made_second = read_back(host, &read_second, &guides);
        for list in [&draws_a, &dispatch, &read_first, &between, &read_second] {
            list.close();
        }
        host.execute(&[&draws_a, &dispatch, &read_first, &between, &dispatch, &read_second]);
        eprintln!("{case}");
        layer.assert_clean();
        assert_converted(case, made_first, colour_a);
        if draws {
            assert_converted(case, made_second, colour_b);
        } else {
            assert_neutral(case, &made_second, RENDER);
        }
        assert_eq!(history.take_dirty(), !draws, "{case}");
    }
}

/// The dispatch's list moves or writes targets of another list's pass:
/// because the pass was not drawn in this list (`!drawn_here`), even moving
/// all three targets locally must be refused (`Err(Fallback::Layout)`) so
/// inline conversion cannot bake stale pass A descriptors and bypass
/// submission-time reconciliation when a sibling list submits pass B ahead.
#[test]
#[ignore = "requires hardware D3D12 enhanced barriers and LARP_D3D12_DEBUG=1; run in isolation"]
fn a_pass_the_dispatchs_list_took_apart_is_refused() {
    let alone = Alone::new();
    alone.active();
    let host = crate::host::host().expect("D3D12 host with enhanced barriers");
    static ERROR: AtomicI32 = AtomicI32::new(-1);
    let layer = Callback::listen(host, &ERROR)
        .expect("LARP_D3D12_DEBUG=1 with Windows Graphics Tools installed");
    let targets: [TitleTarget; 3] = std::array::from_fn(|_| TitleTarget::new());
    let targets_b: [TitleTarget; 3] = std::array::from_fn(|_| TitleTarget::new());
    let (colour_a, colour_b) = ([0.5, 0.25, 0.0, 1.0], [0.0, 0.5, 0.25, 1.0]);
    let draws = title_list(host);
    draw_gbuffer(&draws, &targets, colour_a, 0, [TARGET; 3]);
    for t in &targets_b {
        t.move_to(&draws, 0, TARGET);
    }
    draws.close();
    host.execute(&[&draws]);

    for one in &targets {
        let [moves, writes] = std::array::from_fn(|_| title_list(host));
        one.move_to(&moves, TARGET, READABLE);
        assert_eq!(ask(&moves).err(), Some(Fallback::Layout), "moved");
        one.move_to(&moves, READABLE, TARGET);
        one.fill(&writes, RGBA8, NORMAL, [TARGET, TARGET]);
        assert_eq!(writes.own_layout_of(&one.1, 0), None);
        assert_eq!(ask(&writes).err(), Some(Fallback::Layout), "written");
        for list in [&moves, &writes] {
            list.close();
        }
        host.execute(&[&moves, &writes]);
        layer.assert_clean();
    }

    // A/B cross-list regression: pass A was submitted, this dispatch list
    // moves ALL THREE of pass A's targets (`own` known for every target, but
    // `!drawn_here`), while a sibling list draws pass B into different
    // same-sized targets and is submitted ahead. Inline conversion MUST be
    // refused so stale pass A descriptors are never baked inline.
    {
        let [draws_b, moves_all_a] = std::array::from_fn(|_| title_list(host));
        for t in &targets {
            t.move_to(&moves_all_a, TARGET, READABLE);
        }
        assert_eq!(
            ask(&moves_all_a).err(),
            Some(Fallback::Layout),
            "externally sourced pass with all 3 targets locally moved must not convert inline"
        );
        for t in &targets {
            t.move_to(&moves_all_a, READABLE, TARGET);
        }
        draw_gbuffer(&draws_b, &targets_b, colour_b, TARGET, [TARGET; 3]);
        for list in [&draws_b, &moves_all_a] {
            list.close();
        }
        host.execute(&[&draws_b, &moves_all_a]);
        layer.assert_clean();
    }

    // Positive control: a list that DRAWS the pass itself and moves all three
    // targets converts inline cleanly.
    {
        let list = title_list(host);
        draw_gbuffer(&list, &targets, colour_a, TARGET, [READABLE; 3]);
        let guides = ask(&list).unwrap_or_else(|why| panic!("locally drawn positive control: {why:?}"));
        let landed = read_back(host, &list, &guides);
        for t in &targets {
            t.move_to(&list, READABLE, TARGET);
        }
        list.close();
        host.execute(&[&list]);
        layer.assert_clean();
        assert_converted("locally drawn and all 3 moved", landed, colour_a);
    }
}

/// Even when every slot of the shared conversion descriptor ring (`RING`) is
/// occupied, a deferred prelude whose G-buffer is unavailable at submission
/// clears stale guides to neutral defaults via the guides' immutable
/// `clear_heap` (zero ring slots needed) and marks only its own `HistoryToken`.
#[test]
#[ignore = "requires hardware D3D12 enhanced barriers and LARP_D3D12_DEBUG=1; run in isolation"]
fn neutral_guide_clear_succeeds_when_descriptor_ring_is_exhausted() {
    let alone = Alone::new();
    alone.active();
    let host = crate::host::host().expect("D3D12 host with enhanced barriers");
    static ERROR: AtomicI32 = AtomicI32::new(-1);
    let layer = Callback::listen(host, &ERROR)
        .expect("LARP_D3D12_DEBUG=1 with Windows Graphics Tools installed");
    let targets: [TitleTarget; 3] = std::array::from_fn(|_| TitleTarget::new());
    let colour = [0.5, 0.25, 0.0, 1.0];

    // 1. Populate guides with real non-neutral converted values first so we
    //    prove stale data is actually present before the clear runs.
    let [draws, seed] = std::array::from_fn(|_| title_list(host));
    draw_gbuffer(&draws, &targets, colour, 0, [TARGET; 3]);
    draws.close();
    host.execute(&[&draws]);
    let seed_guides = ask(&seed).unwrap_or_else(|why| panic!("seed: {why:?}"));
    let seeded = read_back(host, &seed, &seed_guides);
    seed.close();
    host.execute(&[&seed]);
    layer.assert_clean();
    assert_converted("seeded non-neutral guides", seeded, colour);
    drop(seed);

    // 2. Prepare a deferred prelude on `dispatch` (holds 1 ring slot), then
    //    exhaust every remaining slot in the 8-slot conversion ring.
    let [unbind, dispatch] = std::array::from_fn(|_| title_list(host));
    let history = HistoryToken::new();
    let other_history = HistoryToken::new();
    let guides = ask_with(&dispatch, &history).unwrap_or_else(|why| panic!("dispatch: {why:?}"));
    let landed = read_back(host, &dispatch, &guides);

    let mut held_slots = Vec::new();
    while let Ok(slot) = convert::acquire_ring_slot_for_test() {
        held_slots.push(slot);
    }
    assert!(
        !held_slots.is_empty(),
        "ring should have held the remaining slots beside dispatch's prelude"
    );
    assert_eq!(
        convert::acquire_ring_slot_for_test().err(),
        Some(Fallback::RingFull),
        "all 8 ring slots must be exhausted"
    );

    // 3. Unbind G-buffer ahead of `dispatch` and submit through production
    //    `host.execute` while the ring is 100% exhausted.
    bind_without_textures(&unbind);
    for list in [&unbind, &dispatch] {
        list.close();
    }
    host.execute(&[&unbind, &dispatch]);
    drop(held_slots);
    layer.assert_clean();
    assert_neutral("clear_only under exhausted ring", &landed, RENDER);
    assert!(history.take_dirty(), "owning feature token must be marked dirty");
    assert!(
        !other_history.take_dirty(),
        "unrelated feature token must stay clean"
    );
}
