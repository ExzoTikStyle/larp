//! `xg_xs.dll`: the console's texture layout library. Titles ask it which
//! swizzle mode a texture should use, how large it is, where each mip and
//! slice lies, and to copy linear data into tiled memory and back. Served
//! from `larp_formats::texture`.
//!
//! The title imports `XGCreateTextureComputer` and
//! `XGSuggestSwizzleMode` and calls these computer methods: Release (0x08),
//! the layout (0x10), copies into (0x40) and out of (0x48) a subresource,
//! and the 64 KiB tiling (0x50). The other slots log and fail.
#![allow(non_snake_case)]
// Title code passes pointers the real library would trust.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::sync::atomic::{AtomicU32, Ordering};

use larp_formats::texture::{Dimension, Error, Layout, Swizzle, Texture, TextureDesc};

use super::xasync::{E_INVALIDARG, E_NOTIMPL};
use super::xgameruntime::{HRESULT, S_OK};
use crate::{HleModule, hle_export};

const E_FAIL: HRESULT = 0x8000_4005_u32 as i32;

/// `D3D12_RESOURCE_DESC`, whose layout field carries `0x100 | swizzle
/// mode` on the console (1 row major, 0 "pick one").
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ResourceDesc {
    pub dimension: u32,
    pub alignment: u64,
    pub width: u64,
    pub height: u32,
    pub depth_or_array: u16,
    pub mips: u16,
    pub format: u32,
    pub samples: u32,
    pub quality: u32,
    pub layout: u32,
    pub flags: u32,
}
const _: () = assert!(size_of::<ResourceDesc>() == 0x38);

const SWIZZLED: u32 = 0x100;
const SWIZZLED_MAX: u32 = 0x11f;
const ROW_MAJOR: u32 = 1;
const LAYOUT_64KB_UNDEFINED_SWIZZLE: u32 = 2;

// `XG12_RESOURCE_MISC_FLAG` (`D3D12_RESOURCE_FLAGS`).
const ALLOW_RENDER_TARGET: u32 = 0x1;
const ALLOW_DEPTH_STENCIL: u32 = 0x2;
const ALLOW_UNORDERED_ACCESS: u32 = 0x4;
const ALLOW_DCC: u32 = 0x40_0000;

// `XG_RESOURCE_DIMENSION`.
const BUFFER: u32 = 1;
const TEXTURE_1D: u32 = 2;
const TEXTURE_2D: u32 = 3;
const TEXTURE_3D: u32 = 4;

// `XG_SUGGEST_SWIZZLE_MODE_FLAGS`.
const OPTIMIZE_FOR_MEMORY_FOOTPRINT: u32 = 2;
const OPTIMIZE_FLAGS_MASK: u32 = 3;

/// Maximum slice-0 mip-0 byte footprint that stays on `4KB_S_X` for 2D UAV
/// textures when optimizing for performance.
const UAV_4KB_MAX_BYTES: u64 = 64 << 10;

/// Selects the Scarlett swizzle mode for `desc` and `flags`
/// (`XG_SUGGEST_SWIZZLE_MODE_FLAGS`), matching `xg_xs.dll`'s `XGSuggestSwizzleMode`.
fn suggested_with_flags(desc: &ResourceDesc, flags: u32) -> Result<Swizzle, HRESULT> {
    if (flags & OPTIMIZE_FLAGS_MASK) == OPTIMIZE_FLAGS_MASK {
        return Err(E_INVALIDARG);
    }
    if !(BUFFER..=TEXTURE_3D).contains(&desc.dimension) {
        return Err(E_INVALIDARG);
    }
    let rt_ds = ALLOW_RENDER_TARGET | ALLOW_DEPTH_STENCIL;
    if (desc.flags & rt_ds) == rt_ds {
        return Err(E_INVALIDARG);
    }

    if desc.flags & ALLOW_DEPTH_STENCIL != 0 {
        return Ok(Swizzle::SW_64KB_Z_X);
    }
    if matches!(desc.dimension, BUFFER | TEXTURE_1D) {
        return Ok(Swizzle::LINEAR);
    }
    if desc.layout == LAYOUT_64KB_UNDEFINED_SWIZZLE {
        return Ok(Swizzle::SW_64KB_D);
    }

    let memory_footprint = (flags & OPTIMIZE_FOR_MEMORY_FOOTPRINT) != 0;
    let dcc = (desc.flags & ALLOW_DCC) != 0;

    if desc.flags & ALLOW_RENDER_TARGET != 0 {
        return Ok(if desc.dimension == TEXTURE_3D || !memory_footprint || dcc {
            Swizzle::SW_64KB_R_X
        } else {
            Swizzle::SW_4KB_S
        });
    }
    if desc.flags & ALLOW_UNORDERED_ACCESS != 0 {
        if dcc {
            return Ok(Swizzle::SW_64KB_R_X);
        }
        if desc.dimension == TEXTURE_3D || memory_footprint {
            return Ok(Swizzle::SW_4KB_S);
        }
        if desc.samples != 1 {
            return Ok(Swizzle::SW_64KB_R_X);
        }
        let small = larp_formats::texture::format(desc.format).is_some_and(|f| {
            // `D32_FLOAT_S8X24_UINT` (`19..=22`) has 64-bit (8-byte) DXGI texel footprint,
            // even though its depth plane stores 4 bytes per element.
            let bpe = if (19..=22).contains(&desc.format) { 8 } else { f.bytes };
            let w = desc.width.div_ceil(u64::from(f.block));
            let h = u64::from(desc.height).div_ceil(u64::from(f.block));
            w.checked_mul(h)
                .and_then(|elems| elems.checked_mul(u64::from(bpe)))
                .is_some_and(|bytes| bytes <= UAV_4KB_MAX_BYTES)
        });
        return Ok(if small {
            Swizzle::SW_4KB_S_X
        } else {
            Swizzle::SW_64KB_R_X
        });
    }
    Ok(Swizzle::SW_4KB_S)
}

/// `(desc, flags, out layout)`; the title passes flags 0 and puts the
/// result in the description's layout field.
pub extern "system" fn XGSuggestSwizzleMode(
    desc: *const ResourceDesc,
    flags: u32,
    out: *mut u32,
) -> HRESULT {
    // SAFETY: the title passes a description and room for the layout
    // (either may be null).
    match unsafe { (desc.as_ref(), out.as_mut()) } {
        (Some(desc), Some(out)) => match suggested_with_flags(desc, flags) {
            Ok(swizzle) => {
                *out = SWIZZLED | swizzle.0;
                S_OK
            }
            Err(hr) => hr,
        },
        _ => E_INVALIDARG,
    }
}

#[repr(C)]
pub struct Computer {
    vtable: &'static Vtable,
    refs: AtomicU32,
    desc: ResourceDesc,
    mips: u32,
    texture: Texture,
}

type This = *mut Computer;

fn computer<'a>(this: This) -> &'a Computer {
    // SAFETY: called from computer methods only.
    unsafe { &*this }
}

pub extern "system" fn XGCreateTextureComputer(
    desc: *const ResourceDesc,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description and room for a pointer.
    let (Some(&desc), false) = (unsafe { desc.as_ref() }, out.is_null()) else {
        return E_INVALIDARG;
    };
    let Some(texture) = texture(&desc) else {
        tracing::warn!(?desc, "texture computer: no layout for the description");
        return E_INVALIDARG;
    };
    tracing::trace!(
        width = desc.width,
        height = desc.height,
        format = desc.format,
        layout = format_args!("{:#x}", desc.layout),
        size = texture.size,
        "texture computer: made"
    );
    let mips = texture.planes[0].layout.mips.len() as u32;
    let computer = Box::new(Computer {
        vtable: &VTABLE,
        refs: AtomicU32::new(1),
        desc,
        mips,
        texture,
    });
    // SAFETY: checked non-null.
    unsafe { out.write(Box::into_raw(computer)) };
    S_OK
}

fn texture(desc: &ResourceDesc) -> Option<Texture> {
    let dimension = match desc.dimension {
        TEXTURE_1D => Dimension::Tex1d,
        TEXTURE_2D => Dimension::Tex2d,
        TEXTURE_3D => Dimension::Tex3d,
        _ => return None,
    };
    let swizzle = match desc.layout {
        0 => suggested_with_flags(desc, 0).ok()?,
        ROW_MAJOR => Swizzle::LINEAR,
        LAYOUT_64KB_UNDEFINED_SWIZZLE => {
            if desc.flags & ALLOW_DEPTH_STENCIL != 0 {
                Swizzle::SW_64KB_Z_X
            } else {
                Swizzle::SW_64KB_D
            }
        }
        l if (SWIZZLED..=SWIZZLED_MAX).contains(&l) => Swizzle(l & 0x1f),
        _ => return None,
    };
    let samples = desc.samples.max(1);
    let height = if dimension == Dimension::Tex1d {
        1
    } else {
        desc.height
    };
    let mips = if dimension == Dimension::Tex2d && samples > 1 {
        1
    } else {
        u32::from(desc.mips)
    };
    let texture = Texture::new(&TextureDesc {
        dimension,
        width: u32::try_from(desc.width).ok()?,
        height,
        depth_or_array: u32::from(desc.depth_or_array),
        mips,
        format: desc.format,
        samples,
        swizzle,
    })
    .ok()?;
    // The layout struct has room for 15 mips.
    (texture.planes[0].layout.mips.len() <= MIPS).then_some(texture)
}

const MIPS: usize = 15;

/// One mip in the layout the title reads (offsets 0x00, 0x08, 0x10 and
/// 0x1c are read by the title; the rest follow the library's
/// older public shape).
#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct MipOut {
    pub size: u64,
    pub offset: u64,
    pub slice_size: u64,
    pub pitch_texels: u32,
    pub pitch_bytes: u32,
    pub alignment: u32,
    /// Width, height in elements, depth or array size.
    pub padded: [u32; 3],
    pub elements: [u32; 2],
    pub texels: [u32; 2],
    pub depth_or_array: u32,
    pub samples: u32,
    pub swizzle: u32,
    pub bank_rotation: [u64; 2],
    pub slice_depth: u32,
    pub in_tail: u32,
    /// Where a tail mip starts in elements: x bits 0-10, y 11-21.
    pub tail_position: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PlaneOut {
    /// 1 data, 7 depth, 8 stencil (metadata planes are not made).
    pub usage: u32,
    pub size: u64,
    pub slice_size: u64,
    pub offset: u64,
    pub alignment: u64,
    pub element_bytes: u32,
    pub standard_mips: u32,
    pub tail_mips: u32,
    pub mips: [MipOut; MIPS],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LayoutOut {
    pub size: u64,
    pub alignment: u64,
    pub mips: u32,
    pub planes: u32,
    pub plane: [PlaneOut; 4],
    pub dimension: u32,
}
const _: () = assert!(size_of::<MipOut>() == 0x70);
const _: () = assert!(size_of::<PlaneOut>() == 0x6c8);
const _: () = assert!(size_of::<LayoutOut>() == 0x1b40);

fn mip_out(desc: &ResourceDesc, l: &Layout, i: usize) -> MipOut {
    let m = &l.mips[i];
    let bpe = u64::from(l.desc.element_bytes);
    let block = l.desc.block;
    let three_d = desc.dimension == TEXTURE_3D;
    let array = u32::from(desc.depth_or_array).max(1);
    let mut out = MipOut {
        pitch_texels: m.pitch * block,
        pitch_bytes: m.pitch * l.desc.element_bytes,
        padded: [m.pitch, m.rows, if three_d { m.depth_pitch } else { array }],
        elements: [m.width, m.height],
        texels: [((desc.width >> i) as u32).max(1), (desc.height >> i).max(1)],
        depth_or_array: if three_d { m.depth } else { array },
        samples: l.desc.samples,
        swizzle: l.desc.swizzle.0,
        slice_depth: l.block[2],
        ..MipOut::default()
    };
    let slice = u64::from(m.pitch) * u64::from(m.rows) * bpe;
    let depth = u64::from(if three_d { m.depth_pitch } else { 1 });
    match m.tail {
        None => {
            out.offset = m.offset;
            out.slice_size = slice * u64::from(l.desc.samples);
            out.size = out.slice_size * depth;
            out.alignment = l.alignment as u32;
        }
        Some(t) => {
            out.in_tail = 1;
            out.alignment = 256;
            out.tail_position = t.x | (t.y << 11);
            if three_d {
                // A 3D tail mip is placed by position, not by offset.
                out.slice_size = l.alignment / u64::from(l.block[2]);
            } else {
                out.offset = u64::from(t.offset);
                out.slice_size = slice;
            }
            out.size = out.slice_size * depth;
        }
    }
    out
}

extern "system" fn add_ref(this: This) -> u32 {
    computer(this).refs.fetch_add(1, Ordering::Relaxed) + 1
}

extern "system" fn release(this: This) -> u32 {
    let left = computer(this).refs.fetch_sub(1, Ordering::AcqRel) - 1;
    if left == 0 {
        // SAFETY: made by `Box::into_raw` in `XGCreateTextureComputer`; the
        // last reference is gone.
        drop(unsafe { Box::from_raw(this) });
    }
    left
}

extern "system" fn layout(this: This, out: *mut LayoutOut) -> HRESULT {
    if out.is_null() {
        return E_INVALIDARG;
    }
    let c = computer(this);
    // SAFETY: the title passes room for the layout; every field is plain
    // data, so zeroes are a valid start.
    let out = unsafe {
        out.write_bytes(0, 1);
        &mut *out
    };
    out.size = c.texture.size;
    out.alignment = c.texture.alignment;
    out.mips = c.mips;
    out.planes = c.texture.planes.len() as u32;
    out.dimension = c.desc.dimension;
    // The library calls a depth plane "depth" only beside stencil or
    // without mips; dual-plane depth+stencil without `ALLOW_DEPTH_STENCIL`
    // reports plane 0 as `LUMA` (5).
    let depth =
        c.desc.flags & ALLOW_DEPTH_STENCIL != 0 && (c.texture.planes.len() > 1 || c.mips == 1);
    for (plane, p) in out.plane.iter_mut().zip(&c.texture.planes) {
        let l = &p.layout;
        plane.usage = match (p.stencil, depth, c.texture.planes.len() > 1) {
            (true, _, _) => 8,
            (false, true, _) => 7,
            (false, false, true) => 5,
            (false, false, false) => 1,
        };
        plane.size = l.size;
        plane.slice_size = l.slice_size;
        plane.offset = p.offset;
        plane.alignment = l.alignment;
        plane.element_bytes = l.desc.element_bytes;
        plane.standard_mips = l.first_tail_mip;
        plane.tail_mips = c.mips - l.first_tail_mip;
        for (i, mip) in plane.mips.iter_mut().take(l.mips.len()).enumerate() {
            *mip = mip_out(&c.desc, l, i);
        }
    }
    S_OK
}

/// The plane, its mip and array slice for a subresource index, and the
/// tiled bytes and the linear bytes the copy touches.
struct CopyArgs<'a> {
    layout: &'a Layout,
    mip: u32,
    slice: u32,
    tiled: usize,
    linear: usize,
}

fn copy_args(
    c: &Computer,
    plane: u32,
    subresource: u32,
    row: u32,
    depth: u32,
) -> Option<CopyArgs<'_>> {
    let p = c.texture.planes.get(plane as usize)?;
    let l = &p.layout;
    let (mip, slice) = (subresource % c.mips, subresource / c.mips);
    let m = l.mips.get(mip as usize)?;
    let bytes = m.width as usize * l.desc.element_bytes as usize;
    let depths = l.subresource_depth(mip) as usize;
    let linear = (depths - 1) * depth as usize + (m.height as usize - 1) * row as usize + bytes;
    Some(CopyArgs {
        layout: l,
        mip,
        slice,
        tiled: (p.offset + l.size) as usize,
        linear,
    })
}

fn result(r: Result<(), Error>) -> HRESULT {
    match r {
        Ok(()) => S_OK,
        Err(Error::Unsupported) => E_NOTIMPL,
        Err(_) => E_INVALIDARG,
    }
}

/// `(tiled base, plane, subresource, linear, row pitch, depth pitch)`.
extern "system" fn copy_into(
    this: This,
    tiled: *mut u8,
    plane: u32,
    subresource: u32,
    linear: *const u8,
    row: u32,
    depth: u32,
) -> HRESULT {
    let c = computer(this);
    let Some(a) = copy_args(c, plane, subresource, row, depth) else {
        return E_INVALIDARG;
    };
    if tiled.is_null() || linear.is_null() {
        return E_INVALIDARG;
    }
    let offset = c.texture.planes[plane as usize].offset as usize;
    // SAFETY: the title's memory holds the whole texture and its rows.
    let (tiled, linear) = unsafe {
        (
            std::slice::from_raw_parts_mut(tiled.add(offset), a.tiled - offset),
            std::slice::from_raw_parts(linear, a.linear),
        )
    };
    let r = a
        .layout
        .tile(tiled, a.mip, a.slice, linear, row as usize, depth as usize);
    if r.is_err() {
        tracing::warn!(?r, desc = ?c.desc, subresource, "texture computer: copy into a texture failed");
    }
    result(r)
}

/// `(linear, plane, subresource, sample, tiled base, row pitch, depth
/// pitch)`.
#[allow(clippy::too_many_arguments)]
extern "system" fn copy_from(
    this: This,
    linear: *mut u8,
    plane: u32,
    subresource: u32,
    _sample: u32,
    tiled: *const u8,
    row: u32,
    depth: u32,
) -> HRESULT {
    let c = computer(this);
    let Some(a) = copy_args(c, plane, subresource, row, depth) else {
        return E_INVALIDARG;
    };
    if tiled.is_null() || linear.is_null() {
        return E_INVALIDARG;
    }
    let offset = c.texture.planes[plane as usize].offset as usize;
    // SAFETY: the title's memory holds the whole texture and its rows.
    let (tiled, linear) = unsafe {
        (
            std::slice::from_raw_parts(tiled.add(offset), a.tiled - offset),
            std::slice::from_raw_parts_mut(linear, a.linear),
        )
    };
    let r = a
        .layout
        .detile(tiled, a.mip, a.slice, linear, row as usize, depth as usize);
    if r.is_err() {
        tracing::warn!(?r, desc = ?c.desc, subresource, "texture computer: copy out of a texture failed");
    }
    result(r)
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct PackedMips {
    pub standard: u8,
    pub packed: u8,
    pub tiles: u32,
    pub start: u32,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct SubresourceTiling {
    pub width: u32,
    pub height: u16,
    pub depth: u16,
    pub start: u32,
}

const TILE: u64 = 64 << 10;

/// `(total tiles, packed mips, tile shape in texels, in: room / out:
/// count, first, subresource tilings)`, in 64 KiB tiles of plane 0, for 2D
/// 64 KiB modes only (others fail, as on the console). The mip tail is the
/// packed part, tile 0 of each slice; tilings list the standard mips of
/// every slice in turn. With a tail the console's library lists two slices
/// at most and zeroes all but the first; so do we (the title reads slice 0
/// only).
extern "system" fn tiling(
    this: This,
    tiles: *mut u32,
    packed: *mut PackedMips,
    shape: *mut [u32; 3],
    count: *mut u32,
    first: u32,
    out: *mut SubresourceTiling,
) -> HRESULT {
    let c = computer(this);
    let l = &c.texture.planes[0].layout;
    if l.alignment != TILE {
        return E_FAIL;
    }
    if l.thick {
        return E_NOTIMPL;
    }
    let standard = l.first_tail_mip;
    let tail = standard < c.mips;
    let tail_tiles = match standard {
        0 => l.slice_size / TILE,
        s if s < c.mips => l.mips[s as usize - 1].offset / TILE,
        _ => 0,
    };
    let block = l.desc.block;
    // SAFETY: each output is null or room for its value; `out` is null or
    // has room for `*count` entries.
    unsafe {
        if let Some(t) = tiles.as_mut() {
            *t = (l.size / TILE) as u32;
        }
        if let Some(p) = packed.as_mut() {
            *p = PackedMips {
                standard: standard as u8,
                packed: (c.mips - standard) as u8,
                tiles: tail_tiles as u32,
                start: 0,
            };
        }
        if let Some(s) = shape.as_mut() {
            *s = [l.block[0] * block, l.block[1] * block, l.block[2]];
        }
        if let Some(n) = count.as_mut() {
            if out.is_null() {
                *n = 0;
            } else {
                let slices = if tail { l.slices.min(2) } else { l.slices };
                let wanted = (standard * slices).saturating_sub(first).min(*n);
                for i in 0..wanted {
                    let (slice, mip) = ((first + i) / standard, (first + i) % standard);
                    let m = &l.mips[mip as usize];
                    let entry = if tail && slice > 0 {
                        SubresourceTiling {
                            width: 0,
                            height: 0,
                            depth: 0,
                            start: 0,
                        }
                    } else {
                        SubresourceTiling {
                            width: m.pitch / l.block[0],
                            height: (m.rows / l.block[1]) as u16,
                            depth: 1,
                            start: ((u64::from(slice) * l.slice_size + m.offset) / TILE) as u32,
                        }
                    };
                    out.add(i as usize).write(entry);
                }
                *n = wanted;
            }
        }
    }
    S_OK
}

/// Slot 0x30 `(plane, mip, x, y, z or slice, sample, bit position)`: an
/// element's byte offset from the texture's start. The title reads
/// texels of a 128x4 `4KB_S` texture on the CPU through it (title+0x5151c90);
/// an error returned as an offset made it read wild memory. 0 if outside.
extern "system" fn element_offset(
    this: This,
    plane: u32,
    mip: u32,
    x: u64,
    y: u32,
    z: u32,
    _sample: u32,
    bit: *mut u32,
) -> u64 {
    if !bit.is_null() {
        // SAFETY: the caller passes room for the bit position or null.
        unsafe { bit.write(0) };
    }
    let Some(p) = computer(this).texture.planes.get(plane as usize) else {
        return 0;
    };
    let x = u32::try_from(x).unwrap_or(u32::MAX);
    match p.layout.offset(mip, x, y, z) {
        Ok(at) => p.offset + at,
        Err(e) => {
            tracing::warn!(?e, mip, x, y, z, "texture computer: texel outside its texture");
            0
        }
    }
}

extern "system" fn resource_size_bytes(this: This) -> u64 {
    computer(this).texture.size
}

extern "system" fn resource_base_alignment_bytes(this: This) -> u64 {
    computer(this).texture.alignment
}

extern "system" fn mip_level_offset_bytes(this: This, plane: u32, mip: u32) -> u64 {
    let c = computer(this);
    let Some(p) = c.texture.planes.get(plane as usize) else {
        return u64::MAX;
    };
    if (mip as usize) >= p.layout.mips.len() {
        return u64::MAX;
    }
    p.offset + mip_out(&c.desc, &p.layout, mip as usize).offset
}

extern "system" fn is_tiled_resource(this: This) -> bool {
    matches!(
        computer(this).desc.layout,
        LAYOUT_64KB_UNDEFINED_SWIZZLE | 0x110..=0x113
    )
}

/// Slots the title does not call: coordinates, view descriptor, swizzle pattern info.
extern "system" fn unused(this: This) -> HRESULT {
    tracing::warn!(desc = ?computer(this).desc, "texture computer: method not implemented");
    E_NOTIMPL
}

#[repr(C)]
struct Vtable([*const (); 14]);
// SAFETY: function addresses only.
unsafe impl Sync for Vtable {}

static VTABLE: Vtable = Vtable([
    add_ref as *const (),                       // 0x00 AddRef
    release as *const (),                       // 0x08 Release
    layout as *const (),                        // 0x10 GetResourceLayout
    resource_size_bytes as *const (),           // 0x18 GetResourceSizeBytes
    resource_base_alignment_bytes as *const (), // 0x20 GetResourceBaseAlignmentBytes
    mip_level_offset_bytes as *const (),        // 0x28 GetMipLevelOffsetBytes
    element_offset as *const (),                // 0x30 GetTexelElementOffsetBytes
    unused as *const (),                        // 0x38 GetTexelCoordinate
    copy_into as *const (),                     // 0x40 CopyIntoSubresource
    copy_from as *const (),                     // 0x48 CopyFromSubresource
    tiling as *const (),                        // 0x50 GetResourceTiling
    unused as *const (),                        // 0x58 GetTextureViewDescriptor
    is_tiled_resource as *const (),             // 0x60 IsTiledResource
    unused as *const (),                        // 0x68 GetSwizzlePatternInfo
]);

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "xg",
        dlls: &["xg_xs.dll"],
        exports: vec![
            hle_export!(XGCreateTextureComputer),
            hle_export!(XGSuggestSwizzleMode),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn desc_base(dimension: u32, width: u64, height: u32, format: u32, flags: u32) -> ResourceDesc {
        ResourceDesc {
            dimension,
            alignment: 0,
            width,
            height,
            depth_or_array: 1,
            mips: 1,
            format,
            samples: 1,
            quality: 0,
            layout: 0,
            flags,
        }
    }

    #[test]
    fn xg_struct_layouts_match_gdk() {
        assert_layout!(ResourceDesc, 0x38, {
            dimension: 0x00,
            alignment: 0x08,
            width: 0x10,
            height: 0x18,
            depth_or_array: 0x1c,
            mips: 0x1e,
            format: 0x20,
            samples: 0x24,
            quality: 0x28,
            layout: 0x2c,
            flags: 0x30,
        });
        assert_layout!(MipOut, 0x70, {
            size: 0x00,
            offset: 0x08,
            slice_size: 0x10,
            pitch_texels: 0x18,
            pitch_bytes: 0x1c,
            alignment: 0x20,
            padded: 0x24,
            elements: 0x30,
            texels: 0x38,
            depth_or_array: 0x40,
            samples: 0x44,
            swizzle: 0x48,
            bank_rotation: 0x50,
            slice_depth: 0x60,
            in_tail: 0x64,
            tail_position: 0x68,
        });
        assert_layout!(PlaneOut, 0x6c8, {
            usage: 0x00,
            size: 0x08,
            slice_size: 0x10,
            offset: 0x18,
            alignment: 0x20,
            element_bytes: 0x28,
            standard_mips: 0x2c,
            tail_mips: 0x30,
            mips: 0x38,
        });
        assert_layout!(LayoutOut, 0x1b40, {
            size: 0x00,
            alignment: 0x08,
            mips: 0x10,
            planes: 0x14,
            plane: 0x18,
            dimension: 0x1b38,
        });
        assert_layout!(PackedMips, 0x0c, {
            standard: 0x00,
            packed: 0x01,
            tiles: 0x04,
            start: 0x08,
        });
        assert_layout!(SubresourceTiling, 0x0c, {
            width: 0x00,
            height: 0x04,
            depth: 0x06,
            start: 0x08,
        });
    }

    #[test]
    fn suggest_swizzle_mode_and_computer_align_with_scarlett_rules() {
        let mut out = 0u32;

        // 1D is always LINEAR unless DSV is requested.
        let d1 = desc_base(TEXTURE_1D, 256, 1, 28, 0);
        assert_eq!(XGSuggestSwizzleMode(&d1, 0, &mut out), S_OK);
        assert_eq!(out, SWIZZLED | Swizzle::LINEAR.0);

        // 2D UAV uses 4KB_S_X up to 64 KiB and 64KB_R_X above.
        let small_uav = desc_base(TEXTURE_2D, 128, 128, 28, ALLOW_UNORDERED_ACCESS);
        assert_eq!(XGSuggestSwizzleMode(&small_uav, 0, &mut out), S_OK);
        assert_eq!(out, SWIZZLED | Swizzle::SW_4KB_S_X.0);

        let large_uav = desc_base(TEXTURE_2D, 129, 128, 28, ALLOW_UNORDERED_ACCESS);
        assert_eq!(XGSuggestSwizzleMode(&large_uav, 0, &mut out), S_OK);
        assert_eq!(out, SWIZZLED | Swizzle::SW_64KB_R_X.0);

        // Memory-footprint hint drops non-DCC 2D RTV/UAV to 4KB_S, preserves DSV 64KB_Z_X.
        let rtv = desc_base(TEXTURE_2D, 256, 256, 28, ALLOW_RENDER_TARGET);
        assert_eq!(XGSuggestSwizzleMode(&rtv, OPTIMIZE_FOR_MEMORY_FOOTPRINT, &mut out), S_OK);
        assert_eq!(out, SWIZZLED | Swizzle::SW_4KB_S.0);

        let dsv = desc_base(TEXTURE_2D, 256, 256, 40, ALLOW_DEPTH_STENCIL);
        assert_eq!(XGSuggestSwizzleMode(&dsv, OPTIMIZE_FOR_MEMORY_FOOTPRINT, &mut out), S_OK);
        assert_eq!(out, SWIZZLED | Swizzle::SW_64KB_Z_X.0);

        // Both optimize flags or RTV|DSV fail with E_INVALIDARG.
        assert_eq!(XGSuggestSwizzleMode(&rtv, 3, &mut out), E_INVALIDARG);
        let rt_ds = desc_base(TEXTURE_2D, 64, 64, 40, ALLOW_RENDER_TARGET | ALLOW_DEPTH_STENCIL);
        assert_eq!(XGSuggestSwizzleMode(&rt_ds, 0, &mut out), E_INVALIDARG);

        // Layout=2 (64KB_UNDEFINED_SWIZZLE) produces 64KB_D and marks IsTiledResource = true.
        let tiled = ResourceDesc {
            layout: LAYOUT_64KB_UNDEFINED_SWIZZLE,
            ..desc_base(TEXTURE_2D, 512, 512, 28, 0)
        };
        assert_eq!(XGSuggestSwizzleMode(&tiled, 0, &mut out), S_OK);
        assert_eq!(out, SWIZZLED | Swizzle::SW_64KB_D.0);
        let mut comp: This = std::ptr::null_mut();
        assert_eq!(XGCreateTextureComputer(&tiled, &mut comp), S_OK);
        assert!(is_tiled_resource(comp));
        assert_eq!(resource_size_bytes(comp), 512 * 512 * 4);
        assert_eq!(resource_base_alignment_bytes(comp), 65_536);
        assert_eq!(release(comp), 0);

        // MSAA with MipLevels = 0 resolves to 1 mip instead of failing.
        let msaa = ResourceDesc {
            mips: 0,
            samples: 4,
            layout: SWIZZLED | Swizzle::SW_64KB_R_X.0,
            ..desc_base(TEXTURE_2D, 256, 256, 28, ALLOW_RENDER_TARGET)
        };
        let mut msaa_comp: This = std::ptr::null_mut();
        assert_eq!(XGCreateTextureComputer(&msaa, &mut msaa_comp), S_OK);
        let mut out_layout = unsafe { std::mem::zeroed::<LayoutOut>() };
        assert_eq!(layout(msaa_comp, &mut out_layout), S_OK);
        assert_eq!(out_layout.mips, 1);
        assert_eq!(out_layout.plane[0].mips[0].samples, 4);
        assert_eq!(release(msaa_comp), 0);

        // Tail mips report resource's own swizzle mode and tail_position, and thin 3D tail mips use offset 0.
        let tex3d = ResourceDesc {
            depth_or_array: 64,
            mips: 0,
            layout: SWIZZLED | Swizzle::SW_64KB_R_X.0,
            ..desc_base(TEXTURE_3D, 64, 64, 28, 0)
        };
        let mut comp3d: This = std::ptr::null_mut();
        assert_eq!(XGCreateTextureComputer(&tex3d, &mut comp3d), S_OK);
        assert_eq!(layout(comp3d, &mut out_layout), S_OK);
        assert_eq!(out_layout.plane[0].standard_mips, 0);
        assert_eq!(out_layout.plane[0].tail_mips, 7);
        assert_eq!(out_layout.plane[0].mips[0].swizzle, Swizzle::SW_64KB_R_X.0);
        assert_eq!(out_layout.plane[0].mips[0].offset, 0);
        assert_eq!(out_layout.plane[0].mips[0].slice_size, 65_536);
        assert_ne!(out_layout.plane[0].mips[0].tail_position, 0);
        assert_eq!(mip_level_offset_bytes(comp3d, 0, 0), 0);
        assert_eq!(mip_level_offset_bytes(comp3d, 0, 99), u64::MAX);
        assert_eq!(release(comp3d), 0);
    }

    #[test]
    fn tiling_handles_null_subresource_buffer_and_prt_layouts_report_tiled() {
        let desc = ResourceDesc {
            mips: 0,
            layout: LAYOUT_64KB_UNDEFINED_SWIZZLE,
            ..desc_base(TEXTURE_2D, 512, 512, 28, 0)
        };
        let mut comp: This = std::ptr::null_mut();
        assert_eq!(XGCreateTextureComputer(&desc, &mut comp), S_OK);

        let mut total_tiles = 0u32;
        let mut packed = PackedMips::default();
        let mut shape = [0u32; 3];
        let mut count = 16u32;
        assert_eq!(
            tiling(
                comp,
                &mut total_tiles,
                &mut packed,
                &mut shape,
                &mut count,
                0,
                std::ptr::null_mut(),
            ),
            S_OK
        );
        assert!(total_tiles > 0);
        assert!(packed.standard > 0);
        assert_eq!(count, 0);
        assert_eq!(release(comp), 0);

        for prt_layout in [0x111u32, 0x112] {
            let prt_desc = ResourceDesc {
                layout: prt_layout,
                ..desc_base(TEXTURE_2D, 512, 512, 28, 0)
            };
            let mut prt_comp: This = std::ptr::null_mut();
            assert_eq!(XGCreateTextureComputer(&prt_desc, &mut prt_comp), S_OK);
            assert!(
                is_tiled_resource(prt_comp),
                "layout {prt_layout:#x} must be tiled"
            );
            assert_eq!(release(prt_comp), 0);
        }

        for non_tiled_layout in [
            SWIZZLED | Swizzle::SW_64KB_S.0,
            SWIZZLED | Swizzle::SW_64KB_D_X.0,
        ] {
            let non_prt = ResourceDesc {
                layout: non_tiled_layout,
                ..desc_base(TEXTURE_2D, 512, 512, 28, 0)
            };
            let mut non_prt_comp: This = std::ptr::null_mut();
            assert_eq!(XGCreateTextureComputer(&non_prt, &mut non_prt_comp), S_OK);
            assert!(
                !is_tiled_resource(non_prt_comp),
                "layout {non_tiled_layout:#x} must not be tiled"
            );
            assert_eq!(release(non_prt_comp), 0);
        }
    }

    #[test]
    fn gdk_xg_xs_dll_oracle_matches_suggest_and_layouts() {
        use std::ffi::c_void;
        use windows_sys::Win32::Foundation::{FreeLibrary, HMODULE};
        use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};

        const GDK_XG_DLL: &str = r"C:\Program Files (x86)\Microsoft GDK\261000\GXDK\bin\Scarlett\xg_xs.dll";
        if !std::path::Path::new(GDK_XG_DLL).exists() {
            eprintln!("skipping GDK oracle test: {GDK_XG_DLL} not found");
            return;
        }

        struct Library(HMODULE);
        impl Drop for Library {
            fn drop(&mut self) {
                if !self.0.is_null() {
                    // SAFETY: loaded via `LoadLibraryW` below.
                    unsafe { FreeLibrary(self.0) };
                }
            }
        }

        let wide: Vec<u16> = GDK_XG_DLL.encode_utf16().chain(Some(0)).collect();
        // SAFETY: loads the local GDK Scarlett `xg_xs.dll` for test-only comparison.
        let lib = Library(unsafe { LoadLibraryW(wide.as_ptr()) });
        if lib.0.is_null() {
            eprintln!("skipping GDK oracle test: LoadLibraryW failed for {GDK_XG_DLL}");
            return;
        }

        type SuggestFn = extern "system" fn(*const ResourceDesc, u32, *mut u32) -> HRESULT;
        type CreateFn = extern "system" fn(*const ResourceDesc, *mut *mut c_void) -> HRESULT;

        // SAFETY: exported C functions in `xg_xs.dll` matching `xg_xs.h`.
        let gdk_suggest: SuggestFn = unsafe {
            let p = GetProcAddress(lib.0, c"XGSuggestSwizzleMode".as_ptr().cast())
                .expect("XGSuggestSwizzleMode export");
            std::mem::transmute(p)
        };
        // SAFETY: exported C function in `xg_xs.dll` matching `xg_xs.h`.
        let gdk_create: CreateFn = unsafe {
            let p = GetProcAddress(lib.0, c"XGCreateTextureComputer".as_ptr().cast())
                .expect("XGCreateTextureComputer export");
            std::mem::transmute(p)
        };

        // 1. Compare XGSuggestSwizzleMode across dimensions, formats, flags, sizes, mips, arrays, samples, layouts.
        let formats = [
            ("RGBA8", 28u32),
            ("RGBA16F", 10),
            ("R32F", 41),
            ("R8", 61),
            ("BC1", 71),
            ("BC2", 74),
            ("BC3", 77),
            ("BC4", 80),
            ("BC5", 83),
            ("BC6H", 95),
            ("BC7", 98),
            ("D32F", 40),
            ("D24S8", 45),
            ("D16", 55),
            ("D32FS8", 20),
        ];
        let suggest_flags = [0u32, 1, 2, 3];
        let misc_sets = [
            0u32,
            ALLOW_RENDER_TARGET,
            ALLOW_DEPTH_STENCIL,
            ALLOW_UNORDERED_ACCESS,
            ALLOW_RENDER_TARGET | ALLOW_UNORDERED_ACCESS,
            ALLOW_RENDER_TARGET | ALLOW_DCC,
            ALLOW_UNORDERED_ACCESS | ALLOW_DCC,
            ALLOW_RENDER_TARGET | ALLOW_DEPTH_STENCIL,
            0x8, // DENY_SHADER_RESOURCE
        ];

        // 1D cases
        for &(_, fmt) in &formats[..4] {
            for &misc in &[0u32, ALLOW_RENDER_TARGET, ALLOW_DEPTH_STENCIL, ALLOW_UNORDERED_ACCESS] {
                for &sflags in &suggest_flags {
                    let d = desc_base(TEXTURE_1D, 256, 1, fmt, misc);
                    let mut got = 0u32;
                    let mut exp = 0u32;
                    assert_eq!(XGSuggestSwizzleMode(&d, sflags, &mut got), gdk_suggest(&d, sflags, &mut exp));
                    if XGSuggestSwizzleMode(&d, sflags, &mut got) == S_OK {
                        assert_eq!(got, exp, "1D mismatch fmt={fmt} misc={misc:#x} sflags={sflags}");
                    }
                }
            }
        }

        // 2D cases across formats, UAV size boundary, arrays, mips, samples, layouts
        for &(fname, fmt) in &formats {
            for &(w, h) in &[(64u64, 64u32), (128, 128), (129, 128), (256, 256), (257, 256), (512, 512)] {
                for &misc in &misc_sets {
                    for &sflags in &suggest_flags {
                        let d = ResourceDesc { mips: 0, ..desc_base(TEXTURE_2D, w, h, fmt, misc) };
                        let mut got = 0u32;
                        let mut exp = 0u32;
                        let ghr = XGSuggestSwizzleMode(&d, sflags, &mut got);
                        let ehr = gdk_suggest(&d, sflags, &mut exp);
                        assert_eq!(ghr, ehr, "2D hr mismatch {fname} {w}x{h} misc={misc:#x} sflags={sflags}");
                        if ghr == S_OK {
                            assert_eq!(got, exp, "2D swizzle mismatch {fname} {w}x{h} misc={misc:#x} sflags={sflags}");
                        }
                    }
                }
            }
        }
        for &arr in &[1u16, 6] {
            for &mips in &[0u16, 1, 4] {
                for &samples in &[0u32, 1, 2, 4, 8] {
                    for &layout_in in &[0u32, ROW_MAJOR, LAYOUT_64KB_UNDEFINED_SWIZZLE, 3, SWIZZLED | 5] {
                        for &misc in &[0u32, ALLOW_RENDER_TARGET, ALLOW_UNORDERED_ACCESS] {
                            let d = ResourceDesc {
                                depth_or_array: arr,
                                mips,
                                samples,
                                layout: layout_in,
                                ..desc_base(TEXTURE_2D, 128, 128, 28, misc)
                            };
                            let mut got = 0u32;
                            let mut exp = 0u32;
                            assert_eq!(XGSuggestSwizzleMode(&d, 0, &mut got), gdk_suggest(&d, 0, &mut exp));
                            assert_eq!(
                                got, exp,
                                "2D arr={arr} mips={mips} samples={samples} layout={layout_in:#x} misc={misc:#x}"
                            );
                        }
                    }
                }
            }
        }

        // 3D cases
        for &(fname, fmt) in &[("RGBA8", 28), ("RGBA16F", 10), ("R32F", 41), ("BC1", 71), ("BC7", 98)] {
            for &(w, h, depth) in &[(16u64, 16u32, 16u16), (64, 64, 64)] {
                for &misc in &[0u32, ALLOW_RENDER_TARGET, ALLOW_UNORDERED_ACCESS, ALLOW_UNORDERED_ACCESS | ALLOW_DCC] {
                    for &sflags in &suggest_flags {
                        let d = ResourceDesc {
                            depth_or_array: depth,
                            mips: 0,
                            ..desc_base(TEXTURE_3D, w, h, fmt, misc)
                        };
                        let mut got = 0u32;
                        let mut exp = 0u32;
                        let ghr = XGSuggestSwizzleMode(&d, sflags, &mut got);
                        let ehr = gdk_suggest(&d, sflags, &mut exp);
                        assert_eq!(ghr, ehr);
                        if ghr == S_OK {
                            assert_eq!(got, exp, "3D mismatch {fname} {w}x{h}x{depth} misc={misc:#x} sflags={sflags}");
                        }
                    }
                }
            }
        }

        // Invalid dimension check
        for &dim in &[0u32, 5] {
            let d = desc_base(dim, 64, 64, 28, 0);
            let mut got = 0u32;
            let mut exp = 0u32;
            assert_eq!(XGSuggestSwizzleMode(&d, 0, &mut got), gdk_suggest(&d, 0, &mut exp));
        }

        // 2. Compare XGCreateTextureComputer desc conversion & layouts (without metadata planes).
        const DENY_CC: u32 = 0x30_0000;
        const DENY_HTILE: u32 = 0x8000_0000;
        let layout_cases = [
            ResourceDesc { mips: 4, ..desc_base(TEXTURE_1D, 256, 1, 28, 0) },
            desc_base(TEXTURE_1D, 128, 0, 41, 0),
            ResourceDesc { mips: 0, ..desc_base(TEXTURE_2D, 1024, 1024, 98, 0) }, // BC7 full mip chain
            ResourceDesc { depth_or_array: 2, mips: 4, ..desc_base(TEXTURE_2D, 512, 512, 28, ALLOW_RENDER_TARGET | DENY_CC) },
            ResourceDesc { mips: 0, ..desc_base(TEXTURE_2D, 128, 128, 28, ALLOW_UNORDERED_ACCESS) },
            ResourceDesc { mips: 0, samples: 4, ..desc_base(TEXTURE_2D, 256, 256, 28, ALLOW_RENDER_TARGET | DENY_CC) }, // MSAA mips=0
            ResourceDesc { mips: 4, ..desc_base(TEXTURE_2D, 512, 512, 45, ALLOW_DEPTH_STENCIL | DENY_HTILE) }, // D24S8
            desc_base(TEXTURE_2D, 512, 512, 40, ALLOW_DEPTH_STENCIL | DENY_HTILE), // D32F single mip
            ResourceDesc { mips: 4, ..desc_base(TEXTURE_2D, 512, 512, 55, ALLOW_DEPTH_STENCIL | DENY_HTILE) }, // D16 multi mip
            ResourceDesc { layout: LAYOUT_64KB_UNDEFINED_SWIZZLE, ..desc_base(TEXTURE_2D, 512, 512, 28, 0) },
            ResourceDesc { layout: ROW_MAJOR, ..desc_base(TEXTURE_2D, 64, 64, 28, 0) },
            // Thin 3D (`SW_64KB_R_X`); thick 3D mip chains (`SW_4KB_S` / `SW_64KB_S`) are
            // intentionally packed mip-major on host by `larp_formats` (#1436).
            ResourceDesc { depth_or_array: 64, mips: 0, ..desc_base(TEXTURE_3D, 64, 64, 28, ALLOW_RENDER_TARGET | DENY_CC) },
            ResourceDesc { depth_or_array: 2, mips: 0, layout: LAYOUT_64KB_UNDEFINED_SWIZZLE, ..desc_base(TEXTURE_2D, 1024, 1024, 98, 0) }, // BC7 tiled array
            ResourceDesc {
                layout: 0x111,
                ..desc_base(TEXTURE_2D, 512, 512, 28, 0)
            }, // PRT 64KB_S_T
            ResourceDesc {
                layout: 0x112,
                ..desc_base(TEXTURE_2D, 512, 512, 28, 0)
            }, // PRT 64KB_D_T
        ];

        for (idx, d) in layout_cases.iter().enumerate() {
            let mut ours_ptr: This = std::ptr::null_mut();
            let mut gdk_ptr: *mut c_void = std::ptr::null_mut();
            assert_eq!(XGCreateTextureComputer(d, &mut ours_ptr), S_OK, "case {idx}");
            assert_eq!(gdk_create(d, &mut gdk_ptr), S_OK, "gdk case {idx}");

            // SAFETY: COM vtable layout on `XGTextureAddressComputer` from `xg_xs.h`.
            unsafe {
                let vt = *gdk_ptr.cast::<*const *const ()>();
                let gdk_release: extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(*vt.add(1));
                let gdk_layout: extern "system" fn(*mut c_void, *mut LayoutOut) -> HRESULT =
                    std::mem::transmute(*vt.add(2));
                let gdk_size: extern "system" fn(*mut c_void) -> u64 = std::mem::transmute(*vt.add(3));
                let gdk_align: extern "system" fn(*mut c_void) -> u64 = std::mem::transmute(*vt.add(4));
                let gdk_mip_off: extern "system" fn(*mut c_void, u32, u32) -> u64 =
                    std::mem::transmute(*vt.add(5));
                let gdk_tiled: extern "system" fn(*mut c_void) -> bool = std::mem::transmute(*vt.add(12));

                let mut ours = std::mem::zeroed::<LayoutOut>();
                let mut gdk = std::mem::zeroed::<LayoutOut>();
                assert_eq!(layout(ours_ptr, &mut ours), S_OK);
                assert_eq!(gdk_layout(gdk_ptr, &mut gdk), S_OK);

                assert_eq!(resource_size_bytes(ours_ptr), gdk_size(gdk_ptr), "case {idx} size fn");
                assert_eq!(resource_base_alignment_bytes(ours_ptr), gdk_align(gdk_ptr), "case {idx} align fn");
                assert_eq!(is_tiled_resource(ours_ptr), gdk_tiled(gdk_ptr), "case {idx} tiled fn");
                assert_eq!(ours.size, gdk.size, "case {idx} size");
                assert_eq!(ours.alignment, gdk.alignment, "case {idx} alignment");
                assert_eq!(ours.mips, gdk.mips, "case {idx} mips");
                assert_eq!(ours.planes, gdk.planes, "case {idx} planes");
                assert_eq!(ours.dimension, gdk.dimension, "case {idx} dim");

                for p in 0..ours.planes as usize {
                    let op = &ours.plane[p];
                    let gp = &gdk.plane[p];
                    assert_eq!(op.usage, gp.usage, "case {idx} plane {p} usage");
                    assert_eq!(op.size, gp.size, "case {idx} plane {p} size");
                    assert_eq!(op.slice_size, gp.slice_size, "case {idx} plane {p} slice_size");
                    assert_eq!(op.offset, gp.offset, "case {idx} plane {p} offset");
                    assert_eq!(op.alignment, gp.alignment, "case {idx} plane {p} alignment");
                    assert_eq!(op.element_bytes, gp.element_bytes, "case {idx} plane {p} bpe");
                    assert_eq!(op.standard_mips, gp.standard_mips, "case {idx} plane {p} std_mips");
                    assert_eq!(op.tail_mips, gp.tail_mips, "case {idx} plane {p} tail_mips");
                    for m in 0..ours.mips as usize {
                        let om = &op.mips[m];
                        let gm = &gp.mips[m];
                        assert_eq!(om.size, gm.size, "case {idx} p{p}m{m} size");
                        assert_eq!(om.offset, gm.offset, "case {idx} p{p}m{m} offset");
                        assert_eq!(om.slice_size, gm.slice_size, "case {idx} p{p}m{m} slice_size");
                        assert_eq!(om.pitch_texels, gm.pitch_texels, "case {idx} p{p}m{m} pitch_texels");
                        assert_eq!(om.pitch_bytes, gm.pitch_bytes, "case {idx} p{p}m{m} pitch_bytes");
                        assert_eq!(om.alignment, gm.alignment, "case {idx} p{p}m{m} alignment");
                        assert_eq!(om.padded, gm.padded, "case {idx} p{p}m{m} padded");
                        assert_eq!(om.elements, gm.elements, "case {idx} p{p}m{m} elements");
                        assert_eq!(om.texels, gm.texels, "case {idx} p{p}m{m} texels");
                        assert_eq!(om.depth_or_array, gm.depth_or_array, "case {idx} p{p}m{m} depth_or_array");
                        assert_eq!(om.samples, gm.samples, "case {idx} p{p}m{m} samples");
                        assert_eq!(om.swizzle, gm.swizzle, "case {idx} p{p}m{m} swizzle");
                        assert_eq!(om.slice_depth, gm.slice_depth, "case {idx} p{p}m{m} slice_depth");
                        assert_eq!(om.in_tail, gm.in_tail, "case {idx} p{p}m{m} in_tail");
                        assert_eq!(om.tail_position, gm.tail_position, "case {idx} p{p}m{m} tail_pos");
                        assert_eq!(
                            mip_level_offset_bytes(ours_ptr, p as u32, m as u32),
                            gdk_mip_off(gdk_ptr, p as u32, m as u32),
                            "case {idx} p{p}m{m} GetMipLevelOffsetBytes"
                        );
                    }
                }
                gdk_release(gdk_ptr);
                release(ours_ptr);
            }
        }

        // Compare GetTexelElementOffsetBytes & GetResourceTiling on addressable non-XOR layouts.
        let offset_cases = [
            ResourceDesc { mips: 0, layout: SWIZZLED | Swizzle::SW_4KB_S.0, ..desc_base(TEXTURE_2D, 256, 256, 98, 0) },
            ResourceDesc { depth_or_array: 2, mips: 0, layout: LAYOUT_64KB_UNDEFINED_SWIZZLE, ..desc_base(TEXTURE_2D, 512, 512, 28, 0) },
            ResourceDesc {
                depth_or_array: 64,
                mips: 1,
                layout: SWIZZLED | Swizzle::SW_4KB_S.0,
                ..desc_base(TEXTURE_3D, 64, 64, 28, 0)
            },
        ];
        for (idx, d) in offset_cases.iter().enumerate() {
            let mut ours_ptr: This = std::ptr::null_mut();
            let mut gdk_ptr: *mut c_void = std::ptr::null_mut();
            assert_eq!(XGCreateTextureComputer(d, &mut ours_ptr), S_OK);
            assert_eq!(gdk_create(d, &mut gdk_ptr), S_OK);
            unsafe {
                let vt = *gdk_ptr.cast::<*const *const ()>();
                let gdk_release: extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(*vt.add(1));
                let gdk_elem_off: extern "system" fn(
                    *mut c_void, u32, u32, u64, u32, u32, u32, *mut u32,
                ) -> u64 = std::mem::transmute(*vt.add(6));
                let gdk_tiling: extern "system" fn(
                    *mut c_void, *mut u32, *mut PackedMips, *mut [u32; 3], *mut u32, u32, *mut SubresourceTiling,
                ) -> HRESULT = std::mem::transmute(*vt.add(10));

                let coords: &[(u32, u64, u32, u32)] = if d.mips == 1 {
                    &[(0, 0, 0, 0), (0, 17, 23, 0), (0, 17, 23, 19)]
                } else {
                    &[(0, 0, 0, 0), (0, 17, 23, 0), (3, 3, 5, 0)]
                };
                for &(mip, x, y, z) in coords {
                    let mut obit = 1u32;
                    let mut gbit = 1u32;
                    let oo = element_offset(ours_ptr, 0, mip, x, y, z, 0, &mut obit);
                    let go = gdk_elem_off(gdk_ptr, 0, mip, x, y, z, 0, &mut gbit);
                    assert_eq!(oo, go, "offset case {idx} mip={mip} ({x},{y},{z})");
                    assert_eq!(obit, gbit);
                }

                let (mut otiles, mut gtiles) = (0u32, 0u32);
                let (mut opacked, mut gpacked) = (
                    PackedMips { standard: 0, packed: 0, tiles: 0, start: 0 },
                    PackedMips { standard: 0, packed: 0, tiles: 0, start: 0 },
                );
                let (mut oshape, mut gshape) = ([0u32; 3], [0u32; 3]);
                let (mut ocnt, mut gcnt) = (16u32, 16u32);
                let mut osubs = [SubresourceTiling { width: 0, height: 0, depth: 0, start: 0 }; 16];
                let mut gsub_init = [SubresourceTiling { width: 0, height: 0, depth: 0, start: 0 }; 16];
                let ohr = tiling(ours_ptr, &mut otiles, &mut opacked, &mut oshape, &mut ocnt, 0, osubs.as_mut_ptr());
                let ghr = gdk_tiling(gdk_ptr, &mut gtiles, &mut gpacked, &mut gshape, &mut gcnt, 0, gsub_init.as_mut_ptr());
                assert_eq!(ohr, ghr, "tiling hr case {idx}");
                if ohr == S_OK {
                    assert_eq!(otiles, gtiles);
                    assert_eq!(
                        (opacked.standard, opacked.packed, opacked.tiles, opacked.start),
                        (gpacked.standard, gpacked.packed, gpacked.tiles, gpacked.start)
                    );
                    assert_eq!(oshape, gshape);
                    assert_eq!(ocnt, gcnt);
                    for i in 0..ocnt as usize {
                        assert_eq!(
                            (osubs[i].width, osubs[i].height, osubs[i].depth, osubs[i].start),
                            (gsub_init[i].width, gsub_init[i].height, gsub_init[i].depth, gsub_init[i].start),
                            "tiling sub[{i}] case {idx}"
                        );
                    }
                    let (mut ocnt_null, mut gcnt_null) = (16u32, 16u32);
                    assert_eq!(
                        tiling(
                            ours_ptr,
                            &mut otiles,
                            &mut opacked,
                            &mut oshape,
                            &mut ocnt_null,
                            0,
                            std::ptr::null_mut()
                        ),
                        gdk_tiling(
                            gdk_ptr,
                            &mut gtiles,
                            &mut gpacked,
                            &mut gshape,
                            &mut gcnt_null,
                            0,
                            std::ptr::null_mut()
                        ),
                        "tiling null out hr case {idx}"
                    );
                    assert_eq!(ocnt_null, gcnt_null, "tiling null out count case {idx}");
                }
                gdk_release(gdk_ptr);
                release(ours_ptr);
            }
        }

        // Invalid layout=3 (`64KB_STANDARD_SWIZZLE`) & dimension=1 (`BUFFER`) fail in both.
        for bad in [
            ResourceDesc { layout: 3, ..desc_base(TEXTURE_2D, 512, 512, 28, 0) },
            ResourceDesc { layout: ROW_MAJOR, ..desc_base(BUFFER, 64, 1, 0, 0) },
        ] {
            let mut ours_ptr: This = std::ptr::null_mut();
            let mut gdk_ptr: *mut c_void = std::ptr::null_mut();
            assert_eq!(XGCreateTextureComputer(&bad, &mut ours_ptr), E_INVALIDARG);
            assert_eq!(gdk_create(&bad, &mut gdk_ptr), E_INVALIDARG);
        }
    }
}
