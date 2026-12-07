use super::*;

/// The BC7 dictionary as the console's decoder reads it: the word after
/// the widths is pixel 0's index (the widths again in all entries but the
/// first), so set 1 holds only the spilled 32nd word. The old reading
/// (`LARP_BCPACK_OLD_BC7=1`) is the same words one pixel earlier.
#[test]
fn bc7_dictionary_indices_line_up() {
    let (new, old) = (
        Tables::parse_with(BUILTIN, false).unwrap(),
        Tables::parse_with(BUILTIN, true).unwrap(),
    );
    for (k, (ix, was)) in new.bc7_fast.iter().zip(&old.bc7_fast).enumerate() {
        assert_eq!(ix.ctrl, was.ctrl, "entry {k}");
        assert_eq!(ix.rows, was.rows, "entry {k}");
        assert_eq!(ix.bits, was.bits, "entry {k}");
        assert_eq!(ix.bits[1], 0, "entry {k}: unexpected secondary index set");
        assert_eq!(ix.ix[1], [0; 16], "entry {k}");
        assert_eq!(was.ix[1], [0; 16], "entry {k}");
        let b0 = ix.bits[0];
        if b0 == 0 {
            assert_eq!(ix.ix[0], [0; 16], "entry {k}");
            assert_eq!(was.ix[0], [0; 16], "entry {k}");
        } else {
            if k > 0 {
                let shifted_width = b0.wrapping_shl(8 - u32::from(b0));
                assert_eq!(ix.ix[0][0], shifted_width, "entry {k}");
            }
            assert_eq!(ix.ix[0][1..], was.ix[0][..15], "entry {k}");
        }
    }
}

#[test]
fn bc7_dictionary_backed_decode_compares_old_and_new_reading() {
    let (new, old) = (
        Tables::parse_with(BUILTIN, false).unwrap(),
        Tables::parse_with(BUILTIN, true).unwrap(),
    );
    let dict_k = new
        .bc7_fast
        .iter()
        .zip(&old.bc7_fast)
        .position(|(n, o)| {
            n.bits[0] >= 2 && (1..16).any(|p| (n.ix[0][p] & 0xf0) != (o.ix[0][p] & 0xf0))
        })
        .expect("at least one BC7 dictionary entry must differ across old_bc7");
    let ctrl_idx = new
        .ctrl7
        .iter()
        .position(|&c| c != 0 && (c & 7) == 6)
        .expect("mode 6 must exist in ctrl7");

    let r = (dict_k + 1) as u8;
    let unspread = |v: u8| (v & 1) | ((v >> 1) & 2) | ((v >> 2) & 4) | ((v >> 3) & 8);
    let mut rec = [0u8; 32];
    rec[2] = unspread(r);
    rec[3] = unspread(r >> 1);
    assert_eq!(references(&rec, true), (usize::from(r), usize::from(r)));
    rec[30] = (ctrl_idx & 31) as u8;
    rec[31] = ((ctrl_idx >> 5) & 15) as u8;

    let packed = encode_records_stream(&new, 7, &rec, false);
    let mut out_new = [0u8; 16];
    let mut out_old = [0u8; 16];
    decode(7, &packed, &mut out_new, &new).unwrap();
    decode(7, &packed, &mut out_old, &old).unwrap();
    assert_ne!(out_new, out_old);
    assert_eq!(out_new.as_slice(), decode_records_reference(&new, 7, &rec));
    assert_eq!(out_old.as_slice(), decode_records_reference(&old, 7, &rec));

    #[cfg(target_os = "windows")]
    if let Some(dll) = gdk::BcPackDll::load() {
        let oracle = dll.decompress(7, &packed, 16).unwrap();
        assert_eq!(out_new.as_slice(), oracle.as_slice());
        assert_ne!(out_old.as_slice(), oracle.as_slice());
    }
}

#[test]
fn decode_repeats_cleanly_across_formats_and_errors() {
    let tables = Tables::parse_with(BUILTIN, false).unwrap();
    let zero_src = [0u8; 4096];
    let mut dst = vec![0u8; 200 * 16];
    // Short/corrupt streams across formats must fail cleanly without poisoning subsequent calls.
    assert!(decode(7, &zero_src, &mut dst[..16 * 16], &tables).is_err());
    assert!(decode(1, &zero_src, &mut dst[..8 * 8], &tables).is_err());
    assert!(decode(2, &zero_src, &mut dst[..16], &tables).is_err());

    for (bc, blocks) in [
        (7u8, 160usize),
        (1, 16),
        (6, 129),
        (4, 200),
        (3, 64),
        (5, 128),
    ] {
        let (_, _, block_bytes) = format_params(bc);
        let rec = synth_records(&tables, bc, blocks, 0x7700_0000 + u64::from(bc));
        let exp = decode_records_reference(&tables, bc, &rec);
        let packed = encode_records_stream(&tables, bc, &rec, false);
        assert!(
            decode(
                bc,
                &packed[..packed.len() / 2],
                &mut dst[..blocks * block_bytes],
                &tables,
            )
            .is_err()
        );
        dst[..blocks * block_bytes].fill(0xa5);
        decode(bc, &packed, &mut dst[..blocks * block_bytes], &tables).unwrap();
        assert_eq!(
            &dst[..blocks * block_bytes],
            exp.as_slice(),
            "BC{bc} blocks={blocks}"
        );
    }
}

#[cfg(target_os = "windows")]
mod gdk {
    use std::ffi::c_void;
    use std::os::windows::ffi::OsStrExt;
    use std::path::PathBuf;

    type CompressFn = unsafe extern "C" fn(
        bc_index: usize,
        packed_size: *mut usize,
        output_buffer: *mut c_void,
        output_buffer_size: usize,
        input_buffer: *const c_void,
        input_buffer_size: usize,
    ) -> i32;

    type DecompressFn = unsafe extern "C" fn(
        bc_index: usize,
        output_buffer: *mut c_void,
        output_buffer_size: usize,
        packed_stream: *const c_void,
        packed_size: usize,
    ) -> i32;

    unsafe extern "system" {
        fn LoadLibraryW(name: *const u16) -> *mut c_void;
        fn GetProcAddress(module: *mut c_void, name: *const u8) -> *const c_void;
        fn FreeLibrary(module: *mut c_void) -> i32;
    }

    pub struct BcPackDll {
        module: *mut c_void,
        compress_fn: CompressFn,
        decompress_fn: DecompressFn,
    }

    fn dll_path() -> Option<PathBuf> {
        if let Some(gxdk) = std::env::var_os("GXDKLatest") {
            let base = PathBuf::from(gxdk);
            for rel in [r"bin\Scarlett\BCPack.dll", r"GXDK\bin\Scarlett\BCPack.dll"] {
                let candidate = base.join(rel);
                if candidate.is_file() {
                    return Some(candidate);
                }
            }
        }
        let fallback = PathBuf::from(
            r"C:\Program Files (x86)\Microsoft GDK\261000\GXDK\bin\Scarlett\BCPack.dll",
        );
        fallback.is_file().then_some(fallback)
    }

    impl BcPackDll {
        pub fn load() -> Option<Self> {
            let path = dll_path()?;
            let wide: Vec<u16> = path
                .as_os_str()
                .encode_wide()
                .chain(std::iter::once(0))
                .collect();
            // SAFETY: `wide` is a NUL-terminated UTF-16 path string.
            let module = unsafe { LoadLibraryW(wide.as_ptr()) };
            if module.is_null() {
                return None;
            }
            // SAFETY: `module` is a valid HMODULE returned by `LoadLibraryW`.
            let c_ptr = unsafe { GetProcAddress(module, c"BCPackCompress".as_ptr().cast()) };
            let d_ptr = unsafe { GetProcAddress(module, c"BCPackDecompress".as_ptr().cast()) };
            if c_ptr.is_null() || d_ptr.is_null() {
                // SAFETY: `module` is valid and non-null.
                unsafe { FreeLibrary(module) };
                return None;
            }
            // SAFETY: Export signatures match `BCPack.h` (`__cdecl` on x86_64).
            let (compress_fn, decompress_fn) = unsafe {
                (
                    std::mem::transmute::<*const c_void, CompressFn>(c_ptr),
                    std::mem::transmute::<*const c_void, DecompressFn>(d_ptr),
                )
            };
            Some(Self {
                module,
                compress_fn,
                decompress_fn,
            })
        }

        pub fn compress(&self, bc: u8, input: &[u8]) -> Result<Vec<u8>, i32> {
            let cap = input.len() * 4 + 65_536;
            let mut out = vec![0u8; cap];
            let mut packed = 0usize;
            // SAFETY: Pointers and byte lengths describe `out` and `input`.
            let hr = unsafe {
                (self.compress_fn)(
                    usize::from(bc),
                    &mut packed,
                    out.as_mut_ptr().cast(),
                    out.len(),
                    input.as_ptr().cast(),
                    input.len(),
                )
            };
            if hr < 0 {
                return Err(hr);
            }
            out.truncate(packed);
            Ok(out)
        }

        pub fn decompress(&self, bc: u8, packed: &[u8], out_len: usize) -> Result<Vec<u8>, i32> {
            let mut out = vec![0u8; out_len];
            // SAFETY: Pointers and byte lengths describe `out` and `packed`.
            let hr = unsafe {
                (self.decompress_fn)(
                    usize::from(bc),
                    out.as_mut_ptr().cast(),
                    out.len(),
                    packed.as_ptr().cast(),
                    packed.len(),
                )
            };
            if hr < 0 {
                return Err(hr);
            }
            Ok(out)
        }
    }

    impl Drop for BcPackDll {
        fn drop(&mut self) {
            // SAFETY: `self.module` was returned by `LoadLibraryW`.
            unsafe { FreeLibrary(self.module) };
        }
    }
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn byte(&mut self) -> u8 {
        (self.next() >> 24) as u8
    }
}

fn synth_bc_texture(bc: u8, blocks: usize, seed: u64) -> Vec<u8> {
    let block_size = match bc {
        1 | 4 => 8,
        3 | 5 | 6 | 7 => 16,
        _ => unreachable!(),
    };
    const BC6_MODES: [u8; 14] = [0, 1, 2, 6, 10, 14, 18, 22, 26, 30, 3, 7, 11, 15];
    let mut rng = Rng(seed);
    let mut data = Vec::with_capacity(blocks * block_size);
    for i in 0..blocks {
        let mut blk = [0u8; 16];
        if i == 0 || i.is_multiple_of(16) {
            for b in &mut blk[..block_size] {
                *b = rng.byte();
            }
        } else {
            let lookback = 1 + (rng.next() as usize % i.min(32));
            let start = (i - lookback) * block_size;
            blk[..block_size].copy_from_slice(&data[start..start + block_size]);
            if (rng.next() & 3) == 0 {
                let pos = rng.next() as usize % block_size;
                blk[pos] ^= 1 + (rng.byte() & 7);
            }
        }
        if bc == 7 {
            let mode = i % 8;
            let mask = u8::MAX >> (7 - mode);
            blk[0] = (blk[0] & !mask) | (1u8 << mode);
        } else if bc == 6 {
            let code = BC6_MODES[i % BC6_MODES.len()];
            if code < 2 {
                blk[0] = (blk[0] & !3) | code;
            } else {
                blk[0] = (blk[0] & !31) | code;
            }
        }
        data.extend_from_slice(&blk[..block_size]);
    }
    data
}

#[test]
fn gdk_bcpack_dll_oracle_matches_byte_for_byte() {
    #[cfg(not(target_os = "windows"))]
    {
        eprintln!("skipping GDK BCPack.dll oracle test on non-Windows");
        return;
    }
    #[cfg(target_os = "windows")]
    {
        let Some(dll) = gdk::BcPackDll::load() else {
            eprintln!("skipping GDK BCPack.dll oracle test (GXDKLatest / GDK 261000 absent)");
            return;
        };
        let tables = Tables::builtin().unwrap();
        for (bc, block_size) in [(1u8, 8usize), (3, 16), (4, 8), (5, 16), (6, 16), (7, 16)] {
            for &(blocks, seed) in &[
                (1usize, 0x0101_0202_0303_0404u64),
                (64, 0x1111_2222_3333_4444),
                (127, 0x1270_2222_3333_4444),
                (128, 0x1280_3333_4444_5555),
                (129, 0x1290_4444_5555_6666),
                (255, 0x2222_3333_4444_5555),
                (256, 0x3333_4444_5555_6666),
                (257, 0x4444_5555_6666_7777),
                (1024, 0x5555_6666_7777_8888),
                (4096, 0x6666_7777_8888_9999),
            ] {
                let raw = synth_bc_texture(bc, blocks, seed);
                match dll.compress(bc, &raw) {
                    Ok(packed) => {
                        let oracle = dll.decompress(bc, &packed, raw.len()).unwrap_or_else(|hr| {
                            panic!("BCPackDecompress failed BC{bc} blocks={blocks}: {hr:#x}")
                        });
                        assert_eq!(
                            oracle, raw,
                            "BCPack.dll round-trip mismatch BC{bc} blocks={blocks}"
                        );

                        let mut got = vec![0u8; blocks * block_size];
                        decode(bc, &packed, &mut got, &tables).unwrap_or_else(|e| {
                            panic!("decode failed BC{bc} blocks={blocks}: {e}")
                        });
                        assert_eq!(got, oracle, "oracle mismatch BC{bc} blocks={blocks}");
                    }
                    Err(hr) if blocks == 1 && hr == 0x8000_4005u32 as i32 => {
                        // `BCPackCompress` returns `E_FAIL` (0x80004005) when the packed stream
                        // cannot shrink below `inputBufferSize`, which is always true for a single
                        // 8- or 16-byte block. Compress a 64-block stream sharing the same seed
                        // (identical block 0), verify `BCPackDecompress` on the full stream, and
                        // verify `decode` with `blocks = 1` matches block 0 of the oracle.
                        let raw64 = synth_bc_texture(bc, 64, seed);
                        assert_eq!(&raw64[..block_size], raw.as_slice());
                        let packed64 = dll.compress(bc, &raw64).unwrap_or_else(|chr| {
                            panic!("BCPackCompress fallback failed BC{bc}: {chr:#x}")
                        });
                        let oracle64 =
                            dll.decompress(bc, &packed64, raw64.len())
                                .unwrap_or_else(|dhr| {
                                    panic!("BCPackDecompress fallback failed BC{bc}: {dhr:#x}")
                                });
                        assert_eq!(oracle64, raw64);

                        let mut got = vec![0u8; block_size];
                        decode(bc, &packed64, &mut got, &tables)
                            .unwrap_or_else(|e| panic!("decode failed BC{bc} blocks=1: {e}"));
                        assert_eq!(
                            got,
                            &oracle64[..block_size],
                            "oracle mismatch BC{bc} blocks=1"
                        );
                    }
                    Err(hr) => panic!("BCPackCompress failed BC{bc} blocks={blocks}: {hr:#x}"),
                }
            }
        }
        println!("GDK BCPack.dll oracle verified 6 BC formats across 10 block counts");
    }
}

fn format_params(bc: u8) -> (&'static [u8], usize, usize) {
    match bc {
        1 => (&[7, 7, 4, 5, 4, 4, 5, 4, 7, 7, 7, 7], 1, 8),
        3 => (&[3, 3, 7, 5, 5, 5, 5, 4, 5, 4, 7, 7], 2, 16),
        4 => (&[7, 7, 7, 7, 5, 5, 5, 5, 5, 5, 5, 5], 1, 8),
        5 => (&[3, 3, 7, 7, 5, 5, 5, 5, 5, 5, 5, 5], 2, 16),
        6 => (&[3, 3, 7, 7, 7, 4, 4, 4, 5, 5, 5, 7, 7, 7, 7, 4], 2, 16),
        _ => (&[3, 3, 7, 7, 7, 7, 7, 6, 6, 4, 5, 7, 7, 7, 7, 4], 2, 16),
    }
}

fn find_bucket(model: &Model, sym: u8) -> Option<&Bucket> {
    let b = if sym == 0 {
        0
    } else {
        (8 - sym.leading_zeros()) as usize
    };
    if b >= BUCKETS {
        return None;
    }
    let buck = &model.buckets[b];
    (buck.freq > 0).then_some(buck)
}

#[derive(Clone, Copy)]
struct FragSpec<'a> {
    sub: u8,
    shape: u8,
    reset: bool,
    syms: &'a [u8],
}

fn encode_frag_rev(
    model: &Model,
    syms: &[u8],
    final_x: u32,
    pop_tail_bytes: usize,
    park_pad_byte: bool,
) -> (Vec<u8>, u32) {
    assert!(!syms.is_empty());
    let mut x = final_x;
    let mut rev = Vec::with_capacity(syms.len() + 8);
    if park_pad_byte {
        rev.push(0);
    }
    for &sym in syms.iter().rev() {
        let buck = find_bucket(model, sym).expect("symbol must be representable in model");
        let f = u32::from(buck.freq);
        let max_x = f << 16;
        while x >= max_x {
            rev.push((x & 0xff) as u8);
            x >>= 8;
        }
        assert!(
            x >= (f << 8),
            "rANS state underflow for sym={sym} f={f} x={x}"
        );
        let q_hi = x / f;
        let rem = x % f;
        let q_sym = u32::from(sym) - u32::from(buck.sym_base);
        let slot = u32::from(buck.start) + q_sym * f + rem;
        x = (q_hi << 16) + slot;
        assert!(x > LOW);
        let (dec_sym, dec_next) = decode_sym_from_bucket(buck, x, slot);
        if dec_sym != sym || dec_next != q_hi * f + rem {
            panic!("sym mismatch");
        }
    }
    for _ in 0..pop_tail_bytes {
        rev.push((x & 0xff) as u8);
        x >>= 8;
    }
    rev.reverse();
    (rev, x)
}

fn encode_lane_stream(tables: &Tables, width: u8, frags: &[FragSpec<'_>]) -> Vec<u8> {
    let mut built: Vec<Vec<u8>> = Vec::with_capacity(frags.len());
    // Encode backwards so fragment `k` picks `final_x = nx` whenever `k + 1` leaves
    // `nx` (< LOW) compatible with `k`'s last symbol frequency (`nx >= (last_f << 8)`).
    let mut next_x0_for_keep: Option<u32> = None;
    for (idx, frag) in frags.iter().enumerate().rev() {
        let group = width - frag.sub;
        let model_idx = usize::from(group) * 16 + usize::from(frag.shape & 15);
        let model = &tables.models[model_idx];
        let is_last_frag = idx + 1 == frags.len();
        let last_sym = *frag.syms.last().unwrap();
        let last_f = u32::from(find_bucket(model, last_sym).unwrap().freq);
        let mut use_reset = frag.reset;
        let (final_x, park_pad) = if is_last_frag {
            use_reset = true;
            (LOW, true)
        } else {
            match next_x0_for_keep {
                Some(nx) if !frag.reset && nx >= (last_f << 8) && nx < LOW => (nx, false),
                _ => {
                    use_reset = true;
                    (last_f << 8, false)
                }
            }
        };
        let prev_resets = idx == 0 || frags[idx - 1].reset;
        let pop_bytes = if prev_resets { 4 } else { 1 };
        let (payload, x_rem) = encode_frag_rev(model, frag.syms, final_x, pop_bytes, park_pad);
        if prev_resets {
            assert_eq!(x_rem, 0);
            next_x0_for_keep = None;
        } else {
            next_x0_for_keep = Some(x_rem);
        }
        let hdr_reset = if use_reset { 0x10 } else { 0 };
        let (hdr_long, len_bytes) = if payload.len() <= 256 {
            (0u8, vec![(payload.len() - 1) as u8])
        } else {
            let adj = payload.len() - 257;
            (0x20u8, vec![(adj & 0xff) as u8, (adj >> 8) as u8])
        };
        let hdr = ((frag.sub & 3) << 6) | hdr_long | hdr_reset | (frag.shape & 15);
        let mut fbytes = Vec::with_capacity(1 + len_bytes.len() + payload.len());
        fbytes.push(hdr);
        fbytes.extend_from_slice(&len_bytes);
        fbytes.extend_from_slice(&payload);
        built.push(fbytes);
    }
    let mut out = Vec::new();
    for fbytes in built.into_iter().rev() {
        out.extend_from_slice(&fbytes);
    }
    // Verify single-lane rANS decoding matches every concatenated fragment symbol.
    let mut expected_syms = Vec::new();
    for f in frags {
        expected_syms.extend_from_slice(f.syms);
    }
    let mut pos = 0usize;
    let mut x = 0u32;
    let mut decoded = Vec::with_capacity(expected_syms.len());
    while pos < out.len() {
        let b = out[pos];
        pos += 1;
        let group = width.wrapping_sub(b >> 6);
        let model = &tables.models[usize::from(group) * 16 + usize::from(b & 15)];
        let reset_f = (b & 0x10) != 0;
        let long_f = (b & 0x20) != 0;
        let left = if long_f {
            let c0 = out[pos];
            let c1 = out[pos + 1];
            pos += 2;
            (usize::from(c1) << 8 | usize::from(c0)) + 257
        } else {
            let c0 = out[pos];
            pos += 1;
            usize::from(c0) + 1
        };
        let end = pos + left;
        while pos < end || x > LOW {
            while x < LOW && pos < end {
                x = (x << 8) | u32::from(out[pos]);
                pos += 1;
            }
            if x > LOW {
                let slot = x & 0xffff;
                let bk = bucket_of_scalar(model, slot);
                let (sym, nx) = decode_sym_from_bucket(&model.buckets[bk], x, slot);
                x = nx;
                decoded.push(sym);
            } else {
                pos = end;
                break;
            }
        }
        if reset_f {
            x = 0;
        }
    }
    assert_eq!(
        decoded,
        expected_syms,
        "single-lane rANS check failed for width={width} frags={}",
        frags.len()
    );
    out
}

fn mux_lane_streams(
    tables: &Tables,
    widths: &[u8],
    per: usize,
    blocks: usize,
    lane_streams: &[Vec<u8>],
) -> Vec<u8> {
    let mut cursors = [0usize; 16];
    let mut muxed = Vec::new();
    let mut m = LaneMachine::new(widths, per, &[]);
    let total_pos = blocks * per;
    let mut pos = 0usize;
    while pos < total_pos {
        let active = (!m.stalled) & m.full;
        let mut hdr = active & !m.phase3;
        while hdr != 0 {
            let j = hdr.trailing_zeros() as usize;
            hdr &= hdr - 1;
            m.step_header(j);
        }
        let p3_orig = active & m.phase3;
        let mut p3 = p3_orig;
        let mut out_set = p3_orig;
        let mut need_set = 0u16;
        let mut latch_clr = 0u16;
        while p3 != 0 {
            let j = p3.trailing_zeros() as usize;
            p3 &= p3 - 1;
            let bit = 1u16 << j;
            let mut x = m.x[j];
            let has_l = u32::from((m.has_latch >> j) & 1);
            let take = u32::from(x < LOW) & has_l;
            let left = m.left[j].wrapping_sub(take);
            m.left[j] = left;
            x = if take != 0 {
                (x << 8) | u32::from(m.latch[j])
            } else {
                x
            };
            let has_l_after = has_l ^ take;
            latch_clr |= (take as u16) << j;
            let left_nz = u16::from(left != 0);
            need_set |= (left_nz & ((has_l_after as u16) ^ 1)) << j;
            if x > LOW {
                let model = &tables.models[usize::from(m.model[j]) & 127];
                let slot = x & 0xffff;
                let b = bucket_of_scalar(model, slot);
                let (sym, next_x) = decode_sym_from_bucket(&model.buckets[b], x, slot);
                m.x[j] = next_x;
                m.out[j] = sym;
            } else {
                out_set &= !bit;
                if left_nz != 0 {
                    m.x[j] = x;
                } else {
                    m.phase3 &= !bit;
                    m.phase[j] = 0;
                    need_set |= ((has_l_after as u16) ^ 1) << j;
                    m.x[j] = if (m.reset & bit) != 0 { 0 } else { x };
                }
            }
        }
        m.has_latch &= !latch_clr;
        m.need = (m.need & !p3_orig) | need_set;
        m.has_out |= out_set;
        let waiting = m.has_out & m.done;
        let want = m.need & !waiting;
        let mut g = want;
        let mut taken = 0usize;
        let mut granted = 0u16;
        let mut io_stalled = 0u16;
        while g != 0 {
            let j = g.trailing_zeros() as usize;
            g &= g - 1;
            if taken < ROUND_BYTES {
                assert!(
                    cursors[j] < lane_streams[j].len(),
                    "lane {j} exhausted at pos={pos}/{total_pos}"
                );
                let byte = lane_streams[j][cursors[j]];
                cursors[j] += 1;
                muxed.push(byte);
                m.latch[j] = byte;
                taken += 1;
                granted |= 1u16 << j;
            } else {
                io_stalled |= 1u16 << j;
            }
        }
        m.has_latch |= granted;
        m.stalled = io_stalled | waiting;
        let deliver = m.has_out & !m.stalled;
        let moved = deliver != 0;
        m.has_out &= !deliver;
        m.done |= deliver;
        if m.done == m.full {
            pos += 1;
            m.done = 0;
            m.idle = 0;
        } else if taken > 0 || moved {
            m.idle = 0;
        } else {
            m.idle += 1;
            assert!(m.idle <= 3, "muxer stalled at pos={pos}");
        }
    }
    muxed
}

fn choose_valid_sub_shape(
    tables: &Tables,
    width: u8,
    syms: &[u8],
    pref_sub: u8,
    pref_shape: u8,
) -> (u8, u8) {
    let max_sym = syms.iter().copied().max().unwrap_or(0);
    let need_b = if max_sym == 0 {
        0
    } else {
        (8 - max_sym.leading_zeros()) as usize
    };
    let min_group = need_b.saturating_sub(1);
    for dsub in 0..=3u8 {
        let sub = (pref_sub + dsub) & 3;
        if width < sub {
            continue;
        }
        let group = usize::from(width - sub);
        if group < min_group {
            continue;
        }
        for ds in 0..16u8 {
            let shape = (pref_shape + ds) & 15;
            let model = &tables.models[group * 16 + usize::from(shape)];
            if syms.iter().all(|&s| find_bucket(model, s).is_some()) {
                return (sub, shape);
            }
        }
    }
    panic!("no valid model found for width={width} max_sym={max_sym}");
}

fn pick_keepable_split(
    tables: &Tables,
    width: u8,
    syms: &[u8],
    approx: usize,
) -> Option<(u8, u8, usize)> {
    let lo = approx.saturating_sub(16).max(1);
    let hi = (approx + 16).min(syms.len().saturating_sub(1));
    for split in lo..=hi {
        let last_sym = syms[split - 1];
        let (sub, shape) =
            choose_valid_sub_shape(tables, width, &syms[..split], 1, (split as u8) & 15);
        let model = &tables.models[usize::from(width - sub) * 16 + usize::from(shape)];
        let last_f = find_bucket(model, last_sym).unwrap().freq;
        if last_f <= 256 {
            return Some((sub, shape, split));
        }
    }
    None
}

fn encode_records_stream(tables: &Tables, bc: u8, records: &[u8], multi_frag: bool) -> Vec<u8> {
    let (widths, per, _) = format_params(bc);
    let lanes_n = widths.len();
    let stride = lanes_n * per;
    assert_eq!(records.len() % stride, 0);
    let blocks = records.len() / stride;
    let total_pos = blocks * per;
    let mut lane_streams = Vec::with_capacity(lanes_n);
    for (j, &width) in widths.iter().enumerate() {
        let mut syms = Vec::with_capacity(total_pos);
        for b in 0..blocks {
            let base = b * stride + j * per;
            for p in 0..per {
                syms.push(records[base + p]);
            }
        }
        if !multi_frag || total_pos < 8 {
            let (sub, shape) = choose_valid_sub_shape(tables, width, &syms, 0, j as u8);
            let frags = [FragSpec {
                sub,
                shape,
                reset: true,
                syms: &syms,
            }];
            lane_streams.push(encode_lane_stream(tables, width, &frags));
        } else {
            // Split into up to 3 fragments mixing `reset = false`, `reset = true`, and different shapes.
            let (sub0, shape0, s1) =
                pick_keepable_split(tables, width, &syms[..total_pos], total_pos / 3)
                    .unwrap_or_else(|| {
                        let cut = total_pos / 3;
                        let (sub, shape) =
                            choose_valid_sub_shape(tables, width, &syms[..cut], 0, j as u8);
                        (sub, shape, cut)
                    });
            let s2 = (s1 + (total_pos - s1) / 2).max(s1 + 1);
            let first_f = find_bucket(
                &tables.models[usize::from(width - sub0) * 16 + usize::from(shape0)],
                syms[s1 - 1],
            )
            .unwrap()
            .freq;
            let reset0 = first_f > 256;
            let (sub1, shape1) =
                choose_valid_sub_shape(tables, width, &syms[s1..s2], 2, (j as u8 + 5) & 15);
            let (sub2, shape2) =
                choose_valid_sub_shape(tables, width, &syms[s2..], 0, (j as u8 + 11) & 15);
            let frags = [
                FragSpec {
                    sub: sub0,
                    shape: shape0,
                    reset: reset0,
                    syms: &syms[..s1],
                },
                FragSpec {
                    sub: sub1,
                    shape: shape1,
                    reset: true,
                    syms: &syms[s1..s2],
                },
                FragSpec {
                    sub: sub2,
                    shape: shape2,
                    reset: true,
                    syms: &syms[s2..],
                },
            ];
            lane_streams.push(encode_lane_stream(tables, width, &frags));
        }
    }
    mux_lane_streams(tables, widths, per, blocks, &lane_streams)
}

fn synth_records(tables: &Tables, bc: u8, blocks: usize, seed: u64) -> Vec<u8> {
    let (widths, per, _) = format_params(bc);
    let stride = widths.len() * per;
    let mut valid_ctrl7 = Vec::new();
    for (idx, &v) in tables.ctrl7.iter().enumerate() {
        if v != 0 {
            valid_ctrl7.push(idx);
        }
    }
    let mut rng = Rng(seed);
    let mut out = vec![0u8; blocks * stride];
    for b in 0..blocks {
        let rec = &mut out[b * stride..(b + 1) * stride];
        let mut ep_ref = 0u8;
        let mut ix_ref = 0u8;
        if b > 0 && (rng.next() & 1) == 0 {
            ep_ref = 1 + (rng.next() as usize % (b + 128).min(255)) as u8;
            ix_ref = 1 + (rng.next() as usize % (b + 128).min(255)) as u8;
        }
        if per == 1 {
            rec[0] = ep_ref;
            rec[1] = ix_ref;
        } else {
            // Paired reference nibbles encoding `(d, ix)`.
            rec[2] = (ix_ref & 1) | ((ix_ref >> 1) & 2) | ((ix_ref >> 2) & 4) | ((ix_ref >> 3) & 8);
            let hi = ix_ref >> 1;
            rec[3] = (hi & 1) | ((hi >> 1) & 2) | ((hi >> 2) & 4) | ((hi >> 3) & 8);
            let dsmall = if b == 0 { 0u8 } else { (rng.next() & 31) as u8 };
            rec[0] = (dsmall & 1) | ((dsmall >> 1) & 2) | ((dsmall >> 2) & 4) | ((dsmall >> 3) & 8);
            let hd = dsmall >> 1;
            rec[1] = (hd & 1) | ((hd >> 1) & 2) | ((hd >> 2) & 4) | ((hd >> 3) & 8);
        }
        for j in 2..widths.len() {
            let cap = if bc == 7 && (11..=14).contains(&j) {
                16usize // Keep index nibbles modest so BC7 2..4-bit modes stay clean.
            } else {
                1usize << (widths[j] + 1)
            };
            for p in 0..per {
                rec[j * per + p] = (rng.next() as usize % cap) as u8;
            }
        }
        match bc {
            6 => {
                rec[30] = (b % 14) as u8; // Modes 1..=14
                rec[31] = (b % 32) as u8; // Partition 0..=31
            }
            7 => {
                let idx = valid_ctrl7[b % valid_ctrl7.len()];
                rec[30] = (idx & 31) as u8;
                rec[31] = ((idx >> 5) & 15) as u8;
            }
            _ => {}
        }
    }
    out
}

fn decode_records_reference(tables: &Tables, bc: u8, records: &[u8]) -> Vec<u8> {
    let (widths, per, block_bytes) = format_params(bc);
    let stride = widths.len() * per;
    let blocks = records.len() / stride;
    let mut out = vec![0u8; blocks * block_bytes];
    match bc {
        1 => {
            let mut h = init_history(&tables.bc1);
            decode_bc1_chunk(tables, records, &mut out, &mut h, 0);
        }
        3 => {
            let mut h = init_history(&tables.bc3);
            decode_bc3_chunk(tables, records, &mut out, &mut h, 0);
        }
        4 => {
            let mut h = init_history(&tables.bc4);
            decode_bc4_chunk(tables, records, &mut out, &mut h, 0);
        }
        5 => {
            let mut h = init_history(&tables.bc5);
            decode_bc5_chunk(tables, records, &mut out, &mut h, 0);
        }
        6 => {
            let mut h = init_history(&tables.bc6);
            decode_bc6_chunk_scalar(records, &mut out, &mut h, 0).unwrap();
        }
        _ => {
            let mut h = init_history(&tables.bc7_fast);
            decode_bc7_chunk_scalar(tables, records, &mut out, &mut h, 0).unwrap();
        }
    }
    out
}

#[test]
fn pure_rust_decode_round_trips_all_formats_and_edges() {
    let tables = Tables::builtin().unwrap();
    for bc in [1u8, 3, 4, 5, 6, 7] {
        let (_, _, block_bytes) = format_params(bc);
        for &blocks in &[1usize, 2, 127, 128, 129, 255, 256, 257, 384] {
            let records = synth_records(
                &tables,
                bc,
                blocks,
                0x900d_0000 + u64::from(bc) * 997 + blocks as u64,
            );
            let expected = decode_records_reference(&tables, bc, &records);

            for multi_frag in [false, true] {
                if blocks < 8 && multi_frag {
                    continue;
                }
                let packed = encode_records_stream(&tables, bc, &records, multi_frag);
                let mut got = vec![0u8; blocks * block_bytes];
                decode(bc, &packed, &mut got, &tables).unwrap_or_else(|e| {
                    panic!("BC{bc} blocks={blocks} multi={multi_frag} err={e}")
                });
                assert_eq!(got, expected, "BC{bc} blocks={blocks} multi={multi_frag}");

                // Trailing bytes after the last needed payload byte are ignored.
                let mut padded = packed.clone();
                padded.extend_from_slice(&[0xaa, 0xbb, 0xcc, 0xdd, 0xee]);
                let mut got_pad = vec![0u8; blocks * block_bytes];
                decode(bc, &padded, &mut got_pad, &tables).unwrap();
                assert_eq!(got_pad, expected, "padded BC{bc} blocks={blocks}");
            }
        }
    }

    // Explicitly exercise long (>256 payload bytes) fragments causing 2-byte header lengths (`phase = 2`)
    // alongside short stalling fragments across lanes.
    let blocks = 520usize;
    let records = synth_records(&tables, 7, blocks, 0xface_b00c);
    let expected = decode_records_reference(&tables, 7, &records);
    let packed_long = encode_records_stream(&tables, 7, &records, false);
    assert!(packed_long.len() > 2048);
    let mut got_long = vec![0u8; blocks * 16];
    decode(7, &packed_long, &mut got_long, &tables).unwrap();
    assert_eq!(got_long, expected);
}

#[cfg(target_arch = "x86_64")]
#[test]
fn avx2_matches_scalar_parity() {
    if !(std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("bmi1")
        && std::arch::is_x86_feature_detected!("bmi2"))
    {
        return;
    }
    let tables = Tables::builtin().unwrap();
    for bc in [1u8, 3, 4, 5, 6, 7] {
        let (widths, per, _) = format_params(bc);
        let stride = widths.len() * per;
        let blocks = 300usize;
        let records = synth_records(&tables, bc, blocks, 0x1234_5678 + u64::from(bc));
        let packed = encode_records_stream(&tables, bc, &records, true);

        let mut m_scalar = LaneMachine::new(widths, per, &packed);
        let mut m_avx = LaneMachine::new(widths, per, &packed);
        let mut base = 0usize;
        while base < blocks {
            let n = (blocks - base).min(128);
            let rec_len = n * stride;
            let mut rec_s = vec![0u8; rec_len + 4];
            let mut rec_a = vec![0u8; rec_len + 4];
            advance_scalar(&mut m_scalar, &tables.models, n, &mut rec_s).unwrap();
            // SAFETY: AVX2/BMI1/BMI2 verified above.
            unsafe {
                match (m_avx.full, m_avx.per) {
                    (0x0fff, 1) => advance_avx2::<12, 1>(&mut m_avx, &tables.models, n, &mut rec_a),
                    (0x0fff, _) => advance_avx2::<12, 2>(&mut m_avx, &tables.models, n, &mut rec_a),
                    _ => advance_avx2::<16, 2>(&mut m_avx, &tables.models, n, &mut rec_a),
                }
            }
            .unwrap();
            assert_eq!(
                rec_a[..rec_len],
                rec_s[..rec_len],
                "lane parity BC{bc} base={base}"
            );
            if rec_s[..rec_len] != records[base * stride..base * stride + rec_len] {
                for b in 0..n {
                    let off = b * stride;
                    if rec_s[off..off + stride]
                        != records[base * stride + off..base * stride + off + stride]
                    {
                        panic!(
                            "first diff BC{bc} block={} got={:?} exp={:?}",
                            base + b,
                            &rec_s[off..off + stride],
                            &records[base * stride + off..base * stride + off + stride]
                        );
                    }
                }
            }
            assert_eq!(m_avx.x, m_scalar.x);
            assert_eq!(m_avx.left, m_scalar.left);
            assert_eq!(m_avx.phase3, m_scalar.phase3);
            assert_eq!(m_avx.src_pos, m_scalar.src_pos);
            base += n;
        }
    }

    // Direct chunk parity for BC6H and BC7 (covering every valid mode and history rollover).
    let rec6 = synth_records(&tables, 6, 300, 0x6666_7777);
    let mut h6_s = init_history(&tables.bc6);
    let mut h6_a = init_history(&tables.bc6);
    let mut out6_s = vec![0u8; 300 * 16];
    let mut out6_a = vec![0u8; 300 * 16];
    for chunk in (0..300).step_by(128) {
        let n = (300 - chunk).min(128);
        let rs = &rec6[chunk * 32..(chunk + n) * 32];
        decode_bc6_chunk_scalar(
            rs,
            &mut out6_s[chunk * 16..(chunk + n) * 16],
            &mut h6_s,
            chunk,
        )
        .unwrap();
        // SAFETY: AVX2/BMI2 verified above.
        unsafe {
            decode_bc6_chunk_avx2(
                rs,
                &mut out6_a[chunk * 16..(chunk + n) * 16],
                &mut h6_a,
                chunk,
            )
            .unwrap();
        }
    }
    assert_eq!(out6_a, out6_s, "BC6 chunk AVX2 vs scalar mismatch");

    let rec7 = synth_records(&tables, 7, 300, 0x7777_8888);
    let mut h7_s = init_history(&tables.bc7_fast);
    let mut h7_a = init_history(&tables.bc7_fast);
    let mut out7_s = vec![0u8; 300 * 16];
    let mut out7_a = vec![0u8; 300 * 16];
    for chunk in (0..300).step_by(128) {
        let n = (300 - chunk).min(128);
        let rs = &rec7[chunk * 32..(chunk + n) * 32];
        decode_bc7_chunk_scalar(
            &tables,
            rs,
            &mut out7_s[chunk * 16..(chunk + n) * 16],
            &mut h7_s,
            chunk,
        )
        .unwrap();
        // SAFETY: AVX2/BMI2 verified above.
        unsafe {
            decode_bc7_chunk_avx2(
                &tables,
                rs,
                &mut out7_a[chunk * 16..(chunk + n) * 16],
                &mut h7_a,
                chunk,
            )
            .unwrap();
        }
    }
    assert_eq!(out7_a, out7_s, "BC7 chunk AVX2 vs scalar mismatch");
}

#[test]
fn error_paths_and_table_validation() {
    let tables = Tables::builtin().unwrap();

    // Format and destination validation.
    for bad_bc in [0u8, 2, 8, 255] {
        assert!(decode(bad_bc, &[0; 64], &mut [0; 16], &tables).is_err());
    }
    for (bc, bad_lens) in [
        (1u8, &[0usize, 7, 9][..]),
        (4, &[0, 1, 7, 15]),
        (3, &[0, 8, 15, 17]),
        (5, &[0, 8, 15, 17]),
        (6, &[0, 8, 15, 17]),
        (7, &[0, 8, 15, 17]),
    ] {
        for &len in bad_lens {
            let mut dst = vec![0u8; len];
            assert!(decode(bc, &[0; 64], &mut dst, &tables).is_err());
        }
    }

    // Truncated streams sweeping `1..=20` bytes from exact EOF so both sides of
    // `src_pos + 16 <= src.len()` in `advance_avx2` and `advance_scalar` are exercised.
    for (bc, blocks) in [(1u8, 32usize), (7, 16)] {
        let (widths, per, block_bytes) = format_params(bc);
        let stride = widths.len() * per;
        let rec = synth_records(&tables, bc, blocks, 0x1111_0000 + u64::from(bc));
        let exp = decode_records_reference(&tables, bc, &rec);
        let full_packed = encode_records_stream(&tables, bc, &rec, false);
        let mut out = vec![0u8; blocks * block_bytes];
        let mut rec_buf = vec![0u8; blocks * stride + 4];

        // Trim any trailing bytes muxed on the final round after the last needed symbol.
        let mut exact_len = full_packed.len();
        while exact_len > 0 && decode(bc, &full_packed[..exact_len - 1], &mut out, &tables).is_ok()
        {
            exact_len -= 1;
        }
        let exact = &full_packed[..exact_len];
        decode(bc, exact, &mut out, &tables).unwrap();
        assert_eq!(out, exp);
        let mut m_ok = LaneMachine::new(widths, per, exact);
        advance_scalar(&mut m_ok, &tables.models, blocks, &mut rec_buf).unwrap();
        assert_eq!(&rec_buf[..blocks * stride], rec.as_slice());

        for bad_src in [&[][..], &exact[..exact.len() / 2]] {
            assert!(decode(bc, bad_src, &mut out, &tables).is_err());
            let mut m = LaneMachine::new(widths, per, bad_src);
            assert!(advance_scalar(&mut m, &tables.models, blocks, &mut rec_buf).is_err());
        }
        for cut in 1..=20.min(exact.len()) {
            let short = &exact[..exact.len() - cut];
            assert!(
                decode(bc, short, &mut out, &tables).is_err(),
                "expected Err on BC{bc} cut={cut}"
            );
            let mut m = LaneMachine::new(widths, per, short);
            assert!(
                advance_scalar(&mut m, &tables.models, blocks, &mut rec_buf).is_err(),
                "expected scalar Err on BC{bc} cut={cut}"
            );
        }
    }

    // Craft a stream whose lane 0 sets `x == LOW` (`0x01, 0x00, 0x00, 0x00`) with `left == 1 > 0`.
    // Test both short (`src_pos + 16 > src.len()`) and padded (`src_pos + 16 <= src.len()`) forms
    // through `decode` and directly through `advance_scalar`.
    let mut corrupt_lanes = vec![vec![0x10u8, 4, 1, 0, 0, 0, 0]; 12];
    for stream in &mut corrupt_lanes[1..] {
        stream[1] = 3; // length 4 bytes
        stream.truncate(6);
        stream[2..6].copy_from_slice(&[2, 0, 0, 0]);
    }
    let mut stall_src = Vec::new();
    for round in 0..7usize {
        for stream in &corrupt_lanes {
            if round < stream.len() {
                stall_src.push(stream[round]);
            }
        }
    }
    let mut stall_padded = stall_src.clone();
    stall_padded.extend_from_slice(&[0u8; 32]);
    let (w1, per1, _) = format_params(1);
    for bad in [stall_src.as_slice(), stall_padded.as_slice()] {
        assert!(decode(1, bad, &mut [0u8; 8], &tables).is_err());
        let mut m = LaneMachine::new(w1, per1, bad);
        let mut rec_buf = [0u8; 16];
        assert!(advance_scalar(&mut m, &tables.models, 1, &mut rec_buf).is_err());
    }

    // Unused BC7 control code via `decode` and directly via `decode_bc7_chunk_scalar`.
    if let Some(unused_idx) = tables.ctrl7.iter().position(|&c| c == 0) {
        let mut bad7 = synth_records(&tables, 7, 1, 0x7001);
        bad7[30] = (unused_idx & 31) as u8;
        bad7[31] = ((unused_idx >> 5) & 15) as u8;
        let src7 = encode_records_stream(&tables, 7, &bad7, false);
        assert!(decode(7, &src7, &mut [0u8; 16], &tables).is_err());
        let mut h7 = init_history(&tables.bc7_fast);
        assert_eq!(
            decode_bc7_chunk_scalar(&tables, &bad7, &mut [0u8; 16], &mut h7, 0),
            Err(Error("unused BC7 control code"))
        );
    }

    // Out-of-range BC6H modes via `decode` (`s[30]` in 14, 31 -> modes 15, 32)
    // and directly via `decode_bc6_chunk_scalar` (including `s[30] = 255` -> mode 0).
    for bad_s30 in [14u8, 31u8] {
        let mut bad6 = synth_records(&tables, 6, 1, 0x6001);
        bad6[30] = bad_s30;
        let src6 = encode_records_stream(&tables, 6, &bad6, false);
        assert!(decode(6, &src6, &mut [0u8; 16], &tables).is_err());
    }
    for bad_s30 in [14u8, 31u8, 255u8] {
        let mut bad6 = synth_records(&tables, 6, 1, 0x6001);
        bad6[30] = bad_s30;
        let mut h6 = init_history(&tables.bc6);
        assert_eq!(
            decode_bc6_chunk_scalar(&bad6, &mut [0u8; 16], &mut h6, 0),
            Err(Error("BC6H mode out of range"))
        );
    }

    // Table validation: size, empty bucket, non-65536 tiling.
    assert!(Tables::parse(&BUILTIN[..TABLES_SIZE - 1]).is_err());
    let mut with_extra = BUILTIN.to_vec();
    with_extra.push(0);
    assert!(Tables::parse(&with_extra).is_err());

    let mut empty_bucket = BUILTIN.to_vec();
    empty_bucket[0] = 0;
    empty_bucket[1] = 0;
    assert!(Tables::parse(&empty_bucket).is_err());

    let mut bad_tiling = BUILTIN.to_vec();
    let f0 = u16::from_le_bytes([bad_tiling[0], bad_tiling[1]]).wrapping_add(1);
    bad_tiling[0..2].copy_from_slice(&f0.to_le_bytes());
    assert!(Tables::parse(&bad_tiling).is_err());

    // Table validation: BC7 `ctrl7` invariants (`subsets == 0`, wrong subset count causing
    // `Bits::put_masked` overflow, and `mode = 0` with `part >= 16` bleeding into `R0`).
    const CTRL7_OFFSET: usize = MODELS * BUCKETS * 2 + 256 + 64 + 256 + 64 + 64;
    for bad_ctrl in [
        0x0001u16,           // mode 1 with subsets == 0
        0x00c6u16,           // mode 6 (1 subset) with subsets == 3 (`Bits::put_masked` overflow)
        (16 << 8) | 0xc0u16, // mode 0 (3 subsets) with part == 16 (`R0` bleed)
        (63 << 8) | 0xc0u16, // mode 0 (3 subsets) with part == 63 (`R0` bleed)
    ] {
        let mut bad_c = BUILTIN.to_vec();
        bad_c[CTRL7_OFFSET..CTRL7_OFFSET + 2].copy_from_slice(&bad_ctrl.to_le_bytes());
        assert!(
            Tables::parse(&bad_c).is_err(),
            "expected Err for invalid ctrl7={bad_ctrl:#06x}"
        );
    }

    // Table validation: BC7 dictionary index width > 8 (`ix.bits[0] = 9`, `ix.bits[1] = 9`).
    const BC7_DICT_OFFSET: usize = TABLES_SIZE - DICTIONARY * (50 + 66);
    for set in [0usize, 1] {
        let mut bad_ix = BUILTIN.to_vec();
        bad_ix[BC7_DICT_OFFSET + 50 + set] = 9;
        assert_eq!(
            Tables::parse(&bad_ix).err(),
            Some(Error("invalid BC7 dictionary index width"))
        );
    }

    // Custom BC1 dictionary `ep >= 0xe1` must be masked with `M_565` so `ep_ref + res_ep`
    // cannot carry across RGB565 channels (`0xe1 + 0x1f == 0x100` would bleed into G0/G1).
    const BC1_DICT_OFFSET: usize = CTRL7_OFFSET + 512 * 2;
    let mut custom_bc1 = BUILTIN.to_vec();
    custom_bc1[BC1_DICT_OFFSET..BC1_DICT_OFFSET + 6]
        .copy_from_slice(&[0xe1, 0x00, 0x00, 0xe1, 0x00, 0x00]);
    let custom_tables = Tables::parse(&custom_bc1).unwrap();
    let mut rec_bc1 = [0u8; 12];
    rec_bc1[0] = 2; // d = 2 -> delta = +1, ix = 0 -> ep_r = 1 (dictionary entry 0)
    assert_eq!(references(&rec_bc1, false), (1, 0));
    rec_bc1[2] = 1; // ZZ_U8[1] = 0xff -> & 0x1f = 0x1f on R0
    rec_bc1[5] = 1; // ZZ_U8[1] = 0xff -> & 0x1f = 0x1f on R1
    let packed_bc1 = encode_records_stream(&custom_tables, 1, &rec_bc1, false);
    let mut out_bc1 = [0u8; 8];
    decode(1, &packed_bc1, &mut out_bc1, &custom_tables).unwrap();
    // Masked R0 = (0xe1 & 0x1f) + 0x1f = 0x20 -> & 0x1f = 0, G0 = 0, B0 = 0 -> c0 = 0, c1 = 0.
    assert_eq!(&out_bc1[..4], &[0, 0, 0, 0]);

    assert_eq!(IDENTITY[1], BUILTIN);
    assert!(!IDENTITY[0].is_empty());
    assert!(
        !IDENTITY[0].contains(&b'\r'),
        "bcpack.rs must use LF line endings"
    );
    let _ = old_bc7_reading();
}

fn bench_payload(
    tables: &Tables,
    bc: u8,
    blocks: usize,
    packed: &[u8],
    expected: &[u8],
    label: &str,
) {
    let (widths, per, block_bytes) = format_params(bc);
    let stride = widths.len() * per;
    let mut out = vec![0u8; blocks * block_bytes];
    decode(bc, packed, &mut out, tables).unwrap();
    assert_eq!(out, expected);

    let mut records = vec![0u8; blocks * stride + 4];
    let iters = 20;
    let mut best_total = f64::MAX;
    let mut best_lanes = f64::MAX;
    let mut best_recon = f64::MAX;
    for _ in 0..5 {
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            decode(
                bc,
                std::hint::black_box(packed),
                std::hint::black_box(&mut out),
                tables,
            )
            .unwrap();
        }
        best_total = best_total.min(t0.elapsed().as_secs_f64() / iters as f64);

        let t1 = std::time::Instant::now();
        for _ in 0..iters {
            lanes(
                tables,
                widths,
                per,
                blocks,
                std::hint::black_box(packed),
                &mut records,
            )
            .unwrap();
            std::hint::black_box(&records);
        }
        best_lanes = best_lanes.min(t1.elapsed().as_secs_f64() / iters as f64);

        let t2 = std::time::Instant::now();
        for _ in 0..iters {
            let recs = std::hint::black_box(&records[..blocks * stride]);
            let dst_out = std::hint::black_box(&mut out[..]);
            match bc {
                1 => {
                    let mut h = init_history(&tables.bc1);
                    decode_bc1_chunk(tables, recs, dst_out, &mut h, 0);
                }
                3 => {
                    let mut h = init_history(&tables.bc3);
                    decode_bc3_chunk(tables, recs, dst_out, &mut h, 0);
                }
                4 => {
                    let mut h = init_history(&tables.bc4);
                    decode_bc4_chunk(tables, recs, dst_out, &mut h, 0);
                }
                5 => {
                    let mut h = init_history(&tables.bc5);
                    decode_bc5_chunk(tables, recs, dst_out, &mut h, 0);
                }
                6 => {
                    let mut h = init_history(&tables.bc6);
                    decode_bc6_chunk(recs, dst_out, &mut h, 0).unwrap();
                }
                _ => {
                    let mut h = init_history(&tables.bc7_fast);
                    decode_bc7_chunk(tables, recs, dst_out, &mut h, 0).unwrap();
                }
            }
        }
        best_recon = best_recon.min(t2.elapsed().as_secs_f64() / iters as f64);
    }
    let mb_s = (expected.len() as f64 / 1e6) / best_total;
    println!(
        "BC{bc} [{label}]: out={} KiB packed={} KiB ({:.1}%) -> {mb_s:.1} MB/s (total {:.3} ms = lanes {:.3} ms + recon {:.3} ms)",
        expected.len() / 1024,
        packed.len() / 1024,
        packed.len() as f64 * 100.0 / expected.len() as f64,
        best_total * 1e3,
        best_lanes * 1e3,
        best_recon * 1e3,
    );
}

#[test]
#[ignore = "benchmark"]
fn bcpack_throughput() {
    let tables = Tables::builtin().unwrap();
    let cases = [
        (1u8, 65_536usize),
        (3, 32_768),
        (4, 65_536),
        (5, 32_768),
        (6, 32_768),
        (7, 32_768),
    ];
    #[cfg(target_os = "windows")]
    if let Some(dll) = gdk::BcPackDll::load() {
        for (bc, blocks) in cases {
            let raw = synth_bc_texture(bc, blocks, 0xdead_beef_cafe_0000 + u64::from(bc));
            let packed = dll.compress(bc, &raw).unwrap();
            bench_payload(&tables, bc, blocks, &packed, &raw, "gdk");
        }
        return;
    }
    for (bc, blocks) in cases {
        let records = synth_records(&tables, bc, blocks, 0xdead_beef_cafe_0000 + u64::from(bc));
        let expected = decode_records_reference(&tables, bc, &records);
        let packed = encode_records_stream(&tables, bc, &records, false);
        bench_payload(&tables, bc, blocks, &packed, &expected, "synth");
    }
}
