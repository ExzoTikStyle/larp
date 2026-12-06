//! BCPack: lossless packing of BC1-BC7 block streams, as the console's
//! DirectStorage hardware unpacks them. Decode only; BC2 is left out (no
//! title data uses it).
//!
//! A packed stream has no header. It is 12 or 16 interleaved rANS *lanes*;
//! each lane is a run of fragments (header byte, length, payload) coded with
//! one of 128 static models, and a fixed schedule decides which lane takes
//! the next input byte. The lanes' symbols form one record per block: two
//! back references (to one of the last 256 blocks, or to a per-format
//! dictionary that stands in for blocks -1 to -255) and the residuals of the
//! endpoints and indices against them. The models, the index rank tables,
//! the BC7 control codes and the dictionaries are constants of the format,
//! kept in `bcpack-tables.bin` beside this file ([`Tables::builtin`]).

use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Error(pub &'static str);

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "BCPack: {}", self.0)
    }
}

impl std::error::Error for Error {}

const MODELS: usize = 128;
const BUCKETS: usize = 9;
const HISTORY: usize = 256;
const DICTIONARY: usize = 255;
/// rANS: decode while the state is above this, read while below.
const LOW: u32 = 1 << 24;
/// Input bytes per schedule round.
const ROUND_BYTES: usize = 8;

/// The tables larp ships with (see [`Tables::parse`]).
const BUILTIN: &[u8] = include_bytes!("bcpack-tables.bin");

/// What decides this decoder's output: its source and its tables. The
/// storage module's store of decoded results is valid only for the decoder
/// that filled it, and is emptied when either changes.
pub const IDENTITY: [&[u8]; 2] = [include_bytes!("bcpack.rs"), BUILTIN];

/// Bytes of the table file (see [`Tables::parse`]).
pub const TABLES_SIZE: usize = MODELS * BUCKETS * 2
    + 256
    + 64
    + 256
    + 64
    + 64
    + 512 * 2
    + DICTIONARY * (6 + 16 + 8 + 32 + 2 + 16 + 4 + 32 + 25 + 33 + 50 + 66);

#[derive(Clone, Copy, Default)]
struct Bc1Hist {
    ep: [u8; 8],
    ix: u32,
}

#[derive(Clone, Copy, Default)]
struct Bc3Hist {
    ep: [u8; 8],
    ix_a: u64,
    ix_c: u32,
}

#[derive(Clone, Copy, Default)]
struct Bc4Hist {
    ep: [u8; 2],
    ix: u64,
}

#[derive(Clone, Copy, Default)]
struct Bc5Hist {
    ep: [u8; 4],
    ix0: u64,
    ix1: u64,
}

#[derive(Clone, Copy, Default)]
struct Bc6Hist {
    /// Endpoint 0 R G B, then endpoints 1-3, left-aligned and biased.
    e: [[u16; 3]; 4],
    mode: u8,
    ix: [u8; 16],
}

#[derive(Clone, Copy, Default)]
struct Bc7Ep {
    ctrl: u16,
    /// Per subset: R0 R1 G0 G1 B0 B1 A0 A1, left-aligned.
    rows: [[u16; 8]; 3],
}

#[derive(Clone, Copy, Default)]
struct Bc7Ix {
    bits: [u8; 2],
    ix: [[i16; 16]; 2],
}

#[repr(C, align(64))]
#[derive(Clone, Copy, Default)]
struct Bc7Hist {
    rows: [[u8; 8]; 3],
    ctrl: u16,
    bits: [u8; 2],
    ix: [[u8; 16]; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Bucket {
    recip: u64,
    start: u16,
    freq: u16,
    sym_base: u16,
    _pad: u16,
}

#[repr(C, align(64))]
#[derive(Clone, Copy, Default)]
struct Model {
    /// `start[1..9] - 1` so `slot > thresh[k]` iff `slot >= start[k + 1]`.
    thresh: [i32; 8],
    buckets: [Bucket; BUCKETS],
}

/// The format's constant tables.
pub struct Tables {
    models: Box<[Model; MODELS]>,
    quad1: [u32; 256],
    quad3c: [u32; 256],
    pair3a: [u8; 64],
    pair4: [u8; 64],
    pair5: [u8; 64],
    ctrl7: [u16; 512],
    bc1: Vec<Bc1Hist>,
    bc3: Vec<Bc3Hist>,
    bc4: Vec<Bc4Hist>,
    bc5: Vec<Bc5Hist>,
    bc6: Vec<Bc6Hist>,
    bc7_fast: Vec<Bc7Hist>,
    #[cfg(test)]
    bc7: Vec<(Bc7Ep, Bc7Ix)>,
}

struct Reader<'a>(&'a [u8]);

impl Reader<'_> {
    fn bytes<const N: usize>(&mut self) -> [u8; N] {
        let (head, rest) = self.0.split_at(N);
        self.0 = rest;
        head.try_into().unwrap_or([0; N])
    }
    fn u8(&mut self) -> u8 {
        self.bytes::<1>()[0]
    }
    fn u16(&mut self) -> u16 {
        u16::from_le_bytes(self.bytes())
    }
}

impl Tables {
    /// The tables larp ships with.
    pub fn builtin() -> Result<Tables, Error> {
        Tables::parse(BUILTIN)
    }

    /// Reads the table file: 128 x 9 u16 model frequencies (per bucket, the
    /// frequency of each of its symbols), the rank tables (BC1 256 B, BC3
    /// alpha 64 B and colour 256 B, BC4 64 B, BC5 64 B), 512 u16 BC7 control
    /// words, then 255 dictionary entries per format in format order: BC1
    /// 6 + 16 B, BC3 8 + 32 B, BC4 2 + 16 B, BC5 4 + 32 B, BC6H (u8 mode,
    /// 12 u16, u8 mode, 16 i16), BC7 (u16 control, 24 u16, 2 u8, 32 i16).
    /// Little-endian, no padding. Every model must tile 65536.
    pub fn parse(bytes: &[u8]) -> Result<Tables, Error> {
        Tables::parse_with(bytes, old_bc7_reading())
    }

    /// [`Tables::parse`], with the BC7 dictionary's indices read as before
    /// the fix when `old_bc7` is set (see [`old_bc7_reading`]).
    pub fn parse_with(bytes: &[u8], old_bc7: bool) -> Result<Tables, Error> {
        if bytes.len() != TABLES_SIZE {
            return Err(Error("table file has the wrong size"));
        }
        let mut r = Reader(bytes);
        let mut models = Box::new([Model::default(); MODELS]);
        for m in 0..MODELS {
            let mut freq = [0u32; BUCKETS];
            for f in &mut freq {
                *f = u32::from(r.u16());
            }
            // Model 16 g + shape has g + 2 buckets; bucket b > 0 holds 2^(b-1) symbols.
            let used = m / 16 + 2;
            let mut start = [0u32; BUCKETS + 1];
            let mut at = 0u32;
            for b in 0..used {
                if freq[b] == 0 {
                    return Err(Error("a model has an empty bucket"));
                }
                start[b] = at;
                at += freq[b] << b.saturating_sub(1);
            }
            if at != 1 << 16 {
                return Err(Error("a model does not tile 65536"));
            }
            start[used..].fill(1 << 16);
            let model = &mut models[m];
            for k in 0..8 {
                model.thresh[k] = (start[k + 1] - 1) as i32;
            }
            // Bucket 0 holds symbol 0 across slots 1 .. freq[0] - 1 (slot 0 unused),
            // unified with buckets b > 0 using start = 1, freq = freq[0] - 1, recip = 0.
            model.buckets[0] = Bucket {
                recip: 0,
                start: 1,
                freq: (freq[0] - 1) as u16,
                sym_base: 0,
                _pad: 0,
            };
            for b in 1..used {
                model.buckets[b] = Bucket {
                    recip: (1u64 << 32).div_ceil(u64::from(freq[b])),
                    start: start[b] as u16,
                    freq: freq[b] as u16,
                    sym_base: 1u16 << (b - 1),
                    _pad: 0,
                };
            }
        }
        let rank1: [u8; 256] = r.bytes();
        let rank3a: [u8; 64] = r.bytes();
        let rank3c: [u8; 256] = r.bytes();
        let rank4: [u8; 64] = r.bytes();
        let rank5: [u8; 64] = r.bytes();
        let mut quad1 = [0u32; 256];
        let mut quad3c = [0u32; 256];
        for i in 0..256 {
            let v1 = rank1[i];
            quad1[i] = u32::from(v1 & 3)
                | (u32::from((v1 >> 2) & 3) << 2)
                | (u32::from((v1 >> 4) & 3) << 8)
                | (u32::from((v1 >> 6) & 3) << 10);
            let v3 = rank3c[i];
            quad3c[i] = u32::from(v3 & 3)
                | (u32::from((v3 >> 2) & 3) << 2)
                | (u32::from((v3 >> 4) & 3) << 8)
                | (u32::from((v3 >> 6) & 3) << 10);
        }
        let mut pair3a = [0u8; 64];
        let mut pair4 = [0u8; 64];
        let mut pair5 = [0u8; 64];
        for i in 0..64 {
            pair3a[i] = rank3a[i] & 0x77;
            pair4[i] = rank4[i] & 0x77;
            pair5[i] = rank5[i] & 0x77;
        }
        let mut ctrl7 = [0u16; 512];
        for c in &mut ctrl7 {
            *c = r.u16();
        }
        let pack_2bit = |ix: &[u8]| -> u32 {
            let mut acc = 0u32;
            for (p, &v) in ix.iter().enumerate() {
                acc |= u32::from(v & 3) << (2 * p);
            }
            acc
        };
        let pack_3bit = |ix: &[u8]| -> u64 {
            let mut acc = 0u64;
            for (p, &v) in ix.iter().enumerate() {
                acc |= u64::from(v & 7) << (4 * p);
            }
            acc
        };
        let bc1 = (0..DICTIONARY)
            .map(|_| {
                let mut ep = [0u8; 8];
                for v in &mut ep[..6] {
                    *v = r.u8();
                }
                let ix_bytes: [u8; 16] = r.bytes();
                Bc1Hist {
                    ep,
                    ix: pack_2bit(&ix_bytes),
                }
            })
            .collect();
        let bc3 = (0..DICTIONARY)
            .map(|_| {
                let mut ep = [0u8; 8];
                for v in &mut ep {
                    *v = r.u8();
                }
                let ix_bytes: [u8; 32] = r.bytes();
                Bc3Hist {
                    ep,
                    ix_a: pack_3bit(&ix_bytes[..16]),
                    ix_c: pack_2bit(&ix_bytes[16..]),
                }
            })
            .collect();
        let bc4 = (0..DICTIONARY)
            .map(|_| {
                let ep = [r.u8(), r.u8()];
                let ix_bytes: [u8; 16] = r.bytes();
                Bc4Hist {
                    ep,
                    ix: pack_3bit(&ix_bytes),
                }
            })
            .collect();
        let bc5 = (0..DICTIONARY)
            .map(|_| {
                let ep: [u8; 4] = r.bytes();
                let ix_bytes: [u8; 32] = r.bytes();
                Bc5Hist {
                    ep,
                    ix0: pack_3bit(&ix_bytes[..16]),
                    ix1: pack_3bit(&ix_bytes[16..]),
                }
            })
            .collect();
        let bc6 = (0..DICTIONARY)
            .map(|_| {
                // The endpoint entry's mode byte plays no part in decoding.
                r.u8();
                let mut e = [[0u16; 3]; 4];
                for v in e.as_flattened_mut() {
                    *v = r.u16();
                }
                let mode = r.u8();
                let bits = bc6_index_bits(mode);
                let mut ix = [0u8; 16];
                for v in &mut ix {
                    let w = r.u16();
                    *v = if bits == 0 {
                        0
                    } else {
                        (w as u8).wrapping_shl(8 - u32::from(bits))
                    };
                }
                Bc6Hist { e, mode, ix }
            })
            .collect();
        let mut bc7_fast = Vec::with_capacity(DICTIONARY);
        #[cfg(test)]
        let mut bc7 = Vec::with_capacity(DICTIONARY);
        for _ in 0..DICTIONARY {
            let mut ep = Bc7Ep {
                ctrl: r.u16(),
                ..Default::default()
            };
            for v in ep.rows.as_flattened_mut() {
                *v = r.u16();
            }
            let mut ix = Bc7Ix {
                bits: [r.u8(), r.u8()],
                ..Default::default()
            };
            // The 32 index slots follow the widths. The first word holds
            // the widths again in all entries but the first, yet the
            // console's decoder (GDK BCPack.dll, compared byte for byte on
            // the title's streams) takes it as pixel 0's index: read the
            // old way, the stored indices land one pixel early and BC7
            // blocks built from the dictionary come out wrong. The last
            // word spills into set 1, which no entry uses (0 bits).
            if old_bc7 {
                // The reading before the fix: skip the word, 31 indices.
                r.u16();
                for v in &mut ix.ix.as_flattened_mut()[..31] {
                    *v = r.u16() as i16;
                }
            } else {
                for v in ix.ix.as_flattened_mut() {
                    *v = r.u16() as i16;
                }
            }
            let mut fast = Bc7Hist {
                ctrl: ep.ctrl,
                bits: ix.bits,
                ..Default::default()
            };
            for row in 0..3 {
                for col in 0..8 {
                    fast.rows[row][col] = (ep.rows[row][col] >> 8) as u8;
                }
            }
            for set in 0..2 {
                let b = ix.bits[set];
                if b != 0 {
                    for p in 0..16 {
                        fast.ix[set][p] = (ix.ix[set][p] as u8).wrapping_shl(8 - u32::from(b));
                    }
                }
            }
            bc7_fast.push(fast);
            #[cfg(test)]
            bc7.push((ep, ix));
        }
        Ok(Tables {
            models,
            quad1,
            quad3c,
            pair3a,
            pair4,
            pair5,
            ctrl7,
            bc1,
            bc3,
            bc4,
            bc5,
            bc6,
            bc7_fast,
            #[cfg(test)]
            bc7,
        })
    }
}

/// `LARP_BCPACK_OLD_BC7=1`: read the BC7 dictionary's indices as before the
/// fix (skip the word after the widths, 31 indices), for an A/B. Off by
/// default: that reading differs from the console's decoder.
pub fn old_bc7_reading() -> bool {
    std::env::var_os("LARP_BCPACK_OLD_BC7").is_some_and(|v| v == "1")
}

/// Unpacks `src` (BC number `bc`, 1 and 3-7) into `dst`, whose length gives
/// the block count. The stream carries no size: bytes after the last one the
/// lanes need are ignored, a stream that runs out is an error.
pub fn decode(bc: u8, src: &[u8], dst: &mut [u8], tables: &Tables) -> Result<(), Error> {
    let block = match bc {
        1 | 4 => 8,
        3 | 5 | 6 | 7 => 16,
        _ => return Err(Error("unsupported BC format")),
    };
    if dst.is_empty() || !dst.len().is_multiple_of(block) {
        return Err(Error("destination is not a whole number of blocks"));
    }
    let (widths, per): (&[u8], usize) = match bc {
        1 => (&[7, 7, 4, 5, 4, 4, 5, 4, 7, 7, 7, 7], 1),
        3 => (&[3, 3, 7, 5, 5, 5, 5, 4, 5, 4, 7, 7], 2),
        4 => (&[7, 7, 7, 7, 5, 5, 5, 5, 5, 5, 5, 5], 1),
        5 => (&[3, 3, 7, 7, 5, 5, 5, 5, 5, 5, 5, 5], 2),
        6 => (&[3, 3, 7, 7, 7, 4, 4, 4, 5, 5, 5, 7, 7, 7, 7, 4], 2),
        _ => (&[3, 3, 7, 7, 7, 7, 7, 6, 6, 4, 5, 7, 7, 7, 7, 4], 2),
    };
    let mut machine = LaneMachine::new(widths, per, src);
    let t = tables;
    match bc {
        1 => {
            let mut h = init_history(&t.bc1);
            chunk_decode(&mut machine, t, block, dst, |r, o, base| {
                decode_bc1_chunk(t, r, o, &mut h, base);
                Ok(())
            })
        }
        3 => {
            let mut h = init_history(&t.bc3);
            chunk_decode(&mut machine, t, block, dst, |r, o, base| {
                decode_bc3_chunk(t, r, o, &mut h, base);
                Ok(())
            })
        }
        4 => {
            let mut h = init_history(&t.bc4);
            chunk_decode(&mut machine, t, block, dst, |r, o, base| {
                decode_bc4_chunk(t, r, o, &mut h, base);
                Ok(())
            })
        }
        5 => {
            let mut h = init_history(&t.bc5);
            chunk_decode(&mut machine, t, block, dst, |r, o, base| {
                decode_bc5_chunk(t, r, o, &mut h, base);
                Ok(())
            })
        }
        6 => {
            let mut h = init_history(&t.bc6);
            chunk_decode(&mut machine, t, block, dst, |r, o, base| {
                decode_bc6_chunk(r, o, &mut h, base)
            })
        }
        _ => {
            let mut h = init_history(&t.bc7_fast);
            chunk_decode(&mut machine, t, block, dst, |r, o, base| {
                decode_bc7_chunk(t, r, o, &mut h, base)
            })
        }
    }
}

fn chunk_decode(
    machine: &mut LaneMachine<'_>,
    t: &Tables,
    block: usize,
    dst_all: &mut [u8],
    mut step_fn: impl FnMut(&[u8], &mut [u8], usize) -> Result<(), Error>,
) -> Result<(), Error> {
    const CHUNK_BLOCKS: usize = 128;
    let mut records = [0u8; CHUNK_BLOCKS * 32 + 4];
    let stride = machine.stride;
    let blocks = dst_all.len() / block;
    let mut base = 0usize;
    while base < blocks {
        let n = (blocks - base).min(CHUNK_BLOCKS);
        let rec_len = n * stride;
        lanes_advance(machine, t, n, &mut records[..rec_len + 4])?;
        let out_slice = &mut dst_all[base * block..(base + n) * block];
        step_fn(&records[..rec_len], out_slice, base)?;
        base += n;
    }
    Ok(())
}

const SHUF8: [u64; 256] = {
    let mut table = [0u64; 256];
    let mut m = 0usize;
    while m < 256 {
        let mut bytes = [0x80u8; 8];
        let mut idx = 0u8;
        let mut k = 0usize;
        while k < 8 {
            if (m >> k) & 1 != 0 {
                bytes[k] = idx;
                idx += 1;
            }
            k += 1;
        }
        table[m] = u64::from_le_bytes(bytes);
        m += 1;
    }
    table
};

const MASK8: [u64; 256] = {
    let mut table = [0u64; 256];
    let mut m = 0usize;
    while m < 256 {
        let mut bytes = [0u8; 8];
        let mut k = 0usize;
        while k < 8 {
            if (m >> k) & 1 != 0 {
                bytes[k] = 0xff;
            }
            k += 1;
        }
        table[m] = u64::from_le_bytes(bytes);
        m += 1;
    }
    table
};

// Lanes.

struct LaneMachine<'a> {
    x: [u32; 16],
    left: [u32; 16],
    width: [u8; 16],
    model: [u8; 16],
    phase: [u8; 16],
    latch: [u8; 16],
    out: [u8; 16],
    phase3: u16,
    long: u16,
    reset: u16,
    need: u16,
    has_latch: u16,
    has_out: u16,
    stalled: u16,
    done: u16,
    full: u16,
    idle: u32,
    per: usize,
    stride: usize,
    src: &'a [u8],
    src_pos: usize,
}

impl<'a> LaneMachine<'a> {
    fn new(widths: &[u8], per: usize, src: &'a [u8]) -> Self {
        let mut width = [0u8; 16];
        width[..widths.len()].copy_from_slice(widths);
        let full = ((1u32 << widths.len()) - 1) as u16;
        Self {
            x: [0; 16],
            left: [0; 16],
            width,
            model: [0; 16],
            phase: [0; 16],
            latch: [0; 16],
            out: [0; 16],
            phase3: 0,
            long: 0,
            reset: 0,
            need: full,
            has_latch: 0,
            has_out: 0,
            stalled: 0,
            done: 0,
            full,
            idle: 0,
            per,
            stride: widths.len() * per,
            src,
            src_pos: 0,
        }
    }

    #[inline(always)]
    fn step_header(&mut self, j: usize) {
        let bit = 1u16 << j;
        if (self.has_latch & bit) == 0 {
            return;
        }
        self.has_latch &= !bit;
        let b = self.latch[j];
        self.need |= bit;
        match self.phase[j] {
            0 => {
                // The top two bits shrink the alphabet; width >= 3.
                let group = self.width[j].wrapping_sub(b >> 6);
                self.model[j] = group * 16 + (b & 15);
                if b & 0x10 != 0 {
                    self.reset |= bit;
                } else {
                    self.reset &= !bit;
                }
                if b & 0x20 != 0 {
                    self.long |= bit;
                } else {
                    self.long &= !bit;
                }
                self.left[j] = 0;
                self.phase[j] = 1;
            }
            1 if (self.long & bit) != 0 => {
                self.left[j] = u32::from(b);
                self.phase[j] = 2;
            }
            1 => {
                self.left[j] = u32::from(b) + 1;
                self.phase[j] = 3;
                self.phase3 |= bit;
            }
            _ => {
                self.left[j] = (u32::from(b) << 8 | self.left[j]) + 257;
                self.phase[j] = 3;
                self.phase3 |= bit;
            }
        }
    }
}

#[inline(always)]
fn decode_sym_from_bucket(buck: &Bucket, x: u32, slot: u32) -> (u8, u32) {
    let offset = slot.wrapping_sub(u32::from(buck.start));
    let q = ((u64::from(offset) * buck.recip) >> 32) as u32;
    let f = u32::from(buck.freq);
    let sym = u32::from(buck.sym_base) + q;
    let rem = offset.wrapping_sub(q.wrapping_mul(f));
    let next_x = (x >> 16).wrapping_mul(f).wrapping_add(rem);
    (sym as u8, next_x)
}

#[inline(always)]
fn bucket_of_scalar(m: &Model, slot: u32) -> usize {
    let s = slot as i32;
    let t = &m.thresh;
    let mut b = if s > t[3] { 4 } else { 0 };
    b += if s > t[b + 1] { 2 } else { 0 };
    b += if s > t[b] { 1 } else { 0 };
    b + usize::from(s > t[7])
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "bmi1", enable = "bmi2")]
unsafe fn advance_avx2<const LANES: usize, const PER: usize>(
    m: &mut LaneMachine<'_>,
    models: &[Model; MODELS],
    blocks: usize,
    records: &mut [u8],
) -> Result<(), Error> {
    use std::arch::x86_64::{
        __m256i, _mm_blendv_epi8, _mm_cvtsi128_si64, _mm_loadl_epi64, _mm_loadu_si128,
        _mm_set1_epi8, _mm_set_epi64x, _mm_setzero_si128, _mm_shuffle_epi8, _mm_srli_si128,
        _mm_storeu_si128, _mm_unpackhi_epi8, _mm_unpacklo_epi64, _mm_unpacklo_epi8,
        _mm_xor_si128, _mm256_cmpgt_epi32, _mm256_load_si256, _mm256_movemask_epi8,
        _mm256_set1_epi32, _pdep_u32,
    };

    let full = ((1u32 << LANES) - 1) as u16;
    let stride = LANES * PER;
    let total_pos = blocks * PER;
    let mut pos = 0usize;
    let mut at = 0usize;
    let src = m.src;

    let mut x_arr = m.x;
    let mut left_arr = m.left;
    let mut model_arr = m.model;
    let mut phase_arr = m.phase;
    let mut latch_arr = m.latch;
    let mut out_arr = m.out;
    let mut sym_vec = _mm_setzero_si128();
    let mut even_vec = _mm_setzero_si128();
    let mut phase3 = m.phase3;
    let mut long = m.long;
    let mut reset = m.reset;
    let mut need = m.need;
    let mut has_latch = m.has_latch;
    let mut has_out = m.has_out;
    let mut stalled = m.stalled;
    let mut done = m.done;
    let mut idle = m.idle;
    let mut src_pos = m.src_pos;
    let width_arr = m.width;

    struct StepCtx<'a> {
        x: &'a mut [u32; 16],
        left: &'a mut [u32; 16],
        model: &'a [u8; 16],
        phase: &'a mut [u8; 16],
        latch: &'a [u8; 16],
        out: &'a mut [u8; 16],
        has_latch: u16,
        reset: u16,
        phase3: &'a mut u16,
        out_set: &'a mut u16,
        need_set: &'a mut u16,
        latch_clr: &'a mut u16,
    }

    #[inline(always)]
    unsafe fn step_lane_avx2(j: usize, models: &[Model; MODELS], ctx: &mut StepCtx<'_>) {
        let bit = 1u16 << j;
        // SAFETY: `j < 16`.
        let mut x = unsafe { *ctx.x.get_unchecked(j) };
        let has_l = u32::from((ctx.has_latch >> j) & 1);
        let take = u32::from(x < LOW) & has_l;
        // SAFETY: `j < 16`.
        let left = unsafe {
            let l = ctx.left.get_unchecked(j).wrapping_sub(take);
            *ctx.left.get_unchecked_mut(j) = l;
            l
        };
        // SAFETY: `j < 16`.
        let shifted = (x << 8) | u32::from(unsafe { *ctx.latch.get_unchecked(j) });
        x = if take != 0 { shifted } else { x };
        let has_l_after = has_l ^ take;
        *ctx.latch_clr |= (take as u16) << j;
        let left_nz = u16::from(left != 0);
        *ctx.need_set |= (left_nz & ((has_l_after as u16) ^ 1)) << j;

        if x > LOW {
            // SAFETY: `j < 16`, and `model_arr[j] & 127 < 128`.
            let model =
                unsafe { models.get_unchecked(usize::from(*ctx.model.get_unchecked(j)) & 127) };
            let slot = x & 0xffff;
            // SAFETY: `model.thresh` is 32-byte aligned inside `Model`; AVX2 verified by caller.
            let b = unsafe {
                let s = _mm256_set1_epi32(slot as i32);
                let t = _mm256_load_si256(model.thresh.as_ptr().cast::<__m256i>());
                let cmp = _mm256_cmpgt_epi32(s, t);
                let mask = _mm256_movemask_epi8(cmp) as u32;
                ((!mask).trailing_zeros() >> 2) as usize
            };
            // SAFETY: `b <= 8 < BUCKETS`.
            let buck = unsafe { model.buckets.get_unchecked(b) };
            let (sym, next_x) = decode_sym_from_bucket(buck, x, slot);
            // SAFETY: `j < 16`.
            unsafe {
                *ctx.x.get_unchecked_mut(j) = next_x;
                *ctx.out.get_unchecked_mut(j) = sym;
            }
        } else {
            *ctx.out_set &= !bit;
            if left_nz != 0 {
                // SAFETY: `j < 16`.
                unsafe { *ctx.x.get_unchecked_mut(j) = x };
            } else {
                *ctx.phase3 &= !bit;
                // SAFETY: `j < 16`.
                unsafe { *ctx.phase.get_unchecked_mut(j) = 0 };
                *ctx.need_set |= ((has_l_after as u16) ^ 1) << j;
                // SAFETY: `j < 16`.
                unsafe {
                    *ctx.x.get_unchecked_mut(j) = if (ctx.reset & bit) != 0 { 0 } else { x };
                }
            }
        }
    }

    while pos < total_pos {
        let active = (!stalled) & full;
        let mut hdr = active & !phase3;
        while hdr != 0 {
            let j = hdr.trailing_zeros() as usize;
            hdr &= hdr - 1;
            let bit = 1u16 << j;
            if (has_latch & bit) != 0 {
                has_latch &= !bit;
                let b = latch_arr[j];
                need |= bit;
                match phase_arr[j] {
                    0 => {
                        let group = width_arr[j].wrapping_sub(b >> 6);
                        model_arr[j] = group * 16 + (b & 15);
                        if b & 0x10 != 0 {
                            reset |= bit;
                        } else {
                            reset &= !bit;
                        }
                        if b & 0x20 != 0 {
                            long |= bit;
                        } else {
                            long &= !bit;
                        }
                        left_arr[j] = 0;
                        phase_arr[j] = 1;
                    }
                    1 if (long & bit) != 0 => {
                        left_arr[j] = u32::from(b);
                        phase_arr[j] = 2;
                    }
                    1 => {
                        left_arr[j] = u32::from(b) + 1;
                        phase_arr[j] = 3;
                        phase3 |= bit;
                    }
                    _ => {
                        left_arr[j] = (u32::from(b) << 8 | left_arr[j]) + 257;
                        phase_arr[j] = 3;
                        phase3 |= bit;
                    }
                }
            }
        }
        let p3_orig = active & phase3;

        let mut out_set = p3_orig;
        let mut need_set = 0u16;
        let mut latch_clr = 0u16;
        let mut ctx = StepCtx {
            x: &mut x_arr,
            left: &mut left_arr,
            model: &model_arr,
            phase: &mut phase_arr,
            latch: &latch_arr,
            out: &mut out_arr,
            has_latch,
            reset,
            phase3: &mut phase3,
            out_set: &mut out_set,
            need_set: &mut need_set,
            latch_clr: &mut latch_clr,
        };
        if p3_orig == full {
            for j in 0..LANES {
                // SAFETY: `j < LANES <= 16`, AVX2 verified by caller.
                unsafe { step_lane_avx2(j, models, &mut ctx) };
            }
        } else {
            let mut p3 = p3_orig;
            while p3 != 0 {
                let j = p3.trailing_zeros() as usize;
                p3 &= p3 - 1;
                // SAFETY: `j < 16`, AVX2 verified by caller.
                unsafe { step_lane_avx2(j, models, &mut ctx) };
            }
        }
        has_latch &= !latch_clr;
        need = (need & !p3_orig) | need_set;
        has_out |= out_set;

        let waiting = has_out & done;
        let want = need & !waiting;
        let (taken, io_stalled) = if src_pos + 16 <= src.len() {
            let granted = _pdep_u32(0xff, u32::from(want)) as u16;
            let lo = (granted & 0xff) as usize;
            let hi = (granted >> 8) as usize;
            let cnt_lo = lo.count_ones() as usize;
            let cnt_hi = hi.count_ones() as usize;
            // SAFETY: `lo < 256`, `hi < 256`, and `src_pos + 16 <= src.len()` so both 8-byte loads are in bounds.
            unsafe {
                let shuf_lo = *SHUF8.get_unchecked(lo);
                let shuf_hi = *SHUF8.get_unchecked(hi);
                let shuf_vec = _mm_set_epi64x(shuf_hi as i64, shuf_lo as i64);
                let src_lo = _mm_loadl_epi64(src.as_ptr().add(src_pos).cast());
                let src_hi = _mm_loadl_epi64(src.as_ptr().add(src_pos + cnt_lo).cast());
                let res_lo = _mm_shuffle_epi8(src_lo, shuf_vec);
                let res_hi = _mm_shuffle_epi8(src_hi, _mm_srli_si128::<8>(shuf_vec));
                let new_bytes = _mm_unpacklo_epi64(res_lo, res_hi);
                let blend_mask = _mm_xor_si128(shuf_vec, _mm_set1_epi8(-128));
                let cur_latch = _mm_loadu_si128(latch_arr.as_ptr().cast());
                let updated = _mm_blendv_epi8(cur_latch, new_bytes, blend_mask);
                _mm_storeu_si128(latch_arr.as_mut_ptr().cast(), updated);
            }
            let taken = cnt_lo + cnt_hi;
            src_pos += taken;
            has_latch |= granted;
            (taken, want & !granted)
        } else {
            let mut g = want;
            let mut taken = 0usize;
            let mut granted = 0u16;
            let mut io_s = 0u16;
            while g != 0 {
                let j = g.trailing_zeros() as usize;
                g &= g - 1;
                if taken < ROUND_BYTES {
                    if src_pos < src.len() {
                        latch_arr[j] = src[src_pos];
                        src_pos += 1;
                        taken += 1;
                        granted |= 1u16 << j;
                    }
                } else {
                    io_s |= 1u16 << j;
                }
            }
            has_latch |= granted;
            (taken, io_s)
        };

        stalled = io_stalled | waiting;
        let deliver = has_out & !stalled;
        let moved = deliver != 0;
        has_out &= !deliver;
        done |= deliver;
        if deliver != 0 {
            let d_lo = (deliver & 0xff) as usize;
            let d_hi = (deliver >> 8) as usize;
            // SAFETY: `d_lo < 256`, `d_hi < 256`, `out_arr` is 16 bytes.
            unsafe {
                let d_mask = _mm_set_epi64x(
                    *MASK8.get_unchecked(d_hi) as i64,
                    *MASK8.get_unchecked(d_lo) as i64,
                );
                let out_vec = _mm_loadu_si128(out_arr.as_ptr().cast());
                sym_vec = _mm_blendv_epi8(sym_vec, out_vec, d_mask);
            }
        }
        if done == full {
            done = 0;
            idle = 0;
            if PER == 1 {
                // SAFETY: caller provides `records` with 4 bytes trailing pad, so 16-byte write at `at` (`at + 12 + 4 <= records.len()`) is in bounds.
                unsafe {
                    _mm_storeu_si128(records.as_mut_ptr().add(at).cast(), sym_vec);
                }
                at += stride;
                pos += 1;
            } else {
                if (pos & 1) == 0 {
                    even_vec = sym_vec;
                } else {
                    let lo = _mm_unpacklo_epi8(even_vec, sym_vec);
                    let hi = _mm_unpackhi_epi8(even_vec, sym_vec);
                    // SAFETY: `at + stride <= records.len()` (`stride` is 24 or 32; `records` has +4 slack).
                    unsafe {
                        let dst = records.as_mut_ptr().add(at);
                        _mm_storeu_si128(dst.cast(), lo);
                        if stride == 32 {
                            _mm_storeu_si128(dst.add(16).cast(), hi);
                        } else {
                            std::ptr::write_unaligned(
                                dst.add(16).cast::<i64>(),
                                _mm_cvtsi128_si64(hi),
                            );
                        }
                    }
                    at += stride;
                }
                pos += 1;
            }
        } else if taken > 0 || moved {
            idle = 0;
        } else {
            idle += 1;
            if idle > 3 {
                return Err(Error("the stream ends early or is corrupt"));
            }
        }
    }

    m.x = x_arr;
    m.left = left_arr;
    m.model = model_arr;
    m.phase = phase_arr;
    m.latch = latch_arr;
    m.out = out_arr;
    m.phase3 = phase3;
    m.long = long;
    m.reset = reset;
    m.need = need;
    m.has_latch = has_latch;
    m.has_out = has_out;
    m.stalled = stalled;
    m.done = done;
    m.idle = idle;
    m.src_pos = src_pos;
    Ok(())
}

fn advance_scalar(
    m: &mut LaneMachine<'_>,
    models: &[Model; MODELS],
    blocks: usize,
    records: &mut [u8],
) -> Result<(), Error> {
    let total_pos = blocks * m.per;
    let mut pos = 0usize;
    let mut at = 0usize;
    let full = m.full;
    let per = m.per;
    let stride = m.stride;
    let src = m.src;

    while pos < total_pos {
        let active = (!m.stalled) & full;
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
            let shifted = (x << 8) | u32::from(m.latch[j]);
            x = if take != 0 { shifted } else { x };
            let has_l_after = has_l ^ take;
            latch_clr |= (take as u16) << j;
            let left_nz = u16::from(left != 0);
            need_set |= (left_nz & ((has_l_after as u16) ^ 1)) << j;

            if x > LOW {
                let model = &models[usize::from(m.model[j]) & 127];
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
                if m.src_pos < src.len() {
                    m.latch[j] = src[m.src_pos];
                    m.src_pos += 1;
                    taken += 1;
                    granted |= 1u16 << j;
                }
            } else {
                io_stalled |= 1u16 << j;
            }
        }
        m.has_latch |= granted;
        m.stalled = io_stalled | waiting;

        let mut deliver = m.has_out & !m.stalled;
        let moved = deliver != 0;
        m.has_out &= !deliver;
        m.done |= deliver;
        while deliver != 0 {
            let j = deliver.trailing_zeros() as usize;
            deliver &= deliver - 1;
            records[at + j * per] = m.out[j];
        }
        if m.done == full {
            pos += 1;
            at += if per == 1 {
                stride
            } else if pos.is_multiple_of(per) {
                stride - per + 1
            } else {
                1
            };
            m.done = 0;
            m.idle = 0;
        } else if taken > 0 || moved {
            m.idle = 0;
        } else {
            m.idle += 1;
            if m.idle > 3 {
                return Err(Error("the stream ends early or is corrupt"));
            }
        }
    }
    Ok(())
}

fn lanes_advance(
    machine: &mut LaneMachine<'_>,
    t: &Tables,
    blocks: usize,
    records: &mut [u8],
) -> Result<(), Error> {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("bmi1")
        && std::arch::is_x86_feature_detected!("bmi2")
    {
        // SAFETY: runtime AVX2/BMI1/BMI2 check succeeded above.
        return unsafe {
            match (machine.full, machine.per) {
                (0x0fff, 1) => advance_avx2::<12, 1>(machine, &t.models, blocks, records),
                (0x0fff, _) => advance_avx2::<12, 2>(machine, &t.models, blocks, records),
                _ => advance_avx2::<16, 2>(machine, &t.models, blocks, records),
            }
        };
    }
    advance_scalar(machine, &t.models, blocks, records)
}

#[cfg(test)]
fn lanes(
    t: &Tables,
    widths: &[u8],
    per: usize,
    blocks: usize,
    src: &[u8],
    records: &mut [u8],
) -> Result<(), Error> {
    let mut machine = LaneMachine::new(widths, per, src);
    lanes_advance(&mut machine, t, blocks, records)
}

// Blocks.

const SPREAD4: [u8; 16] = {
    let mut t = [0u8; 16];
    let mut v = 0usize;
    while v < 16 {
        t[v] = ((v & 1) | ((v & 2) << 1) | ((v & 4) << 2) | ((v & 8) << 3)) as u8;
        v += 1;
    }
    t
};

const ZZ_U8: [u8; 256] = {
    let mut t = [0u8; 256];
    let mut v = 0usize;
    while v < 256 {
        let b = v as u8;
        t[v] = (b >> 1) ^ (b & 1).wrapping_neg();
        v += 1;
    }
    t
};

const ZZ_SHIFT: [[u8; 256]; 9] = {
    let mut t = [[0u8; 256]; 9];
    let mut p = 1usize;
    while p <= 8 {
        let mut v = 0usize;
        while v < 256 {
            t[p][v] = ZZ_U8[v].wrapping_shl(8 - p as u32);
            v += 1;
        }
        p += 1;
    }
    t
};

const BC1_BYTE_CODE: [u8; 256] = {
    const CODE: [u8; 4] = [0, 2, 3, 1];
    let mut t = [0u8; 256];
    let mut b = 0usize;
    while b < 256 {
        t[b] = CODE[b & 3]
            | (CODE[(b >> 2) & 3] << 2)
            | (CODE[(b >> 4) & 3] << 4)
            | (CODE[(b >> 6) & 3] << 6);
        b += 1;
    }
    t
};

const BC4_PAIR_CODE: [u8; 256] = {
    const CODE: [u8; 8] = [0, 2, 3, 4, 5, 6, 7, 1];
    let mut t = [0u8; 256];
    let mut b = 0usize;
    while b < 256 {
        t[b] = CODE[b & 7] | (CODE[(b >> 4) & 7] << 3);
        b += 1;
    }
    t
};

/// For `(bits - 2)` in `0..3`, `odd_first` in `0..2`, and byte `0..256`:
/// packed pair of zigzagged 4-bit residuals left-aligned to 8 bits.
const NIBBLES_LUT: [[[u16; 256]; 2]; 3] = {
    let mut t = [[[0u16; 256]; 2]; 3];
    let mut bi = 0usize;
    while bi < 3 {
        let sh = (8 - (bi + 2)) as u32;
        let mut b = 0usize;
        while b < 256 {
            let v = b as u8;
            let mut e = 0u8;
            let mut o = 0u8;
            let mut k = 0u8;
            while k < 4 {
                e |= ((v >> (2 * k)) & 1) << k;
                o |= ((v >> (2 * k + 1)) & 1) << k;
                k += 1;
            }
            let ze = ((e >> 1) ^ (e & 1).wrapping_neg()).wrapping_shl(sh);
            let zo = ((o >> 1) ^ (o & 1).wrapping_neg()).wrapping_shl(sh);
            t[bi][0][b] = u16::from_le_bytes([ze, zo]);
            t[bi][1][b] = u16::from_le_bytes([zo, ze]);
            b += 1;
        }
        bi += 1;
    }
    t
};

const M_565: u64 = u64::from_le_bytes([0x1f, 0x3f, 0x1f, 0x1f, 0x3f, 0x1f, 0, 0]);

#[inline(always)]
fn references(s: &[u8], paired: bool) -> (usize, usize) {
    let (d, ix) = if paired {
        (
            SPREAD4[usize::from(s[0] & 15)] | (SPREAD4[usize::from(s[1] & 15)] << 1),
            SPREAD4[usize::from(s[2] & 15)] | (SPREAD4[usize::from(s[3] & 15)] << 1),
        )
    } else {
        (s[0], s[1])
    };
    let delta = (d >> 1) ^ (d & 1).wrapping_neg();
    (usize::from(ix.wrapping_add(delta)), usize::from(ix))
}

/// Pre-seeds the 256-entry ring buffer so `(i - r) & 255` reads dictionary
/// entry `r - i - 1` whenever `r > i` (`r` in `1..=255`).
fn init_history<T: Copy + Default>(dict: &[T]) -> [T; HISTORY] {
    let mut history = [T::default(); HISTORY];
    for (k, &entry) in dict.iter().enumerate() {
        history[HISTORY - 1 - k] = entry;
    }
    history
}

#[inline(always)]
fn add_2bit_16(a: u32, b: u32) -> u32 {
    let lo = (a & 0x5555_5555).wrapping_add(b & 0x5555_5555);
    lo ^ ((a ^ b) & 0xaaaa_aaaa)
}

#[inline(always)]
fn pack_bc1_block(ep: &[u8; 8], ix: u32, out: &mut [u8]) {
    let c0 = (u16::from(ep[0]) << 11) | (u16::from(ep[1]) << 5) | u16::from(ep[2]);
    let c1 = (u16::from(ep[3]) << 11) | (u16::from(ep[4]) << 5) | u16::from(ep[5]);
    let ix_b = ix.to_le_bytes();
    let coded = [
        BC1_BYTE_CODE[usize::from(ix_b[0])],
        BC1_BYTE_CODE[usize::from(ix_b[1])],
        BC1_BYTE_CODE[usize::from(ix_b[2])],
        BC1_BYTE_CODE[usize::from(ix_b[3])],
    ];
    out[..2].copy_from_slice(&c0.to_le_bytes());
    out[2..4].copy_from_slice(&c1.to_le_bytes());
    out[4..8].copy_from_slice(&coded);
}

#[inline(always)]
fn pack_bc4_block(e0: u8, e1: u8, ix: u64, out: &mut [u8]) {
    let b = ix.to_le_bytes();
    let bits = u64::from(BC4_PAIR_CODE[usize::from(b[0])])
        | (u64::from(BC4_PAIR_CODE[usize::from(b[1])]) << 6)
        | (u64::from(BC4_PAIR_CODE[usize::from(b[2])]) << 12)
        | (u64::from(BC4_PAIR_CODE[usize::from(b[3])]) << 18)
        | (u64::from(BC4_PAIR_CODE[usize::from(b[4])]) << 24)
        | (u64::from(BC4_PAIR_CODE[usize::from(b[5])]) << 30)
        | (u64::from(BC4_PAIR_CODE[usize::from(b[6])]) << 36)
        | (u64::from(BC4_PAIR_CODE[usize::from(b[7])]) << 42);
    let v = u64::from(e0 ^ 0x80) | (u64::from(e1 ^ 0x80) << 8) | (bits << 16);
    out[..8].copy_from_slice(&v.to_le_bytes());
}

#[inline(always)]
fn pack_pairs_3bit(pair_lut: &[u8; 64], s: &[u8]) -> u64 {
    u64::from_le_bytes([
        pair_lut[usize::from(s[0] & 63)],
        pair_lut[usize::from(s[1] & 63)],
        pair_lut[usize::from(s[2] & 63)],
        pair_lut[usize::from(s[3] & 63)],
        pair_lut[usize::from(s[4] & 63)],
        pair_lut[usize::from(s[5] & 63)],
        pair_lut[usize::from(s[6] & 63)],
        pair_lut[usize::from(s[7] & 63)],
    ])
}

#[inline(always)]
fn pack_quads_2bit(quad_lut: &[u32; 256], s: &[u8]) -> u32 {
    quad_lut[usize::from(s[0])]
        | (quad_lut[usize::from(s[1])] << 4)
        | (quad_lut[usize::from(s[2])] << 16)
        | (quad_lut[usize::from(s[3])] << 20)
}

fn decode_bc1_chunk(
    t: &Tables,
    records: &[u8],
    out: &mut [u8],
    history: &mut [Bc1Hist; HISTORY],
    base_i: usize,
) {
    for (k, (s, block)) in records.chunks_exact(12).zip(out.chunks_exact_mut(8)).enumerate() {
        let i = base_i + k;
        let (ep_r, ix_r) = references(s, false);
        let ep_ref = if ep_r == 0 {
            0u64
        } else {
            u64::from_le_bytes(history[i.wrapping_sub(ep_r) & 255].ep)
        };
        let ix_ref = if ix_r == 0 {
            0u32
        } else {
            history[i.wrapping_sub(ix_r) & 255].ix
        };
        let res_ep = u64::from_le_bytes([
            ZZ_U8[usize::from(s[2])],
            ZZ_U8[usize::from(s[3])],
            ZZ_U8[usize::from(s[4])],
            ZZ_U8[usize::from(s[5])],
            ZZ_U8[usize::from(s[6])],
            ZZ_U8[usize::from(s[7])],
            0,
            0,
        ]) & M_565;
        let ep = ep_ref.wrapping_add(res_ep) & M_565;
        let ix = add_2bit_16(pack_quads_2bit(&t.quad1, &s[8..12]), ix_ref);
        let ep_bytes = ep.to_le_bytes();
        history[i & 255] = Bc1Hist { ep: ep_bytes, ix };
        pack_bc1_block(&ep_bytes, ix, block);
    }
}

fn decode_bc3_chunk(
    t: &Tables,
    records: &[u8],
    out: &mut [u8],
    history: &mut [Bc3Hist; HISTORY],
    base_i: usize,
) {
    for (k, (s, block)) in records.chunks_exact(24).zip(out.chunks_exact_mut(16)).enumerate() {
        let i = base_i + k;
        let (ep_r, ix_r) = references(s, true);
        let ep_ref = if ep_r == 0 {
            [0u8; 8]
        } else {
            history[i.wrapping_sub(ep_r) & 255].ep
        };
        let (ix_a_ref, ix_c_ref) = if ix_r == 0 {
            (0u64, 0u32)
        } else {
            let h = &history[i.wrapping_sub(ix_r) & 255];
            (h.ix_a, h.ix_c)
        };
        let res_rgb = u64::from_le_bytes([
            ZZ_U8[usize::from(s[14])],
            ZZ_U8[usize::from(s[16])],
            ZZ_U8[usize::from(s[18])],
            ZZ_U8[usize::from(s[15])],
            ZZ_U8[usize::from(s[17])],
            ZZ_U8[usize::from(s[19])],
            0,
            0,
        ]) & M_565;
        let rgb = (u64::from_le_bytes(ep_ref) & M_565).wrapping_add(res_rgb) & M_565;
        let mut ep = rgb.to_le_bytes();
        ep[6] = ep_ref[6].wrapping_add(ZZ_U8[usize::from(s[4])]);
        ep[7] = ep_ref[7].wrapping_add(ZZ_U8[usize::from(s[5])]);
        let ix_a = pack_pairs_3bit(&t.pair3a, &s[6..14]).wrapping_add(ix_a_ref)
            & 0x7777_7777_7777_7777;
        let ix_c = add_2bit_16(pack_quads_2bit(&t.quad3c, &s[20..24]), ix_c_ref);
        history[i & 255] = Bc3Hist { ep, ix_a, ix_c };
        pack_bc4_block(ep[6], ep[7], ix_a, &mut block[..8]);
        pack_bc1_block(&ep, ix_c, &mut block[8..]);
    }
}

fn decode_bc4_chunk(
    t: &Tables,
    records: &[u8],
    out: &mut [u8],
    history: &mut [Bc4Hist; HISTORY],
    base_i: usize,
) {
    for (k, (s, block)) in records.chunks_exact(12).zip(out.chunks_exact_mut(8)).enumerate() {
        let i = base_i + k;
        let (ep_r, ix_r) = references(s, false);
        let ep_ref = if ep_r == 0 {
            [0u8; 2]
        } else {
            history[i.wrapping_sub(ep_r) & 255].ep
        };
        let ix_ref = if ix_r == 0 {
            0u64
        } else {
            history[i.wrapping_sub(ix_r) & 255].ix
        };
        let ep = [
            ep_ref[0].wrapping_add(ZZ_U8[usize::from(s[2])]),
            ep_ref[1].wrapping_add(ZZ_U8[usize::from(s[3])]),
        ];
        let ix = pack_pairs_3bit(&t.pair4, &s[4..12]).wrapping_add(ix_ref)
            & 0x7777_7777_7777_7777;
        history[i & 255] = Bc4Hist { ep, ix };
        pack_bc4_block(ep[0], ep[1], ix, block);
    }
}

fn decode_bc5_chunk(
    t: &Tables,
    records: &[u8],
    out: &mut [u8],
    history: &mut [Bc5Hist; HISTORY],
    base_i: usize,
) {
    for (k, (s, block)) in records.chunks_exact(24).zip(out.chunks_exact_mut(16)).enumerate() {
        let i = base_i + k;
        let (ep_r, ix_r) = references(s, true);
        let ep_ref = if ep_r == 0 {
            [0u8; 4]
        } else {
            history[i.wrapping_sub(ep_r) & 255].ep
        };
        let (ix0_ref, ix1_ref) = if ix_r == 0 {
            (0u64, 0u64)
        } else {
            let h = &history[i.wrapping_sub(ix_r) & 255];
            (h.ix0, h.ix1)
        };
        let ep = [
            ep_ref[0].wrapping_add(ZZ_U8[usize::from(s[4])]),
            ep_ref[1].wrapping_add(ZZ_U8[usize::from(s[5])]),
            ep_ref[2].wrapping_add(ZZ_U8[usize::from(s[6])]),
            ep_ref[3].wrapping_add(ZZ_U8[usize::from(s[7])]),
        ];
        let ix0 = pack_pairs_3bit(&t.pair5, &s[8..16]).wrapping_add(ix0_ref)
            & 0x7777_7777_7777_7777;
        let ix1 = pack_pairs_3bit(&t.pair5, &s[16..24]).wrapping_add(ix1_ref)
            & 0x7777_7777_7777_7777;
        history[i & 255] = Bc5Hist { ep, ix0, ix1 };
        pack_bc4_block(ep[0], ep[1], ix0, &mut block[..8]);
        pack_bc4_block(ep[2], ep[3], ix1, &mut block[8..]);
    }
}

#[inline(always)]
fn load_nibbles_16(s: &[u8; 8], bits: u8) -> [u8; 16] {
    let lut = &NIBBLES_LUT[usize::from(bits - 2)];
    let words = [
        lut[1][usize::from(s[0])],
        lut[1][usize::from(s[1])],
        lut[1][usize::from(s[2])],
        lut[1][usize::from(s[3])],
        lut[1][usize::from(s[4])],
        lut[1][usize::from(s[5])],
        lut[0][usize::from(s[6])],
        lut[0][usize::from(s[7])],
    ];
    let mut out = [0u8; 16];
    for (k, &w) in words.iter().enumerate() {
        out[2 * k..2 * k + 2].copy_from_slice(&w.to_le_bytes());
    }
    out
}

/// Little-endian bit writer for one 128-bit block.
#[derive(Default)]
struct Bits {
    v: u128,
    at: u32,
}

impl Bits {
    #[inline(always)]
    fn put(&mut self, value: u64, n: u32) {
        if n > 0 && self.at < 128 {
            self.v |= (u128::from(value) & ((1u128 << n) - 1)) << self.at;
        }
        self.at += n;
    }

    #[inline(always)]
    fn put_masked(&mut self, value: u64, n: u32) {
        self.v |= u128::from(value) << self.at;
        self.at += n;
    }
}

// BC7.

/// Public BC7 anchor indices: second subset of two; second and third of three.
const ANCHOR2: [u8; 64] = [
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 2, 8, 2, 2, 8, 8, 15, 2, 8,
    2, 2, 8, 8, 2, 2, 15, 15, 6, 8, 2, 8, 15, 15, 2, 8, 2, 2, 2, 15, 15, 6, 6, 2, 6, 8, 15, 15, 2,
    2, 15, 15, 15, 15, 15, 2, 2, 15,
];
const ANCHOR3A: [u8; 64] = [
    3, 3, 15, 15, 8, 3, 15, 15, 8, 8, 6, 6, 6, 5, 3, 3, 3, 3, 8, 15, 3, 3, 6, 10, 5, 8, 8, 6, 8, 5,
    15, 15, 8, 15, 3, 5, 6, 10, 8, 15, 15, 3, 15, 5, 15, 15, 15, 15, 3, 15, 5, 5, 5, 8, 5, 10, 5,
    10, 8, 13, 15, 12, 3, 3,
];
const ANCHOR3B: [u8; 64] = [
    15, 8, 8, 3, 15, 15, 3, 8, 15, 15, 15, 15, 15, 15, 15, 8, 15, 8, 15, 3, 15, 8, 15, 8, 3, 15, 6,
    10, 15, 15, 10, 8, 15, 3, 15, 10, 10, 8, 9, 10, 6, 15, 8, 15, 3, 6, 6, 8, 15, 3, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 3, 15, 15, 8,
];

/// Anchor bitmask in nibble-packed 64-bit representation: bit `4 * a` is 1 for each anchor `a`.
const BC7_DROP_MASK: [[u64; 64]; 3] = {
    let mut t = [[0u64; 64]; 3];
    let mut p = 0usize;
    while p < 64 {
        t[0][p] = 1u64;
        t[1][p] = 1u64 | (1u64 << (4 * ANCHOR2[p] as u32));
        t[2][p] = 1u64
            | (1u64 << (4 * ANCHOR3A[p] as u32))
            | (1u64 << (4 * ANCHOR3B[p] as u32));
        p += 1;
    }
    t
};

/// Anchor bitmask (`u16`) per `(subsets - 1, part)`.
const BC7_ANCHOR_BITS: [[u16; 64]; 3] = {
    let mut t = [[0u16; 64]; 3];
    let mut p = 0usize;
    while p < 64 {
        t[0][p] = 1u16;
        t[1][p] = 1u16 | (1u16 << ANCHOR2[p]);
        t[2][p] = 1u16 | (1u16 << ANCHOR3A[p]) | (1u16 << ANCHOR3B[p]);
        p += 1;
    }
    t
};

/// Endpoint bits of R G B A per mode (public), before p-bits and rotation.
const BC7_BITS: [[u8; 4]; 8] = [
    [4, 4, 4, 0],
    [6, 6, 6, 0],
    [5, 5, 5, 0],
    [7, 7, 7, 0],
    [5, 5, 5, 6],
    [7, 7, 7, 8],
    [7, 7, 7, 7],
    [5, 5, 5, 5],
];
/// Index bits of the primary and secondary sets per mode.
const BC7_INDEX: [[u8; 2]; 8] = [
    [3, 0],
    [3, 0],
    [2, 0],
    [2, 0],
    [3, 2],
    [2, 2],
    [4, 0],
    [2, 0],
];

const fn pbits(mode: u16) -> bool {
    matches!(mode, 0 | 1 | 3 | 6 | 7)
}

#[derive(Clone, Copy)]
struct Bc7ModeInfo {
    prec: [u8; 4],
    order: [u8; 4],
    col_mask: u64,
}

const BC7_INFO: [Bc7ModeInfo; 32] = {
    let mut t = [Bc7ModeInfo {
        prec: [0; 4],
        order: [0, 1, 2, 3],
        col_mask: 0,
    }; 32];
    let mut idx = 0usize;
    while idx < 32 {
        let mode = (idx & 7) as u16;
        let rot = (idx >> 3) & 3;
        let mut p = BC7_BITS[mode as usize];
        let mut order = [0u8, 1, 2, 3];
        if rot != 0 {
            let tmp = p[3];
            p[3] = p[rot - 1];
            p[rot - 1] = tmp;
            let o = order[3];
            order[3] = order[rot - 1];
            order[rot - 1] = o;
        } else if pbits(mode) {
            p[0] += 1;
        }
        let mut m = [0u8; 8];
        let mut c = 0usize;
        while c < 8 {
            let pc = p[c / 2];
            m[c] = if pc == 0 {
                0
            } else {
                0xffu8.wrapping_shl(8 - pc as u32)
            };
            c += 1;
        }
        t[idx] = Bc7ModeInfo {
            prec: p,
            order,
            col_mask: u64::from_le_bytes(m),
        };
        idx += 1;
    }
    t
};

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "bmi2")]
unsafe fn pack_bc7_ix_bmi2(ix: &[u8; 16], bits: u8, drop_mask: u64) -> u64 {
    use std::arch::x86_64::{
        _mm_and_si128, _mm_cvtsi128_si64, _mm_cvtsi32_si128, _mm_loadu_si128, _mm_or_si128,
        _mm_packus_epi16, _mm_set1_epi16, _mm_setzero_si128, _mm_srl_epi16, _pext_u64,
    };
    // SAFETY: `ix` is a valid 16-byte array.
    let v = unsafe { _mm_loadu_si128(ix.as_ptr().cast()) };
    let sh_e = _mm_cvtsi32_si128(i32::from(8 - bits));
    let sh_o = _mm_cvtsi32_si128(i32::from(12 - bits));
    let even = _mm_and_si128(_mm_srl_epi16(v, sh_e), _mm_set1_epi16(0x000f));
    let odd = _mm_and_si128(_mm_srl_epi16(v, sh_o), _mm_set1_epi16(0x00f0));
    let nib = _mm_cvtsi128_si64(_mm_packus_epi16(
        _mm_or_si128(even, odd),
        _mm_setzero_si128(),
    )) as u64;
    let base = match bits {
        2 => 0x3333_3333_3333_3333u64,
        3 => 0x7777_7777_7777_7777u64,
        _ => 0xffff_ffff_ffff_ffffu64,
    };
    let keep = base ^ (drop_mask << (bits - 1));
    _pext_u64(nib, keep)
}

#[inline(always)]
fn bc7_pack_header_and_eps(h: &Bc7Hist, info: Bc7ModeInfo) -> Bits {
    let ctrl = h.ctrl;
    let mode = ctrl & 7;
    let subsets = usize::from((ctrl & 0xff) >> 6);
    let part = usize::from((ctrl >> 8) & 63);
    let rot = usize::from((ctrl >> 3) & 3);
    let mut w = Bits::default();
    w.put_masked(1 << mode, u32::from(mode) + 1);
    match mode {
        0 => w.put_masked(part as u64, 4),
        1 | 2 | 3 | 7 => w.put_masked(part as u64, 6),
        4 => {
            w.put_masked(rot as u64, 2);
            w.put_masked(u64::from((ctrl >> 5) & 1), 1);
        }
        5 => w.put_masked(rot as u64, 2),
        _ => {}
    }
    let ends = 2 * subsets;
    let has_pbits = pbits(mode);
    for &ch_u8 in &info.order {
        let ch = usize::from(ch_u8);
        let p = info.prec[ch];
        if p == 0 {
            continue;
        }
        let sh = u32::from(8 - p);
        let drop = u32::from(ch == 0 && has_pbits);
        let shift = sh + drop;
        let width = u32::from(p) - drop;
        for e in 0..ends {
            w.put_masked(u64::from(h.rows[e / 2][2 * ch + (e & 1)] >> shift), width);
        }
    }
    if mode == 1 {
        let sh = u32::from(8 - info.prec[0]);
        for row in 0..subsets {
            w.put_masked(u64::from((h.rows[row][0] >> sh) & 1), 1);
        }
    } else if has_pbits {
        let sh = u32::from(8 - info.prec[0]);
        for e in 0..ends {
            w.put_masked(u64::from((h.rows[e / 2][e & 1] >> sh) & 1), 1);
        }
    }
    w
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "bmi2")]
unsafe fn decode_bc7_chunk_avx2(
    t: &Tables,
    records: &[u8],
    out: &mut [u8],
    history: &mut [Bc7Hist; HISTORY],
    base_i: usize,
) -> Result<(), Error> {
    use std::arch::x86_64::{_mm_add_epi8, _mm_and_si128, _mm_loadu_si128, _mm_set1_epi8, _mm_storeu_si128};

    for (k, (s, block)) in records.chunks_exact(32).zip(out.chunks_exact_mut(16)).enumerate() {
        let i = base_i + k;
        let (ep_ref, ix_ref) = references(s, true);
        let ctrl = t.ctrl7[usize::from(s[31] & 15) << 5 | usize::from(s[30] & 31)];
        if ctrl == 0 {
            return Err(Error("unused BC7 control code"));
        }
        let mode = usize::from(ctrl & 7);
        let subsets = usize::from((ctrl & 0xff) >> 6);
        let info = BC7_INFO[usize::from(ctrl & 31)];
        let three = subsets == 3;
        let or0 = |v: u8| if three { 0 } else { v };
        let if3 = |v: u8| if three { v } else { 0 };
        let stored = [
            [s[4], s[5], s[6], s[7], s[8], s[9], or0(s[10]), or0(s[11])],
            [
                s[12],
                s[13],
                s[14],
                s[15],
                s[16],
                s[17],
                or0(s[18]),
                or0(s[19]),
            ],
            [
                s[20],
                s[21],
                if3(s[10]),
                if3(s[11]),
                if3(s[18]),
                if3(s[19]),
                0,
                0,
            ],
        ];
        let mut h = Bc7Hist {
            ctrl,
            bits: BC7_INDEX[mode],
            ..Default::default()
        };
        let (r_subsets, r_rows) = if ep_ref == 0 {
            (0usize, [[0u8; 8]; 3])
        } else {
            let r = &history[i.wrapping_sub(ep_ref) & 255];
            (usize::from((r.ctrl & 0xff) >> 6), r.rows)
        };
        let common = subsets.min(r_subsets);
        let p = info.prec;
        let columns = if p[3] > 0 { 8 } else { 6 };
        for row in 0..subsets {
            let base = u64::from_le_bytes(r_rows[if row < common { row } else { 0 }]) & info.col_mask;
            let st = &stored[row];
            let res = [
                ZZ_SHIFT[usize::from(p[0])][usize::from(st[0])],
                ZZ_SHIFT[usize::from(p[0])][usize::from(st[1])],
                ZZ_SHIFT[usize::from(p[1])][usize::from(st[2])],
                ZZ_SHIFT[usize::from(p[1])][usize::from(st[3])],
                ZZ_SHIFT[usize::from(p[2])][usize::from(st[4])],
                ZZ_SHIFT[usize::from(p[2])][usize::from(st[5])],
                if columns > 6 {
                    ZZ_SHIFT[usize::from(p[3])][usize::from(st[6])]
                } else {
                    0
                },
                if columns > 6 {
                    ZZ_SHIFT[usize::from(p[3])][usize::from(st[7])]
                } else {
                    0
                },
            ];
            let base_bytes = base.to_le_bytes();
            for c in 0..columns {
                h.rows[row][c] = base_bytes[c].wrapping_add(res[c]);
            }
        }

        let (rx_bits, rx_ix) = if ix_ref == 0 {
            ([0u8; 2], &[[0u8; 16]; 2])
        } else {
            let rx = &history[i.wrapping_sub(ix_ref) & 255];
            (rx.bits, &rx.ix)
        };
        let bits = h.bits;
        let s0_bytes = [s[22], s[23], s[24], s[25], s[26], s[27], s[28], s[29]];
        let cur0 = load_nibbles_16(&s0_bytes, bits[0]);
        // SAFETY: `cur0`, `rx_ix[0]`, and `h.ix[0]` are 16-byte arrays.
        unsafe {
            let cur_v = _mm_loadu_si128(cur0.as_ptr().cast());
            let sum_v = if rx_bits[0] != 0 {
                _mm_add_epi8(cur_v, _mm_loadu_si128(rx_ix[0].as_ptr().cast()))
            } else {
                cur_v
            };
            let mask_v = _mm_set1_epi8((0xffu8 << (8 - bits[0])) as i8);
            _mm_storeu_si128(h.ix[0].as_mut_ptr().cast(), _mm_and_si128(sum_v, mask_v));
        }
        if bits[1] != 0 {
            let s1_bytes = [s[12], s[13], s[14], s[15], s[16], s[17], s[20], s[21]];
            let cur1 = load_nibbles_16(&s1_bytes, bits[1]);
            // SAFETY: `cur1`, `rx_ix[1]`, and `h.ix[1]` are 16-byte arrays.
            unsafe {
                let cur_v = _mm_loadu_si128(cur1.as_ptr().cast());
                let sum_v = if rx_bits[1] != 0 {
                    _mm_add_epi8(cur_v, _mm_loadu_si128(rx_ix[1].as_ptr().cast()))
                } else {
                    cur_v
                };
                let mask_v = _mm_set1_epi8((0xffu8 << (8 - bits[1])) as i8);
                _mm_storeu_si128(h.ix[1].as_mut_ptr().cast(), _mm_and_si128(sum_v, mask_v));
            }
        }
        history[i & 255] = h;

        let mut w = bc7_pack_header_and_eps(&h, info);
        let part = usize::from((ctrl >> 8) & 63);
        let drop0 = BC7_DROP_MASK[subsets - 1][part];
        match mode {
            4 => {
                // SAFETY: AVX2+BMI2 verified by caller.
                let p1 = unsafe { pack_bc7_ix_bmi2(&h.ix[1], bits[1], 1) };
                w.put_masked(p1, 31);
                let p0 = unsafe { pack_bc7_ix_bmi2(&h.ix[0], bits[0], drop0) };
                w.put_masked(p0, 47);
            }
            5 => {
                // SAFETY: AVX2+BMI2 verified by caller.
                let p0 = unsafe { pack_bc7_ix_bmi2(&h.ix[0], bits[0], drop0) };
                w.put_masked(p0, 31);
                let p1 = unsafe { pack_bc7_ix_bmi2(&h.ix[1], bits[1], 1) };
                w.put_masked(p1, 31);
            }
            _ => {
                // SAFETY: AVX2+BMI2 verified by caller.
                let p0 = unsafe { pack_bc7_ix_bmi2(&h.ix[0], bits[0], drop0) };
                let n0 = 16 * u32::from(bits[0]) - subsets as u32;
                w.put_masked(p0, n0);
            }
        }
        block.copy_from_slice(&w.v.to_le_bytes());
    }
    Ok(())
}

fn decode_bc7_chunk_scalar(
    t: &Tables,
    records: &[u8],
    out: &mut [u8],
    history: &mut [Bc7Hist; HISTORY],
    base_i: usize,
) -> Result<(), Error> {
    for (k, (s, block)) in records.chunks_exact(32).zip(out.chunks_exact_mut(16)).enumerate() {
        let i = base_i + k;
        let (ep_ref, ix_ref) = references(s, true);
        let ctrl = t.ctrl7[usize::from(s[31] & 15) << 5 | usize::from(s[30] & 31)];
        if ctrl == 0 {
            return Err(Error("unused BC7 control code"));
        }
        let mode = usize::from(ctrl & 7);
        let subsets = usize::from((ctrl & 0xff) >> 6);
        let info = BC7_INFO[usize::from(ctrl & 31)];
        let three = subsets == 3;
        let or0 = |v: u8| if three { 0 } else { v };
        let if3 = |v: u8| if three { v } else { 0 };
        let stored = [
            [s[4], s[5], s[6], s[7], s[8], s[9], or0(s[10]), or0(s[11])],
            [
                s[12],
                s[13],
                s[14],
                s[15],
                s[16],
                s[17],
                or0(s[18]),
                or0(s[19]),
            ],
            [
                s[20],
                s[21],
                if3(s[10]),
                if3(s[11]),
                if3(s[18]),
                if3(s[19]),
                0,
                0,
            ],
        ];
        let mut h = Bc7Hist {
            ctrl,
            bits: BC7_INDEX[mode],
            ..Default::default()
        };
        let (r_subsets, r_rows) = if ep_ref == 0 {
            (0usize, [[0u8; 8]; 3])
        } else {
            let r = &history[i.wrapping_sub(ep_ref) & 255];
            (usize::from((r.ctrl & 0xff) >> 6), r.rows)
        };
        let common = subsets.min(r_subsets);
        let p = info.prec;
        let columns = if p[3] > 0 { 8 } else { 6 };
        for row in 0..subsets {
            let base = u64::from_le_bytes(r_rows[if row < common { row } else { 0 }]) & info.col_mask;
            let base_bytes = base.to_le_bytes();
            let st = &stored[row];
            for c in 0..columns {
                let res = ZZ_SHIFT[usize::from(p[c / 2])][usize::from(st[c])];
                h.rows[row][c] = base_bytes[c].wrapping_add(res);
            }
        }
        let (rx_bits, rx_ix) = if ix_ref == 0 {
            ([0u8; 2], &[[0u8; 16]; 2])
        } else {
            let rx = &history[i.wrapping_sub(ix_ref) & 255];
            (rx.bits, &rx.ix)
        };
        let bits = h.bits;
        let s0_bytes = [s[22], s[23], s[24], s[25], s[26], s[27], s[28], s[29]];
        let cur0 = load_nibbles_16(&s0_bytes, bits[0]);
        let m0 = 0xffu8 << (8 - bits[0]);
        for idx in 0..16 {
            let rxv = if rx_bits[0] != 0 { rx_ix[0][idx] } else { 0 };
            h.ix[0][idx] = cur0[idx].wrapping_add(rxv) & m0;
        }
        if bits[1] != 0 {
            let s1_bytes = [s[12], s[13], s[14], s[15], s[16], s[17], s[20], s[21]];
            let cur1 = load_nibbles_16(&s1_bytes, bits[1]);
            let m1 = 0xffu8 << (8 - bits[1]);
            for idx in 0..16 {
                let rxv = if rx_bits[1] != 0 { rx_ix[1][idx] } else { 0 };
                h.ix[1][idx] = cur1[idx].wrapping_add(rxv) & m1;
            }
        }
        history[i & 255] = h;

        let mut w = bc7_pack_header_and_eps(&h, info);
        let part = usize::from((ctrl >> 8) & 63);
        let anchor_bits = BC7_ANCHOR_BITS[subsets - 1][part];
        let mut put_set = |set: usize, anch: u16| {
            let b = bits[set];
            let sh = 8 - b;
            for p in 0..16 {
                let n = u32::from(b) - u32::from((anch >> p) & 1);
                w.put(u64::from(h.ix[set][p] >> sh), n);
            }
        };
        match mode {
            4 => {
                put_set(1, 1);
                put_set(0, anchor_bits);
            }
            5 => {
                put_set(0, anchor_bits);
                put_set(1, 1);
            }
            _ => put_set(0, anchor_bits),
        }
        block.copy_from_slice(&w.v.to_le_bytes());
    }
    Ok(())
}

fn decode_bc7_chunk(
    t: &Tables,
    records: &[u8],
    out: &mut [u8],
    history: &mut [Bc7Hist; HISTORY],
    base_i: usize,
) -> Result<(), Error> {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("bmi2") {
        // SAFETY: runtime AVX2 + BMI2 check succeeded above.
        return unsafe { decode_bc7_chunk_avx2(t, records, out, history, base_i) };
    }
    decode_bc7_chunk_scalar(t, records, out, history, base_i)
}

// BC6H.

/// Bits of endpoint 0, then of the other endpoints' R, G, B, per mode 1-14.
const BC6_BITS: [[u8; 4]; 15] = [
    [0; 4],
    [10, 5, 5, 5],
    [7, 6, 6, 6],
    [11, 5, 4, 4],
    [11, 4, 5, 4],
    [11, 4, 4, 5],
    [9, 5, 5, 5],
    [8, 6, 5, 5],
    [8, 5, 6, 5],
    [8, 5, 5, 6],
    [6, 6, 6, 6],
    [10, 10, 10, 10],
    [11, 9, 9, 9],
    [12, 8, 8, 8],
    [16, 4, 4, 4],
];
/// Mode code and its width, modes 1-14.
const BC6_CODE: [(u64, u32); 15] = [
    (0, 0),
    (0, 2),
    (1, 2),
    (2, 5),
    (6, 5),
    (10, 5),
    (14, 5),
    (18, 5),
    (22, 5),
    (26, 5),
    (30, 5),
    (3, 5),
    (7, 5),
    (11, 5),
    (15, 5),
];

/// A run of the public BC6H layout: `len` bits of channel `ch` (0-2; 3 is
/// the partition) of endpoint `ep`, from bit `first` up.
#[derive(Clone, Copy)]
struct Run {
    ch: u8,
    ep: u8,
    first: u8,
    len: u8,
}

const fn r(ch: u8, ep: u8, first: u8, len: u8) -> Run {
    Run { ch, ep, first, len }
}

const R: u8 = 0;
const G: u8 = 1;
const B: u8 = 2;
const D: Run = r(3, 0, 0, 5);

/// The header after the mode bits, per mode 1-14. Modes 13 and 14 write the
/// high base bits in ascending order (what the console's packer does).
#[rustfmt::skip]
const BC6_LAYOUT: [&[Run]; 15] = [
    &[],
    &[
        r(G, 2, 4, 1), r(B, 2, 4, 1), r(B, 3, 4, 1), r(R, 0, 0, 10), r(G, 0, 0, 10), r(B, 0, 0, 10),
        r(R, 1, 0, 5), r(G, 3, 4, 1), r(G, 2, 0, 4), r(G, 1, 0, 5), r(B, 3, 0, 1), r(G, 3, 0, 4),
        r(B, 1, 0, 5), r(B, 3, 1, 1), r(B, 2, 0, 4), r(R, 2, 0, 5), r(B, 3, 2, 1), r(R, 3, 0, 5),
        r(B, 3, 3, 1), D,
    ],
    &[
        r(G, 2, 5, 1), r(G, 3, 4, 1), r(G, 3, 5, 1), r(R, 0, 0, 7), r(B, 3, 0, 1), r(B, 3, 1, 1),
        r(B, 2, 4, 1), r(G, 0, 0, 7), r(B, 2, 5, 1), r(B, 3, 2, 1), r(G, 2, 4, 1), r(B, 0, 0, 7),
        r(B, 3, 3, 1), r(B, 3, 5, 1), r(B, 3, 4, 1), r(R, 1, 0, 6), r(G, 2, 0, 4), r(G, 1, 0, 6),
        r(G, 3, 0, 4), r(B, 1, 0, 6), r(B, 2, 0, 4), r(R, 2, 0, 6), r(R, 3, 0, 6), D,
    ],
    &[
        r(R, 0, 0, 10), r(G, 0, 0, 10), r(B, 0, 0, 10), r(R, 1, 0, 5), r(R, 0, 10, 1), r(G, 2, 0, 4),
        r(G, 1, 0, 4), r(G, 0, 10, 1), r(B, 3, 0, 1), r(G, 3, 0, 4), r(B, 1, 0, 4), r(B, 0, 10, 1),
        r(B, 3, 1, 1), r(B, 2, 0, 4), r(R, 2, 0, 5), r(B, 3, 2, 1), r(R, 3, 0, 5), r(B, 3, 3, 1), D,
    ],
    &[
        r(R, 0, 0, 10), r(G, 0, 0, 10), r(B, 0, 0, 10), r(R, 1, 0, 4), r(R, 0, 10, 1), r(G, 3, 4, 1),
        r(G, 2, 0, 4), r(G, 1, 0, 5), r(G, 0, 10, 1), r(G, 3, 0, 4), r(B, 1, 0, 4), r(B, 0, 10, 1),
        r(B, 3, 1, 1), r(B, 2, 0, 4), r(R, 2, 0, 4), r(B, 3, 0, 1), r(B, 3, 2, 1), r(R, 3, 0, 4),
        r(G, 2, 4, 1), r(B, 3, 3, 1), D,
    ],
    &[
        r(R, 0, 0, 10), r(G, 0, 0, 10), r(B, 0, 0, 10), r(R, 1, 0, 4), r(R, 0, 10, 1), r(B, 2, 4, 1),
        r(G, 2, 0, 4), r(G, 1, 0, 4), r(G, 0, 10, 1), r(B, 3, 0, 1), r(G, 3, 0, 4), r(B, 1, 0, 5),
        r(B, 0, 10, 1), r(B, 2, 0, 4), r(R, 2, 0, 4), r(B, 3, 1, 1), r(B, 3, 2, 1), r(R, 3, 0, 4),
        r(B, 3, 4, 1), r(B, 3, 3, 1), D,
    ],
    &[
        r(R, 0, 0, 9), r(B, 2, 4, 1), r(G, 0, 0, 9), r(G, 2, 4, 1), r(B, 0, 0, 9), r(B, 3, 4, 1),
        r(R, 1, 0, 5), r(G, 3, 4, 1), r(G, 2, 0, 4), r(G, 1, 0, 5), r(B, 3, 0, 1), r(G, 3, 0, 4),
        r(B, 1, 0, 5), r(B, 3, 1, 1), r(B, 2, 0, 4), r(R, 2, 0, 5), r(B, 3, 2, 1), r(R, 3, 0, 5),
        r(B, 3, 3, 1), D,
    ],
    &[
        r(R, 0, 0, 8), r(G, 3, 4, 1), r(B, 2, 4, 1), r(G, 0, 0, 8), r(B, 3, 2, 1), r(G, 2, 4, 1),
        r(B, 0, 0, 8), r(B, 3, 3, 1), r(B, 3, 4, 1), r(R, 1, 0, 6), r(G, 2, 0, 4), r(G, 1, 0, 5),
        r(B, 3, 0, 1), r(G, 3, 0, 4), r(B, 1, 0, 5), r(B, 3, 1, 1), r(B, 2, 0, 4), r(R, 2, 0, 6),
        r(R, 3, 0, 6), D,
    ],
    &[
        r(R, 0, 0, 8), r(B, 3, 0, 1), r(B, 2, 4, 1), r(G, 0, 0, 8), r(G, 2, 5, 1), r(G, 2, 4, 1),
        r(B, 0, 0, 8), r(G, 3, 5, 1), r(B, 3, 4, 1), r(R, 1, 0, 5), r(G, 3, 4, 1), r(G, 2, 0, 4),
        r(G, 1, 0, 6), r(G, 3, 0, 4), r(B, 1, 0, 5), r(B, 3, 1, 1), r(B, 2, 0, 4), r(R, 2, 0, 5),
        r(B, 3, 2, 1), r(R, 3, 0, 5), r(B, 3, 3, 1), D,
    ],
    &[
        r(R, 0, 0, 8), r(B, 3, 1, 1), r(B, 2, 4, 1), r(G, 0, 0, 8), r(B, 2, 5, 1), r(G, 2, 4, 1),
        r(B, 0, 0, 8), r(B, 3, 5, 1), r(B, 3, 4, 1), r(R, 1, 0, 5), r(G, 3, 4, 1), r(G, 2, 0, 4),
        r(G, 1, 0, 5), r(B, 3, 0, 1), r(G, 3, 0, 4), r(B, 1, 0, 6), r(B, 2, 0, 4), r(R, 2, 0, 5),
        r(B, 3, 2, 1), r(R, 3, 0, 5), r(B, 3, 3, 1), D,
    ],
    &[
        r(R, 0, 0, 6), r(G, 3, 4, 1), r(B, 3, 0, 1), r(B, 3, 1, 1), r(B, 2, 4, 1), r(G, 0, 0, 6),
        r(G, 2, 5, 1), r(B, 2, 5, 1), r(B, 3, 2, 1), r(G, 2, 4, 1), r(B, 0, 0, 6), r(G, 3, 5, 1),
        r(B, 3, 3, 1), r(B, 3, 5, 1), r(B, 3, 4, 1), r(R, 1, 0, 6), r(G, 2, 0, 4), r(G, 1, 0, 6),
        r(G, 3, 0, 4), r(B, 1, 0, 6), r(B, 2, 0, 4), r(R, 2, 0, 6), r(R, 3, 0, 6), D,
    ],
    &[r(R, 0, 0, 10), r(G, 0, 0, 10), r(B, 0, 0, 10), r(R, 1, 0, 10), r(G, 1, 0, 10), r(B, 1, 0, 10)],
    &[
        r(R, 0, 0, 10), r(G, 0, 0, 10), r(B, 0, 0, 10), r(R, 1, 0, 9), r(R, 0, 10, 1), r(G, 1, 0, 9),
        r(G, 0, 10, 1), r(B, 1, 0, 9), r(B, 0, 10, 1),
    ],
    &[
        r(R, 0, 0, 10), r(G, 0, 0, 10), r(B, 0, 0, 10), r(R, 1, 0, 8), r(R, 0, 10, 2), r(G, 1, 0, 8),
        r(G, 0, 10, 2), r(B, 1, 0, 8), r(B, 0, 10, 2),
    ],
    &[
        r(R, 0, 0, 10), r(G, 0, 0, 10), r(B, 0, 0, 10), r(R, 1, 0, 4), r(R, 0, 10, 6), r(G, 1, 0, 4),
        r(G, 0, 10, 6), r(B, 1, 0, 4), r(B, 0, 10, 6),
    ],
];

const fn bc6_index_bits(mode: u8) -> u8 {
    match mode {
        1..=10 => 3,
        11..=14 => 4,
        _ => 0,
    }
}

#[inline(always)]
fn wide_u16(a: u8, b: u8) -> u16 {
    u16::from(SPREAD4[usize::from(a & 15)])
        | (u16::from(SPREAD4[usize::from(b & 15)]) << 1)
        | (u16::from(SPREAD4[usize::from(a >> 4)]) << 8)
        | (u16::from(SPREAD4[usize::from(b >> 4)]) << 9)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "bmi2")]
unsafe fn pack_bc6_ix_bmi2(ix: &[u8; 16], bits: u8, drop_mask: u64) -> u64 {
    use std::arch::x86_64::{
        _mm_and_si128, _mm_cvtsi128_si64, _mm_cvtsi32_si128, _mm_loadu_si128, _mm_or_si128,
        _mm_packus_epi16, _mm_set1_epi16, _mm_set1_epi8, _mm_setzero_si128, _mm_srl_epi16,
        _mm_xor_si128, _pext_u64,
    };
    // SAFETY: `ix` is a valid 16-byte array.
    let v = _mm_xor_si128(unsafe { _mm_loadu_si128(ix.as_ptr().cast()) }, _mm_set1_epi8(-128));
    let sh_e = _mm_cvtsi32_si128(i32::from(8 - bits));
    let sh_o = _mm_cvtsi32_si128(i32::from(12 - bits));
    let even = _mm_and_si128(_mm_srl_epi16(v, sh_e), _mm_set1_epi16(0x000f));
    let odd = _mm_and_si128(_mm_srl_epi16(v, sh_o), _mm_set1_epi16(0x00f0));
    let nib = _mm_cvtsi128_si64(_mm_packus_epi16(
        _mm_or_si128(even, odd),
        _mm_setzero_si128(),
    )) as u64;
    let base = if bits == 3 {
        0x7777_7777_7777_7777u64
    } else {
        0xffff_ffff_ffff_ffffu64
    };
    let keep = base ^ (drop_mask << (bits - 1));
    _pext_u64(nib, keep)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "bmi2")]
unsafe fn decode_bc6_chunk_avx2(
    records: &[u8],
    out: &mut [u8],
    history: &mut [Bc6Hist; HISTORY],
    base_i: usize,
) -> Result<(), Error> {
    use std::arch::x86_64::{_mm_add_epi8, _mm_and_si128, _mm_loadu_si128, _mm_set1_epi8, _mm_storeu_si128};

    let z = |v: u16| (v >> 1) ^ (v & 1).wrapping_neg();
    let zero_e = [[0u16; 3]; 4];
    for (k, (s, block)) in records.chunks_exact(32).zip(out.chunks_exact_mut(16)).enumerate() {
        let i = base_i + k;
        let (ep_ref, ix_ref) = references(s, true);
        let mode = s[30].wrapping_add(1);
        if !(1..=14).contains(&mode) {
            return Err(Error("BC6H mode out of range"));
        }
        let two = mode < 11;
        let shift = BC6_BITS[usize::from(mode)].map(|b| 16 - u32::from(b));
        let e0 = [wide_u16(s[4], s[5]), wide_u16(s[6], s[7]), wide_u16(s[8], s[9])].map(z);
        let e1 = [
            wide_u16(s[10], s[11]),
            wide_u16(s[12], s[13]),
            wide_u16(s[14], s[15]),
        ]
        .map(z);
        let (e2, e3) = if two {
            (
                [s[16], s[18], s[20]].map(|v| z(v.into())),
                [s[17], s[19], s[21]].map(|v| z(v.into())),
            )
        } else {
            (e0, e1)
        };
        let r_e = if ep_ref == 0 {
            &zero_e
        } else {
            &history[i.wrapping_sub(ep_ref) & 255].e
        };
        let mut h = Bc6Hist {
            mode,
            ..Default::default()
        };
        let mask = |sh: u32| 0xffffu16 << sh;
        for c in 0..3 {
            h.e[0][c] = r_e[0][c].wrapping_add(e0[c] << shift[0]) & mask(shift[0]);
        }
        for (ek, res) in [e1, e2, e3]
            .iter()
            .enumerate()
            .take(if two { 3 } else { 1 })
        {
            for c in 0..3 {
                h.e[ek + 1][c] =
                    r_e[ek + 1][c].wrapping_add(res[c] << shift[1 + c]) & mask(shift[1 + c]);
            }
        }
        if !two {
            for c in 0..3 {
                h.e[2][c] = (h.e[0][c] >> shift[0]) << shift[1];
            }
            h.e[3] = h.e[1];
        }
        let bits = bc6_index_bits(mode);
        let (rx_mode, rx_ix) = if ix_ref == 0 {
            (11u8, &[0u8; 16])
        } else {
            let rx = &history[i.wrapping_sub(ix_ref) & 255];
            (rx.mode, &rx.ix)
        };
        let rx_has = bc6_index_bits(rx_mode) != 0;
        let s_bytes = [s[22], s[23], s[24], s[25], s[26], s[27], s[28], s[29]];
        let cur = load_nibbles_16(&s_bytes, bits);
        // SAFETY: `cur`, `rx_ix`, and `h.ix` are 16-byte arrays.
        unsafe {
            let cur_v = _mm_loadu_si128(cur.as_ptr().cast());
            let sum_v = if rx_has {
                _mm_add_epi8(cur_v, _mm_loadu_si128(rx_ix.as_ptr().cast()))
            } else {
                cur_v
            };
            let mask_v = _mm_set1_epi8((0xffu8 << (8 - bits)) as i8);
            _mm_storeu_si128(h.ix.as_mut_ptr().cast(), _mm_and_si128(sum_v, mask_v));
        }
        history[i & 255] = h;

        let field = |ep_i: usize, c: usize| {
            let sh = if ep_i == 0 { shift[0] } else { shift[1 + c] };
            u64::from((h.e[ep_i][c] ^ 0x8000) >> sh)
        };
        let mut w = Bits::default();
        let (code, n) = BC6_CODE[usize::from(mode)];
        w.put_masked(code, n);
        let part = s[31] & 31;
        for run in BC6_LAYOUT[usize::from(mode)] {
            if run.ch == 3 {
                w.put_masked(part.into(), 5);
            } else {
                let len = u32::from(run.len);
                let val = (field(run.ep.into(), run.ch.into()) >> run.first) & ((1u64 << len) - 1);
                w.put_masked(val, len);
            }
        }
        let drop_mask = if two {
            BC7_DROP_MASK[1][usize::from(part)]
        } else {
            1
        };
        // SAFETY: AVX2+BMI2 verified by caller.
        let packed_ix = unsafe { pack_bc6_ix_bmi2(&h.ix, bits, drop_mask) };
        let n_ix = if two { 46 } else { 63 };
        w.put_masked(packed_ix, n_ix);
        block.copy_from_slice(&w.v.to_le_bytes());
    }
    Ok(())
}

fn decode_bc6_chunk_scalar(
    records: &[u8],
    out: &mut [u8],
    history: &mut [Bc6Hist; HISTORY],
    base_i: usize,
) -> Result<(), Error> {
    let z = |v: u16| (v >> 1) ^ (v & 1).wrapping_neg();
    let zero_e = [[0u16; 3]; 4];
    for (k, (s, block)) in records.chunks_exact(32).zip(out.chunks_exact_mut(16)).enumerate() {
        let i = base_i + k;
        let (ep_ref, ix_ref) = references(s, true);
        let mode = s[30].wrapping_add(1);
        if !(1..=14).contains(&mode) {
            return Err(Error("BC6H mode out of range"));
        }
        let two = mode < 11;
        let shift = BC6_BITS[usize::from(mode)].map(|b| 16 - u32::from(b));
        let e0 = [wide_u16(s[4], s[5]), wide_u16(s[6], s[7]), wide_u16(s[8], s[9])].map(z);
        let e1 = [
            wide_u16(s[10], s[11]),
            wide_u16(s[12], s[13]),
            wide_u16(s[14], s[15]),
        ]
        .map(z);
        let (e2, e3) = if two {
            (
                [s[16], s[18], s[20]].map(|v| z(v.into())),
                [s[17], s[19], s[21]].map(|v| z(v.into())),
            )
        } else {
            (e0, e1)
        };
        let r_e = if ep_ref == 0 {
            &zero_e
        } else {
            &history[i.wrapping_sub(ep_ref) & 255].e
        };
        let mut h = Bc6Hist {
            mode,
            ..Default::default()
        };
        let mask = |sh: u32| 0xffffu16 << sh;
        for c in 0..3 {
            h.e[0][c] = r_e[0][c].wrapping_add(e0[c] << shift[0]) & mask(shift[0]);
        }
        for (ek, res) in [e1, e2, e3]
            .iter()
            .enumerate()
            .take(if two { 3 } else { 1 })
        {
            for c in 0..3 {
                h.e[ek + 1][c] =
                    r_e[ek + 1][c].wrapping_add(res[c] << shift[1 + c]) & mask(shift[1 + c]);
            }
        }
        if !two {
            for c in 0..3 {
                h.e[2][c] = (h.e[0][c] >> shift[0]) << shift[1];
            }
            h.e[3] = h.e[1];
        }
        let bits = bc6_index_bits(mode);
        let (rx_mode, rx_ix) = if ix_ref == 0 {
            (11u8, &[0u8; 16])
        } else {
            let rx = &history[i.wrapping_sub(ix_ref) & 255];
            (rx.mode, &rx.ix)
        };
        let rx_has = bc6_index_bits(rx_mode) != 0;
        let s_bytes = [s[22], s[23], s[24], s[25], s[26], s[27], s[28], s[29]];
        let cur = load_nibbles_16(&s_bytes, bits);
        let m_ix = 0xffu8 << (8 - bits);
        for p in 0..16 {
            let rxv = if rx_has { rx_ix[p] } else { 0 };
            h.ix[p] = cur[p].wrapping_add(rxv) & m_ix;
        }
        history[i & 255] = h;

        let field = |ep_i: usize, c: usize| {
            let sh = if ep_i == 0 { shift[0] } else { shift[1 + c] };
            u64::from((h.e[ep_i][c] ^ 0x8000) >> sh)
        };
        let mut w = Bits::default();
        let (code, n) = BC6_CODE[usize::from(mode)];
        w.put_masked(code, n);
        let part = s[31] & 31;
        for run in BC6_LAYOUT[usize::from(mode)] {
            if run.ch == 3 {
                w.put_masked(part.into(), 5);
            } else {
                w.put(
                    field(run.ep.into(), run.ch.into()) >> run.first,
                    run.len.into(),
                );
            }
        }
        let anchor = if two { ANCHOR2[usize::from(part)] } else { 0 };
        let sh_ix = 8 - bits;
        for p in 0..16 {
            let short = p == 0 || p == usize::from(anchor);
            let v = (h.ix[p] ^ 0x80) >> sh_ix;
            w.put(u64::from(v), u32::from(bits) - u32::from(short));
        }
        block.copy_from_slice(&w.v.to_le_bytes());
    }
    Ok(())
}

fn decode_bc6_chunk(
    records: &[u8],
    out: &mut [u8],
    history: &mut [Bc6Hist; HISTORY],
    base_i: usize,
) -> Result<(), Error> {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("bmi2") {
        // SAFETY: runtime AVX2 + BMI2 check succeeded above.
        return unsafe { decode_bc6_chunk_avx2(records, out, history, base_i) };
    }
    decode_bc6_chunk_scalar(records, out, history, base_i)
}

#[cfg(test)]
mod tests {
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
        for (k, ((_, ix), (_, was))) in new.bc7.iter().zip(&old.bc7).enumerate() {
            assert!(ix.bits[1] != 0 || ix.ix[1][1..] == [0; 15], "entry {k}: {:?}", ix.ix);
            if k > 0 {
                let widths = i16::from(ix.bits[0]) | i16::from(ix.bits[1]) << 8;
                assert_eq!(ix.ix[0][0], widths, "entry {k}");
            }
            assert_eq!(ix.ix.as_flattened()[1..], was.ix.as_flattened()[..31], "entry {k}");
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

        for (bc, blocks) in [(7u8, 160usize), (1, 16), (6, 129), (4, 200), (3, 64), (5, 128)] {
            let (_, _, block_bytes) = format_params(bc);
            let rec = synth_records(&tables, bc, blocks, 0x7700_0000 + u64::from(bc));
            let exp = decode_records_reference(&tables, bc, &rec);
            let packed = encode_records_stream(&tables, bc, &rec, false);
            assert!(decode(bc, &packed[..packed.len() / 2], &mut dst[..blocks * block_bytes], &tables).is_err());
            dst[..blocks * block_bytes].fill(0xa5);
            decode(bc, &packed, &mut dst[..blocks * block_bytes], &tables).unwrap();
            assert_eq!(&dst[..blocks * block_bytes], exp.as_slice(), "BC{bc} blocks={blocks}");
        }
    }

    #[cfg(target_os = "windows")]
    mod gdk {
        use std::ffi::c_void;
        use std::path::Path;

        const DLL_PATH: &[u8] =
            b"C:\\Program Files (x86)\\Microsoft GDK\\261000\\GXDK\\bin\\Scarlett\\BCPack.dll\0";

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
            fn LoadLibraryA(name: *const u8) -> *mut c_void;
            fn GetProcAddress(module: *mut c_void, name: *const u8) -> *const c_void;
            fn FreeLibrary(module: *mut c_void) -> i32;
        }

        pub struct BcPackDll {
            module: *mut c_void,
            compress_fn: CompressFn,
            decompress_fn: DecompressFn,
        }

        impl BcPackDll {
            pub fn load() -> Option<Self> {
                let path = Path::new(
                    "C:\\Program Files (x86)\\Microsoft GDK\\261000\\GXDK\\bin\\Scarlett\\BCPack.dll",
                );
                if !path.is_file() {
                    return None;
                }
                // SAFETY: `DLL_PATH` is a NUL-terminated static path string.
                let module = unsafe { LoadLibraryA(DLL_PATH.as_ptr()) };
                if module.is_null() {
                    return None;
                }
                // SAFETY: `module` is a valid HMODULE returned by `LoadLibraryA`.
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
                // SAFETY: `self.module` was returned by `LoadLibraryA`.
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
                eprintln!("skipping GDK BCPack.dll oracle test (GDK 261000 absent)");
                return;
            };
            let tables = Tables::builtin().unwrap();
            for (bc, block_size) in [(1u8, 8usize), (3, 16), (4, 8), (5, 16), (6, 16), (7, 16)] {
                for &(blocks, seed) in &[
                    (64usize, 0x1111_2222_3333_4444u64),
                    (255, 0x2222_3333_4444_5555),
                    (256, 0x3333_4444_5555_6666),
                    (257, 0x4444_5555_6666_7777),
                    (1024, 0x5555_6666_7777_8888),
                    (4096, 0x6666_7777_8888_9999),
                ] {
                    let raw = synth_bc_texture(bc, blocks, seed);
                    let packed = dll
                        .compress(bc, &raw)
                        .unwrap_or_else(|hr| panic!("BCPackCompress failed BC{bc} blocks={blocks}: {hr:#x}"));
                    let oracle = dll
                        .decompress(bc, &packed, raw.len())
                        .unwrap_or_else(|hr| panic!("BCPackDecompress failed BC{bc} blocks={blocks}: {hr:#x}"));
                    assert_eq!(oracle, raw, "BCPack.dll round-trip mismatch BC{bc} blocks={blocks}");

                    let mut got = vec![0u8; blocks * block_size];
                    decode(bc, &packed, &mut got, &tables)
                        .unwrap_or_else(|e| panic!("decode failed BC{bc} blocks={blocks}: {e}"));
                    assert_eq!(got, oracle, "oracle mismatch BC{bc} blocks={blocks}");
                }
            }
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
    ) -> (Vec<u8>, u32) {
        assert!(!syms.is_empty());
        let mut x = final_x;
        let mut rev = Vec::with_capacity(syms.len() + 8);
        for &sym in syms.iter().rev() {
            let buck = find_bucket(model, sym).expect("symbol must be representable in model");
            let f = u32::from(buck.freq);
            let max_x = f << 16;
            while x >= max_x {
                rev.push((x & 0xff) as u8);
                x >>= 8;
            }
            assert!(x >= (f << 8), "rANS state underflow for sym={sym} f={f} x={x}");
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
            let last_sym = *frag.syms.last().unwrap();
            let last_f = u32::from(find_bucket(model, last_sym).unwrap().freq);
            let mut use_reset = frag.reset;
            let final_x = match next_x0_for_keep {
                Some(nx) if !frag.reset && nx >= (last_f << 8) && nx < LOW => nx,
                _ => {
                    use_reset = true;
                    last_f << 8
                }
            };
            let prev_resets = idx == 0 || frags[idx - 1].reset;
            let pop_bytes = if prev_resets { 4 } else { 1 };
            let (payload, x_rem) = encode_frag_rev(model, frag.syms, final_x, pop_bytes);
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
                    break;
                }
            }
            if reset_f {
                x = 0;
            }
        }
        assert_eq!(
            decoded, expected_syms,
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

    fn choose_valid_sub_shape(tables: &Tables, width: u8, syms: &[u8], pref_sub: u8, pref_shape: u8) -> (u8, u8) {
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

    fn pick_keepable_split(tables: &Tables, width: u8, syms: &[u8], approx: usize) -> Option<(u8, u8, usize)> {
        let lo = approx.saturating_sub(16).max(1);
        let hi = (approx + 16).min(syms.len().saturating_sub(1));
        for split in lo..=hi {
            let last_sym = syms[split - 1];
            let (sub, shape) = choose_valid_sub_shape(tables, width, &syms[..split], 1, (split as u8) & 15);
            let model = &tables.models[usize::from(width - sub) * 16 + usize::from(shape)];
            let last_f = find_bucket(model, last_sym).unwrap().freq;
            if last_f <= 256 {
                return Some((sub, shape, split));
            }
        }
        None
    }

    fn encode_records_stream(
        tables: &Tables,
        bc: u8,
        records: &[u8],
        multi_frag: bool,
    ) -> Vec<u8> {
        let (widths, per, _) = format_params(bc);
        let lanes_n = widths.len();
        let stride = lanes_n * per;
        assert_eq!(records.len() % stride, 0);
        let blocks = records.len() / stride;
        let total_pos = blocks * per;
        let mut lane_streams = Vec::with_capacity(lanes_n);
        for (j, &width) in widths.iter().enumerate() {
            let mut syms = Vec::with_capacity(total_pos + 1);
            for b in 0..blocks {
                let base = b * stride + j * per;
                for p in 0..per {
                    syms.push(records[base + p]);
                }
            }
            // Append one sentinel symbol so faster lanes park in `waiting` (`has_out & done`)
            // on the final block instead of terminating early and requesting extra bytes.
            syms.push(0);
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
                let (sub0, shape0, s1) = pick_keepable_split(tables, width, &syms[..total_pos], total_pos / 3)
                    .unwrap_or_else(|| {
                        let cut = total_pos / 3;
                        let (sub, shape) = choose_valid_sub_shape(tables, width, &syms[..cut], 0, j as u8);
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
                let (sub1, shape1) = choose_valid_sub_shape(tables, width, &syms[s1..s2], 2, (j as u8 + 5) & 15);
                let (sub2, shape2) = choose_valid_sub_shape(tables, width, &syms[s2..], 0, (j as u8 + 11) & 15);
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
        let (_, _, block_bytes) = format_params(bc);
        let (_, per, _) = format_params(bc);
        let lanes_n = format_params(bc).0.len();
        let stride = lanes_n * per;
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
                let records = synth_records(&tables, bc, blocks, 0x900d_0000 + u64::from(bc) * 997 + blocks as u64);
                let expected = decode_records_reference(&tables, bc, &records);

                for multi_frag in [false, true] {
                    if blocks < 8 && multi_frag {
                        continue;
                    }
                    let packed = encode_records_stream(&tables, bc, &records, multi_frag);
                    let mut got = vec![0u8; blocks * block_bytes];
                    decode(bc, &packed, &mut got, &tables)
                        .unwrap_or_else(|e| panic!("BC{bc} blocks={blocks} multi={multi_frag} err={e}"));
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
                assert_eq!(rec_a[..rec_len], rec_s[..rec_len], "lane parity BC{bc} base={base}");
                if rec_s[..rec_len] != records[base * stride..base * stride + rec_len] {
                    for b in 0..n {
                        let off = b * stride;
                        if rec_s[off..off + stride] != records[base * stride + off..base * stride + off + stride] {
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
            decode_bc6_chunk_scalar(rs, &mut out6_s[chunk * 16..(chunk + n) * 16], &mut h6_s, chunk).unwrap();
            // SAFETY: AVX2/BMI2 verified above.
            unsafe {
                decode_bc6_chunk_avx2(rs, &mut out6_a[chunk * 16..(chunk + n) * 16], &mut h6_a, chunk).unwrap();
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
            decode_bc7_chunk_scalar(&tables, rs, &mut out7_s[chunk * 16..(chunk + n) * 16], &mut h7_s, chunk).unwrap();
            // SAFETY: AVX2/BMI2 verified above.
            unsafe {
                decode_bc7_chunk_avx2(&tables, rs, &mut out7_a[chunk * 16..(chunk + n) * 16], &mut h7_a, chunk).unwrap();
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

        // Truncated streams and `x == LOW` stall corruption.
        let rec1 = synth_records(&tables, 1, 32, 0x1111_0001);
        let packed1 = encode_records_stream(&tables, 1, &rec1, false);
        let mut out1 = vec![0u8; 32 * 8];
        assert!(decode(1, &[], &mut out1, &tables).is_err());
        assert!(decode(1, &packed1[..packed1.len() / 2], &mut out1, &tables).is_err());
        assert!(decode(1, &packed1[..packed1.len().saturating_sub(16)], &mut out1, &tables).is_err());

        // Craft a stream whose lane 0 sets `x == LOW` (`0x01, 0x00, 0x00, 0x00`) with `left == 1 > 0`.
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
        assert!(decode(1, &stall_src, &mut [0u8; 8], &tables).is_err());

        // Unused BC7 control code.
        if let Some(unused_idx) = tables.ctrl7.iter().position(|&c| c == 0) {
            let mut bad7 = synth_records(&tables, 7, 1, 0x7001);
            bad7[30] = (unused_idx & 31) as u8;
            bad7[31] = ((unused_idx >> 5) & 15) as u8;
            let src7 = encode_records_stream(&tables, 7, &bad7, false);
            assert!(decode(7, &src7, &mut [0u8; 16], &tables).is_err());
        }

        // Out-of-range BC6H modes (`mode = 15` via `s[30] = 14`, and `mode = 32` via `s[30] = 31`).
        for bad_s30 in [14u8, 31u8] {
            let mut bad6 = synth_records(&tables, 6, 1, 0x6001);
            bad6[30] = bad_s30;
            let src6 = encode_records_stream(&tables, 6, &bad6, false);
            assert!(decode(6, &src6, &mut [0u8; 16], &tables).is_err());
        }

        // Table validation.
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

        assert_eq!(IDENTITY[1], BUILTIN);
        assert!(!IDENTITY[0].is_empty());
        let _ = old_bc7_reading();
    }

    fn bench_payload(tables: &Tables, bc: u8, blocks: usize, packed: &[u8], expected: &[u8], label: &str) {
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
}
