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
        const BC7_SUBSETS: [u16; 8] = [3, 2, 3, 2, 1, 1, 1, 2];
        let mut ctrl7 = [0u16; 512];
        for slot in &mut ctrl7 {
            let c = r.u16();
            if c != 0 {
                let ok_subsets = ((c & 0xff) >> 6) == BC7_SUBSETS[usize::from(c & 7)];
                let ok_part = c & 7 != 0 || ((c >> 8) & 63) < 16;
                if !ok_subsets || !ok_part {
                    return Err(Error("invalid BC7 control word"));
                }
            }
            *slot = c;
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
                let ep = (u64::from_le_bytes(ep) & M_565).to_le_bytes();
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
        for _ in 0..DICTIONARY {
            let ctrl = r.u16();
            let mut rows = [[0u8; 8]; 3];
            for v in rows.as_flattened_mut() {
                *v = (r.u16() >> 8) as u8;
            }
            let bits = [r.u8(), r.u8()];
            // BC7 index widths are 0 or 2..=4 in valid tables; widths > 8
            // (including 9..=16, ignored before) are rejected because `Bc7Hist`
            // left-aligns indices in `u8` (`8 - b`) and `Bits::put_masked`
            // writes unmasked bits directly into the accumulator.
            if bits[0] > 8 || bits[1] > 8 {
                return Err(Error("invalid BC7 dictionary index width"));
            }
            // The 32 index slots follow the widths. The first word holds
            // the widths again in all entries but the first, yet the
            // console's decoder (GDK BCPack.dll, compared byte for byte on
            // the title's streams) takes it as pixel 0's index: read the
            // old way, the stored indices land one pixel early and BC7
            // blocks built from the dictionary come out wrong. The last
            // word spills into set 1, which no entry uses (0 bits).
            let mut raw_ix = [[0u16; 16]; 2];
            if old_bc7 {
                // The reading before the fix: skip the word, 31 indices.
                r.u16();
                for v in &mut raw_ix.as_flattened_mut()[..31] {
                    *v = r.u16();
                }
            } else {
                for v in raw_ix.as_flattened_mut() {
                    *v = r.u16();
                }
            }
            let mut ix = [[0u8; 16]; 2];
            for set in 0..2 {
                let b = bits[set];
                if b != 0 {
                    let sh = 8 - u32::from(b);
                    for p in 0..16 {
                        ix[set][p] = (raw_ix[set][p] as u8).wrapping_shl(sh);
                    }
                }
            }
            bc7_fast.push(Bc7Hist {
                rows,
                ctrl,
                bits,
                ix,
            });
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

#[cfg(target_arch = "x86_64")]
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

#[cfg(target_arch = "x86_64")]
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

#[cfg(any(target_arch = "x86_64", test))]
fn is_fast_bmi2_cpuid(vendor: &[u8; 12], leaf1_eax: u32) -> bool {
    match vendor {
        b"GenuineIntel" => true,
        b"AuthenticAMD" => {
            let base_family = (leaf1_eax >> 8) & 0x0f;
            let ext_family = (leaf1_eax >> 20) & 0xff;
            let family = if base_family == 0x0f {
                base_family + ext_family
            } else {
                base_family
            };
            // Excavator (0x15) and Zen 1/2 (0x17) microcode PDEP/PEXT;
            // Zen 3+ (family >= 0x19) implements fast hardware BMI2.
            family >= 0x19
        }
        _ => false,
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn has_fast_bmi2() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering};
    // 0 = uninitialized, 1 = slow/absent, 2 = fast hardware BMI2.
    static STATE: AtomicU8 = AtomicU8::new(0);
    match STATE.load(Ordering::Relaxed) {
        2 => true,
        1 => false,
        _ => {
            let fast = std::arch::is_x86_feature_detected!("bmi2") && {
                let leaf0 = std::arch::x86_64::__cpuid(0);
                if leaf0.eax >= 1 {
                    let mut vendor = [0u8; 12];
                    vendor[0..4].copy_from_slice(&leaf0.ebx.to_le_bytes());
                    vendor[4..8].copy_from_slice(&leaf0.edx.to_le_bytes());
                    vendor[8..12].copy_from_slice(&leaf0.ecx.to_le_bytes());
                    let leaf1 = std::arch::x86_64::__cpuid(1);
                    is_fast_bmi2_cpuid(&vendor, leaf1.eax)
                } else {
                    false
                }
            };
            STATE.store(if fast { 2 } else { 1 }, Ordering::Relaxed);
            fast
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "bmi1")]
unsafe fn advance_avx2<const LANES: usize, const PER: usize>(
    m: &mut LaneMachine<'_>,
    models: &[Model; MODELS],
    blocks: usize,
    records: &mut [u8],
) -> Result<(), Error> {
    use std::arch::x86_64::{
        __m256i, _mm_blendv_epi8, _mm_cvtsi128_si64, _mm_loadl_epi64, _mm_loadu_si128,
        _mm_set_epi64x, _mm_set1_epi8, _mm_setzero_si128, _mm_shuffle_epi8, _mm_srli_si128,
        _mm_storeu_si128, _mm_unpackhi_epi8, _mm_unpacklo_epi8, _mm_unpacklo_epi64, _mm_xor_si128,
        _mm256_cmpgt_epi32, _mm256_load_si256, _mm256_movemask_epi8, _mm256_set1_epi32,
    };

    let full = ((1u32 << LANES) - 1) as u16;
    let stride = LANES * PER;
    assert!(
        records.len() >= blocks * stride + 4,
        "records needs 4 bytes of slack"
    );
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
                // The fragment ends; a byte read in this step does not reach the carried state.
                *ctx.phase3 &= !bit;
                // SAFETY: `j < 16`.
                unsafe { *ctx.phase.get_unchecked_mut(j) = 0 };
                *ctx.need_set |= ((has_l_after as u16) ^ 1) << j;
                if (ctx.reset & bit) != 0 {
                    // SAFETY: `j < 16`.
                    unsafe { *ctx.x.get_unchecked_mut(j) = 0 };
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
            let mut g = want;
            let mut granted = 0u16;
            for _ in 0..ROUND_BYTES {
                if g == 0 {
                    break;
                }
                let b = g & g.wrapping_neg();
                granted |= b;
                g ^= b;
            }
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
                    // The fragment ends; a byte read in this step does not reach the carried state.
                    m.phase3 &= !bit;
                    m.phase[j] = 0;
                    need_set |= ((has_l_after as u16) ^ 1) << j;
                    if (m.reset & bit) != 0 {
                        m.x[j] = 0;
                    }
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
    // With `PER == 1` (`stride == 12`), `advance_avx2` writes 16 bytes at `k * 12`,
    // spilling 4 bytes past the last 12-byte record into trailing slack.
    assert!(
        records.len() >= blocks * machine.stride + 4,
        "records needs 4 bytes of slack"
    );
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("bmi1") {
        // SAFETY: runtime AVX2/BMI1 check succeeded above, and `records` slack is asserted.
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
    for (k, (s, block)) in records
        .chunks_exact(12)
        .zip(out.chunks_exact_mut(8))
        .enumerate()
    {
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
    for (k, (s, block)) in records
        .chunks_exact(24)
        .zip(out.chunks_exact_mut(16))
        .enumerate()
    {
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
        let ix_a =
            pack_pairs_3bit(&t.pair3a, &s[6..14]).wrapping_add(ix_a_ref) & 0x7777_7777_7777_7777;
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
    for (k, (s, block)) in records
        .chunks_exact(12)
        .zip(out.chunks_exact_mut(8))
        .enumerate()
    {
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
        let ix = pack_pairs_3bit(&t.pair4, &s[4..12]).wrapping_add(ix_ref) & 0x7777_7777_7777_7777;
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
    for (k, (s, block)) in records
        .chunks_exact(24)
        .zip(out.chunks_exact_mut(16))
        .enumerate()
    {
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
        let ix0 =
            pack_pairs_3bit(&t.pair5, &s[8..16]).wrapping_add(ix0_ref) & 0x7777_7777_7777_7777;
        let ix1 =
            pack_pairs_3bit(&t.pair5, &s[16..24]).wrapping_add(ix1_ref) & 0x7777_7777_7777_7777;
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
#[cfg(any(target_arch = "x86_64", test))]
const BC7_DROP_MASK: [[u64; 64]; 3] = {
    let mut t = [[0u64; 64]; 3];
    let mut p = 0usize;
    while p < 64 {
        t[0][p] = 1u64;
        t[1][p] = 1u64 | (1u64 << (4 * ANCHOR2[p] as u32));
        t[2][p] = 1u64 | (1u64 << (4 * ANCHOR3A[p] as u32)) | (1u64 << (4 * ANCHOR3B[p] as u32));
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

/// Extracts `bits`-wide index fields (`bits` in `2..=4`) from 16 nibble-packed
/// pixels in `nib`, dropping the MSB of each anchor pixel whose `4 * a` bit is
/// set in `drop_mask` (matching `_pext_u64(nib, keep)` without BMI2 `PEXT`).
#[cfg(any(target_arch = "x86_64", test))]
#[inline(always)]
fn pext_nibbles_swar(nib: u64, bits: u8, drop_mask: u64) -> u64 {
    let base = match bits {
        2 => 0x3333_3333_3333_3333u64,
        3 => 0x7777_7777_7777_7777u64,
        _ => 0xffff_ffff_ffff_ffffu64,
    };
    let keep = base ^ (drop_mask << (bits - 1));
    let x = nib & keep;
    let mut y = match bits {
        2 => {
            let t = (x | (x >> 2)) & 0x0f0f_0f0f_0f0f_0f0f;
            let t = (t | (t >> 4)) & 0x00ff_00ff_00ff_00ff;
            let t = (t | (t >> 8)) & 0x0000_ffff_0000_ffff;
            (t | (t >> 16)) & 0x0000_0000_ffff_ffff
        }
        3 => {
            let t = (x & 0x0707_0707_0707_0707) | ((x >> 1) & 0x3838_3838_3838_3838);
            let t = (t & 0x003f_003f_003f_003f) | ((t >> 2) & 0x0fc0_0fc0_0fc0_0fc0);
            let t = (t & 0x0000_0fff_0000_0fff) | ((t >> 4) & 0x00ff_f000_00ff_f000);
            (t & 0x0000_0000_00ff_ffff) | ((t >> 8) & 0x0000_ffff_ff00_0000)
        }
        _ => x,
    };
    let mut hi = drop_mask & !1;
    while hi != 0 {
        let top_bit = 63 - hi.leading_zeros();
        hi ^= 1u64 << top_bit;
        let pos = (top_bit >> 2) * u32::from(bits) + u32::from(bits - 1);
        let m = (1u64 << pos) - 1;
        y = (y & m) | ((y & !m) >> 1);
    }
    let m0 = (1u64 << (bits - 1)) - 1;
    (y & m0) | ((y & !m0) >> 1)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "bmi2")]
#[inline]
unsafe fn pext_nibbles_bmi2(nib: u64, bits: u8, drop_mask: u64) -> u64 {
    let base = match bits {
        2 => 0x3333_3333_3333_3333u64,
        3 => 0x7777_7777_7777_7777u64,
        _ => 0xffff_ffff_ffff_ffffu64,
    };
    let keep = base ^ (drop_mask << (bits - 1));
    std::arch::x86_64::_pext_u64(nib, keep)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn bc7_ix_to_nibbles_avx2(ix: &[u8; 16], bits: u8) -> u64 {
    use std::arch::x86_64::{
        _mm_and_si128, _mm_cvtsi32_si128, _mm_cvtsi128_si64, _mm_loadu_si128, _mm_or_si128,
        _mm_packus_epi16, _mm_set1_epi16, _mm_setzero_si128, _mm_srl_epi16,
    };
    // SAFETY: `ix` is a valid 16-byte array.
    let v = unsafe { _mm_loadu_si128(ix.as_ptr().cast()) };
    let sh_e = _mm_cvtsi32_si128(i32::from(8 - bits));
    let sh_o = _mm_cvtsi32_si128(i32::from(12 - bits));
    let even = _mm_and_si128(_mm_srl_epi16(v, sh_e), _mm_set1_epi16(0x000f));
    let odd = _mm_and_si128(_mm_srl_epi16(v, sh_o), _mm_set1_epi16(0x00f0));
    _mm_cvtsi128_si64(_mm_packus_epi16(
        _mm_or_si128(even, odd),
        _mm_setzero_si128(),
    )) as u64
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
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn bc7_reconstruct_block_avx2(
    t: &Tables,
    s: &[u8],
    history: &mut [Bc7Hist; HISTORY],
    i: usize,
) -> Result<(Bits, usize, usize, u64, [u8; 2]), Error> {
    use std::arch::x86_64::{
        _mm_add_epi8, _mm_and_si128, _mm_loadu_si128, _mm_set1_epi8, _mm_storeu_si128,
    };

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
    let w = bc7_pack_header_and_eps(&h, info);
    let part = usize::from((ctrl >> 8) & 63);
    let drop0 = BC7_DROP_MASK[subsets - 1][part];
    history[i & 255] = h;
    Ok((w, mode, subsets, drop0, bits))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "bmi2")]
unsafe fn decode_bc7_chunk_avx2_bmi2(
    t: &Tables,
    records: &[u8],
    out: &mut [u8],
    history: &mut [Bc7Hist; HISTORY],
    base_i: usize,
) -> Result<(), Error> {
    for (k, (s, block)) in records
        .chunks_exact(32)
        .zip(out.chunks_exact_mut(16))
        .enumerate()
    {
        let i = base_i + k;
        // SAFETY: AVX2+BMI2 verified by caller.
        let (mut w, mode, subsets, drop0, bits) =
            unsafe { bc7_reconstruct_block_avx2(t, s, history, i)? };
        let ix = &history[i & 255].ix;
        match mode {
            4 => {
                // SAFETY: AVX2+BMI2 verified by caller.
                let p1 = unsafe {
                    pext_nibbles_bmi2(bc7_ix_to_nibbles_avx2(&ix[1], bits[1]), bits[1], 1)
                };
                w.put_masked(p1, 31);
                let p0 = unsafe {
                    pext_nibbles_bmi2(bc7_ix_to_nibbles_avx2(&ix[0], bits[0]), bits[0], drop0)
                };
                w.put_masked(p0, 47);
            }
            5 => {
                // SAFETY: AVX2+BMI2 verified by caller.
                let p0 = unsafe {
                    pext_nibbles_bmi2(bc7_ix_to_nibbles_avx2(&ix[0], bits[0]), bits[0], drop0)
                };
                w.put_masked(p0, 31);
                let p1 = unsafe {
                    pext_nibbles_bmi2(bc7_ix_to_nibbles_avx2(&ix[1], bits[1]), bits[1], 1)
                };
                w.put_masked(p1, 31);
            }
            _ => {
                // SAFETY: AVX2+BMI2 verified by caller.
                let p0 = unsafe {
                    pext_nibbles_bmi2(bc7_ix_to_nibbles_avx2(&ix[0], bits[0]), bits[0], drop0)
                };
                let n0 = 16 * u32::from(bits[0]) - subsets as u32;
                w.put_masked(p0, n0);
            }
        }
        block.copy_from_slice(&w.v.to_le_bytes());
    }
    Ok(())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn decode_bc7_chunk_avx2_swar(
    t: &Tables,
    records: &[u8],
    out: &mut [u8],
    history: &mut [Bc7Hist; HISTORY],
    base_i: usize,
) -> Result<(), Error> {
    for (k, (s, block)) in records
        .chunks_exact(32)
        .zip(out.chunks_exact_mut(16))
        .enumerate()
    {
        let i = base_i + k;
        // SAFETY: AVX2 verified by caller.
        let (mut w, mode, subsets, drop0, bits) =
            unsafe { bc7_reconstruct_block_avx2(t, s, history, i)? };
        let ix = &history[i & 255].ix;
        match mode {
            4 => {
                // SAFETY: AVX2 verified by caller.
                let nib1 = unsafe { bc7_ix_to_nibbles_avx2(&ix[1], bits[1]) };
                w.put_masked(pext_nibbles_swar(nib1, bits[1], 1), 31);
                let nib0 = unsafe { bc7_ix_to_nibbles_avx2(&ix[0], bits[0]) };
                w.put_masked(pext_nibbles_swar(nib0, bits[0], drop0), 47);
            }
            5 => {
                // SAFETY: AVX2 verified by caller.
                let nib0 = unsafe { bc7_ix_to_nibbles_avx2(&ix[0], bits[0]) };
                w.put_masked(pext_nibbles_swar(nib0, bits[0], drop0), 31);
                let nib1 = unsafe { bc7_ix_to_nibbles_avx2(&ix[1], bits[1]) };
                w.put_masked(pext_nibbles_swar(nib1, bits[1], 1), 31);
            }
            _ => {
                // SAFETY: AVX2 verified by caller.
                let nib0 = unsafe { bc7_ix_to_nibbles_avx2(&ix[0], bits[0]) };
                let n0 = 16 * u32::from(bits[0]) - subsets as u32;
                w.put_masked(pext_nibbles_swar(nib0, bits[0], drop0), n0);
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
    for (k, (s, block)) in records
        .chunks_exact(32)
        .zip(out.chunks_exact_mut(16))
        .enumerate()
    {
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
            let base =
                u64::from_le_bytes(r_rows[if row < common { row } else { 0 }]) & info.col_mask;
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
    if std::arch::is_x86_feature_detected!("avx2") {
        if has_fast_bmi2() {
            // SAFETY: runtime AVX2 and fast-BMI2 checks succeeded above.
            return unsafe { decode_bc7_chunk_avx2_bmi2(t, records, out, history, base_i) };
        }
        // SAFETY: runtime AVX2 check succeeded above.
        return unsafe { decode_bc7_chunk_avx2_swar(t, records, out, history, base_i) };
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
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn bc6_ix_to_nibbles_avx2(ix: &[u8; 16], bits: u8) -> u64 {
    use std::arch::x86_64::{
        _mm_and_si128, _mm_cvtsi32_si128, _mm_cvtsi128_si64, _mm_loadu_si128, _mm_or_si128,
        _mm_packus_epi16, _mm_set1_epi8, _mm_set1_epi16, _mm_setzero_si128, _mm_srl_epi16,
        _mm_xor_si128,
    };
    // SAFETY: `ix` is a valid 16-byte array.
    let v = _mm_xor_si128(
        unsafe { _mm_loadu_si128(ix.as_ptr().cast()) },
        _mm_set1_epi8(-128),
    );
    let sh_e = _mm_cvtsi32_si128(i32::from(8 - bits));
    let sh_o = _mm_cvtsi32_si128(i32::from(12 - bits));
    let even = _mm_and_si128(_mm_srl_epi16(v, sh_e), _mm_set1_epi16(0x000f));
    let odd = _mm_and_si128(_mm_srl_epi16(v, sh_o), _mm_set1_epi16(0x00f0));
    _mm_cvtsi128_si64(_mm_packus_epi16(
        _mm_or_si128(even, odd),
        _mm_setzero_si128(),
    )) as u64
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn bc6_reconstruct_block_avx2(
    s: &[u8],
    history: &mut [Bc6Hist; HISTORY],
    i: usize,
) -> Result<(Bits, bool, u8, u64), Error> {
    use std::arch::x86_64::{
        _mm_add_epi8, _mm_and_si128, _mm_loadu_si128, _mm_set1_epi8, _mm_storeu_si128,
    };

    let z = |v: u16| (v >> 1) ^ (v & 1).wrapping_neg();
    let zero_e = [[0u16; 3]; 4];
    let (ep_ref, ix_ref) = references(s, true);
    let mode = s[30].wrapping_add(1);
    if !(1..=14).contains(&mode) {
        return Err(Error("BC6H mode out of range"));
    }
    let two = mode < 11;
    let shift = BC6_BITS[usize::from(mode)].map(|b| 16 - u32::from(b));
    let e0 = [
        wide_u16(s[4], s[5]),
        wide_u16(s[6], s[7]),
        wide_u16(s[8], s[9]),
    ]
    .map(z);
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
    history[i & 255] = h;
    Ok((w, two, bits, drop_mask))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "bmi2")]
unsafe fn decode_bc6_chunk_avx2_bmi2(
    records: &[u8],
    out: &mut [u8],
    history: &mut [Bc6Hist; HISTORY],
    base_i: usize,
) -> Result<(), Error> {
    for (k, (s, block)) in records
        .chunks_exact(32)
        .zip(out.chunks_exact_mut(16))
        .enumerate()
    {
        let i = base_i + k;
        // SAFETY: AVX2+BMI2 verified by caller.
        let (mut w, two, bits, drop_mask) = unsafe { bc6_reconstruct_block_avx2(s, history, i)? };
        let ix = &history[i & 255].ix;
        // SAFETY: AVX2+BMI2 verified by caller.
        let packed_ix =
            unsafe { pext_nibbles_bmi2(bc6_ix_to_nibbles_avx2(ix, bits), bits, drop_mask) };
        w.put_masked(packed_ix, if two { 46 } else { 63 });
        block.copy_from_slice(&w.v.to_le_bytes());
    }
    Ok(())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn decode_bc6_chunk_avx2_swar(
    records: &[u8],
    out: &mut [u8],
    history: &mut [Bc6Hist; HISTORY],
    base_i: usize,
) -> Result<(), Error> {
    for (k, (s, block)) in records
        .chunks_exact(32)
        .zip(out.chunks_exact_mut(16))
        .enumerate()
    {
        let i = base_i + k;
        // SAFETY: AVX2 verified by caller.
        let (mut w, two, bits, drop_mask) = unsafe { bc6_reconstruct_block_avx2(s, history, i)? };
        let ix = &history[i & 255].ix;
        // SAFETY: AVX2 verified by caller.
        let nib = unsafe { bc6_ix_to_nibbles_avx2(ix, bits) };
        let packed_ix = pext_nibbles_swar(nib, bits, drop_mask);
        w.put_masked(packed_ix, if two { 46 } else { 63 });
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
    for (k, (s, block)) in records
        .chunks_exact(32)
        .zip(out.chunks_exact_mut(16))
        .enumerate()
    {
        let i = base_i + k;
        let (ep_ref, ix_ref) = references(s, true);
        let mode = s[30].wrapping_add(1);
        if !(1..=14).contains(&mode) {
            return Err(Error("BC6H mode out of range"));
        }
        let two = mode < 11;
        let shift = BC6_BITS[usize::from(mode)].map(|b| 16 - u32::from(b));
        let e0 = [
            wide_u16(s[4], s[5]),
            wide_u16(s[6], s[7]),
            wide_u16(s[8], s[9]),
        ]
        .map(z);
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
    if std::arch::is_x86_feature_detected!("avx2") {
        if has_fast_bmi2() {
            // SAFETY: runtime AVX2 and fast-BMI2 checks succeeded above.
            return unsafe { decode_bc6_chunk_avx2_bmi2(records, out, history, base_i) };
        }
        // SAFETY: runtime AVX2 check succeeded above.
        return unsafe { decode_bc6_chunk_avx2_swar(records, out, history, base_i) };
    }
    decode_bc6_chunk_scalar(records, out, history, base_i)
}

#[cfg(test)]
mod tests;
