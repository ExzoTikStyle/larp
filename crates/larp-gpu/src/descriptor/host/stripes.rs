//! LARP_DESCRIPTOR_STRIPES selects the mapping once per heap. Mode 0 uses 64
//! low-bit locks. Modes 1 and 2 hash the slot into at most 1,024 and 16,384
//! cache-line-sized locks respectively (64 KiB and 1 MiB per large heap).

// Adapted from Darner 710852a (descriptor/host.rs), based on ReVIctory
// 74ff043. The mapping is fixed for each heap's entire lifetime. Every
// reader, writer, eviction check and try-lock must choose the same stripe.

/// Default stripe mode when `LARP_DESCRIPTOR_STRIPES` is unset.
pub(super) const DEFAULT_MODE: u8 = 2;

/// Parses `LARP_DESCRIPTOR_STRIPES`: unset (`NotPresent`) uses [`DEFAULT_MODE`],
/// valid integers select that mode, and unrecognized or non-Unicode values
/// fall back to mode 0 (`64` locks).
pub(super) fn parse_mode(value: Result<String, std::env::VarError>) -> u8 {
    match value {
        Ok(v) => v.trim().parse::<u8>().unwrap_or(0),
        Err(std::env::VarError::NotPresent) => DEFAULT_MODE,
        Err(std::env::VarError::NotUnicode(_)) => 0,
    }
}

pub(super) struct Stripes {
    bits: u32,
    hash: bool,
}
impl Stripes {
    pub(super) fn new(count: usize, mode: u8) -> Self {
        let cap = match mode {
            1 => 10,
            2 => 14,
            _ => 6,
        };
        let bits = count
            .min(1 << cap)
            .next_power_of_two()
            .trailing_zeros()
            .clamp(6, cap);
        Self {
            bits,
            hash: cap != 6,
        }
    }
    pub(super) fn len(&self) -> usize {
        1usize << self.bits
    }
    #[inline]
    pub(super) fn at(&self, index: u32) -> usize {
        if self.hash {
            (index.wrapping_mul(0x9e37_79b1) >> (32 - self.bits)) as usize
        } else {
            index as usize & 63
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn descriptor_stripes_are_bounded_and_spread_regular_strides() {
        for size in [0, 1, 63, 128, 4096, 1000000, u32::MAX as usize] {
            for mode in [0, 1, 2] {
                let map = Stripes::new(size, mode);
                assert!((64..=16384).contains(&map.len()));
                for i in 0..10000 {
                    assert!(map.at(i) < map.len());
                }
                if mode == 0 {
                    assert_eq!(map.at(128), 0);
                }
            }
        }
        let m = Stripes::new(1 << 20, 2);
        assert!(
            (0..256)
                .map(|i| m.at(i * 64))
                .collect::<std::collections::HashSet<_>>()
                .len()
                > 200
        );
    }

    #[test]
    fn default_and_unknown_modes_keep_the_original_mapping() {
        for mode in [0, 3, 255] {
            let m = Stripes::new(1_000_000, mode);
            assert_eq!(m.len(), 64);
            for i in [0, 1, 63, 64, 999_999, u32::MAX] {
                assert_eq!(m.at(i), i as usize & 63);
            }
        }
        assert_eq!(Stripes::new(1_000_000, 1).len(), 1024);
        assert_eq!(Stripes::new(1_000_000, 2).len(), 16384);
    }

    #[test]
    fn parse_mode_uses_default_when_unset_and_parses_overrides() {
        use std::env::VarError;
        use std::ffi::OsString;

        assert_eq!(parse_mode(Err(VarError::NotPresent)), 2);
        assert_eq!(parse_mode(Err(VarError::NotUnicode(OsString::from("bad")))), 0);
        assert_eq!(parse_mode(Ok("0".to_owned())), 0);
        assert_eq!(parse_mode(Ok("1".to_owned())), 1);
        assert_eq!(parse_mode(Ok("2".to_owned())), 2);
        assert_eq!(parse_mode(Ok(" 2 ".to_owned())), 2);
        assert_eq!(parse_mode(Ok("\t0\n".to_owned())), 0);
        assert_eq!(parse_mode(Ok("invalid".to_owned())), 0);
        assert_eq!(parse_mode(Ok(String::new())), 0);
        assert_eq!(parse_mode(Ok("-1".to_owned())), 0);
        assert_eq!(parse_mode(Ok("999".to_owned())), 0);
    }
}
