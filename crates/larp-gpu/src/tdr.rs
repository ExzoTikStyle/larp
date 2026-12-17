//! Windows' timeout detection and recovery (TDR) for the host GPU, read once
//! when the host device is made (#1054).
//!
//! With `TdrLevel` 0 a GPU that stops answering is never reset: a slow or
//! hung world frame freezes the whole desktop, and the runtime never sees a
//! device removal it could report. With 1 the timeout is a blue screen. Both
//! are set by hand (often to keep slow frames from being reset), so the log
//! names them; raising `TdrDelay` is what gives slow frames room.

use windows_sys::Win32::Foundation::{ERROR_FILE_NOT_FOUND, ERROR_SUCCESS};
use windows_sys::Win32::System::Registry::{
    HKEY_LOCAL_MACHINE, REG_DWORD, RRF_RT_REG_DWORD, RegDeleteKeyValueW, RegGetValueW,
    RegSetKeyValueW,
};

/// Where Windows keeps the values.
const KEY: &str = r"SYSTEM\CurrentControlSet\Control\GraphicsDrivers";

/// The TDR values in the registry; `None` where one is not set and Windows
/// uses its default.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Tdr {
    /// 0 off, 1 bugcheck, 2 recover to VGA, 3 recover (the default).
    pub(crate) level: Option<u32>,
    /// Seconds the GPU may take before it counts as hung (default 2).
    pub(crate) delay: Option<u32>,
    /// Seconds a driver call may take (default 5).
    pub(crate) ddi_delay: Option<u32>,
}

/// Whether Windows' WDDM TDR registry values apply in this process.
///
/// Under Wine/Proton, GPU timeouts are governed by the host kernel's DRM
/// driver rather than Windows' `GraphicsDrivers` registry keys, so probing
/// the registry or giving `larp tdr` advice does not apply.
fn should_probe_registry(wine: bool) -> bool {
    !wine
}

impl Tdr {
    /// Reads the three TDR registry values through `read_dword` unconditionally.
    fn read_raw_with(mut read_dword: impl FnMut(&str) -> Option<u32>) -> Self {
        Tdr {
            level: read_dword("TdrLevel"),
            delay: read_dword("TdrDelay"),
            ddi_delay: read_dword("TdrDdiDelay"),
        }
    }

    /// Reads the TDR values through `read_dword` on native Windows (`!wine`),
    /// or returns `None` without probing under Wine.
    fn read_with(wine: bool, read_dword: impl FnMut(&str) -> Option<u32>) -> Option<Self> {
        should_probe_registry(wine).then(|| Self::read_raw_with(read_dword))
    }

    pub(crate) fn read() -> Option<Self> {
        Self::read_with(crate::host::on_wine(), dword)
    }

    /// What a hung GPU would do to the PC with these values, when that is
    /// worse than a device removal the runtime reports.
    pub(crate) fn warning(&self) -> Option<&'static str> {
        match self.level {
            Some(0) => Some(
                "TdrLevel is 0: Windows never resets a hung GPU, so a GPU hang freezes \
                 the whole PC instead of ending the run with a device removal; delete \
                 TdrLevel (or set it to 3) and raise TdrDelay to give slow frames room",
            ),
            Some(1) => Some(
                "TdrLevel is 1: a GPU timeout stops Windows with a blue screen instead \
                 of ending the run with a device removal; delete TdrLevel (or set it \
                 to 3) and raise TdrDelay to give slow frames room",
            ),
            _ => None,
        }
    }
}

/// A DWORD value under [`KEY`]; `None` when it is missing or not a DWORD.
fn dword(name: &str) -> Option<u32> {
    let key = wide(KEY);
    let name = wide(name);
    let mut value = 0u32;
    let mut size = size_of::<u32>() as u32;
    // SAFETY: `key` and `name` are NUL-terminated UTF-16 strings that outlive
    // the call, and `value` has room for the `size` bytes a DWORD takes.
    let status = unsafe {
        RegGetValueW(
            HKEY_LOCAL_MACHINE,
            key.as_ptr(),
            name.as_ptr(),
            RRF_RT_REG_DWORD,
            std::ptr::null_mut(),
            (&raw mut value).cast(),
            &mut size,
        )
    };
    (status == ERROR_SUCCESS).then_some(value)
}

fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

fn shown(value: Option<u32>) -> String {
    value.map_or_else(|| "default".to_owned(), |v| v.to_string())
}

/// The `TdrDelay`, seconds, from which no hint is given on a removal, and the
/// value `larp tdr --delay` suggests.
pub const ROOMY_DELAY: u32 = 10;

/// Windows' own `TdrDdiDelay` when the value is not set, seconds.
pub const DEFAULT_DDI_DELAY: u32 = 5;

/// `DXGI_ERROR_DEVICE_HUNG`: the reason Windows gives the device whose work
/// ran past the timeout.
const DEVICE_HUNG: u32 = 0x887A_0006;

/// `DXGI_ERROR_DEVICE_RESET`: the reason it gives the other devices on a card
/// it reset.
const DEVICE_RESET: u32 = 0x887A_0007;

/// Whether a removal with this reason can be a GPU timeout, which a longer
/// `TdrDelay` gives room: Windows' reset of a card leaves the device hung or
/// reset, and no other reason. An unknown reason (`None`) may be one.
fn may_be_timeout(reason: Option<u32>) -> bool {
    reason.is_none_or(|r| matches!(r, DEVICE_HUNG | DEVICE_RESET))
}

/// Called once when the host device is found removed, with what
/// `GetDeviceRemovedReason` gave (`None`: not known): with a short `TdrDelay`
/// (Windows' default is 2 s) and a reason a timeout leaves, says in the log
/// how to give slow frames room. With any other reason it says that a longer
/// `TdrDelay` is not expected to help, so nobody raises it for nothing. Reads only;
/// never changes anything.
pub(crate) fn note_removal(reason: Option<u32>) {
    let Some(tdr) = Tdr::read() else { return };
    if !may_be_timeout(reason) {
        tracing::error!(
            reason = %format_args!("{:#010X}", reason.unwrap_or_default()),
            delay = %shown(tdr.delay),
            "device removal with a reason a GPU timeout does not leave (that is \
             {DEVICE_HUNG:#010X} or {DEVICE_RESET:#010X}, with a display driver event 4101 in \
             Windows' System log): a longer TdrDelay is not expected to help this one"
        );
        return;
    }
    if tdr.delay.unwrap_or(2) >= ROOMY_DELAY {
        return;
    }
    tracing::error!(
        delay = %shown(tdr.delay),
        "device removal with a short GPU timeout (TdrDelay): a frame slower than that is \
         reset by Windows; `larp tdr --delay {ROOMY_DELAY}` as Administrator raises it \
         (takes effect after a restart)"
    );
}

fn read_values_with(read_dword: impl FnMut(&str) -> Option<u32>) -> [Option<u32>; 3] {
    let tdr = Tdr::read_raw_with(read_dword);
    [tdr.level, tdr.delay, tdr.ddi_delay]
}

/// `TdrLevel`, `TdrDelay` and `TdrDdiDelay` as the registry has them (`None`:
/// not set, Windows' default), for `larp tdr`.
///
/// Reads the registry directly without gating on `on_wine()`; callers that
/// skip or refuse WDDM TDR settings on Wine check `on_wine()` themselves.
pub fn read_values() -> [Option<u32>; 3] {
    read_values_with(dword)
}

/// Writes the DWORD `name` under [`KEY`]. `Err` is the Win32 error
/// (5: needs Administrator).
pub fn set_value(name: &str, value: u32) -> Result<(), u32> {
    let key = wide(KEY);
    let name = wide(name);
    // SAFETY: zero-ended UTF-16 strings and the DWORD live through the call.
    let status = unsafe {
        RegSetKeyValueW(
            HKEY_LOCAL_MACHINE,
            key.as_ptr(),
            name.as_ptr(),
            REG_DWORD,
            (&raw const value).cast(),
            size_of::<u32>() as u32,
        )
    };
    if status == ERROR_SUCCESS { Ok(()) } else { Err(status) }
}

/// Deletes the value `name` under [`KEY`]; a value that is not there is not
/// an error.
pub fn delete_value(name: &str) -> Result<(), u32> {
    let key = wide(KEY);
    let name = wide(name);
    // SAFETY: zero-ended UTF-16 strings that live through the call.
    let status = unsafe { RegDeleteKeyValueW(HKEY_LOCAL_MACHINE, key.as_ptr(), name.as_ptr()) };
    if status == ERROR_SUCCESS || status == ERROR_FILE_NOT_FOUND { Ok(()) } else { Err(status) }
}

/// Logs the values, and warns when a GPU hang would freeze the PC or stop
/// it with a blue screen.
pub(crate) fn log() {
    let Some(tdr) = Tdr::read() else { return };
    tracing::info!(
        level = %shown(tdr.level),
        delay = %shown(tdr.delay),
        ddi_delay = %shown(tdr.ddi_delay),
        "GPU timeout detection (TdrLevel, TdrDelay, TdrDdiDelay)"
    );
    if let Some(warning) = tdr.warning() {
        tracing::warn!("{warning}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn level(level: Option<u32>) -> Tdr {
        Tdr {
            level,
            ..Tdr::default()
        }
    }

    #[test]
    fn off_and_bugcheck_warn() {
        assert!(level(Some(0)).warning().unwrap().contains("freezes"));
        assert!(level(Some(1)).warning().unwrap().contains("blue screen"));
    }

    #[test]
    fn recovery_and_the_default_do_not_warn() {
        for l in [None, Some(2), Some(3)] {
            assert_eq!(level(l).warning(), None, "TdrLevel {l:?}");
        }
    }

    #[test]
    fn delay_alone_does_not_warn() {
        let tdr = Tdr {
            level: Some(3),
            delay: Some(60),
            ddi_delay: Some(60),
        };
        assert_eq!(tdr.warning(), None);
    }

    #[test]
    fn a_missing_value_reads_as_the_default() {
        assert_eq!(dword("LarpTestNoSuchValue"), None);
    }

    #[test]
    fn only_a_hung_or_reset_device_may_be_a_timeout() {
        assert!(may_be_timeout(Some(DEVICE_HUNG)));
        assert!(may_be_timeout(Some(DEVICE_RESET)));
        // Removed, driver internal error, invalid call, out of memory.
        for other in [0x887A_0005, 0x887A_0020, 0x887A_0001, 0x8007_000E] {
            assert!(!may_be_timeout(Some(other)), "{other:#010X}");
        }
    }

    #[test]
    fn an_unknown_reason_may_be_a_timeout() {
        assert!(may_be_timeout(None));
    }

    #[test]
    fn shown_names_the_default() {
        assert_eq!(shown(None), "default");
        assert_eq!(shown(Some(60)), "60");
    }

    #[test]
    fn wine_skips_windows_tdr_registry_probes() {
        assert!(should_probe_registry(false));
        assert!(!should_probe_registry(true));

        let mut native_probed = Vec::new();
        let native_read = Tdr::read_with(false, |name| {
            native_probed.push(name.to_owned());
            match name {
                "TdrLevel" => Some(3),
                "TdrDelay" => Some(10),
                "TdrDdiDelay" => Some(15),
                _ => None,
            }
        });
        assert_eq!(
            native_read,
            Some(Tdr {
                level: Some(3),
                delay: Some(10),
                ddi_delay: Some(15),
            })
        );
        assert_eq!(native_probed, ["TdrLevel", "TdrDelay", "TdrDdiDelay"]);

        let mut unset_probed = Vec::new();
        let unset_read = Tdr::read_with(false, |name| {
            unset_probed.push(name.to_owned());
            None
        });
        assert_eq!(unset_read, Some(Tdr::default()));
        assert_eq!(unset_probed.len(), 3);

        let mut wine_probed = Vec::new();
        let wine_read = Tdr::read_with(true, |name| {
            wine_probed.push(name.to_owned());
            Some(0)
        });
        assert_eq!(wine_read, None);
        assert!(wine_probed.is_empty(), "expected 0 probes on Wine, got {wine_probed:?}");
    }

    #[test]
    fn read_values_reads_registry_without_wine_gate() {
        let mut probed = Vec::new();
        let values = read_values_with(|name| {
            probed.push(name.to_owned());
            match name {
                "TdrLevel" => Some(3),
                "TdrDelay" => Some(12),
                "TdrDdiDelay" => Some(20),
                _ => None,
            }
        });
        assert_eq!(values, [Some(3), Some(12), Some(20)]);
        assert_eq!(probed, ["TdrLevel", "TdrDelay", "TdrDdiDelay"]);

        let mut unset_probed = Vec::new();
        let unset = read_values_with(|name| {
            unset_probed.push(name.to_owned());
            None
        });
        assert_eq!(unset, [None, None, None]);
        assert_eq!(unset_probed, ["TdrLevel", "TdrDelay", "TdrDdiDelay"]);
    }
}
