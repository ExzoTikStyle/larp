#![cfg(all(windows, feature = "diagnostics"))]

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

struct TempDir(PathBuf);

impl TempDir {
    fn new() -> Self {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "larp-relaunch-trace-{}-{nonce}",
            std::process::id()
        ));
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn unconfirmed_predecessor_keeps_shared_trace_file_and_confirmed_start_writes_new_trace() {
    let temp = TempDir::new();
    let cache = temp.0.join("cache");
    let data = temp.0.join("data");
    fs::create_dir_all(&cache).unwrap();
    fs::create_dir_all(&data).unwrap();
    let missing_exe = temp.0.join("missing.exe");

    // Negative cases: zero and malformed inherited handle values must fail the
    // predecessor wait, warn, and avoid truncating the existing trace file.
    for bad_handle in ["0", "not-a-handle"] {
        let existing_trace = temp.0.join(format!("predecessor-{bad_handle}.jsonl"));
        let sentinel = "predecessor trace line\n";
        fs::write(&existing_trace, sentinel).unwrap();

        let output = Command::new(env!("CARGO_BIN_EXE_larp"))
            .env("LARP_CACHE_DIR", &cache)
            .env("LARP_DATA_DIR", &data)
            .env("LARP_GAME_DIR", &temp.0)
            .env("LARP_LOG", "warn")
            .env("NO_COLOR", "1")
            .env("LARP_RELAUNCHED_FROM", bad_handle)
            .env("LARP_ZONE_TRACE", &existing_trace)
            .args(["run"])
            .arg(&missing_exe)
            .output()
            .unwrap();

        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            !output.status.success(),
            "expected error for missing exe, got {output:?}"
        );
        assert_eq!(
            fs::read_to_string(&existing_trace).unwrap(),
            sentinel,
            "bad handle {bad_handle:?} truncated shared trace file; stderr={stderr}"
        );
        assert!(
            stderr.contains("LARP_ZONE_TRACE"),
            "expected warning mentioning LARP_ZONE_TRACE for {bad_handle:?}, stderr={stderr}"
        );
    }

    // Positive control: when LARP_RELAUNCHED_FROM is absent, LARP_ZONE_TRACE
    // stays active and flushes the run summary to the trace file.
    let active_trace = temp.0.join("active-trace.jsonl");
    let output = Command::new(env!("CARGO_BIN_EXE_larp"))
        .env("LARP_CACHE_DIR", &cache)
        .env("LARP_DATA_DIR", &data)
        .env("LARP_GAME_DIR", &temp.0)
        .env("LARP_LOG", "warn")
        .env("NO_COLOR", "1")
        .env_remove("LARP_RELAUNCHED_FROM")
        .env("LARP_ZONE_TRACE", &active_trace)
        .args(["run"])
        .arg(&missing_exe)
        .output()
        .unwrap();

    assert!(
        !output.status.success(),
        "expected error for missing exe, got {output:?}"
    );
    let recorded = fs::read_to_string(&active_trace).unwrap();
    assert!(
        recorded.contains(r#""kind":"summary""#),
        "expected flushed summary in positive control, got {recorded:?}"
    );
}
