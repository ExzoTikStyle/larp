#![cfg(windows)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

static NEXT_PACKAGE: AtomicU64 = AtomicU64::new(0);

struct Package(PathBuf);

impl Package {
    fn stage(built: &str) -> (Self, PathBuf, PathBuf, PathBuf) {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let seq = NEXT_PACKAGE.fetch_add(1, Ordering::Relaxed);
        let root =
            std::env::temp_dir().join(format!("larp-package-{}-{nonce}-{seq}", std::process::id()));
        fs::create_dir(&root).unwrap();
        let shaders = root.join("bin/shader-replace");
        fs::create_dir_all(&shaders).unwrap();
        let exe = root.join("bin/larp.exe");
        fs::copy(env!("CARGO_BIN_EXE_larp"), &exe).unwrap();
        let input = root.join("input");
        fs::create_dir(&input).unwrap();
        let outputs = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/shader-replace");
        for name in built.lines() {
            fs::copy(outputs.join(name), shaders.join(name)).unwrap();
        }
        (Package(root), shaders, exe, input)
    }

    fn run_translate(&self, exe: &Path, shaders: &Path, input: &Path, native: &str) -> String {
        let output = Command::new(exe)
            .current_dir(&self.0)
            .env("LARP_SHADER_REPLACE", shaders)
            .env("LARP_NATIVE_SHADERS", native)
            .env("LARP_LOG", "warn")
            .env("NO_COLOR", "1")
            .arg("translate")
            .arg(input)
            .output()
            .unwrap();
        let log = String::from_utf8_lossy(&output.stderr).into_owned();
        assert!(output.status.success(), "{log}");
        log
    }
}

impl Drop for Package {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn packaged_executable_names_the_missing_built_shader() {
    let built = include_str!(concat!(env!("OUT_DIR"), "/shader-replacements.txt"));
    let (package, shaders, exe, input) = Package::stage(built);
    let mut names = built.lines().filter(|name| name.ends_with(".dxil"));
    let first = names.next().expect("a built replacement");
    let second = names.next().expect("a second built replacement");
    let run = |native: &str| package.run_translate(&exe, &shaders, &input, native);
    let warning = "files built for this executable are missing";
    let complete = run("");
    assert!(!complete.contains(warning), "{complete}");

    let hash = first.split_once('.').unwrap().0;
    let overridden = run(hash);
    assert!(!overridden.contains(warning), "{overridden}");

    fs::remove_file(shaders.join(first)).unwrap();
    let one_missing = run(hash);
    assert!(one_missing.contains(warning) && one_missing.contains(first), "{one_missing}");

    fs::remove_file(shaders.join(second)).unwrap();
    let two_missing = run("");
    assert!(two_missing.contains(warning), "{two_missing}");
    for name in [first, second] {
        assert!(two_missing.contains(name), "{two_missing}");
    }
}

#[test]
fn retired_atmospheric_gather_shaders_are_not_packaged() {
    let built = include_str!(concat!(env!("OUT_DIR"), "/shader-replacements.txt"));
    assert!(
        built.lines().any(|name| name.ends_with(".compute.dxil")),
        "expected active compute replacements in shader-replacements.txt"
    );
    for retired in [
        "7c1419b5888b6d38.compute.dxil",
        "136986812880cead.compute.dxil",
    ] {
        assert!(
            !built.lines().any(|name| name == retired),
            "{retired} is still packaged"
        );
    }
}

#[test]
fn packaged_executable_names_a_missing_built_sidecar() {
    let built = include_str!(concat!(env!("OUT_DIR"), "/shader-replacements.txt"));
    let interface = built
        .lines()
        .find(|name| name.ends_with(".interface"))
        .expect("built replacements must list .interface sidecars");
    let views = built
        .lines()
        .find(|name| name.ends_with(".views"))
        .expect("built replacements must list .views sidecars");
    let (package, shaders, exe, input) = Package::stage(built);
    let warning = "files built for this executable are missing";
    let complete = package.run_translate(&exe, &shaders, &input, "");
    assert!(!complete.contains(warning), "{complete}");

    fs::remove_file(shaders.join(interface)).unwrap();
    let missing_interface = package.run_translate(&exe, &shaders, &input, "");
    assert!(
        missing_interface.contains(warning) && missing_interface.contains(interface),
        "{missing_interface}"
    );

    fs::remove_file(shaders.join(views)).unwrap();
    let missing_both = package.run_translate(&exe, &shaders, &input, "");
    assert!(
        missing_both.contains(warning)
            && missing_both.contains(interface)
            && missing_both.contains(views),
        "{missing_both}"
    );
}
