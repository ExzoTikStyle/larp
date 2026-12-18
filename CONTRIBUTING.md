# Contributing to larp

Thank you for helping improve `larp`! Because this project moves fast across Windows NVIDIA, Windows AMD, and Linux/Proton, please follow these guidelines so maintainers can review and merge your work quickly and safely.

## Pull Request Rules
1. **Keep PRs small and focused.** One PR = one bug fix, optimization, or feature. Large multi-feature PRs are hard to bisect and will be asked to split.
2. **Never break Windows NVIDIA Stable (`main`).** A change that is correct and no slower everywhere ships everywhere. A workaround is gated on the property that causes the problem (a driver behaviour, a device feature or limit, a vkd3d-proton behaviour); `on_wine()` / `is_amd()` only when Wine or the vendor itself is the cause. AMD-only work may also target `amd-test`; Linux work targets `main`.
3. **State cache impact honestly.** Any change to `crates/larp-shader/` or `shaders/` invalidates users' compiled shader/pipeline caches — note `NONE`, `PARTIAL`, or `FULL` in the PR template.
4. **Add proportionate tests and report real hardware honestly.** Run the focused tests that cover the changed behaviour and the affected crate/callers where relevant. Do not make `cargo test --workspace`, `cargo check --workspace --features diagnostics` or `cargo build --release -p larp` mandatory local checks for every PR: broad workspace validation belongs to CI. Clearly state whether a change was tested in-game (and on which GPU/driver/OS) or unit-tested only.
5. **Respect `blobs.rs` scoping (PR #376).** Native Windows PSO blobs must stay scoped by adapter, driver version, and PIX mode (`legacy_windows_blobs_are_ignored_and_incomplete_identity_reuses_only_memory` must pass).
6. **Pure LF on Linux scripts.** All files under `linux/` must use LF line endings and pass `bash -n`.
7. **Zero copyrighted or binary files.** Never commit `.exe`, `.dll`, `.pdb`, game files, dumps, keys, or piracy/repack links. All contributions are licensed under **GPL-3.0-or-later**.

## Windows Toolchain Checks

For fast iteration, run the test or test filter covering the changed behaviour first, then the touched crate's relevant library tests when the change can affect their interactions. For example: `cargo test -p larp-hle --lib <test-filter>` and, when warranted, `cargo test -p larp-hle --lib`. Expand to other crates only when the change affects their interfaces or behaviour. Re-running the entire workspace after a one-function change adds compilation and test time without proportionate signal; CI performs broad workspace checks.

On Windows, verify with both the GNU and MSVC 1.100 toolchains when the change's risk or platform impact calls for it. Run MSVC tests from a Visual Studio developer environment with `rustup run 1.100.0-x86_64-pc-windows-msvc cargo test -p <crate> --lib <test-filter>`. For GNU commands, put the matching MinGW runtime DLL directory before other MinGW directories on `PATH`; in PowerShell, set `$env:RUSTFLAGS = '-C link-arg=-luuid'` when testing `larp-gpu`. For GNU clippy, use a separate target directory such as `$env:CARGO_TARGET_DIR = 'target\\gnu-lint'`.

If a change touches GPU cache paths, also run `cargo test -p larp-gpu legacy_windows_blobs_are_ignored_and_incomplete_identity_reuses_only_memory` to preserve the adapter, driver, and PIX scoping required by PR #376.

### GPU tests and the Agility SDK

The GPU tests that need Shader Model 6.6, in `larp-gpu` and `larp-shader`, run on Windows' own Direct3D 12 runtime when it has Shader Model 6.6 (Windows 11 does). Windows 10's runtime does not. There, an MSVC test build loads an Agility SDK runtime from `D3D12\` beside the test program, as `larp.exe` does from `bin\D3D12\`. That folder is:

- `target\debug\deps\D3D12\` for a debug build;
- `target\release\deps\D3D12\` with `--release`;
- the same under `CARGO_TARGET_DIR`, if you set it.

Put `D3D12Core.dll` and `d3d12SDKLayers.dll` there. Use Agility SDK 1.600 or newer; the tests take an older runtime, or a file whose exported SDK version and file version disagree, for none. Take them from a larp release's `bin\D3D12\`, or from `build\native\bin\x64\` of the NuGet package [`Microsoft.Direct3D.D3D12` 1.620.2](https://www.nuget.org/packages/Microsoft.Direct3D.D3D12/1.620.2). Without a supported runtime, those tests skip and print the folder the files go in. `cargo clean` deletes the folder.

The Agility SDK has no WARP of its own, so on Windows 10 the tests skip their WARP runs.

## Becoming a Triage or Subsystem Maintainer
Active contributors with a track record of clean, well-tested PRs or accurate log triage may be invited to:
1. **Triage role:** label issues, request missing `zip-logs`, close verified duplicates.
2. **Subsystem Reviewer / Maintainer:** review PRs in your area of expertise (GPU/D3D12, Shaders, AMD, Linux/Proton, Audio, Input). All merges to `main` and `amd-test` require green CI and PR review; release tags (`v*`) remain repository-admin only.

### Maintainer Triage Queues
- **New issues to triage:** `is:issue is:open label:triage`
- **Safe zero-recompile PRs to review first:** `is:pr is:open label:cache:none -label:size:XL`
- **Verified & ready for final merge:** `is:pr is:open label:reviewed-ready`
