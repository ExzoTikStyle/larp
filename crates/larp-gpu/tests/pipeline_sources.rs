//! Ensures `larp_gpu::manifest_pipeline_sources()` stays complete relative to
//! `crates/larp-gpu/src/{pipeline,descriptor}` files and transitive `crate::` /
//! `super::` imports from all listed pipeline manifest sources.

use std::collections::{BTreeSet, HashMap, VecDeque};
use std::path::{Path, PathBuf};

/// Modules imported by `PIPELINE_SOURCES` files that do not change PSO
/// descriptors, root signatures, descriptor/sampler heap limits, shader DXIL
/// translation/replacement, or pipeline blob naming (either runtime-only or
/// captured directly by `translation_settings()` / `Parts`).
const NON_DESCRIPTOR_MODULES: &[(&str, &str)] = &[
    ("affinity", "runtime CPU placement of background pipeline workers"),
    ("askwhy", "stall diagnostics and GPU hang wait reporting"),
    ("barriers", "runtime resource state transition emission on command lists"),
    ("bufobj", "buffer allocation and GPU address placement, not PSO descriptions"),
    ("capture", "runtime frame capture triggers and PIX/RenderDoc markers"),
    ("cardzones", "VRAM heap allocation zone counters and logging"),
    ("commit_pressure", "runtime Windows system-commit headroom sampler for mip and texture-heap trimming"),
    ("constcheck", "diagnostics-only constant buffer content validation"),
    ("copyback", "runtime GPU-to-CPU staging readbacks"),
    ("copystat", "allocation/copy statistics counters"),
    ("cullfirst", "runtime-only classification of dependent culling shader pipelines and their skip guard"),
    ("dlss", "upscaler dispatch runtime state, not shader/PSO naming"),
    ("drivercache", "runtime-only NVIDIA DXCache working-set trimming; memory only, not PSO descriptions"),
    ("finals", "present/final-target tracking and shutdown checks"),
    ("frame", "frame counters, pacing, and present hooks"),
    ("heapfeed", "runtime descriptor copy batching into GPU heaps"),
    ("heaps", "descriptor heap allocation pools, not descriptor limits in translation"),
    ("host", "calls `set_host_max_wave` once at init (captured via `host_uses_wave32()` in `translation_settings()`) and `set_host_native16` (captured via `native_f16()` there) and exposes adapter/driver/capability queries (`nvidia_driver_version()`, `is_nvidia_blackwell()`, `mesh_shaders()`, `depth_bounds()`, `is_amd()`, `native_16bit_ops()`) captured directly in `Parts`"),
    ("hostmem", "host-visible upload memory allocator"),
    ("hud_layout", "UI HUD overlay layout metadata"),
    ("hudless", "HUD-less frame capture output routing"),
    ("list", "D3D12 command list recording wrapper and COM state"),
    ("loopreport", "diagnostics shader loop-limit telemetry buffer and readback"),
    ("made", "runtime created-resource tracking table"),
    ("memory", "title physical/virtual memory mapping bookkeeping"),
    ("mesh_rest", "runtime-only rest pipeline bound after mesh draws on Intel; a separate PSO, not part of title pipeline blob identity"),
    ("mips", "streaming mip residency feedback tracking"),
    ("object", "D3D12 COM resource handle wrappers and lifetimes"),
    ("overlay", "debug overlay UI drawing and metrics"),
    ("pager", "virtual texture/resource page mapping runtime"),
    ("passes", "diagnostics-only render pass boundary counters"),
    ("passrec", "diagnostics-only render pass recording trace"),
    ("perf_flags", "runtime performance trace flags"),
    ("pickwatch", "diagnostics-only shader/view pick watchpoints"),
    ("pieces", "buffer sub-piece placement tracking"),
    ("pix", "PIX marker emission and DLL detection (also hashed via `dir`)"),
    ("placedrt", "optional placed render-target heap allocation; resource descriptions are unchanged"),
    ("poolheap", "pooled heap sub-allocator"),
    ("query", "timestamp/occlusion query heap management"),
    ("queue", "command queue submission wrapper"),
    ("regions", "memory region alias tracking"),
    ("residency", "MakeResident / Evict paging manager"),
    ("rr", "ray reconstruction's G-buffer bind capture and guide conversion at the upscaler dispatch, not shader/PSO naming"),
    ("safecopy", "diagnostics-only safe buffer copy helpers"),
    ("shadow", "title address shadow table bookkeeping"),
    ("shows", "diagnostics-only descriptor inspection formatting"),
    ("skinstat", "diagnostics-only skinned mesh draw counters"),
    ("slotfree", "deferred view slot recycling across frames in flight"),
    ("sparse", "tiled/sparse resource page update runtime"),
    ("stall", "CPU/GPU wait and stall telemetry"),
    ("tablefill", "runtime descriptor table population helpers"),
    ("tableslots", "diagnostics-only material slot inspection"),
    ("texevents", "texture lifecycle logging events"),
    ("texheap", "texture allocation heap manager"),
    ("texlevels", "diagnostics-only texture mip level tracking"),
    ("texture", "texture resource creation and view formatting helpers"),
    ("vmcalls", "console VM/guest ABI helper wrappers"),
    ("watch", "diagnostics-only resource watchpoints"),
    ("wcheap", "write-combined heap ownership and release notifications, not pipeline descriptions"),
];

fn collect_rs_files(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            collect_rs_files(&path, out);
        } else if path.extension().is_some_and(|e| e == "rs") {
            out.push(path);
        }
    }
}

fn is_test_only_file(rel: &str) -> bool {
    rel.ends_with("/tests.rs")
        || rel.ends_with("_tests.rs")
        || rel.ends_with("_test.rs")
}

fn strip_comments_and_strings(text: &str) -> String {
    let bytes = text.as_bytes();
    let n = bytes.len();
    let mut out = String::with_capacity(n);
    let mut i = 0;

    let is_ident_char = |b: u8| b.is_ascii_alphanumeric() || b == b'_';

    while i < n {
        // Line comment `// ...`
        if i + 1 < n && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            while i < n && bytes[i] != b'\n' {
                i += 1;
            }
            out.push(' ');
            continue;
        }
        // Nested block comment `/* ... */`
        if i + 1 < n && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            i += 2;
            let mut depth = 1usize;
            while i < n && depth > 0 {
                if i + 1 < n && bytes[i] == b'/' && bytes[i + 1] == b'*' {
                    depth += 1;
                    i += 2;
                } else if i + 1 < n && bytes[i] == b'*' && bytes[i + 1] == b'/' {
                    depth -= 1;
                    i += 2;
                } else {
                    i += 1;
                }
            }
            out.push(' ');
            continue;
        }
        // Raw string literal: `r#"..."#`, `br#"..."#`, `cr#"..."#`
        let boundary = i == 0 || !is_ident_char(bytes[i - 1]);
        if boundary {
            let prefix_len = if i + 1 < n && (bytes[i] == b'b' || bytes[i] == b'c') && bytes[i + 1] == b'r' {
                Some(2)
            } else if bytes[i] == b'r' {
                Some(1)
            } else {
                None
            };
            if let Some(plen) = prefix_len {
                let mut j = i + plen;
                while j < n && bytes[j] == b'#' {
                    j += 1;
                }
                if j < n && bytes[j] == b'"' {
                    let hashes = j - (i + plen);
                    j += 1;
                    while j < n {
                        if bytes[j] == b'"' && j + 1 + hashes <= n && bytes[j + 1..j + 1 + hashes].iter().all(|&b| b == b'#') {
                            j += 1 + hashes;
                            break;
                        }
                        j += 1;
                    }
                    out.push(' ');
                    i = j;
                    continue;
                }
            }
        }
        // Byte/C/normal string literal `"..."`
        if (boundary && (bytes[i] == b'b' || bytes[i] == b'c') && i + 1 < n && bytes[i + 1] == b'"')
            || bytes[i] == b'"'
        {
            if bytes[i] != b'"' {
                i += 1;
            }
            i += 1;
            while i < n {
                if bytes[i] == b'\\' {
                    i += 2;
                } else if bytes[i] == b'"' {
                    i += 1;
                    break;
                } else {
                    i += 1;
                }
            }
            out.push(' ');
            continue;
        }
        // Character/byte literal `'x'` or `b'x'` or `'\x..'`; leave lifetimes `'a` intact.
        if (boundary && bytes[i] == b'b' && i + 1 < n && bytes[i + 1] == b'\'') || bytes[i] == b'\'' {
            let q = if bytes[i] == b'b' { i + 1 } else { i };
            if q + 1 < n && bytes[q + 1] == b'\\' {
                let mut k = q + 3;
                while k < n && k < q + 12 {
                    if bytes[k] == b'\'' {
                        i = k + 1;
                        out.push(' ');
                        break;
                    }
                    k += 1;
                }
                if k < n && k < q + 12 && bytes[k] == b'\'' {
                    continue;
                }
            } else if q + 2 < n && bytes[q + 2] == b'\'' {
                i = q + 3;
                out.push(' ');
                continue;
            }
        }

        let ch = text[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

#[derive(Debug, PartialEq, Eq)]
enum Tok<'a> {
    Ident(&'a str),
    ColonColon,
    LBrace,
    RBrace,
    Comma,
    Semi,
    Other(char),
}

fn tokenize(s: &str) -> Vec<Tok<'_>> {
    let mut toks = Vec::new();
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
        } else if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            i += 1;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            toks.push(Tok::Ident(&s[start..i]));
        } else if b == b':' && i + 1 < bytes.len() && bytes[i + 1] == b':' {
            toks.push(Tok::ColonColon);
            i += 2;
        } else {
            let ch = s[i..].chars().next().unwrap();
            i += ch.len_utf8();
            toks.push(match ch {
                '{' => Tok::LBrace,
                '}' => Tok::RBrace,
                ',' => Tok::Comma,
                ';' => Tok::Semi,
                c => Tok::Other(c),
            });
        }
    }
    toks
}

fn module_segments(file_rel: &str) -> Vec<&str> {
    if file_rel == "lib.rs" || file_rel == "main.rs" {
        return Vec::new();
    }
    let mut segs: Vec<&str> = file_rel.split('/').collect();
    if let Some(last) = segs.last_mut() {
        *last = last.strip_suffix(".rs").unwrap_or(last);
    }
    if segs.last() == Some(&"mod") {
        segs.pop();
    }
    segs
}

fn skip_balanced_braces(toks: &[Tok<'_>], pos: &mut usize) {
    if *pos >= toks.len() || toks[*pos] != Tok::LBrace {
        return;
    }
    let mut depth = 0usize;
    while *pos < toks.len() {
        match toks[*pos] {
            Tok::LBrace => depth += 1,
            Tok::RBrace => {
                depth -= 1;
                if depth == 0 {
                    *pos += 1;
                    return;
                }
            }
            _ => {}
        }
        *pos += 1;
    }
}

fn collect_root_suffix(toks: &[Tok<'_>], mut pos: usize, out: &mut BTreeSet<String>) {
    if pos >= toks.len() {
        return;
    }
    match toks[pos] {
        Tok::LBrace => {
            pos += 1;
            let mut expect_head = true;
            while pos < toks.len() {
                match toks[pos] {
                    Tok::RBrace => break,
                    Tok::Comma => {
                        expect_head = true;
                        pos += 1;
                    }
                    Tok::LBrace => {
                        skip_balanced_braces(toks, &mut pos);
                    }
                    Tok::Ident(name) => {
                        if expect_head && name != "self" && name != "super" && name != "crate" {
                            out.insert(name.to_owned());
                            expect_head = false;
                        } else {
                            expect_head = false;
                        }
                        pos += 1;
                    }
                    _ => {
                        expect_head = false;
                        pos += 1;
                    }
                }
            }
        }
        Tok::Ident(name) if name != "self" && name != "super" && name != "crate" => {
            out.insert(name.to_owned());
        }
        _ => {}
    }
}

fn extract_crate_modules_for_file(text: &str, file_rel: &str) -> BTreeSet<String> {
    let clean = strip_comments_and_strings(text);
    let toks = tokenize(&clean);
    let mut cur_mod_path: Vec<&str> = module_segments(file_rel);
    let mut brace_mods: Vec<Option<&str>> = Vec::new();
    let mut mods = BTreeSet::new();

    let mut i = 0;
    while i < toks.len() {
        if toks[i] == Tok::Ident("mod")
            && i + 2 < toks.len()
            && let Tok::Ident(mname) = toks[i + 1]
            && toks[i + 2] == Tok::LBrace
        {
            cur_mod_path.push(mname);
            brace_mods.push(Some(mname));
            i += 3;
            continue;
        }
        if toks[i] == Tok::LBrace {
            brace_mods.push(None);
            i += 1;
            continue;
        }
        if toks[i] == Tok::RBrace {
            if let Some(Some(_)) = brace_mods.pop() {
                cur_mod_path.pop();
            }
            i += 1;
            continue;
        }
        if toks[i] == Tok::Ident("crate") && i + 1 < toks.len() && toks[i + 1] == Tok::ColonColon {
            collect_root_suffix(&toks, i + 2, &mut mods);
            i += 2;
            continue;
        }
        if toks[i] == Tok::Ident("super") && i + 1 < toks.len() && toks[i + 1] == Tok::ColonColon {
            let mut supers = 0usize;
            let mut j = i;
            while j + 1 < toks.len() && toks[j] == Tok::Ident("super") && toks[j + 1] == Tok::ColonColon {
                supers += 1;
                j += 2;
            }
            assert!(
                supers <= cur_mod_path.len(),
                "{file_rel}: `super::` chain depth {supers} exceeds module depth {} ({cur_mod_path:?})",
                cur_mod_path.len()
            );
            let remaining = &cur_mod_path[..cur_mod_path.len() - supers];
            if let Some(&root) = remaining.first() {
                mods.insert(root.to_owned());
            } else {
                collect_root_suffix(&toks, j, &mut mods);
            }
            i = j;
            continue;
        }
        i += 1;
    }
    mods
}

#[test]
fn extract_crate_modules_handles_edge_cases() {
    let grouped = extract_crate_modules_for_file("use crate::{draw, rt::X};", "pipeline/make.rs");
    assert_eq!(grouped, BTreeSet::from(["draw".to_owned(), "rt".to_owned()]));

    let multiline = extract_crate_modules_for_file(
        "use crate::{\n    a::{b, c},\n    d::Item,\n};",
        "pipeline/make.rs",
    );
    assert_eq!(multiline, BTreeSet::from(["a".to_owned(), "d".to_owned()]));

    let spaced = extract_crate_modules_for_file("let _ = crate :: foo :: bar();", "pipeline.rs");
    assert_eq!(spaced, BTreeSet::from(["foo".to_owned()]));

    let ignored_comments_and_strings = extract_crate_modules_for_file(
        "// crate::comment_only\n/// crate::doc_only\n/* nested /* crate::block_nested */ crate::block */\nlet s = \"crate::in_string\";\nlet r = r#\"crate::in_raw\"#;\n",
        "pipeline.rs",
    );
    assert!(ignored_comments_and_strings.is_empty(), "{ignored_comments_and_strings:?}");

    let word_boundary = extract_crate_modules_for_file(
        "use my_crate::x; use notcrate::y;",
        "pipeline.rs",
    );
    assert!(word_boundary.is_empty(), "{word_boundary:?}");

    let super_root = extract_crate_modules_for_file(
        "use super::x; use super::{y, z::W};",
        "pipeline.rs",
    );
    assert_eq!(
        super_root,
        BTreeSet::from(["x".to_owned(), "y".to_owned(), "z".to_owned()])
    );

    let super_sub = extract_crate_modules_for_file("use super::blobs;", "pipeline/make.rs");
    assert_eq!(super_sub, BTreeSet::from(["pipeline".to_owned()]));

    let inline_mod = extract_crate_modules_for_file(
        "#[cfg(test)] mod tests { use super::packed_indices_len; }",
        "bvh.rs",
    );
    assert_eq!(inline_mod, BTreeSet::from(["bvh".to_owned()]));

    let inline_nested_mod = extract_crate_modules_for_file(
        "mod a { mod b { use super::super::super::ext; } }",
        "pipeline.rs",
    );
    assert_eq!(inline_nested_mod, BTreeSet::from(["ext".to_owned()]));

    let subfile_inline_mod = extract_crate_modules_for_file(
        "mod tests { use super::super::make; }",
        "pipeline/created.rs",
    );
    assert_eq!(subfile_inline_mod, BTreeSet::from(["pipeline".to_owned()]));
}

#[test]
fn manifest_pipeline_sources_cover_pipeline_descriptor_and_imports() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let listed: HashMap<&str, &str> = larp_gpu::manifest_pipeline_sources().iter().copied().collect();
    assert_eq!(
        listed.len(),
        larp_gpu::manifest_pipeline_sources().len(),
        "duplicate path in PIPELINE_SOURCES"
    );

    // Validate `NON_DESCRIPTOR_MODULES` entries are unique and documented.
    let mut non_desc: HashMap<&str, &str> = HashMap::new();
    for &(module, why) in NON_DESCRIPTOR_MODULES {
        assert!(!why.trim().is_empty(), "empty justification for `{module}`");
        assert!(
            non_desc.insert(module, why).is_none(),
            "duplicate NON_DESCRIPTOR_MODULES entry `{module}`"
        );
    }

    // Every listed entry exists under `src/` and matches its on-disk content.
    let mut covered_roots = BTreeSet::new();
    for (&rel, &embedded) in &listed {
        let on_disk = std::fs::read_to_string(src.join(rel))
            .unwrap_or_else(|e| panic!("missing source `{rel}`: {e}"));
        assert_eq!(embedded, on_disk, "stale include for `{rel}`");
        let root = rel
            .split('/')
            .next()
            .unwrap()
            .strip_suffix(".rs")
            .unwrap_or_else(|| rel.split('/').next().unwrap());
        covered_roots.insert(root.to_owned());
    }

    // Every non-test `.rs` file under any covered module directory (`pipeline/`, `descriptor/`, etc.) is covered.
    for root in &covered_roots {
        let sub_dir = src.join(root);
        if sub_dir.is_dir() {
            let mut files = Vec::new();
            collect_rs_files(&sub_dir, &mut files);
            files.sort();
            for path in files {
                let rel = path
                    .strip_prefix(&src)
                    .unwrap()
                    .to_string_lossy()
                    .replace('\\', "/");
                if is_test_only_file(&rel) {
                    continue;
                }
                assert!(
                    listed.contains_key(rel.as_str()),
                    "`{rel}` missing from pipeline manifest PIPELINE_SOURCES"
                );
            }
        }
    }
    assert!(listed.contains_key("pipeline.rs"));
    assert!(listed.contains_key("descriptor.rs"));

    // Transitive BFS over all `PIPELINE_SOURCES`: every `crate::<mod>` / `super::<mod>`
    // referenced must be covered in `PIPELINE_SOURCES` or justified in `NON_DESCRIPTOR_MODULES`.
    let mut visited_files: BTreeSet<String> = BTreeSet::new();
    let mut queue: VecDeque<String> = listed
        .keys()
        .filter(|rel| !is_test_only_file(rel))
        .map(|&rel| rel.to_owned())
        .collect();

    while let Some(rel) = queue.pop_front() {
        if !visited_files.insert(rel.clone()) {
            continue;
        }
        let text = listed
            .get(rel.as_str())
            .copied()
            .map(str::to_owned)
            .unwrap_or_else(|| std::fs::read_to_string(src.join(&rel)).unwrap());
        for m in extract_crate_modules_for_file(&text, &rel) {
            if covered_roots.contains(&m) {
                for &cand in listed.keys() {
                    let cand_root = cand
                        .split('/')
                        .next()
                        .unwrap()
                        .strip_suffix(".rs")
                        .unwrap_or_else(|| cand.split('/').next().unwrap());
                    if cand_root == m && !visited_files.contains(cand) && !is_test_only_file(cand) {
                        queue.push_back(cand.to_owned());
                    }
                }
            } else {
                assert!(
                    non_desc.contains_key(m.as_str()),
                    "`{rel}` imports `crate::{m}`, which is neither in PIPELINE_SOURCES nor NON_DESCRIPTOR_MODULES"
                );
            }
        }
    }
}

#[test]
fn translator_setters_are_all_hashed_in_translation_settings() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    collect_rs_files(&src, &mut files);
    files.sort();

    let mut setters = BTreeSet::new();
    for path in files {
        let text = std::fs::read_to_string(&path).unwrap();
        let clean = strip_comments_and_strings(&text);
        let toks = tokenize(&clean);
        let mut i = 0;
        while i + 5 < toks.len() {
            if toks[i] == Tok::Ident("larp_shader")
                && toks[i + 1] == Tok::ColonColon
                && toks[i + 2] == Tok::Ident("emit")
                && toks[i + 3] == Tok::ColonColon
                && let Tok::Ident(fn_name) = toks[i + 4]
                && fn_name.starts_with("set_")
            {
                setters.insert(fn_name.to_owned());
            }
            i += 1;
        }
    }

    let expected_getters: HashMap<&str, &str> = HashMap::from([
        ("set_view_heap_limit", "view_heap_limit"),
        ("set_view_title_limit", "view_title_limit"),
        ("set_host_max_wave", "host_uses_wave32"),
        ("set_host_native16", "native_f16"),
        ("set_host_nvidia", "host_nvidia"),
        ("set_host_amd", "bvh_fences_enabled"),
        ("set_single_return", "single_return"),
        ("set_ps_keep_waterfall_default", "ps_keep_waterfall_enabled"),
        ("set_emulate_barycentrics", "barycentrics_emulated"),
        ("set_host_intel", "host_is_intel"),
    ]);
    let manifest_text = std::fs::read_to_string(src.join("pipeline/manifest.rs")).unwrap();
    let manifest_code = strip_comments_and_strings(&manifest_text);
    let settings = manifest_code
        .split_once("fn translation_settings()")
        .map(|(_, rest)| rest)
        .expect("translation_settings() in manifest.rs");
    let (settings, _) = settings.split_once("\nfn ").expect("function after translation_settings()");
    assert!(settings.contains("crate::shader_cache::settings_digest()"));

    let cache_text = std::fs::read_to_string(src.join("shader_cache.rs")).unwrap();
    let cache_code = strip_comments_and_strings(&cache_text);
    let (_, hash) = cache_code.split_once("fn hash_settings(").expect("hash_settings() in shader_cache.rs");
    let (hash, _) = hash.split_once("\nfn ").expect("function after hash_settings()");
    let (_, capture) = cache_code
        .split_once("fn with_current_settings<")
        .expect("with_current_settings() in shader_cache.rs");
    let (capture, _) = capture
        .split_once("\npub(crate) fn settings_digest(")
        .expect("settings_digest() in shader_cache.rs");

    for setter in &setters {
        let getter = expected_getters
            .get(setter.as_str())
            .unwrap_or_else(|| panic!("untracked `larp_shader::emit::{setter}` call in larp-gpu"));
        assert!(
            capture.contains(&format!("larp_shader::emit::{getter}()"))
                && hash.contains(&format!("settings.{getter}")),
            "shared translation settings must capture and hash `{getter}` for `{setter}`"
        );
    }
    assert!(
        manifest_code.contains("sites_counted: larp_shader::emit::sites::counted()"),
        "`identity_now()` must capture `larp_shader::emit::sites::counted()`"
    );
}
