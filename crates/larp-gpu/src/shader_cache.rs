//! Translated shaders kept on disk (decision 0003): under the configured
//! cache folder, keyed by the container's content, by the translator
//! that translated it (the BLAKE3 of its sources and effective translation
//! settings, [`build`] / [`build_digest`]),
//! and by the rules by hash that apply to the container's program
//! (`larp_shader::emit::rules_for`), so a changed translator never serves
//! an old translation, one that did not change keeps its translations
//! through rebuilds and version-only releases, and a rule by hash edited,
//! added or removed translates again only the programs it applies to. Entries
//! go through `larp-pipeline`'s content-addressed cache, which writes them
//! atomically; an entry that does not read back is translated again.
//!
//! The build key excludes the crate version, canonicalizes translator
//! switches (`larp_shader::SWITCHES`) through [`collect_extra_switches`], and
//! omits off-by-default opt-in settings so cutting a patch release does not
//! invalidate cached translations and an unset or unread extra switch does not
//! perturb the settings digest.
//!
//! The entry is our own encoding (`VSH2`) of [`HostShader`] and [`NativeMeta`]:
//! a field added to either must be added to `encode_entry` and `decode_entry` too
//! (entries of older builds are ignored anyway).

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::path::PathBuf;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use larp_pipeline::{Cache, CacheKey, Converter};
use larp_shader::emit::{self, HostShader, StaticSampler, UserData};
use larp_shader::native::StageIo;
use larp_shader::resource::RootIndexedView;
use larp_shader::{Container, FourCC, HwStage, NativeProgram, ResourceType, RootType, UsedResource};

static CACHE: OnceLock<Cache> = OnceLock::new();
static HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);

/// Keeps translated shaders in `dir` from now on.
pub fn use_shader_cache(dir: PathBuf) {
    match Cache::open(dir) {
        Ok(cache) => {
            let _ = CACHE.set(cache);
        }
        Err(e) => tracing::warn!(error = %e, "shader cache: cannot be opened, every shader is translated afresh"),
    }
}

/// Flushes any pending async shader cache writes to disk.
pub(crate) fn end() {
    if let Some(cache) = CACHE.get() {
        cache.flush();
    }
}

/// Shaders found in the cache and translated since the start.
pub(crate) fn counts() -> (u64, u64) {
    (HITS.load(Ordering::Relaxed), MISSES.load(Ordering::Relaxed))
}

const BUILD_KEY_DOMAIN: &[u8] = b"larp-shader-cache-build-v2";
const SETTINGS_KEY_DOMAIN: &[u8] = b"larp-shader-cache-settings-v1";

/// Canonical effective translation settings shared by [`build_digest`] and
/// [`settings_digest`]: every setting that changes emitted [`HostShader`]s,
/// independent of the translator sources.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SettingsKeyInputs<'a> {
    loop_limit: u32,
    view_heap_limit: u32,
    view_title_limit: u32,
    host_uses_wave32: bool,
    bvh_fences_enabled: bool,
    heap_first_lane_enabled: bool,
    coherent_views_enabled: bool,
    loop_exit: bool,
    join_edges: bool,
    defer_pixel_discards: bool,
    single_return: bool,
    no_live_quads: Option<&'a str>,
    host_float_bits: u32,
    host_nvidia: bool,
    shader_opt: u32,
    shader_d2: bool,
    loop_report: bool,
    mesh_edge_flags: bool,
    ps_keep_waterfall_enabled: bool,
    /// Whether 16-bit float code is native `half` code (`larp_shader::emit::native_f16`).
    native_f16: bool,
    /// Whether pixel programs read barycentrics from inputs of ours.
    barycentrics_emulated: bool,
    /// Whether the host is an Intel card, whose replaced programs take Intel's forms.
    host_is_intel: bool,
    /// The forms for an Intel card under Windows (`larp_shader::emit::intel_forms`): 0 where none is on.
    intel_forms: u8,
    extra_switches: &'a BTreeMap<&'a str, Vec<u8>>,
}

/// Canonical inputs to [`build_digest`]: the translator's source digest and
/// the effective translation settings ([`SettingsKeyInputs`]) that change
/// emitted [`HostShader`]s.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct BuildKeyInputs<'a> {
    sources_digest: [u8; 32],
    settings: SettingsKeyInputs<'a>,
}

fn hash_bytes(hash: &mut blake3::Hasher, bytes: &[u8]) {
    hash.update(&(bytes.len() as u64).to_le_bytes());
    hash.update(bytes);
}

fn hash_tagged(hash: &mut blake3::Hasher, domain: &[u8], key: &[u8], value: &[u8]) {
    hash_bytes(hash, domain);
    hash_bytes(hash, key);
    hash_bytes(hash, value);
}

/// Length-prefixed BLAKE3 digest of `larp_shader::sources()` and this file
/// (the cache entry encoding).
fn sources_digest() -> [u8; 32] {
    sources_digest_from(larp_shader::sources().iter().copied())
}

fn sources_digest_from<'a>(sources: impl IntoIterator<Item = &'a str>) -> [u8; 32] {
    let mut hash = blake3::Hasher::new();
    for source in sources.into_iter().chain([include_str!("shader_cache.rs")]) {
        hash_bytes(&mut hash, source.as_bytes());
    }
    *hash.finalize().as_bytes()
}

/// Canonicalizes `larp_shader::SWITCHES` from `lookup`:
/// - `LARP_SHADER_LOOP_LIMIT`, `LARP_SHADER_OPT`, `LARP_SHADER_D2`, `LARP_LOOP_REPORT`,
///   `LARP_MESH_EDGE_FLAGS` and `LARP_HOST_NATIVE16` are represented by typed
///   [`SettingsKeyInputs`] fields rather than raw strings.
/// - `LARP_WIDE_JOINS_ANY_GROUP` is keyed by [`emit::static_rules_for`] and
///   [`emit::rules_for_with_code`] only for the programs it affects.
/// - Any other switch is omitted when unset (`None`), and otherwise included
///   by name and raw bytes (including present-empty `Some("")`, since `!= "0"`
///   switches treat an empty value as enabled).
fn collect_extra_switches<'a>(
    names: &[&'a str],
    mut lookup: impl FnMut(&str) -> Option<OsString>,
) -> BTreeMap<&'a str, Vec<u8>> {
    let mut extra = BTreeMap::<&'a str, Vec<u8>>::new();
    for &name in names {
        match name {
            "LARP_SHADER_LOOP_LIMIT"
            | "LARP_SHADER_OPT"
            | "LARP_SHADER_D2"
            | "LARP_LOOP_REPORT"
            | "LARP_MESH_EDGE_FLAGS"
            | "LARP_HOST_NATIVE16" => {}
            "LARP_WIDE_JOINS_ANY_GROUP" => {}
            _ => match lookup(name) {
                Some(value) => {
                    extra.insert(name, value.as_encoded_bytes().to_vec());
                }
                None => {
                    extra.remove(name);
                }
            },
        }
    }
    extra
}

fn hash_settings(hash: &mut blake3::Hasher, settings: &SettingsKeyInputs<'_>) {
    hash_bytes(hash, &settings.loop_limit.to_le_bytes());
    hash_bytes(hash, &settings.view_heap_limit.to_le_bytes());
    hash_bytes(hash, &settings.view_title_limit.to_le_bytes());
    hash_bytes(hash, &[u8::from(settings.host_uses_wave32)]);
    hash_bytes(hash, &[
        u8::from(settings.bvh_fences_enabled),
        u8::from(settings.heap_first_lane_enabled),
        u8::from(settings.coherent_views_enabled),
        u8::from(settings.loop_exit),
        u8::from(settings.join_edges),
        u8::from(settings.defer_pixel_discards),
        u8::from(settings.single_return),
    ]);
    if let Some(key) = settings.no_live_quads {
        hash_tagged(hash, b"opt", b"no_live_quads", key.as_bytes());
    }
    hash_bytes(hash, &settings.host_float_bits.to_le_bytes());
    hash_bytes(hash, &[u8::from(settings.host_nvidia)]);
    hash_bytes(hash, &settings.shader_opt.to_le_bytes());

    if settings.shader_d2 {
        hash_tagged(hash, b"opt", b"shader_d2", &[1]);
    }
    if settings.loop_report {
        hash_tagged(hash, b"opt", b"loop_report", &[1]);
    }
    if settings.mesh_edge_flags {
        hash_tagged(hash, b"opt", b"mesh_edge_flags", &[1]);
    }
    if settings.ps_keep_waterfall_enabled {
        hash_tagged(hash, b"opt", b"ps_keep_waterfall", &[1]);
    }
    // Recorded only when on, so the keys of other hosts stay as they were.
    if settings.native_f16 {
        hash_tagged(hash, b"opt", b"native_f16", &[1]);
    }
    if settings.barycentrics_emulated {
        hash_tagged(hash, b"opt", b"barycentrics_emulated", &[1]);
    }
    if settings.host_is_intel {
        hash_tagged(hash, b"opt", b"host_intel", &[1]);
    }
    if settings.intel_forms != 0 {
        hash_tagged(hash, b"opt", b"intel_forms", &[settings.intel_forms]);
    }

    for (&name, value) in settings.extra_switches {
        hash_tagged(hash, b"switch", name.as_bytes(), value.as_slice());
    }
}

fn settings_digest_from(settings: &SettingsKeyInputs<'_>) -> [u8; 32] {
    let mut hash = blake3::Hasher::new();
    hash_bytes(&mut hash, SETTINGS_KEY_DOMAIN);
    hash_settings(&mut hash, settings);
    *hash.finalize().as_bytes()
}

/// Deterministic build key for [`BuildKeyInputs`], independent of the crate
/// release version. Always-present settings use length-prefixed framing;
/// non-default optional settings and set extra switches follow as
/// length-prefixed `(domain, key, value)` records via [`hash_settings`].
fn build_digest(inputs: &BuildKeyInputs<'_>) -> [u8; 32] {
    let mut hash = blake3::Hasher::new();
    hash_bytes(&mut hash, BUILD_KEY_DOMAIN);
    hash_bytes(&mut hash, &inputs.sources_digest);
    hash_settings(&mut hash, &inputs.settings);
    *hash.finalize().as_bytes()
}

fn with_current_settings<R>(f: impl FnOnce(&SettingsKeyInputs<'_>) -> R) -> R {
    let loop_limit = larp_shader::emit::loop_limit();
    // So are the view heap's null slot (it differs by host GPU) and the
    // null slot that ends the title's slots there (it follows from the
    // host's own regions, `descriptor/host.rs`): a translation cached
    // with another clamp must not be served.
    crate::descriptor::host::probe_view_limit();
    let extra_switches =
        collect_extra_switches(larp_shader::SWITCHES, |name| std::env::var_os(name));
    let quads = larp_shader::emit::no_live_quads_key();
    let settings = SettingsKeyInputs {
        bvh_fences_enabled: larp_shader::emit::bvh_fences_enabled(),
        heap_first_lane_enabled: larp_shader::emit::heap_first_lane_enabled(),
        coherent_views_enabled: larp_shader::emit::coherent_views_enabled(),
        loop_exit: larp_shader::emit::loop_exit(),
        join_edges: larp_shader::emit::join_edges(),
        defer_pixel_discards: larp_shader::emit::defer_pixel_discards(),
        single_return: larp_shader::emit::single_return(),
        no_live_quads: quads.as_deref(),
        loop_limit,
        view_heap_limit: larp_shader::emit::view_heap_limit(),
        view_title_limit: larp_shader::emit::view_title_limit(),
        host_uses_wave32: larp_shader::emit::host_uses_wave32(),
        host_float_bits: larp_shader::emit::host_float_bits(),
        // NVIDIA graphics stages read user data at rows the driver cannot know.
        host_nvidia: larp_shader::emit::host_nvidia(),
        shader_opt: larp_shader::emit::shader_opt(),
        shader_d2: larp_shader::emit::shader_d2(),
        loop_report: larp_shader::emit::loop_report(),
        mesh_edge_flags: larp_shader::emit::mesh_edge_flags(),
        ps_keep_waterfall_enabled: larp_shader::emit::ps_keep_waterfall_enabled(),
        native_f16: larp_shader::emit::native_f16(),
        barycentrics_emulated: larp_shader::emit::barycentrics_emulated(),
        host_is_intel: larp_shader::emit::host_is_intel(),
        intel_forms: larp_shader::emit::intel_forms(),
        extra_switches: &extra_switches,
    };
    f(&settings)
}

/// Canonical digest of the current effective translation settings (without
/// [`sources_digest`]), shared with [`crate::pipeline::manifest`].
pub(crate) fn settings_digest() -> [u8; 32] {
    with_current_settings(settings_digest_from)
}

/// What identifies this translator: [`build_digest`] over the core translator
/// sources ([`larp_shader::sources`]), this file's cache encoding, and the
/// effective translation settings. Scoped subsystem sources and rules by
/// hash remain part of the per-program key ([`cached`]).
fn build() -> &'static [u8; 32] {
    static BUILD: OnceLock<[u8; 32]> = OnceLock::new();
    BUILD.get_or_init(|| {
        with_current_settings(|settings| {
            let limit = settings.loop_limit;
            if limit != larp_shader::emit::DEFAULT_LOOP_LIMIT {
                tracing::info!(
                    limit,
                    "LARP_SHADER_LOOP_LIMIT: translated loops stop sooner"
                );
            }
            build_digest(&BuildKeyInputs {
                sources_digest: sources_digest(),
                settings: *settings,
            })
        })
    })
}

/// Compact native-program metadata stored in `VSH2` alongside [`HostShader`] so
/// warm shader-cache hits perform zero `zlib_rs` decompression and zero GFX10 ISA decode.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct NativeMeta {
    pub(crate) used: Vec<UsedResource>,
    pub(crate) stores: bool,
    pub(crate) stores_by_address: bool,
    pub(crate) stores_images: bool,
    pub(crate) threads: Option<[u32; 3]>,
    pub(crate) depth_first: bool,
    pub(crate) diag: Option<(u32, [u32; 3])>,
}

struct CachedEntry {
    shader: HostShader,
    meta: NativeMeta,
    code_key: Option<(u32, u64)>,
    /// What the rules' scoped tags read of the program ([`emit::ProgramFacts`]).
    facts: emit::ProgramFacts,
    rules: [u8; 32],
}

/// What [`cached_with`] translates on a miss: the translation, its metadata, and what
/// [`emit::rules_for_with_code`] needs to check the entry's rules on a hit.
type Translated = (HostShader, NativeMeta, Option<(u32, u64)>, emit::ProgramFacts, [u8; 32]);

/// Single-pass inspection of a console program's GFX10 ISA for buffer, raw-address,
/// and image stores/atomics.
pub(crate) fn inspect_stores(program: &NativeProgram) -> (bool, bool, bool) {
    use larp_shader::gfx10::{Encoding, decode};
    let Ok(code) = decode(&program.code) else {
        return (true, true, true);
    };
    let (mut stores, mut by_addr, mut images) = (false, false, false);
    for i in &code {
        let name = i.name();
        match i.encoding {
            Encoding::Mubuf | Encoding::Mtbuf => {
                if name.is_none_or(|n| {
                    (n.contains("store") || n.contains("atomic")) && !n.contains("scratch")
                }) {
                    stores = true;
                }
            }
            Encoding::Smem | Encoding::Flat | Encoding::Global => {
                if name.is_none_or(|n| {
                    (n.contains("store") || n.contains("atomic")) && !n.contains("scratch")
                }) {
                    stores = true;
                    by_addr = true;
                }
            }
            Encoding::Sop1 => {
                if name.is_none_or(|n| matches!(n, "s_setpc_b64" | "s_swappc_b64")) {
                    stores = true;
                    by_addr = true;
                }
            }
            Encoding::Mimg => {
                if name.is_none_or(|n| n.contains("store") || n.contains("atomic")) {
                    images = true;
                }
            }
            _ => {}
        }
        if stores && by_addr && images {
            break;
        }
    }
    (stores, by_addr, images)
}

pub(crate) fn depth_first_of(programs: &[NativeProgram]) -> bool {
    programs.iter().any(|p| {
        matches!(
            (p.stage, &p.io),
            (HwStage::Ps, StageIo::Ps { db_shader_control, .. })
                if db_shader_control & 1 << 12 != 0 && db_shader_control & (0b111 | 1 << 8) == 0
        )
    })
}

pub(crate) fn native_meta(programs: &[NativeProgram], diag: Option<(u32, [u32; 3])>) -> NativeMeta {
    let (mut stores, mut stores_by_address, mut stores_images) = if programs.is_empty() {
        (true, true, true)
    } else {
        (false, false, false)
    };
    for p in programs {
        let (s, sa, si) = inspect_stores(p);
        stores |= s;
        stores_by_address |= sa;
        stores_images |= si;
        if stores && stores_by_address && stores_images {
            break;
        }
    }
    let threads = programs.iter().find_map(|p| match p.io {
        StageIo::Cs(cs) => Some(cs.threads),
        _ => None,
    });
    let depth_first = depth_first_of(programs);
    let used = programs
        .iter()
        .find(|p| matches!(p.stage, HwStage::Vs | HwStage::Ps | HwStage::Ms | HwStage::Cs))
        .map(|p| p.used.clone())
        .unwrap_or_default();
    NativeMeta {
        used,
        stores,
        stores_by_address,
        stores_images,
        threads,
        depth_first,
        diag,
    }
}

/// The translation and native metadata of a console shader container, from the
/// cache when there is one.
pub(crate) fn host_shader(
    container: &[u8],
    full_hash: Option<&[u8; 32]>,
) -> Result<(HostShader, NativeMeta), String> {
    translation(container, full_hash, "shader.dxil", false)
}

/// The quad mask variant of a pixel program's translation
/// (`larp_shader::emit::translate_quad_masked`), from the cache when there
/// is one: an entry of its own, beside the program's translation.
pub(crate) fn host_shader_quad_masked(
    container: &[u8],
    full_hash: Option<&[u8; 32]>,
) -> Result<(HostShader, NativeMeta), String> {
    translation(container, full_hash, "shader-quad-mask.dxil", true)
}

fn translate_cold(
    c: &Container<'_>,
    hash64: u64,
    quad_masked: bool,
    with_diag: bool,
) -> Result<Translated, String> {
    let dxil = c
        .part(FourCC::DXIL)
        .ok_or_else(|| larp_shader::ShaderError::Malformed("no DXIL part").to_string())?;
    let programs = larp_shader::native_programs(dxil.data).map_err(|e| e.to_string())?;
    let native = programs
        .iter()
        .find(|p| matches!(p.stage, HwStage::Vs | HwStage::Ps | HwStage::Cs | HwStage::Ms))
        .ok_or_else(|| {
            larp_shader::ShaderError::Unsupported {
                offset: 0,
                what: "a container without a vertex, pixel, compute or mesh program",
            }
            .to_string()
        })?;
    let code_key = u32::try_from(native.code.len())
        .ok()
        .map(|len| (len, emit::code_key(&native.code)));
    let facts = emit::ProgramFacts::of(Some(native));
    let rules = emit::rules_for_with_code(c, hash64, code_key, facts);
    let (shader, diag) =
        emit::translate_native(c, hash64, native, quad_masked, with_diag).map_err(|e| e.to_string())?;
    let meta = native_meta(&programs, diag);
    Ok((shader, meta, code_key, facts, rules))
}

fn translation(
    container: &[u8],
    full_hash: Option<&[u8; 32]>,
    id: &'static str,
    quad_masked: bool,
) -> Result<(HostShader, NativeMeta), String> {
    let c = Container::parse(container).map_err(|e| e.to_string())?;
    let hash64 = match full_hash {
        Some(h) if c.raw.len() == container.len() => {
            u64::from_be_bytes(h[..8].try_into().expect("8 bytes"))
        }
        _ => emit::container_hash(&c),
    };
    let with_diag = cfg!(feature = "diagnostics") && !quad_masked;
    match CACHE.get() {
        Some(cache) => cached_with(
            cache,
            id,
            build(),
            emit::host_uses_wave32(),
            emit::differs_by_diagnostics_hash(hash64),
            &c,
            hash64,
            container,
            || translate_cold(&c, hash64, quad_masked, with_diag),
        ),
        None => {
            let (shader, meta, _, _, _) = translate_cold(&c, hash64, quad_masked, with_diag)?;
            Ok((shader, meta))
        }
    }
}

struct KeyConverter {
    id: &'static str,
}

impl Converter for KeyConverter {
    fn id(&self) -> &'static str {
        self.id
    }
    fn version(&self) -> u32 {
        // Version 1 did not distinguish translations made for 32-lane hosts.
        // Version 2 was VSH1 (HostShader only; required XBCH inflate + ISA decode on hits).
        // Version 3 was VSH2 (HostShader + compact NativeMeta + code rule verification).
        // Version 4 keeps the program's `ProgramFacts` with it, for the scoped rule tags.
        4
    }
    fn convert(&self, _input: &[u8]) -> anyhow::Result<Vec<u8>> {
        unreachable!("shader cache streams inputs via get_or_insert_with")
    }
}

/// `diagnostics`: whether this build's translation of the container is one a
/// build without the diagnostics feature does not make
/// (`larp_shader::emit::differs_by_diagnostics`). Only those entries are
/// kept apart: every other translation is the same in both builds, which
/// share them.
#[allow(clippy::too_many_arguments)]
fn cached_with(
    cache: &Cache,
    id: &'static str,
    build: &[u8; 32],
    wave32: bool,
    diagnostics: bool,
    c: &Container<'_>,
    hash64: u64,
    container: &[u8],
    translate_fn: impl FnOnce() -> Result<Translated, String>,
) -> Result<(HostShader, NativeMeta), String> {
    let static_rules = emit::static_rules_for(c, hash64);
    cached_entry(
        cache, id, build, wave32, diagnostics, &static_rules, container,
        |entry| emit::rules_for_with_code(c, hash64, entry.code_key, entry.facts),
        translate_fn,
    )
}

#[allow(clippy::too_many_arguments)]
fn cached_entry(
    cache: &Cache,
    id: &'static str,
    build: &[u8; 32],
    wave32: bool,
    diagnostics: bool,
    static_rules: &[u8; 32],
    container: &[u8],
    expected_rules: impl Fn(&CachedEntry) -> [u8; 32],
    translate_fn: impl FnOnce() -> Result<Translated, String>,
) -> Result<(HostShader, NativeMeta), String> {
    let wave_byte = [u8::from(wave32)];
    let diag_byte = [u8::from(diagnostics)];
    let key = CacheKey::from_parts(
        &KeyConverter { id },
        &[build, &wave_byte, &diag_byte, static_rules, container],
    );
    let path = cache.path_for(&key);
    let ((shader, meta), hit) = cache
        .get_or_insert_with(
            &key,
            |bytes| {
                let entry = decode_entry(bytes)?;
                let expected = expected_rules(&entry);
                (entry.rules == expected).then_some((entry.shader, entry.meta))
            },
            || {
                let (shader, meta, code_key, facts, rules) = translate_fn().map_err(anyhow::Error::msg)?;
                let bytes = {
                    let _zone = larp_tracy::zone!("shader cache: encode");
                    encode_entry(&shader, &meta, code_key, facts, &rules)
                };
                Ok(((shader, meta), bytes))
            },
        )
        .map_err(|e| format!("{e:#}"))?;
    let (counter, what) = if hit {
        (&HITS, "from the cache")
    } else {
        (&MISSES, "translated and cached")
    };
    counter.fetch_add(1, Ordering::Relaxed);
    tracing::trace!(path = %path.display(), "shader cache: {what}");
    Ok((shader, meta))
}

const MAGIC: &[u8; 4] = b"VSH2";
const STAGES: [HwStage; 8] = [
    HwStage::Ls,
    HwStage::Hs,
    HwStage::Es,
    HwStage::Gs,
    HwStage::Vs,
    HwStage::Ps,
    HwStage::Ms,
    HwStage::Cs,
];

fn root_code(r: RootType) -> u32 {
    match r {
        RootType::Constants => 0,
        RootType::Descriptor => 1,
        RootType::Table => 2,
        RootType::ImmediateSampler => 3,
        RootType::ResourceHeap => 4,
        RootType::SamplerHeap => 5,
        RootType::Other(x) => 6 + x,
    }
}

fn root_type(code: u32) -> RootType {
    match code {
        0 => RootType::Constants,
        1 => RootType::Descriptor,
        2 => RootType::Table,
        3 => RootType::ImmediateSampler,
        4 => RootType::ResourceHeap,
        5 => RootType::SamplerHeap,
        x => RootType::Other(x - 6),
    }
}

fn resource_code(k: ResourceType) -> u32 {
    match k {
        ResourceType::Srv => 0,
        ResourceType::Sampler => 1,
        ResourceType::Cbv => 2,
        ResourceType::Uav => 3,
        ResourceType::Other(x) => 4 + u32::from(x),
    }
}

fn resource_type(code: u32) -> Option<ResourceType> {
    match code {
        0 => Some(ResourceType::Srv),
        1 => Some(ResourceType::Sampler),
        2 => Some(ResourceType::Cbv),
        3 => Some(ResourceType::Uav),
        x => u8::try_from(x - 4).ok().map(ResourceType::Other),
    }
}

/// Little-endian words and length-prefixed lists (`VSH2`: [`HostShader`] + [`NativeMeta`] + rule verification).
fn encode_entry(
    s: &HostShader,
    meta: &NativeMeta,
    code_key: Option<(u32, u64)>,
    facts: emit::ProgramFacts,
    rules: &[u8; 32],
) -> Vec<u8> {
    let mut out = MAGIC.to_vec();
    let word = |out: &mut Vec<u8>, v: u32| out.extend(v.to_le_bytes());
    let stage = STAGES.iter().position(|&x| x == s.stage).unwrap_or(0) as u32;
    word(&mut out, stage);
    word(&mut out, s.dxil.len() as u32);
    out.extend(&s.dxil);
    word(&mut out, s.user_data.len() as u32);
    for u in &s.user_data {
        for v in [u.index, u32::from(u.slot), root_code(u.root), u.dword] {
            word(&mut out, v);
        }
    }
    word(&mut out, s.samplers.len() as u32);
    for sampler in &s.samplers {
        for &v in sampler {
            word(&mut out, v);
        }
    }
    word(&mut out, s.static_samplers.len() as u32);
    for t in &s.static_samplers {
        let [u, v, w] = t.address;
        let words = [
            t.filter,
            u,
            v,
            w,
            t.mip_lod_bias.to_bits(),
            t.max_anisotropy,
            t.comparison,
            t.border,
            t.min_lod.to_bits(),
            t.max_lod.to_bits(),
        ];
        for v in words {
            word(&mut out, v);
        }
    }
    for slots in [&s.root_cbvs, &s.root_srvs, &s.root_uavs] {
        word(&mut out, slots.len() as u32);
        out.extend(slots);
    }
    word(&mut out, s.root_indexed_views.len() as u32);
    for view in &s.root_indexed_views {
        for value in [
            u32::from(view.table_slot),
            u32::from(view.constant_slot),
            view.constant_dword,
            view.byte_offset,
            u32::from(view.shift),
        ] {
            word(&mut out, value);
        }
    }
    word(&mut out, s.half_views.len() as u32);
    for &(slot, dword) in &s.half_views {
        word(&mut out, u32::from(slot));
        word(&mut out, dword);
    }
    word(&mut out, s.half_accesses);
    for n in s.lds_meetings {
        word(&mut out, n);
    }
    word(&mut out, s.constant_reads.len() as u32);
    for &(slot, dword, end, computed) in &s.constant_reads {
        for value in [u32::from(slot), dword, end, computed] {
            word(&mut out, value);
        }
    }
    word(&mut out, s.slot_views.len() as u32);
    for &(slot, entry) in &s.slot_views {
        word(&mut out, u32::from(slot));
        word(&mut out, entry);
    }

    let flags = u32::from(meta.stores)
        | (u32::from(meta.stores_by_address) << 1)
        | (u32::from(meta.stores_images) << 2)
        | (u32::from(meta.depth_first) << 3)
        | (u32::from(meta.threads.is_some()) << 4)
        | (u32::from(meta.diag.is_some()) << 5)
        | (u32::from(code_key.is_some()) << 6)
        | (u32::from(facts.bits()) << 8);
    word(&mut out, flags);
    if let Some(threads) = meta.threads {
        for n in threads {
            word(&mut out, n);
        }
    }
    if let Some((kills, lane_reads)) = meta.diag {
        word(&mut out, kills);
        for n in lane_reads {
            word(&mut out, n);
        }
    }
    if let Some((len, fnv)) = code_key {
        word(&mut out, len);
        out.extend(fnv.to_le_bytes());
    }
    out.extend_from_slice(rules);
    word(&mut out, meta.used.len() as u32);
    for u in &meta.used {
        word(&mut out, resource_code(u.kind));
        word(&mut out, root_code(u.root));
        word(&mut out, u.table_offset_dwords);
        word(&mut out, u.lower_bound);
        word(&mut out, u.stride);
        let packed =
            u32::from(u.dwords) | (u32::from(u.user_data) << 8) | (u32::from(u.slot) << 16);
        word(&mut out, packed);
    }
    out
}

fn decode_entry(bytes: &[u8]) -> Option<CachedEntry> {
    struct Reader<'a>(&'a [u8]);
    impl<'a> Reader<'a> {
        fn take(&mut self, n: usize) -> Option<&'a [u8]> {
            let (head, rest) = self.0.split_at_checked(n)?;
            self.0 = rest;
            Some(head)
        }
        fn word(&mut self) -> Option<u32> {
            Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
        }
        fn qword(&mut self) -> Option<u64> {
            Some(u64::from_le_bytes(self.take(8)?.try_into().ok()?))
        }
        fn list(&mut self) -> Option<Vec<u8>> {
            let n = self.word()? as usize;
            Some(self.take(n)?.to_vec())
        }
    }
    let mut r = Reader(bytes);
    if r.take(4)? != MAGIC {
        return None;
    }
    let stage = *STAGES.get(r.word()? as usize)?;
    let dxil = r.list()?;
    let n = r.word()? as usize;
    let mut user_data = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        user_data.push(UserData {
            index: r.word()?,
            slot: u8::try_from(r.word()?).ok()?,
            root: root_type(r.word()?),
            dword: r.word()?,
        });
    }
    let n = r.word()? as usize;
    let mut samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        samplers.push([r.word()?, r.word()?, r.word()?, r.word()?]);
    }
    let n = r.word()? as usize;
    let mut static_samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        static_samplers.push(StaticSampler {
            filter: r.word()?,
            address: [r.word()?, r.word()?, r.word()?],
            mip_lod_bias: f32::from_bits(r.word()?),
            max_anisotropy: r.word()?,
            comparison: r.word()?,
            border: r.word()?,
            min_lod: f32::from_bits(r.word()?),
            max_lod: f32::from_bits(r.word()?),
        });
    }
    let root_cbvs = r.list()?;
    let root_srvs = r.list()?;
    let root_uavs = r.list()?;
    let n = r.word()? as usize;
    let mut root_indexed_views = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        root_indexed_views.push(RootIndexedView {
            table_slot: u8::try_from(r.word()?).ok()?,
            constant_slot: u8::try_from(r.word()?).ok()?,
            constant_dword: r.word()?,
            byte_offset: r.word()?,
            shift: u8::try_from(r.word()?).ok().filter(|&s| s < 32)?,
        });
    }
    let n = r.word()? as usize;
    let mut half_views = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        half_views.push((u8::try_from(r.word()?).ok()?, r.word()?));
    }
    let half_accesses = r.word()?;
    let lds_meetings = [r.word()?, r.word()?];
    let n = r.word()? as usize;
    let mut constant_reads = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        constant_reads.push((u8::try_from(r.word()?).ok()?, r.word()?, r.word()?, r.word()?));
    }
    let n = r.word()? as usize;
    let mut slot_views = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        slot_views.push((u8::try_from(r.word()?).ok()?, r.word()?));
    }

    let flags = r.word()?;
    if flags & !0xFF7F != 0 {
        return None;
    }
    let facts = emit::ProgramFacts::from_bits((flags >> 8) as u8)?;
    let threads = if flags & (1 << 4) != 0 {
        Some([r.word()?, r.word()?, r.word()?])
    } else {
        None
    };
    let diag = if flags & (1 << 5) != 0 {
        Some((r.word()?, [r.word()?, r.word()?, r.word()?]))
    } else {
        None
    };
    let code_key = if flags & (1 << 6) != 0 {
        Some((r.word()?, r.qword()?))
    } else {
        None
    };
    let rules: [u8; 32] = r.take(32)?.try_into().ok()?;
    let n = r.word()? as usize;
    let mut used = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        let kind = resource_type(r.word()?)?;
        let root = root_type(r.word()?);
        let table_offset_dwords = r.word()?;
        let lower_bound = r.word()?;
        let stride = r.word()?;
        let packed = r.word()?;
        if packed >> 24 != 0 {
            return None;
        }
        used.push(UsedResource {
            kind,
            root,
            table_offset_dwords,
            lower_bound,
            stride,
            dwords: packed as u8,
            user_data: (packed >> 8) as u8,
            slot: (packed >> 16) as u8,
        });
    }

    r.0.is_empty().then_some(CachedEntry {
        shader: HostShader {
            stage,
            dxil,
            user_data,
            samplers,
            static_samplers,
            root_cbvs,
            root_srvs,
            root_uavs,
            root_indexed_views,
            half_views,
            half_accesses,
            lds_meetings,
            constant_reads,
            slot_views,
        },
        meta: NativeMeta {
            used,
            stores: flags & 1 != 0,
            stores_by_address: flags & (1 << 1) != 0,
            stores_images: flags & (1 << 2) != 0,
            threads,
            depth_first: flags & (1 << 3) != 0,
            diag,
        },
        code_key,
        facts,
        rules,
    })
}

#[cfg(test)]
pub(crate) mod tests;
