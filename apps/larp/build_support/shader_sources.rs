use std::collections::BTreeSet;
use std::fs::File;
use std::path::{Component, Path, PathBuf};
use std::sync::{Condvar, Mutex, OnceLock};

/// Lists replacement sources, returning an error instead of silently treating
/// a missing or unreadable source directory as an empty replacement set.
pub(crate) fn source_files(sources: &Path) -> Result<Vec<PathBuf>, String> {
    let entries = std::fs::read_dir(sources).map_err(|e| {
        format!(
            "{}: cannot read replacement shader sources: {e}",
            sources.display()
        )
    })?;
    collect_paths(sources, entries.map(|entry| entry.map(|e| e.path())))
}

/// Collects the listed paths, failing on the first entry the directory
/// could not be read past, so a listing cut short is not taken for a
/// smaller replacement set.
pub(crate) fn collect_paths(
    sources: &Path,
    entries: impl Iterator<Item = std::io::Result<PathBuf>>,
) -> Result<Vec<PathBuf>, String> {
    entries.collect::<std::io::Result<Vec<_>>>().map_err(|e| {
        format!(
            "{}: cannot enumerate replacement shader sources: {e}",
            sources.display()
        )
    })
}

pub(crate) struct ShaderInputs {
    pub(crate) dirs: Vec<PathBuf>,
    pub(crate) files: Vec<PathBuf>,
    pub(crate) includes: Vec<PathBuf>,
}

/// Walks `root` recursively and collects directories (`dirs`), tracked shader
/// inputs (`.hlsl`, `.hlsli`, `.h`, `.views`, `.interface` in `files`), and
/// shared headers (`.hlsli`, `.h` in `includes`) in sorted order.
pub(crate) fn collect_shader_inputs(root: &Path) -> Result<ShaderInputs, String> {
    let mut dirs = Vec::new();
    let mut files = Vec::new();
    let mut includes = Vec::new();
    let mut pending = vec![root.to_path_buf()];
    while let Some(dir) = pending.pop() {
        dirs.push(dir.clone());
        let entries = std::fs::read_dir(&dir)
            .map_err(|e| format!("{}: cannot read shader inputs: {e}", dir.display()))?;
        let children = collect_paths(&dir, entries.map(|entry| entry.map(|e| e.path())))?;
        for path in children {
            if path.is_dir() {
                pending.push(path);
                continue;
            }
            let Some(kind) = path.extension().and_then(|e| e.to_str()) else {
                continue;
            };
            if !matches!(kind, "hlsl" | "hlsli" | "h" | "views" | "interface") {
                continue;
            }
            if matches!(kind, "hlsli" | "h") {
                includes.push(path.clone());
            }
            files.push(path);
        }
    }
    dirs.sort();
    files.sort();
    includes.sort();
    Ok(ShaderInputs { dirs, files, includes })
}

/// Copies sidecar `from` to `to` only when `to` is missing or its bytes differ,
/// staging through a uniquely named file under a sibling `.sync-tmp/` directory
/// so concurrent builds on the same volume never collide or pollute `to`'s
/// folder, while matching destinations keep their modification time.
pub(crate) fn sync_sidecar(from: &Path, to: &Path) -> Result<bool, String> {
    let src = std::fs::read(from).map_err(|e| format!("{}: {e}", from.display()))?;
    write_if_changed(to, &src)
}

/// Writes `src` to `to` only when `to` is missing or its bytes differ,
/// staging through a uniquely named file under a sibling `.sync-tmp/` directory
/// so concurrent builds on the same volume never collide or pollute `to`'s
/// folder, while matching destinations keep their modification time.
pub(crate) fn write_if_changed(to: &Path, src: &[u8]) -> Result<bool, String> {
    use std::io::{ErrorKind, Write};
    use std::sync::atomic::{AtomicU64, Ordering};

    static SEQ: AtomicU64 = AtomicU64::new(0);

    if let Ok(existing) = std::fs::read(to)
        && existing == src
    {
        return Ok(false);
    }
    let parent = to
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let file_name = to
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| format!("{}: invalid sidecar filename", to.display()))?;
    let staging_dir = parent.join(".sync-tmp");

    let (tmp_path, mut tmp_file, seq) = {
        let mut attempt = 0u32;
        loop {
            if let Err(e) = std::fs::create_dir_all(&staging_dir) {
                let exists = staging_dir.is_dir();
                let transient = matches!(
                    e.kind(),
                    ErrorKind::PermissionDenied | ErrorKind::AlreadyExists
                ) || matches!(e.raw_os_error(), Some(5 | 183));
                if !exists {
                    if attempt < 32 && transient {
                        attempt += 1;
                        if attempt <= 4 {
                            std::thread::yield_now();
                        } else {
                            std::thread::sleep(std::time::Duration::from_millis(2));
                        }
                        continue;
                    }
                    return Err(format!("{}: {e}", staging_dir.display()));
                }
            }
            let seq = SEQ.fetch_add(1, Ordering::Relaxed);
            let candidate =
                staging_dir.join(format!("{file_name}.{}.{seq}.tmp", std::process::id()));
            match std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&candidate)
            {
                Ok(file) => break (candidate, file, seq),
                Err(e) if e.kind() == ErrorKind::AlreadyExists => continue,
                Err(e)
                    if attempt < 32
                        && (matches!(e.kind(), ErrorKind::NotFound | ErrorKind::PermissionDenied)
                            || matches!(e.raw_os_error(), Some(3 | 5))) =>
                {
                    attempt += 1;
                    std::thread::sleep(std::time::Duration::from_millis(2));
                    continue;
                }
                Err(e) => return Err(format!("{}: {e}", candidate.display())),
            }
        }
    };

    if let Err(e) = tmp_file.write_all(src).and_then(|()| tmp_file.flush()) {
        drop(tmp_file);
        let _ = std::fs::remove_file(&tmp_path);
        let _ = std::fs::remove_dir(&staging_dir);
        return Err(format!("{}: {e}", tmp_path.display()));
    }
    drop(tmp_file);

    // The replace is refused while another writer has `to` open or is
    // replacing it itself. Eight tries with fixed pauses (56 ms in all) were
    // over before that ended on a starved machine: eight writers begun
    // together paused for the same times and kept meeting, and one of them
    // failed with "Access denied. (os error 5)" (under Wine). So it is tried
    // until a deadline, with a pause that grows to a small limit and differs
    // from one call to the next (by the call's sequence number, up to nearly
    // twice as long), so that writers begun together drift apart.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    let mut pause = std::time::Duration::from_millis(2);
    loop {
        match std::fs::rename(&tmp_path, to) {
            Ok(()) => {
                let _ = std::fs::remove_dir(&staging_dir);
                return Ok(true);
            }
            Err(e) => {
                if let Ok(existing) = std::fs::read(to)
                    && existing == src
                {
                    let _ = std::fs::remove_file(&tmp_path);
                    let _ = std::fs::remove_dir(&staging_dir);
                    return Ok(false);
                }
                let transient = matches!(
                    e.kind(),
                    ErrorKind::PermissionDenied | ErrorKind::AlreadyExists
                ) || matches!(e.raw_os_error(), Some(5 | 32 | 183));
                if transient && std::time::Instant::now() < deadline {
                    std::thread::sleep(pause * (8 + (seq % 8) as u32) / 8);
                    pause = (pause * 2).min(std::time::Duration::from_millis(50));
                    continue;
                }
                let _ = std::fs::remove_file(&tmp_path);
                let _ = std::fs::remove_dir(&staging_dir);
                return Err(format!("{}: {e}", to.display()));
            }
        }
    }
}

/// Whether `source` (the text of a file in `dir`), or a file it includes by
/// a quoted name (`#include "view_heap_layout.hlsli"`, looked for beside the
/// file that includes it, as dxc does) and the files those include, holds
/// `needle`. `read` gives a file's text; one it cannot read is taken as not
/// holding it (dxc then fails on the include itself). Each file is read once.
pub(crate) fn mentions(
    source: &str,
    dir: &Path,
    needle: &str,
    read: &mut dyn FnMut(&Path) -> Option<String>,
) -> bool {
    let mut seen: Vec<PathBuf> = Vec::new();
    let mut pending: Vec<(String, PathBuf)> = vec![(source.to_owned(), dir.to_owned())];
    while let Some((text, at)) = pending.pop() {
        if text.contains(needle) {
            return true;
        }
        for line in text.lines() {
            let Some(rest) = line.trim_start().strip_prefix("#include") else {
                continue;
            };
            let Some(name) = rest.trim().strip_prefix('"').and_then(|r| r.split('"').next()) else {
                continue;
            };
            let path = at.join(name);
            if seen.contains(&path) {
                continue;
            }
            seen.push(path.clone());
            if let Some(included) = read(&path) {
                let parent = path.parent().map_or_else(|| at.clone(), Path::to_path_buf);
                pending.push((included, parent));
            }
        }
    }
    false
}

const STATE_DIR: &str = ".build-state";
const STAGING_DIR: &str = ".sync-tmp";
const LOCK_FILE: &str = "publish.lock";
const MANIFEST_FILE: &str = "generated-manifest";
const MANIFEST_HEADER: &str = "# larp-shader-replace-manifest-v1";

/// Exclusive publisher handle over a verified build-owned replacement output root.
///
/// Acquires an in-process mutex and an OS file lock under `<root>/.build-state/publish.lock`,
/// verifies that neither the root path below `anchor` nor any managed subpath traverses a
/// symlink, junction, or reparse point, and tracks generated outputs in
/// `<root>/.build-state/generated-manifest`. Only outputs previously recorded in that manifest
/// are eligible for stale-file pruning when [`OutputPublisher::commit`] runs after all
/// compilation and sidecar writes succeed.
pub(crate) struct OutputPublisher {
    anchor: PathBuf,
    root: PathBuf,
    state_dir: PathBuf,
    manifest_path: PathBuf,
    previous: BTreeSet<String>,
    // Drop the OS file lock before releasing the in-process per-path lock.
    _lock_file: File,
    _process_guard: ProcessPathLock,
}

impl OutputPublisher {
    /// Verifies `root` under `anchor`, acquires the publisher lock, and reads the previously
    /// recorded generated output manifest (if any).
    pub(crate) fn open(anchor: &Path, root: &Path) -> Result<Self, String> {
        validate_root_path(anchor, root)?;
        ensure_dir_chain(anchor, root)?;

        let state_dir = root.join(STATE_DIR);
        ensure_safe_dir(&state_dir)?;

        let canon_state = std::fs::canonicalize(&state_dir).map_err(|e| {
            format!(
                "{}: cannot canonicalize build state dir: {e}",
                state_dir.display()
            )
        })?;
        let process_guard = ProcessPathLock::acquire(canon_state);

        let lock_path = state_dir.join(LOCK_FILE);
        if let Some(meta) = inspect_no_link(&lock_path)?
            && !meta.is_file()
        {
            return Err(format!(
                "{}: publisher lock path exists and is not a regular file",
                lock_path.display()
            ));
        }
        let lock_file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .open(&lock_path)
            .map_err(|e| format!("{}: cannot open publisher lock: {e}", lock_path.display()))?;
        lock_file.lock().map_err(|e| {
            format!(
                "{}: cannot acquire publisher lock: {e}",
                lock_path.display()
            )
        })?;

        // Re-verify root and state paths after locking in case another actor raced before lock acquisition.
        validate_root_path(anchor, root)?;
        if let Some(meta) = inspect_no_link(root)? {
            if !meta.is_dir() {
                return Err(format!(
                    "{}: replacement output root is not a directory",
                    root.display()
                ));
            }
        } else {
            return Err(format!(
                "{}: replacement output root disappeared",
                root.display()
            ));
        }
        ensure_safe_dir(&state_dir)?;
        if let Some(meta) = inspect_no_link(&lock_path)?
            && !meta.is_file()
        {
            return Err(format!(
                "{}: publisher lock path is not a regular file",
                lock_path.display()
            ));
        }
        if let Some(meta) = inspect_no_link(&root.join(STAGING_DIR))?
            && !meta.is_dir()
        {
            return Err(format!(
                "{}: staging path exists and is not a directory",
                root.join(STAGING_DIR).display()
            ));
        }

        let manifest_path = state_dir.join(MANIFEST_FILE);
        let previous = read_manifest(&manifest_path)?;

        Ok(Self {
            anchor: anchor.to_path_buf(),
            root: root.to_path_buf(),
            state_dir,
            manifest_path,
            previous,
            _lock_file: lock_file,
            _process_guard: process_guard,
        })
    }

    /// Validates every expected relative output path and safely prepares its parent directories
    /// inside the verified output root without following symlinks, junctions, or reparse points.
    pub(crate) fn prepare_targets(&self, expected_rel: &BTreeSet<PathBuf>) -> Result<(), String> {
        validate_root_path(&self.anchor, &self.root)?;
        ensure_safe_existing_dir(&self.root)?;
        if let Some(meta) = inspect_no_link(&self.root.join(STAGING_DIR))?
            && !meta.is_dir()
        {
            return Err(format!(
                "{}: staging path exists and is not a directory",
                self.root.join(STAGING_DIR).display()
            ));
        }

        for rel in expected_rel {
            let _ = normalize_rel_path(rel)?;
            if let Some(parent) = rel.parent()
                && !parent.as_os_str().is_empty()
            {
                ensure_dir_chain(&self.root, &self.root.join(parent))?;
                let staging = self.root.join(parent).join(STAGING_DIR);
                if let Some(meta) = inspect_no_link(&staging)?
                    && !meta.is_dir()
                {
                    return Err(format!(
                        "{}: staging path exists and is not a directory",
                        staging.display()
                    ));
                }
            }
            let target = self.root.join(rel);
            if let Some(meta) = inspect_no_link(&target)?
                && !meta.is_file()
            {
                return Err(format!(
                    "{}: replacement target path exists and is not a regular file",
                    target.display()
                ));
            }
            let part = target.with_extension("dxil.part");
            if let Some(meta) = inspect_no_link(&part)?
                && !meta.is_file()
            {
                return Err(format!(
                    "{}: replacement staging file exists and is not a regular file",
                    part.display()
                ));
            }
        }
        Ok(())
    }

    /// Prunes previously recorded generated outputs no longer in `expected_rel`, removes any
    /// directories left empty below `root`, and atomically updates the build-owned manifest.
    /// Returns the removed relative paths in sorted order.
    pub(crate) fn commit(
        &mut self,
        expected_rel: &BTreeSet<PathBuf>,
    ) -> Result<Vec<PathBuf>, String> {
        use std::io::ErrorKind;

        self.prepare_targets(expected_rel)?;
        ensure_safe_existing_dir(&self.state_dir)?;
        if let Some(meta) = inspect_no_link(&self.state_dir.join(STAGING_DIR))?
            && !meta.is_dir()
        {
            return Err(format!(
                "{}: manifest staging path exists and is not a directory",
                self.state_dir.join(STAGING_DIR).display()
            ));
        }
        if let Some(meta) = inspect_no_link(&self.manifest_path)?
            && !meta.is_file()
        {
            return Err(format!(
                "{}: manifest path is not a regular file",
                self.manifest_path.display()
            ));
        }

        let mut next = BTreeSet::new();
        for rel in expected_rel {
            next.insert(normalize_rel_path(rel)?);
        }

        let stale: Vec<String> = self
            .previous
            .iter()
            .filter(|prev| {
                if next.contains(*prev) {
                    return false;
                }
                #[cfg(windows)]
                if next.iter().any(|cur| cur.eq_ignore_ascii_case(prev)) {
                    return false;
                }
                true
            })
            .cloned()
            .collect();

        let mut removed = Vec::new();
        for rel_str in stale {
            let rel_path = rel_from_normalized(&rel_str);
            let mut cur = self.root.clone();
            let mut missing = false;
            let parts: Vec<&str> = rel_str.split('/').collect();
            for (idx, part) in parts.iter().enumerate() {
                cur.push(part);
                let is_leaf = idx + 1 == parts.len();
                match inspect_no_link(&cur)? {
                    None => {
                        missing = true;
                        break;
                    }
                    Some(meta) if !is_leaf && !meta.is_dir() => {
                        return Err(format!(
                            "{}: expected directory while pruning stale output",
                            cur.display()
                        ));
                    }
                    Some(meta) if is_leaf && !meta.is_file() => {
                        return Err(format!(
                            "{}: recorded output is not a regular file; refusing removal",
                            cur.display()
                        ));
                    }
                    Some(_) => {}
                }
            }
            if missing {
                continue;
            }
            match std::fs::remove_file(&cur) {
                Ok(()) => removed.push(rel_path),
                Err(e) if e.kind() == ErrorKind::NotFound => continue,
                Err(e) => return Err(format!("{}: {e}", cur.display())),
            }
            let mut parent = cur.parent();
            while let Some(dir) = parent {
                if dir == self.root {
                    break;
                }
                if dir
                    .file_name()
                    .is_some_and(|n| n == STATE_DIR || n == STAGING_DIR)
                {
                    break;
                }
                let Some(meta) = inspect_no_link(dir)? else {
                    break;
                };
                if !meta.is_dir() {
                    break;
                }
                let mut entries =
                    std::fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
                if entries
                    .next()
                    .transpose()
                    .map_err(|e| format!("{}: {e}", dir.display()))?
                    .is_some()
                {
                    break;
                }
                match std::fs::remove_dir(dir) {
                    Ok(()) => {}
                    Err(e)
                        if matches!(
                            e.kind(),
                            ErrorKind::NotFound | ErrorKind::DirectoryNotEmpty
                        ) =>
                    {
                        break;
                    }
                    Err(e) => return Err(format!("{}: {e}", dir.display())),
                }
                parent = dir.parent();
            }
        }

        let mut manifest_text = String::from(MANIFEST_HEADER);
        manifest_text.push('\n');
        for entry in &next {
            manifest_text.push_str(entry);
            manifest_text.push('\n');
        }
        write_if_changed(&self.manifest_path, manifest_text.as_bytes())?;
        self.previous = next;
        removed.sort();
        Ok(removed)
    }

    /// Returns the manifest path inside the verified output root's build-state directory.
    #[cfg(test)]
    pub(crate) fn manifest_path(&self) -> &Path {
        &self.manifest_path
    }
}

struct ProcessPathLock {
    canon_state: PathBuf,
}

impl ProcessPathLock {
    fn table() -> &'static (Mutex<BTreeSet<PathBuf>>, Condvar) {
        static LOCKS: OnceLock<(Mutex<BTreeSet<PathBuf>>, Condvar)> = OnceLock::new();
        LOCKS.get_or_init(|| (Mutex::new(BTreeSet::new()), Condvar::new()))
    }

    fn acquire(canon_state: PathBuf) -> Self {
        let (lock, cv) = Self::table();
        let mut active = lock.lock().unwrap_or_else(|e| e.into_inner());
        while !active.insert(canon_state.clone()) {
            active = cv.wait(active).unwrap_or_else(|e| e.into_inner());
        }
        Self { canon_state }
    }
}

impl Drop for ProcessPathLock {
    fn drop(&mut self) {
        let (lock, cv) = Self::table();
        let mut active = lock.lock().unwrap_or_else(|e| e.into_inner());
        active.remove(&self.canon_state);
        cv.notify_all();
    }
}

fn is_reparse_or_symlink(meta: &std::fs::Metadata) -> bool {
    if meta.file_type().is_symlink() {
        return true;
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;
        if meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
            return true;
        }
    }
    false
}

fn inspect_no_link(path: &Path) -> Result<Option<std::fs::Metadata>, String> {
    match std::fs::symlink_metadata(path) {
        Ok(meta) => {
            if is_reparse_or_symlink(&meta) {
                return Err(format!(
                    "{}: refusing symlink, junction, or reparse point in replacement output path",
                    path.display()
                ));
            }
            Ok(Some(meta))
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(format!(
            "{}: cannot inspect replacement output path: {e}",
            path.display()
        )),
    }
}

fn ensure_safe_existing_dir(dir: &Path) -> Result<(), String> {
    match inspect_no_link(dir)? {
        Some(meta) if meta.is_dir() => Ok(()),
        Some(_) => Err(format!("{}: path is not a directory", dir.display())),
        None => Err(format!("{}: directory does not exist", dir.display())),
    }
}

fn ensure_safe_dir(dir: &Path) -> Result<(), String> {
    match inspect_no_link(dir)? {
        Some(meta) if meta.is_dir() => return Ok(()),
        Some(_) => {
            return Err(format!(
                "{}: path exists and is not a directory",
                dir.display()
            ));
        }
        None => {}
    }
    match std::fs::create_dir(dir) {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
        Err(e) => return Err(format!("{}: cannot create directory: {e}", dir.display())),
    }
    ensure_safe_existing_dir(dir)
}

fn validate_root_path(anchor: &Path, root: &Path) -> Result<(), String> {
    let rel = root.strip_prefix(anchor).map_err(|_| {
        format!(
            "{}: replacement output root is outside expected base {}",
            root.display(),
            anchor.display()
        )
    })?;
    let mut cur = anchor.to_path_buf();
    if rel.as_os_str().is_empty() {
        if let Some(meta) = inspect_no_link(&cur)?
            && !meta.is_dir()
        {
            return Err(format!(
                "{}: replacement output root is not a directory",
                cur.display()
            ));
        }
        return Ok(());
    }
    for comp in rel.components() {
        match comp {
            Component::Normal(seg) => {
                cur.push(seg);
                match inspect_no_link(&cur)? {
                    None => break,
                    Some(meta) if !meta.is_dir() => {
                        return Err(format!(
                            "{}: replacement output path component is not a directory",
                            cur.display()
                        ));
                    }
                    Some(_) => {}
                }
            }
            _ => {
                return Err(format!(
                    "{}: invalid component in replacement output root",
                    root.display()
                ));
            }
        }
    }
    Ok(())
}

fn ensure_dir_chain(base: &Path, target: &Path) -> Result<(), String> {
    let rel = target.strip_prefix(base).map_err(|_| {
        format!(
            "{}: directory is outside verified root {}",
            target.display(),
            base.display()
        )
    })?;
    if rel.as_os_str().is_empty() {
        return ensure_safe_dir(base);
    }
    let base_meta = std::fs::metadata(base)
        .map_err(|e| format!("{}: cannot inspect base directory: {e}", base.display()))?;
    if !base_meta.is_dir() {
        return Err(format!("{}: base path is not a directory", base.display()));
    }
    let mut cur = base.to_path_buf();
    for comp in rel.components() {
        let Component::Normal(seg) = comp else {
            return Err(format!(
                "{}: invalid path component under {}",
                target.display(),
                base.display()
            ));
        };
        cur.push(seg);
        ensure_safe_dir(&cur)?;
    }
    Ok(())
}

fn normalize_rel_path(rel: &Path) -> Result<String, String> {
    let mut parts = Vec::new();
    for comp in rel.components() {
        match comp {
            Component::Normal(seg) => {
                let s = seg
                    .to_str()
                    .filter(|s| !s.is_empty() && !s.contains('/') && !s.contains('\\'))
                    .ok_or_else(|| format!("{}: invalid relative output path", rel.display()))?;
                parts.push(s);
            }
            _ => {
                return Err(format!(
                    "{}: replacement output path must be a clean relative path",
                    rel.display()
                ));
            }
        }
    }
    if parts.is_empty() {
        return Err("replacement output path must not be empty".to_owned());
    }
    if matches!(parts[0], STATE_DIR | STAGING_DIR) {
        return Err(format!(
            "{}: reserved directory name in replacement output path",
            rel.display()
        ));
    }
    Ok(parts.join("/"))
}

fn rel_from_normalized(norm: &str) -> PathBuf {
    let mut out = PathBuf::new();
    for seg in norm.split('/') {
        out.push(seg);
    }
    out
}

fn read_manifest(manifest_path: &Path) -> Result<BTreeSet<String>, String> {
    let Some(meta) = inspect_no_link(manifest_path)? else {
        return Ok(BTreeSet::new());
    };
    if !meta.is_file() {
        return Err(format!(
            "{}: manifest path is not a regular file",
            manifest_path.display()
        ));
    }
    let text = std::fs::read_to_string(manifest_path).map_err(|e| {
        format!(
            "{}: cannot read replacement output manifest: {e}",
            manifest_path.display()
        )
    })?;
    let mut lines = text.lines();
    if lines.next() != Some(MANIFEST_HEADER) {
        return Err(format!(
            "{}: unrecognized replacement output manifest header; refusing to prune",
            manifest_path.display()
        ));
    }
    let mut entries = BTreeSet::new();
    for raw in lines {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('/')
            || line.starts_with('\\')
            || line.contains('\\')
            || line.contains(':')
            || line
                .split('/')
                .any(|seg| seg.is_empty() || seg == "." || seg == "..")
        {
            return Err(format!(
                "{}: invalid relative entry {line:?} in manifest",
                manifest_path.display()
            ));
        }
        let rel = rel_from_normalized(line);
        entries.insert(normalize_rel_path(&rel)?);
    }
    Ok(entries)
}
