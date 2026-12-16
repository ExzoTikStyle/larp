use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{SyncSender, sync_channel};
use std::sync::{Arc, Mutex, OnceLock};

use anyhow::{Context, Result};

use crate::Converter;

/// Identifies one conversion result.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CacheKey(blake3::Hash);

impl CacheKey {
    pub fn new(converter: &dyn Converter, input: &[u8]) -> Self {
        Self::from_parts(converter, &[input])
    }

    /// Streams `parts` directly into the BLAKE3 hasher without concatenating into a temporary buffer.
    pub fn from_parts(converter: &dyn Converter, parts: &[&[u8]]) -> Self {
        let mut h = blake3::Hasher::new();
        h.update(converter.id().as_bytes());
        h.update(&[0]);
        h.update(&converter.version().to_le_bytes());
        for part in parts {
            h.update(part);
        }
        CacheKey(h.finalize())
    }

    pub fn to_hex(&self) -> String {
        self.0.to_hex().to_string()
    }
}

/// Maximum queued entries for the background disk writer.
/// Sized for cold shader-translation bursts; [`PENDING_BYTES`] still caps
/// total queued and in-flight payload memory independently.
const WRITER_QUEUE_CAP: usize = 1024;

enum WriteJob {
    Entry {
        path: PathBuf,
        bytes: Arc<[u8]>,
        replace: bool,
    },
    Flush(SyncSender<()>),
}

const PENDING_BYTES: usize = 32 << 20;

/// Marks an entry the background writer framed with an integrity trailer:
/// `[payload][blake3(payload): 32 bytes][INTEGRITY_TRAILER_MAGIC]`.
const INTEGRITY_TRAILER_MAGIC: &[u8; 8] = b"LRPCHK1\0";
const INTEGRITY_HASH_LEN: usize = 32;
const INTEGRITY_TRAILER_LEN: usize = INTEGRITY_HASH_LEN + INTEGRITY_TRAILER_MAGIC.len();

/// What an on-disk entry's integrity trailer says about its bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Integrity {
    /// The trailer matched; it has been cut off and the payload remains.
    Verified,
    /// No trailer: an entry from a build that synced each file before
    /// publishing it. The bytes are the payload as they are.
    Legacy,
    /// A trailer whose hash does not match the payload: a torn or damaged write.
    Corrupt,
}

/// Checks and strips the integrity trailer in place, without copying the payload.
fn verify_trailer(bytes: &mut Vec<u8>) -> Integrity {
    let len = bytes.len();
    if len < INTEGRITY_TRAILER_LEN || !bytes.ends_with(INTEGRITY_TRAILER_MAGIC) {
        return Integrity::Legacy;
    }
    let payload_len = len - INTEGRITY_TRAILER_LEN;
    let stored = &bytes[payload_len..payload_len + INTEGRITY_HASH_LEN];
    if blake3::hash(&bytes[..payload_len]).as_bytes()[..] != *stored {
        return Integrity::Corrupt;
    }
    bytes.truncate(payload_len);
    Integrity::Verified
}

fn integrity_trailer(payload: &[u8]) -> [u8; INTEGRITY_TRAILER_LEN] {
    let mut trailer = [0u8; INTEGRITY_TRAILER_LEN];
    trailer[..INTEGRITY_HASH_LEN].copy_from_slice(blake3::hash(payload).as_bytes());
    trailer[INTEGRITY_HASH_LEN..].copy_from_slice(INTEGRITY_TRAILER_MAGIC);
    trailer
}

/// What one disk read for a key found.
enum DiskRead<T> {
    Hit(T),
    Missing,
    /// Present but unusable (unreadable, or the caller's decoder refused it):
    /// the miss path replaces it.
    Unusable,
    /// The integrity trailer does not match: the miss path replaces it.
    Corrupt,
}

#[derive(Debug, Default)]
struct Pending {
    entries: HashMap<PathBuf, Arc<[u8]>>,
    bytes: usize,
}

#[derive(Debug)]
struct CacheInner {
    root: PathBuf,
    pending: Arc<Mutex<Pending>>,
    writer: OnceLock<Option<SyncSender<WriteJob>>>,
    /// Entries converted but never handed to the writer. Relaxed: a statistic.
    dropped_writes: AtomicU64,
    /// Set by the first dropped write's warning. Relaxed: only gates a log line.
    warned_drop: AtomicBool,
    /// Disk entries whose integrity trailer did not match. Relaxed: a statistic.
    corrupt_reads: AtomicU64,
    /// Set by the first corrupt read's warning. Relaxed: only gates a log line.
    warned_corrupt: AtomicBool,
}

impl CacheInner {
    fn new(root: PathBuf) -> Self {
        Self {
            root,
            pending: Arc::default(),
            writer: OnceLock::new(),
            dropped_writes: AtomicU64::new(0),
            warned_drop: AtomicBool::new(false),
            corrupt_reads: AtomicU64::new(0),
            warned_corrupt: AtomicBool::new(false),
        }
    }
}

/// Content-addressed store under the user's cache directory.
#[derive(Debug, Clone)]
pub struct Cache {
    inner: Arc<CacheInner>,
}

impl Cache {
    /// Opens (creating) a cache at `root`. Refuses locations inside the repo.
    pub fn open(root: impl Into<PathBuf>) -> Result<Self> {
        let root = root.into();
        larp_core::ensure_outside_repo(&root)?;
        std::fs::create_dir_all(&root).with_context(|| format!("creating {}", root.display()))?;
        Ok(Cache {
            inner: Arc::new(CacheInner::new(root)),
        })
    }

    pub fn path_for(&self, key: &CacheKey) -> PathBuf {
        let hex = key.0.to_hex();
        self.inner.root.join(&hex[..2]).join(&hex[2..])
    }

    /// Best effort at exit. Never block on admission to a stalled writer.
    pub fn flush(&self) {
        self.flush_for(std::time::Duration::from_secs(2));
    }

    /// Converted entries this cache never handed to its background writer
    /// (queue full, memory budget spent, or no writer thread). Each one is
    /// converted again on the next start.
    pub fn dropped_writes(&self) -> u64 {
        self.inner.dropped_writes.load(Ordering::Relaxed)
    }

    /// Disk entries whose integrity trailer did not match their contents.
    /// Each one was converted again and its file replaced.
    pub fn corrupt_reads(&self) -> u64 {
        self.inner.corrupt_reads.load(Ordering::Relaxed)
    }

    fn note_dropped_write(&self, reason: &str, bytes: usize) {
        let dropped = self.inner.dropped_writes.fetch_add(1, Ordering::Relaxed) + 1;
        if !self.inner.warned_drop.swap(true, Ordering::Relaxed) {
            tracing::warn!(
                "cache: an entry of {bytes} bytes was not saved ({reason}); {dropped} dropped \
                 so far (expected 0), dropped entries are converted again on the next start \
                 (said once)"
            );
        }
    }

    fn note_corrupt_read(&self, path: &Path) {
        let corrupt = self.inner.corrupt_reads.fetch_add(1, Ordering::Relaxed) + 1;
        if !self.inner.warned_corrupt.swap(true, Ordering::Relaxed) {
            let name = path.strip_prefix(&self.inner.root).unwrap_or(path);
            tracing::warn!(
                entry = %name.display(),
                "cache: an entry on disk failed its integrity check, likely a write cut short by a \
                 crash or power loss; {corrupt} so far (expected 0), it is converted again and \
                 replaced (said once)"
            );
        }
    }

    /// Test barrier across crates. Wait for prior write attempts, including failed ones.
    /// Never use this unbounded wait on the exit path.
    #[doc(hidden)]
    pub fn wait_for_writes_for_test(&self) {
        let sender = self.inner.writer.get().and_then(Option::as_ref).expect("cache writer");
        let (tx, rx) = sync_channel(1);
        sender.send(WriteJob::Flush(tx)).expect("queue write barrier");
        rx.recv().expect("writer acknowledged prior jobs");
    }

    fn flush_for(&self, timeout: std::time::Duration) {
        let Some(Some(sender)) = self.inner.writer.get() else {
            self.report_unsaved(timeout);
            return;
        };
        let start = std::time::Instant::now();
        let (tx, rx) = sync_channel(1);
        let mut barrier = WriteJob::Flush(tx);
        loop {
            match sender.try_send(barrier) {
                Ok(()) => {
                    let _ = rx.recv_timeout(timeout.saturating_sub(start.elapsed()));
                    break;
                }
                Err(std::sync::mpsc::TrySendError::Disconnected(_)) => break,
                Err(std::sync::mpsc::TrySendError::Full(job)) => barrier = job,
            }
            if start.elapsed() >= timeout {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        self.report_unsaved(timeout);
    }

    /// Says how many converted entries will not be on disk at the next start.
    fn report_unsaved(&self, timeout: std::time::Duration) {
        let dropped = self.dropped_writes();
        let (waiting, waiting_bytes) = {
            let pending = self.inner.pending.lock().unwrap_or_else(|e| e.into_inner());
            (pending.entries.len(), pending.bytes)
        };
        if dropped == 0 && waiting == 0 {
            return;
        }
        tracing::warn!(
            "cache: {dropped} entries dropped this run (expected 0) and {waiting} entries \
             ({waiting_bytes} bytes) still waiting to be written when the wait of {} ms ended; \
             these are converted again on the next start",
            timeout.as_millis()
        );
    }

    /// Returns a cached value for `key` (single-open read, or in-memory pending
    /// write) or computes `(value, encoded_bytes)` once, returning `value`
    /// directly from memory while persisting `encoded_bytes` on a bounded
    /// background writer. Returns `(value, hit)`.
    ///
    /// Contract on `decode`: `decode` must reject zeroed, truncated, or
    /// trailing-garbage payloads (e.g. via a magic header and exact-length
    /// check). On power loss after a non-fsynced rename, zeroed data pages
    /// lose the integrity trailer magic and are treated as legacy entries, so
    /// `decode` is what catches them and triggers replacement. Each key domain
    /// should use either `get_or_insert_with` (framed) or `get_or_convert`
    /// (raw), not mix both on the same key.
    pub fn get_or_insert_with<T>(
        &self,
        key: &CacheKey,
        decode: impl Fn(&[u8]) -> Option<T>,
        convert: impl FnOnce() -> Result<(T, Vec<u8>)>,
    ) -> Result<(T, bool)> {
        let path = self.path_for(key);
        let try_pending = || -> Option<T> {
            let arc = self
                .inner
                .pending
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .entries.get(&path)
                .cloned()?;
            decode(&arc)
        };
        let read_disk = || -> DiskRead<T> {
            match std::fs::read(&path) {
                Ok(mut bytes) => {
                    if verify_trailer(&mut bytes) == Integrity::Corrupt {
                        return DiskRead::Corrupt;
                    }
                    match decode(&bytes) {
                        Some(value) => DiskRead::Hit(value),
                        None => DiskRead::Unusable,
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => DiskRead::Missing,
                Err(_) => DiskRead::Unusable,
            }
        };
        {
            let _looking = larp_tracy::zone!("cache: look up");
            if let Some(value) = try_pending() {
                tracing::trace!(key = %key.0.to_hex(), "cache: pending hit");
                return Ok((value, true));
            }
            if let DiskRead::Hit(value) = read_disk() {
                tracing::trace!(key = %key.0.to_hex(), "cache: hit");
                return Ok((value, true));
            }
        }
        // Skip the registry on hits; coalesce only concurrent misses for this path.
        let flight = Flight::new(&path);
        let _guard = flight.lock().lock().unwrap_or_else(|e| e.into_inner());
        if let Some(value) = try_pending() {
            return Ok((value, true));
        }
        // Count a corrupt entry here, under the flight lock, so one damaged file
        // read by both look-ups (and by callers waiting on this flight) counts once.
        let replace = match read_disk() {
            DiskRead::Hit(value) => return Ok((value, true)),
            DiskRead::Missing => false,
            DiskRead::Unusable => true,
            DiskRead::Corrupt => {
                self.note_corrupt_read(&path);
                true
            }
        };
        let (value, output) = convert()?;

        self.enqueue_write(path.clone(), output, replace);
        Ok((value, false))
    }

    fn enqueue_write(&self, path: PathBuf, output: Vec<u8>, replace: bool) {
        let Some(sender) = self.inner.writer.get_or_init(|| spawn_writer(&self.inner)) else {
            self.note_dropped_write("no background writer thread", output.len());
            return;
        };
        let mut pending = self.inner.pending.lock().unwrap_or_else(|e| e.into_inner());
        // Another caller already queued this entry: nothing is lost.
        if pending.entries.contains_key(&path) {
            return;
        }
        if output.len() > PENDING_BYTES - pending.bytes {
            drop(pending);
            self.note_dropped_write("background writer behind, memory budget spent", output.len());
            return;
        }
        // The retained slice has exactly output.len() bytes, regardless of Vec capacity.
        let bytes: Arc<[u8]> = output.into();
        let job = WriteJob::Entry { path: path.clone(), bytes: bytes.clone(), replace };
        if sender.try_send(job).is_ok() {
            pending.bytes += bytes.len();
            pending.entries.insert(path, bytes);
        } else {
            drop(pending);
            self.note_dropped_write("background writer behind, queue full", bytes.len());
        }
    }

    /// Returns the cached output for `input`, converting it first if needed.
    pub fn get_or_convert(&self, converter: &dyn Converter, input: &[u8]) -> Result<PathBuf> {
        let looking = larp_tracy::zone!("cache: look up");
        let key = CacheKey::new(converter, input);
        let path = self.path_for(&key);
        let found = is_usable(&path);
        drop(looking);
        if found {
            tracing::trace!(converter = converter.id(), key = %key.to_hex(), "cache: hit");
            return Ok(path);
        }
        // Skip the registry on hits; coalesce only concurrent misses for this path.
        let flight = Flight::new(&path);
        let _guard = flight.lock().lock().unwrap_or_else(|e| e.into_inner());
        if is_usable(&path) {
            return Ok(path.clone());
        }
        // A zero-length entry can only be torn: converter output is renamed
        // into place after a full write, and is never empty. Drop it so the
        // rename below publishes fresh output instead of the empty file
        // serving as a hit forever.
        if is_empty_file(&path) {
            let _ = std::fs::remove_file(&path);
        }
        // This path hands the caller a file path, not bytes, so the caller reads
        // the file with no integrity check: it keeps the raw format and the
        // per-file sync below. `get_or_insert_with` is the framed, unsynced path.
        let output = converter
            .convert(input)
            .with_context(|| format!("converter {} v{}", converter.id(), converter.version()))?;
        let _zone = larp_tracy::zone!("cache: write");
        let dir = path.parent().expect("hashed path has a parent");
        std::fs::create_dir_all(dir)?;
        // Write-then-rename so readers never see partial output. A stale
        // `.tmp-*` leftover from a previously crashed process must not
        // poison the conversion: retry with a fresh name on AlreadyExists.
        let tmp;
        let mut file = loop {
            let candidate = tempfile_in(dir);
            match std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&candidate)
            {
                Ok(file) => {
                    tmp = candidate;
                    break file;
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e.into()),
            }
        };
        // Sync before publishing so a crash cannot leave a renamed entry
        // whose contents never reached disk.
        let written = file.write_all(&output).and_then(|()| file.sync_all());
        drop(file);
        let published = written.and_then(|()| std::fs::rename(&tmp, &path));
        if published.is_err() {
            let _ = std::fs::remove_file(&tmp);
            // A concurrent process may have published the same key while we
            // converted. If the destination now exists, treat it as a hit.
            if is_usable(&path) {
                return Ok(path.clone());
            }
        }
        published?;
        Ok(path.clone())
    }
}

// Only the cache owns the sender. Dropping its last handle disconnects the
// channel and leaves the worker to drain any accepted jobs without joining.
fn spawn_writer(inner: &CacheInner) -> Option<SyncSender<WriteJob>> {
    let (sender, rx) = sync_channel(WRITER_QUEUE_CAP);
    let pending = inner.pending.clone();
    let spawned = std::thread::Builder::new().name("larp-pipeline-cache".into()).spawn(move || {
        for job in rx {
            match job {
                WriteJob::Entry { path, bytes, replace } => {
                    if let Err(e) = write_entry(&path, &bytes, replace) {
                        tracing::warn!(error = %e, path = %path.display(), "cache: background write failed");
                    }
                    let mut state = pending.lock().unwrap_or_else(|e| e.into_inner());
                    state.entries.remove(&path);
                    state.bytes -= bytes.len();
                }
                WriteJob::Flush(done) => { let _ = done.send(()); }
            }
        }
    });
    if let Err(e) = spawned {
        tracing::warn!(
            error = %e,
            "cache: could not start the background writer; converted entries are not saved this run"
        );
        return None;
    }
    Some(sender)
}

fn write_entry(path: &Path, output: &[u8], replace: bool) -> Result<()> {
    if !replace && is_usable(path) {
        return Ok(());
    }
    let dir = path.parent().expect("hashed path has a parent");
    std::fs::create_dir_all(dir)?;
    // Write-then-rename so readers never see partial output. A stale
    // `.tmp-*` leftover from a previously crashed process must not
    // poison the conversion: retry with a fresh name on AlreadyExists.
    let tmp;
    let mut file = loop {
        let candidate = tempfile_in(dir);
        match std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(file) => {
                tmp = candidate;
                break file;
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e.into()),
        }
    };
    // No per-file `sync_all`: a process crash still leaves the written pages in
    // the OS cache, which reaches disk. On an OS crash or power loss after the
    // rename, partially flushed data with an intact trailer magic is caught by
    // the BLAKE3 hash, while fully zeroed pages lose the trailer magic and rely
    // on the caller's `decode` refusing invalid/zeroed payloads; either path
    // converts the entry again and replaces the file.
    let written = file
        .write_all(output)
        .and_then(|()| file.write_all(&integrity_trailer(output)));
    drop(file);
    let published = written.and_then(|()| std::fs::rename(&tmp, path));
    if published.is_err() {
        let _ = std::fs::remove_file(&tmp);
        // A concurrent process may have published the same key while we
        // converted. If the destination now exists, treat it as a hit.
        if !replace && is_usable(path) {
            return Ok(());
        }
    }
    published?;
    Ok(())
}

/// Whether `path` holds usable cache output: an existing non-empty file.
/// A zero-length file is torn output (entries are published by renaming a
/// fully written temp file, and converter output is never empty), so it
/// must not satisfy a hit.
fn is_usable(path: &Path) -> bool {
    std::fs::metadata(path).is_ok_and(|m| m.is_file() && m.len() > 0)
}

fn is_empty_file(path: &Path) -> bool {
    std::fs::metadata(path).is_ok_and(|m| m.is_file() && m.len() == 0)
}

type FlightMap = HashMap<PathBuf, Arc<Mutex<()>>>;

fn flights() -> &'static Mutex<FlightMap> {
    static FLIGHTS: OnceLock<Mutex<FlightMap>> = OnceLock::new();
    FLIGHTS.get_or_init(Mutex::default)
}

struct Flight<'a> {
    path: &'a Path,
    lock: Option<Arc<Mutex<()>>>,
}

impl<'a> Flight<'a> {
    fn new(path: &'a Path) -> Self {
        let mut active = flights().lock().unwrap_or_else(|e| e.into_inner());
        let lock = match active.get(path) {
            Some(lock) => Arc::clone(lock),
            None => Arc::clone(active.entry(path.to_path_buf()).or_default()),
        };
        Self {
            path,
            lock: Some(lock),
        }
    }

    fn lock(&self) -> &Mutex<()> {
        self.lock.as_deref().expect("live flight")
    }
}

impl Drop for Flight<'_> {
    fn drop(&mut self) {
        let mut active = flights().lock().unwrap_or_else(|e| e.into_inner());
        // Release our Arc under the registry lock, otherwise two departing callers
        // could both see a remaining caller and neither remove the entry.
        drop(self.lock.take());
        if active
            .get(self.path)
            .is_some_and(|lock| Arc::strong_count(lock) == 1)
        {
            active.remove(self.path);
        }
    }
}

static TMP_COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn tempfile_in(dir: &Path) -> PathBuf {
    use std::sync::atomic::Ordering;
    let n = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    dir.join(format!(".tmp-{}-{n}", std::process::id()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Barrier, Condvar};
    use std::time::Duration;

    struct TestDir(Cache);

    impl TestDir {
        fn new() -> Self {
            let root = tempfile_in(&std::env::temp_dir());
            std::fs::create_dir(&root).unwrap();
            Self(Cache { inner: Arc::new(CacheInner::new(root)) })
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0.inner.root);
        }
    }

    struct TestConverter<F>(F);

    impl<F: Fn(&[u8]) -> Result<Vec<u8>> + Send + Sync> Converter for TestConverter<F> {
        fn id(&self) -> &'static str {
            "test.cache"
        }
        fn version(&self) -> u32 {
            1
        }
        fn convert(&self, input: &[u8]) -> Result<Vec<u8>> {
            (self.0)(input)
        }
    }

    #[test]
    fn one_cold_conversion_for_concurrent_requests() {
        const WORKERS: usize = 16;
        let dir = TestDir::new();
        let cache = &dir.0;
        let start = Barrier::new(WORKERS);
        let calls = AtomicUsize::new(0);
        let converter = TestConverter(|input: &[u8]| {
            calls.fetch_add(1, Ordering::Relaxed);
            std::thread::sleep(Duration::from_millis(50));
            Ok(input.iter().rev().copied().collect())
        });
        std::thread::scope(|scope| {
            for _ in 0..WORKERS {
                let (start, converter) = (&start, &converter);
                scope.spawn(move || {
                    start.wait();
                    let path = cache.get_or_convert(converter, b"test").unwrap();
                    assert_eq!(std::fs::read(path).unwrap(), b"tset");
                });
            }
        });
        let warm = cache.get_or_convert(&converter, b"test").unwrap();
        assert_eq!(std::fs::read(&warm).unwrap(), b"tset");
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        assert!(!flights().lock().unwrap().contains_key(&warm));
    }

    #[test]
    fn different_keys_can_convert_in_parallel() {
        let dir = TestDir::new();
        let cache = &dir.0;
        let entered = (Mutex::new(0usize), Condvar::new());
        let converter = TestConverter(|input: &[u8]| {
            let (count, ready) = &entered;
            let mut count = count.lock().unwrap();
            *count += 1;
            ready.notify_all();
            let (_count, deadline) = ready
                .wait_timeout_while(count, Duration::from_secs(3), |n| *n < 2)
                .unwrap();
            assert!(!deadline.timed_out(), "independent keys were serialized");
            Ok(input.to_vec())
        });
        std::thread::scope(|scope| {
            for input in [b"one", b"two"] {
                let converter = &converter;
                scope.spawn(move || {
                    let path = cache.get_or_convert(converter, input).unwrap();
                    assert_eq!(std::fs::read(path).unwrap(), input);
                });
            }
        });
    }

    struct KeyHelper;

    impl Converter for KeyHelper {
        fn id(&self) -> &'static str {
            "test.cache"
        }
        fn version(&self) -> u32 {
            1
        }
        fn convert(&self, _input: &[u8]) -> Result<Vec<u8>> {
            unreachable!("KeyHelper only computes cache keys")
        }
    }

    #[test]
    fn concurrent_publisher_final_file_is_accepted() {
        let dir = TestDir::new();
        let cache = &dir.0;
        let published = b"published-by-concurrent-process".to_vec();
        let published_for_closure = published.clone();
        // Stands in for a concurrent process that published the same key and
        // still holds the file open without sharing, so our rename cannot
        // replace it and fails even though the destination exists.
        let holder: Arc<Mutex<Option<std::fs::File>>> = Arc::new(Mutex::new(None));
        #[cfg(windows)]
        let holder_for_closure = Arc::clone(&holder);
        let converter = TestConverter(move |input: &[u8]| {
            let key = CacheKey::new(&KeyHelper, input);
            let dest = cache.path_for(&key);
            std::fs::create_dir_all(dest.parent().expect("hashed path has a parent")).unwrap();
            std::fs::write(&dest, &published_for_closure).unwrap();
            // Compile-time gate: `std::os::windows` does not exist on other
            // targets, so a runtime `cfg!(windows)` would not compile there.
            #[cfg(windows)]
            {
                use std::os::windows::fs::OpenOptionsExt;
                let file = std::fs::OpenOptions::new()
                    .write(true)
                    .share_mode(0)
                    .open(&dest)
                    .unwrap();
                *holder_for_closure.lock().unwrap() = Some(file);
            }
            Ok(published_for_closure.clone())
        });
        let path = cache.get_or_convert(&converter, b"race").unwrap();
        drop(holder.lock().unwrap().take());
        assert_eq!(std::fs::read(&path).unwrap(), published);
    }

    #[test]
    fn stale_tmp_file_does_not_poison_conversion() {
        let dir = TestDir::new();
        let cache = &dir.0;
        let converter = TestConverter(|input: &[u8]| Ok(input.to_vec()));
        let key = CacheKey::new(&converter, b"stale-tmp");
        let path = cache.path_for(&key);
        let out_dir = path.parent().unwrap();
        std::fs::create_dir_all(out_dir).unwrap();
        // Occupy the next batch of temp names this process would generate so
        // the write path is guaranteed to hit a stale `.tmp-*` file.
        let base = TMP_COUNTER.load(Ordering::Relaxed);
        for i in base..base + 64 {
            let stale = out_dir.join(format!(".tmp-{}-{i}", std::process::id()));
            std::fs::write(&stale, b"junk").unwrap();
        }
        let published = cache
            .get_or_convert(&converter, b"stale-tmp")
            .expect("stale .tmp file must not fail the conversion");
        assert_eq!(std::fs::read(&published).unwrap(), b"stale-tmp");
    }

    #[test]
    fn failed_conversion_can_be_retried() {
        let dir = TestDir::new();
        let calls = AtomicUsize::new(0);
        let converter = TestConverter(|input: &[u8]| {
            anyhow::ensure!(calls.fetch_add(1, Ordering::Relaxed) != 0, "first attempt");
            Ok(input.to_vec())
        });
        assert!(dir.0.get_or_convert(&converter, b"retry").is_err());
        let path = dir.0.get_or_convert(&converter, b"retry").unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"retry");
        assert!(!flights().lock().unwrap().contains_key(&path));
    }

    #[test]
    fn zero_length_entry_is_reconverted() {
        let dir = TestDir::new();
        let cache = &dir.0;
        let calls = AtomicUsize::new(0);
        let converter = TestConverter(|input: &[u8]| {
            calls.fetch_add(1, Ordering::Relaxed);
            Ok(input.iter().rev().copied().collect())
        });
        let key = CacheKey::new(&converter, b"torn");
        let path = cache.path_for(&key);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, b"").unwrap();
        let published = cache.get_or_convert(&converter, b"torn").unwrap();
        assert_eq!(std::fs::read(&published).unwrap(), b"nrot");
        assert_eq!(
            calls.load(Ordering::Relaxed),
            1,
            "empty entry must reconvert"
        );
        // The repaired entry now hits without reconverting again.
        let warm = cache.get_or_convert(&converter, b"torn").unwrap();
        assert_eq!(std::fs::read(&warm).unwrap(), b"nrot");
        assert_eq!(calls.load(Ordering::Relaxed), 1);
    }
    #[test]
    fn cache_key_from_parts_matches_concat_exact() {
        let build = [0xA5u8; 32];
        let wave = [1u8];
        let diag = [0u8];
        let rules = [0x5Au8; 32];
        let container = b"DXBC-some-synthetic-shader-payload-0123456789";
        let concat = [&build[..], &wave[..], &diag[..], &rules[..], &container[..]].concat();
        assert_eq!(
            CacheKey::from_parts(&KeyHelper, &[&build, &wave, &diag, &rules, container]),
            CacheKey::new(&KeyHelper, &concat)
        );
        assert_eq!(
            CacheKey::from_parts(&KeyHelper, &[b"", b"abc", b"", b"def"]),
            CacheKey::new(&KeyHelper, b"abcdef")
        );
    }

    #[test]
    fn get_or_insert_with_returns_in_memory_and_flushes_to_disk() {
        let dir = TestDir::new();
        let cache = &dir.0;
        let calls = AtomicUsize::new(0);
        let key = CacheKey::from_parts(&KeyHelper, &[b"part-a", b"part-b"]);

        let (val, hit) = cache
            .get_or_insert_with(
                &key,
                |b| std::str::from_utf8(b).ok().map(str::to_owned),
                || {
                    calls.fetch_add(1, Ordering::Relaxed);
                    Ok(("decoded-in-memory".to_owned(), b"decoded-in-memory".to_vec()))
                },
            )
            .unwrap();
        assert!(!hit);
        assert_eq!(val, "decoded-in-memory");
        assert_eq!(calls.load(Ordering::Relaxed), 1);

        // Immediate second lookup is served from pending memory or disk without recomputing.
        let (val2, hit2) = cache
            .get_or_insert_with(
                &key,
                |b| std::str::from_utf8(b).ok().map(str::to_owned),
                || -> Result<(String, Vec<u8>)> { panic!("must not re-run convert on hit") },
            )
            .unwrap();
        assert!(hit2);
        assert_eq!(val2, "decoded-in-memory");

        cache.wait_for_writes_for_test();
        assert_eq!(cache.inner.pending.lock().unwrap().bytes, 0);
        assert_eq!(cache.dropped_writes(), 0, "an accepted write is not a dropped one");
        let path = cache.path_for(&key);
        assert_eq!(std::fs::read(&path).unwrap(), framed(b"decoded-in-memory"));

        // Fresh Cache instance on the same root reads persisted file from disk.
        let reopened = Cache {
            inner: Arc::new(CacheInner::new(dir.0.inner.root.clone())),
        };
        let (val3, hit3) = reopened
            .get_or_insert_with(
                &key,
                |b| std::str::from_utf8(b).ok().map(str::to_owned),
                || -> Result<(String, Vec<u8>)> { panic!("must hit disk after flush") },
            )
            .unwrap();
        assert!(hit3);
        assert_eq!(val3, "decoded-in-memory");

        // Invalidated entry (decode returns None) triggers convert and atomically replaces disk file.
        let (val4, hit4) = reopened
            .get_or_insert_with(
                &key,
                |b| (b != b"decoded-in-memory").then(|| String::from_utf8(b.to_vec()).unwrap()),
                || Ok(("v2-updated".to_owned(), b"v2-updated".to_vec())),
            )
            .unwrap();
        assert!(!hit4);
        assert_eq!(val4, "v2-updated");
        reopened.wait_for_writes_for_test();
        assert_eq!(std::fs::read(&path).unwrap(), framed(b"v2-updated"));
        assert_eq!((reopened.dropped_writes(), reopened.corrupt_reads()), (0, 0));
    }

    #[test]
    fn stalled_writer_bounds_admission_flush_and_last_owner_drop() {
        let dir = TestDir::new();
        let cache = &dir.0;
        let (sender, receiver) = sync_channel(1);
        assert!(cache.inner.writer.set(Some(sender)).is_ok());
        cache.enqueue_write("held".into(), vec![1; 16], false);
        assert_eq!(cache.dropped_writes(), 0, "the first job fits the queue");
        // A second write for a key already queued is not lost: not counted.
        cache.enqueue_write("held".into(), vec![1; 16], false);
        assert_eq!(cache.dropped_writes(), 0, "a duplicate of a queued key is not a drop");
        std::thread::scope(|scope| {
            for i in 0..16 {
                scope.spawn(move || cache.enqueue_write(i.to_string().into(), vec![2; 32], false));
            }
        });
        let state = cache.inner.pending.lock().unwrap();
        assert_eq!((state.entries.len(), state.bytes), (1, 16));
        drop(state);
        assert_eq!(cache.dropped_writes(), 16, "each write refused by the full queue is counted");
        cache.flush_for(Duration::ZERO);
        let held = receiver.try_recv().unwrap();
        // Queue space is now available but not enough byte budget.
        cache.enqueue_write("excess".into(), vec![0; PENDING_BYTES], false);
        assert_eq!(cache.inner.pending.lock().unwrap().bytes, 16);
        assert_eq!(cache.dropped_writes(), 17, "a write over the byte budget is counted");
        cache.flush_for(Duration::ZERO);
        drop(dir);
        let WriteJob::Flush(ack) = receiver.try_recv().unwrap() else { panic!("expected barrier") };
        assert!(ack.send(()).is_err(), "flush must have stopped waiting");
        assert!(receiver.recv().is_err());
        drop(held);
    }

    #[test]
    fn writer_queue_admits_1024_small_entries_while_pending_bytes_caps_payload() {
        let dir = TestDir::new();
        let cache = &dir.0;
        let (sender, receiver) = sync_channel(WRITER_QUEUE_CAP);
        assert!(cache.inner.writer.set(Some(sender)).is_ok());

        for i in 0..1024usize {
            cache.enqueue_write(format!("entry-{i}").into(), vec![1; 16], false);
        }
        assert_eq!(cache.dropped_writes(), 0, "all 1024 small entries fit in the queue");
        {
            let state = cache.inner.pending.lock().unwrap();
            assert_eq!((state.entries.len(), state.bytes), (1024, 1024 * 16));
        }

        // Entry 1025 hits WRITER_QUEUE_CAP without blocking.
        cache.enqueue_write("overflow".into(), vec![2; 16], false);
        assert_eq!(cache.dropped_writes(), 1, "entry past WRITER_QUEUE_CAP is dropped");

        // Freeing one queue slot still leaves PENDING_BYTES enforced independently.
        let _first = receiver.try_recv().unwrap();
        cache.enqueue_write("oversized".into(), vec![0; PENDING_BYTES], false);
        assert_eq!(cache.dropped_writes(), 2, "PENDING_BYTES still caps total queued payload");
        assert_eq!(cache.inner.pending.lock().unwrap().bytes, 1024 * 16);

        drop(receiver);
    }

    /// The on-disk format, worked out from its definition: the payload, then
    /// BLAKE3 of the payload, then the 8-byte magic.
    fn framed(payload: &[u8]) -> Vec<u8> {
        let mut bytes = payload.to_vec();
        bytes.extend_from_slice(blake3::hash(payload).as_bytes());
        bytes.extend_from_slice(b"LRPCHK1\0");
        bytes
    }

    fn utf8(bytes: &[u8]) -> Option<String> {
        std::str::from_utf8(bytes).ok().map(str::to_owned)
    }

    /// Looks `key` up, counting conversions; a conversion returns `fresh`.
    fn lookup(cache: &Cache, key: &CacheKey, fresh: &str, calls: &AtomicUsize) -> (String, bool) {
        cache
            .get_or_insert_with(key, utf8, || {
                calls.fetch_add(1, Ordering::Relaxed);
                Ok((fresh.to_owned(), fresh.as_bytes().to_vec()))
            })
            .unwrap()
    }

    /// A cache on a fresh `TestDir` root holding `bytes` on disk for `key`.
    fn seeded(dir: &TestDir, key: &CacheKey, bytes: &[u8]) -> Cache {
        let path = dir.0.path_for(key);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, bytes).unwrap();
        Cache { inner: Arc::new(CacheInner::new(dir.0.inner.root.clone())) }
    }

    #[test]
    fn framed_entry_round_trips_through_disk() {
        let dir = TestDir::new();
        let key = CacheKey::new(&KeyHelper, b"round-trip");
        let calls = AtomicUsize::new(0);
        assert_eq!(lookup(&dir.0, &key, "payload-one", &calls), ("payload-one".to_owned(), false));
        dir.0.wait_for_writes_for_test();

        let on_disk = std::fs::read(dir.0.path_for(&key)).unwrap();
        assert_eq!(on_disk.len(), b"payload-one".len() + 40);
        assert!(on_disk.ends_with(b"LRPCHK1\0"));
        assert_eq!(on_disk, framed(b"payload-one"));

        // A new instance has no pending copy: the decoder sees the bare payload.
        let reopened = Cache { inner: Arc::new(CacheInner::new(dir.0.inner.root.clone())) };
        assert_eq!(lookup(&reopened, &key, "unused", &calls), ("payload-one".to_owned(), true));
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        assert_eq!(reopened.corrupt_reads(), 0);
    }

    #[test]
    fn damaged_framed_entry_is_converted_again_and_replaced() {
        // (what is damaged, byte offset into the framed file)
        let stored = framed(b"stale-but-valid-payload");
        let payload_len = b"stale-but-valid-payload".len();
        for (what, offset) in [("payload", 3), ("hash", payload_len + 5)] {
            let dir = TestDir::new();
            let key = CacheKey::new(&KeyHelper, what.as_bytes());
            let mut damaged = stored.clone();
            damaged[offset] ^= 0x01;
            let cache = seeded(&dir, &key, &damaged);
            let calls = AtomicUsize::new(0);

            assert_eq!(
                lookup(&cache, &key, "fresh", &calls),
                ("fresh".to_owned(), false),
                "a flipped bit in the {what} must not be served"
            );
            assert_eq!(calls.load(Ordering::Relaxed), 1, "{what}: converted once");
            assert_eq!(cache.corrupt_reads(), 1, "{what}: counted once across both look-ups");
            cache.wait_for_writes_for_test();
            assert_eq!(std::fs::read(cache.path_for(&key)).unwrap(), framed(b"fresh"), "{what}");

            // The replaced entry is a clean hit for the next start.
            let reopened = Cache { inner: Arc::new(CacheInner::new(dir.0.inner.root.clone())) };
            assert_eq!(lookup(&reopened, &key, "unused", &calls), ("fresh".to_owned(), true));
            assert_eq!((calls.load(Ordering::Relaxed), reopened.corrupt_reads()), (1, 0), "{what}");
        }
    }

    #[test]
    fn legacy_entry_without_trailer_is_a_hit() {
        // Entries from builds before the trailer: one longer than a trailer, one shorter.
        let long = "a legacy entry well over forty bytes long, no trailer";
        assert!(long.len() > 40);
        for legacy in [long, "short"] {
            let dir = TestDir::new();
            let key = CacheKey::new(&KeyHelper, legacy.as_bytes());
            let cache = seeded(&dir, &key, legacy.as_bytes());
            let calls = AtomicUsize::new(0);
            assert_eq!(lookup(&cache, &key, "converted", &calls), (legacy.to_owned(), true));
            assert_eq!((calls.load(Ordering::Relaxed), cache.corrupt_reads()), (0, 0), "{legacy}");
            // A hit rewrites nothing: the legacy file stays as it was.
            assert_eq!(std::fs::read(cache.path_for(&key)).unwrap(), legacy.as_bytes());
        }
    }

    #[test]
    fn undecodable_legacy_entry_is_not_counted_as_corrupt() {
        // Positive control for the corrupt counter: a decoder refusal heals the
        // entry like a damaged trailer does, but is not an integrity failure.
        let dir = TestDir::new();
        let key = CacheKey::new(&KeyHelper, b"bad-utf8");
        let cache = seeded(&dir, &key, &[0xFF, 0xFE, 0xFD]);
        let calls = AtomicUsize::new(0);
        assert_eq!(lookup(&cache, &key, "healed", &calls), ("healed".to_owned(), false));
        assert_eq!((calls.load(Ordering::Relaxed), cache.corrupt_reads()), (1, 0));
        cache.wait_for_writes_for_test();
        assert_eq!(std::fs::read(cache.path_for(&key)).unwrap(), framed(b"healed"));
    }

    #[test]
    fn get_or_convert_keeps_the_raw_format_and_reads_framed_files_as_is() {
        // get_or_convert hands out a path; its caller reads the bytes itself.
        let dir = TestDir::new();
        let cache = &dir.0;
        let converter = TestConverter(|input: &[u8]| Ok(input.to_vec()));
        let path = cache.get_or_convert(&converter, b"raw").unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"raw", "no trailer on this path");
        // A framed file already at its key is usable output: served, not rewritten.
        let key = CacheKey::new(&converter, b"framed");
        let stored = framed(b"framed");
        let at = cache.path_for(&key);
        std::fs::create_dir_all(at.parent().unwrap()).unwrap();
        std::fs::write(&at, &stored).unwrap();
        let served = cache.get_or_convert(&converter, b"framed").unwrap();
        assert_eq!(std::fs::read(served).unwrap(), stored);
    }

    #[test]
    fn verify_trailer_classifies_by_magic_and_hash() {
        let mut ok = framed(b"xyz");
        assert_eq!(verify_trailer(&mut ok), Integrity::Verified);
        assert_eq!(ok, b"xyz");
        // An empty payload is still framed and verified.
        let mut empty = framed(b"");
        assert_eq!(empty.len(), 40);
        assert_eq!(verify_trailer(&mut empty), Integrity::Verified);
        assert!(empty.is_empty());
        // The magic alone, shorter than a trailer, is legacy data.
        let mut short = b"LRPCHK1\0".to_vec();
        assert_eq!(verify_trailer(&mut short), Integrity::Legacy);
        assert_eq!(short, b"LRPCHK1\0");
        let mut torn = framed(b"xyz");
        torn[0] = b'X';
        assert_eq!(verify_trailer(&mut torn), Integrity::Corrupt);
        assert_eq!(torn.len(), 3 + 40, "a corrupt entry is left whole");
    }

    #[test]
    fn persistence_failure_does_not_discard_successful_conversion() {
        let dir = TestDir::new();
        let key = CacheKey::new(&KeyHelper, b"blocked");
        let path = dir.0.path_for(&key);
        std::fs::write(path.parent().unwrap(), b"not a directory").unwrap();
        let result = dir.0.get_or_insert_with(&key, |_| None, || Ok((42, vec![1]))).unwrap();
        assert_eq!(result, (42, false));
        dir.0.wait_for_writes_for_test();
        assert_eq!(dir.0.inner.pending.lock().unwrap().bytes, 0);
    }
}

#[cfg(test)]
mod reclaim_tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

    struct TestConverter {
        id: &'static str,
        version: u32,
        calls: AtomicUsize,
        mask: u8,
    }

    impl TestConverter {
        fn new(id: &'static str, version: u32) -> Self {
            Self {
                id,
                version,
                calls: AtomicUsize::new(0),
                mask: 0x5a,
            }
        }

        fn calls(&self) -> usize {
            self.calls.load(Ordering::SeqCst)
        }
    }

    impl Converter for TestConverter {
        fn id(&self) -> &'static str {
            self.id
        }

        fn version(&self) -> u32 {
            self.version
        }

        fn convert(&self, input: &[u8]) -> anyhow::Result<Vec<u8>> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Ok(input.iter().map(|byte| byte ^ self.mask).collect())
        }
    }

    /// A unique directory under the OS temp directory, removed on drop.
    struct TempRoot(PathBuf);

    impl TempRoot {
        fn new(label: &str) -> Self {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let n = NEXT.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "larp-pipeline-cache-{label}-{}-{n}",
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&path);
            Self(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempRoot {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn converted(input: &[u8], mask: u8) -> Vec<u8> {
        input.iter().map(|byte| byte ^ mask).collect()
    }

    #[test]
    fn keys_are_stable_for_converter_id_version_and_input() {
        let first = TestConverter::new("pipeline.test", 1);
        let second = TestConverter::new("pipeline.test", 1);
        let newer = TestConverter::new("pipeline.test", 2);
        let other = TestConverter::new("pipeline.other", 1);
        let input = b"same input";

        let key = CacheKey::new(&first, input);
        assert_eq!(key, CacheKey::new(&second, input));
        assert_eq!(key.to_hex(), CacheKey::new(&second, input).to_hex());
        assert_ne!(key, CacheKey::new(&newer, input));
        assert_ne!(key, CacheKey::new(&other, input));
        assert_ne!(key, CacheKey::new(&first, b"different input"));

        // Constructing keys in either order yields the same values.
        let forward = [CacheKey::new(&first, input), CacheKey::new(&newer, input)];
        let reverse = [CacheKey::new(&newer, input), CacheKey::new(&first, input)];
        assert_eq!(forward, [reverse[1], reverse[0]]);
    }

    #[test]
    fn hit_returns_stored_bytes_without_reconverting() {
        let root = TempRoot::new("hit");
        let cache = Cache::open(root.path()).unwrap();
        let converter = TestConverter::new("pipeline.hit", 1);
        let input = b"cache me";

        let path = cache.get_or_convert(&converter, input).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), converted(input, converter.mask));
        assert_eq!(converter.calls(), 1);

        let again = cache.get_or_convert(&converter, input).unwrap();
        assert_eq!(again, path);
        assert_eq!(std::fs::read(&again).unwrap(), converted(input, converter.mask));
        assert_eq!(converter.calls(), 1, "a hit must not run the converter");
    }

    #[test]
    fn changed_input_id_or_version_misses_the_existing_entry() {
        let root = TempRoot::new("miss");
        let cache = Cache::open(root.path()).unwrap();
        let original = TestConverter::new("pipeline.miss", 1);
        let newer = TestConverter::new("pipeline.miss", 2);
        let other = TestConverter::new("pipeline.other", 1);

        let first = cache.get_or_convert(&original, b"input").unwrap();
        assert_eq!(original.calls(), 1);

        let new_version_key = CacheKey::new(&newer, b"input");
        assert_ne!(new_version_key, CacheKey::new(&original, b"input"));
        assert!(!cache.path_for(&new_version_key).exists());
        let new_version = cache.get_or_convert(&newer, b"input").unwrap();
        assert_ne!(new_version, first);

        let new_input = cache.get_or_convert(&original, b"other input").unwrap();
        let new_id = cache.get_or_convert(&other, b"input").unwrap();
        assert_ne!(new_input, first);
        assert_ne!(new_id, first);
        assert_eq!(original.calls(), 2);
        assert_eq!(newer.calls(), 1);
        assert_eq!(other.calls(), 1);
    }

    #[test]
    fn two_cache_instances_agree_on_paths_and_output() {
        let first_root = TempRoot::new("instance-a");
        let second_root = TempRoot::new("instance-b");
        let first_cache = Cache::open(first_root.path()).unwrap();
        let second_cache = Cache::open(second_root.path()).unwrap();
        let first_converter = TestConverter::new("pipeline.det", 3);
        let second_converter = TestConverter::new("pipeline.det", 3);
        let input = b"deterministic";

        let key = CacheKey::new(&first_converter, input);
        let first_path = first_cache.get_or_convert(&first_converter, input).unwrap();
        let second_path = second_cache.get_or_convert(&second_converter, input).unwrap();

        assert_eq!(
            first_path.strip_prefix(first_root.path()).unwrap(),
            second_path.strip_prefix(second_root.path()).unwrap()
        );
        assert_eq!(first_path, first_cache.path_for(&key));
        assert_eq!(second_path, second_cache.path_for(&key));
        assert_eq!(
            std::fs::read(&first_path).unwrap(),
            std::fs::read(&second_path).unwrap()
        );
        assert_eq!(first_converter.calls(), 1);
        assert_eq!(second_converter.calls(), 1);

        let first_root_path = first_root.path().to_path_buf();
        let second_root_path = second_root.path().to_path_buf();
        drop(first_cache);
        drop(second_cache);
        drop(first_root);
        drop(second_root);
        assert!(!first_root_path.exists(), "first temp cache dir not cleaned up");
        assert!(!second_root_path.exists(), "second temp cache dir not cleaned up");
    }
}
