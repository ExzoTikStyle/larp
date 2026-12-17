//! The small performance panel, painted: the frame thread only records frame times ([`frame`]); a
//! shared overlay worker paints the latest sample (GDI, Windows' own fonts) into a picture the
//! overlay blends over the output. The drawing is the author's own, ported from his panels for
//! VIctory and Darner (`painted/*`).

mod canvas;
mod paint;
mod small;

use std::collections::VecDeque;
use std::sync::Mutex;
use std::time::Instant;

use paint::Snapshot;

/// What the 1 % low is of.
const MINUTE_MS: f64 = 60_000.0;
/// After the panel opens, frames are not counted for this long (the first frames after a load or
/// a switch are not the game's usual ones).
const WARM_MS: f64 = 2000.0;
/// The shortest while a rate is figured over.
const MIN_RATE_MS: f64 = 100.0;

/// The frames recorded while the panel shows.
struct Recorder {
    start: Instant,
    /// The last minute's counted frames: when each ended (ms since `start`) and its time.
    minute: VecDeque<(f64, f32)>,
    /// The presents' count and the time at the last paint, and the title's frames since.
    counts: (super::perf::PresentCount, f64, u32),
    last_paint: Option<Instant>,
    /// When the last frame was noted.
    last_frame: Option<Instant>,
}

static RECORDER: Mutex<Option<Recorder>> = Mutex::new(None);

/// One of the title's frames reached the host's present, while the small panel shows.
pub(super) fn frame(presents: super::perf::PresentCount) {
    let mut held = RECORDER.lock().unwrap_or_else(|e| e.into_inner());
    // The size is read again under the lock that hiding the panel takes: a present that read it
    // before F9 turned the panel off must not make a record anew.
    if super::perf::size() != super::perf::Size::Small {
        return;
    }
    let r = held.get_or_insert_with(|| Recorder {
        start: Instant::now(),
        minute: VecDeque::new(),
        counts: (presents, 0.0, 0),
        last_paint: None,
        last_frame: None,
    });
    let at = Instant::now();
    let now = at.duration_since(r.start).as_secs_f64() * 1000.0;
    // (The time since the last frame: none at the first.)
    let ms = r
        .last_frame
        .replace(at)
        .map_or(0.0, |last| at.duration_since(last).as_secs_f32() * 1000.0);
    r.counts.2 += 1;
    if ms > 0.0 && now >= WARM_MS {
        r.minute.push_back((now, ms));
        while r.minute.front().is_some_and(|f| now - f.0 > MINUTE_MS) {
            r.minute.pop_front();
        }
    }
    // (Not at the first frames: a rate over a few milliseconds is not one.)
    if !super::perf::refresh_due(r.last_paint, at) || now - r.counts.1 < MIN_RATE_MS {
        return;
    }
    r.last_paint = Some(at);
    let snapshot = r.snapshot(now, presents);
    super::put_content(super::Place::Corner, super::Content::Small(Small(snapshot)));
}

/// F9 or the menu changed the panel's size to `size`: the record goes with the panel.
pub(super) fn sized(size: super::perf::Size) {
    // The sampler lock precedes RECORDER, then the visibility lock. Drop the
    // old panel on every mode change, even before the first new sample.
    let mut held = RECORDER.lock().unwrap_or_else(|e| e.into_inner());
    if size != super::perf::Size::Small {
        *held = None;
    }
    super::hide_corner();
}

impl Recorder {
    fn snapshot(&mut self, now: f64, presents: super::perf::PresentCount) -> Snapshot {
        // Rates over the last paint's while.
        let (presents0, at0, frames) = self.counts;
        let secs = ((now - at0) / 1000.0).max(0.001);
        let title = f64::from(frames) / secs;
        let screen = presents.since(presents0).map(|count| count as f64 / secs);
        self.counts = (presents, now, 0);
        let lows = super::perf::frame_lows(self.minute.iter().map(|f| f.1));
        let (times, _, amd) = super::perf::generation();
        Snapshot {
            fps: title,
            frame_ms: if title > 0.0 { 1000.0 / title } else { 0.0 },
            low1_fps: lows.map_or(0.0, |[ms, _, _]| 1000.0 / f64::from(ms)),
            generation: (times, amd),
            // `PRESENTS` tracks NGX and Streamline; AMD's proxy uses DXGI's `GetLastPresentCount()`.
            screen_fps: if times > 1 { screen.unwrap_or(title) } else { title },
            counted: lows.is_some(),
        }
    }
}

/// Immutable statistics. The worker uses the requested output even if the
/// window changed size between sampling and drawing.
pub(super) struct Small(Snapshot);

impl Small {
    pub(super) fn paint(&self, height: u32, scale: f32) -> (u32, u32, Vec<[u8; 4]>) {
        let mut canvas = small::paint(&self.0, height, scale);
        shade(&mut canvas.px, canvas.w, |_| 0.9 * super::panels::opacity());
        (canvas.w, canvas.h, straight(&canvas.px))
    }
}

/// The background's colour gradient under a premultiplied picture `w` wide, `strength(row)` (0 to
/// 1) at each row.
fn shade(px: &mut [u8], w: u32, strength: impl Fn(usize) -> f32) {
    // The colour chosen in the menu, at the picture's corners (top left, top right, bottom left,
    // bottom right).
    let colour = super::panels::background();
    let rows = px.len() / (w as usize * 4).max(1);
    for (y, row) in px.chunks_exact_mut((w * 4) as usize).enumerate() {
        let s = strength(y).clamp(0.0, 1.0);
        if s <= 0.0 {
            continue;
        }
        let fy = y as f32 / rows.max(2).saturating_sub(1) as f32;
        for (x, p) in row.chunks_exact_mut(4).enumerate() {
            let fx = x as f32 / w.max(2).saturating_sub(1) as f32;
            let a = f32::from(p[3]) / 255.0;
            let under = s * (1.0 - a);
            for i in 0..3 {
                let top = colour[0][i] + (colour[1][i] - colour[0][i]) * fx;
                let bottom = colour[2][i] + (colour[3][i] - colour[2][i]) * fx;
                let at = top + (bottom - top) * fy;
                p[i] = (f32::from(p[i]) + under * at).round().min(255.0) as u8;
            }
            p[3] = ((a + under) * 255.0).round() as u8;
        }
    }
}

/// Premultiplied RGBA bytes as straight-alpha pixels.
fn straight(px: &[u8]) -> Vec<[u8; 4]> {
    px.chunks_exact(4)
        .map(|p| {
            let a = p[3];
            if a == 0 {
                [0, 0, 0, 0]
            } else {
                let un =
                    |c: u8| ((u32::from(c) * 255 + u32::from(a) / 2) / u32::from(a)).min(255) as u8;
                [un(p[0]), un(p[1]), un(p[2]), a]
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A recorder with `frames` counted frames in its last minute, as 10 ms ones.
    fn recorder_with(frames: usize) -> Recorder {
        Recorder {
            start: Instant::now(),
            minute: (0..frames).map(|i| (i as f64, 10.0)).collect(),
            counts: (super::super::perf::PresentCount::Layer(0), 0.0, 0),
            last_paint: None,
            last_frame: None,
        }
    }

    /// The 1 % low is shown from 100 frames and includes the whole slow tail.
    #[test]
    fn low_needs_enough_frames() {
        let zero = super::super::perf::PresentCount::Layer(0);
        assert!(!recorder_with(0).snapshot(1000.0, zero).counted);
        assert!(!recorder_with(1).snapshot(1000.0, zero).counted);
        assert!(!recorder_with(99).snapshot(1000.0, zero).counted);
        assert!(recorder_with(100).snapshot(1000.0, zero).counted);
        let mut r = recorder_with(200);
        r.minute[0].1 = 90.0;
        assert_eq!(r.snapshot(2000.0, zero).low1_fps, 20.0);
    }

    /// The panel over a grey picture, at several screens' sizes, written where
    /// `LARP_PANEL_PICTURES` says (nothing is written without it).
    #[test]
    fn pictures() {
        let Some(dir) = std::env::var_os("LARP_PANEL_PICTURES") else {
            return;
        };
        for (w, h) in [
            (1280u32, 720u32),
            (1920, 1080),
            (2560, 1440),
            (3840, 2160),
            (2560, 1600),
        ] {
            let s = Snapshot {
                fps: 60.0,
                frame_ms: 16.7,
                low1_fps: 56.0,
                generation: (2, false),
                screen_fps: 120.0,
                counted: true,
            };
            let mut canvas = small::paint(&s, h, super::super::panels::scale());
            shade(&mut canvas.px, canvas.w, |_| {
                0.9 * super::super::panels::opacity()
            });
            let shown = straight(&canvas.px);
            let mut px = vec![[70u8, 80, 90]; (w * h) as usize];
            let (x0, y0) =
                super::super::panels::place((canvas.w, canvas.h), (w, h), (14 * h).div_ceil(941));
            for y in 0..canvas.h.min(h.saturating_sub(y0)) {
                for x in 0..canvas.w.min(w.saturating_sub(x0)) {
                    let [r, g, b, a] = shown[(y * canvas.w + x) as usize];
                    let d = &mut px[((y0 + y) * w + x0 + x) as usize];
                    let mix = |o: u8, c: u8| {
                        ((u32::from(c) * u32::from(a) + u32::from(o) * (255 - u32::from(a))) / 255)
                            as u8
                    };
                    *d = [mix(d[0], r), mix(d[1], g), mix(d[2], b)];
                }
            }
            let mut out = format!("P6 {w} {h} 255\n").into_bytes();
            out.extend(px.iter().flatten());
            std::fs::write(
                std::path::Path::new(&dir).join(format!("small-{w}x{h}.ppm")),
                out,
            )
            .expect("written");
        }
    }
}
