//! Panels of text the layer draws over the frame it presents: the settings
//! menu (`larp_hle::settings`) in the middle, the performance panel
//! ([`perf`]) in the top left corner, and the pipelines' progress
//! (`crate::pipeline`) in the middle of the top, each shown and hidden on
//! its own.
//! Drawn on the host side, at the output size, after the title's frame is
//! copied into the swap chain's buffer.
//!
//! A panel is opaque. It is drawn into pixels on the processor once per
//! change of its content, into an upload buffer of its own, and each
//! present while it shows copies that buffer into the back buffer
//! (`CopyTextureRegion`), on either path a picture reaches the swap chain
//! by (`Host::present`, and frame generation's own presents). With none
//! shown, the present reads one flag and nothing else is done; nothing runs
//! on the recording threads.

mod font;
pub mod perf;
mod painted;
pub mod panels;

use std::sync::{Arc, Mutex};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// The colour of a span of text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tone {
    Heading,
    Text,
    Dim,
    /// A value as it stands.
    Value,
    /// A value fixed elsewhere (by the environment).
    Fixed,
    /// "Takes effect at once".
    Now,
    /// "Takes effect at the next start".
    Later,
    /// A colour of its own (the performance panel's memory pools).
    Rgb([u8; 3]),
}

/// What a row is, which sets its height and its background.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Band {
    Plain,
    /// The panel's title row.
    Title,
    /// The row the cursor is on.
    Selected,
    /// A thin row with a line across.
    Rule,
    /// A bar graph across the row, oldest bar first, the newest against
    /// the right margin: each bar's height (255 the row's) and colour.
    /// Its spans are not drawn.
    Bars(Vec<(u8, Tone)>),
    /// A row of two lines' height whose first span is drawn at twice the
    /// size (each of its characters takes two columns); the other spans
    /// stand on its baseline.
    Head,
    /// A thin bar across the row, `thick` pixels high before scaling, a
    /// pixel below the row's top: a dim track, the parts laid on it from
    /// the left (each's length in 65,535ths of the track, and its colour),
    /// and a light mark across the row's height at `mark` (the same
    /// scale). The row is three pixels higher than the bar. Its spans are
    /// not drawn.
    Meter { parts: Vec<(u16, [u8; 3])>, mark: Option<u16>, thick: u8 },
}

/// Text at a column of the panel's grid.
#[derive(Debug, Clone, PartialEq)]
pub struct Span {
    pub column: u16,
    pub text: String,
    pub tone: Tone,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Row {
    pub band: Band,
    pub spans: Vec<Span>,
}

/// A panel: rows of spans on a grid `columns` characters wide (what is
/// past the edge is cut).
#[derive(Debug, Clone, PartialEq)]
pub struct Panel {
    pub columns: u16,
    pub rows: Vec<Row>,
}

/// The columns kept clear between a row's left text and a value held
/// against its right edge, by [`Panel::fit`].
const FIT_GAP: u16 = 2;

impl Panel {
    /// Widens the panel to what its rows need, at least `least` columns, and
    /// moves every span held against the right edge (its last column the
    /// edge's) out with it. A row needs a span that ends past the edge, and
    /// a value at the edge [`FIT_GAP`] columns clear of the text before it.
    /// The panels lay their values against a width their English labels fit
    /// in; translated labels run longer ("não nomeada por nenhum pool" is 27
    /// columns of a 30-column panel), and a fixed width drew them under their
    /// values. A head row's first span takes two columns a character.
    pub fn fit(mut self, least: u16) -> Self {
        let edge = self.columns;
        let width = |row: &Row, i: usize| {
            let big = if row.band == Band::Head && i == 0 { 2 } else { 1 };
            larp_core::i18n::display_width(&row.spans[i].text) as u16 * big
        };
        let mut wanted = edge.max(least);
        for row in &self.rows {
            if matches!(row.band, Band::Bars(_) | Band::Meter { .. } | Band::Rule) {
                continue;
            }
            let mut spans: Vec<(u16, u16)> =
                (0..row.spans.len()).map(|i| (row.spans[i].column, row.spans[i].column + width(row, i))).collect();
            spans.sort_unstable();
            let mut reach = 0u16;
            for (start, end) in spans {
                if end == edge && start > 0 && reach > 0 {
                    // Moved out by what it lacks, it ends that far past the edge.
                    wanted = wanted.max(edge + (reach + FIT_GAP).saturating_sub(start));
                } else {
                    wanted = wanted.max(end);
                }
                reach = reach.max(end);
            }
        }
        let moved = wanted - edge;
        if moved > 0 {
            for row in &mut self.rows {
                for i in 0..row.spans.len() {
                    if row.spans[i].column + width(row, i) == edge && row.spans[i].column > 0 {
                        row.spans[i].column += moved;
                    }
                }
            }
        }
        self.columns = wanted;
        self
    }
}

/// A place a panel is drawn at, each with a panel of its own: the middle
/// of the output (the menu's, [`show`]), its top left corner
/// ([`show_in_corner`]) and the middle of its top ([`show_at_top`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Place {
    Middle = 0,
    Corner = 1,
    Top = 2,
}

const PLACES: [Place; 3] = [Place::Middle, Place::Corner, Place::Top];

/// A place's panel: its active visibility epoch (`0` when hidden) and the
/// panel with its number (one more at each show, over all places).
struct Slot {
    epoch: AtomicU64,
    panel: Mutex<Option<Shown>>,
}

impl Slot {
    const fn empty() -> Self {
        Self { epoch: AtomicU64::new(0), panel: Mutex::new(None) }
    }
}

#[derive(Clone)]
struct Shown {
    number: u64,
    /// First panel after a hide. Reopening must not reuse a previous session.
    epoch: u64,
    content: Arc<Content>,
}

/// Paints a picture for an output `width` x `height`: its size and its
/// pixels (RGBA in display values, rows top to bottom; the alpha is how
/// solid each pixel is over the frame), or none if it does not fit.
pub type Painter = std::sync::Arc<dyn Fn(u32, u32) -> Option<(u32, u32, Vec<[u8; 4]>)> + Send + Sync>;

/// What a place shows: a panel of text, or a picture painted by its owner.
enum Content {
    Panel(Panel),
    Painted(Painter),
    Small(painted::Small),
}

static SLOTS: [Slot; 3] = [const { Slot::empty() }; 3];
/// Whether any panel shows: the one thing the present reads while none does.
static SHOWN: AtomicBool = AtomicBool::new(false);
/// Held while a place's flag and [`SHOWN`] change together, so that one
/// place hiding does not clear [`SHOWN`] while the other is being shown.
static CHANGING: Mutex<()> = Mutex::new(());
static NUMBER: AtomicU64 = AtomicU64::new(0);

fn put(place: Place, panel: Panel) {
    put_content(place, Content::Panel(panel));
}

fn put_content(place: Place, panel: Content) {
    let slot = &SLOTS[place as usize];
    let content = Arc::new(panel);
    // Writers take CHANGING before the slot. Readers only snapshot the slot.
    let changing = CHANGING.lock().unwrap_or_else(|e| e.into_inner());
    let mut current = slot.panel.lock().unwrap_or_else(|e| e.into_inner());
    let number = NUMBER.fetch_add(1, Ordering::Relaxed) + 1;
    let epoch = current.as_ref().map_or(number, |old| old.epoch);
    let old = current.replace(Shown { number, epoch, content });
    drop(current);
    // Release pairs with the Acquire loads in record, record_one_with, take_away, and shown.
    slot.epoch.store(epoch, Ordering::Release);
    SHOWN.store(true, Ordering::Release);
    drop(changing);
    drop(old);
}

fn take_away(place: Place) {
    let changing = CHANGING.lock().unwrap_or_else(|e| e.into_inner());
    let slot = &SLOTS[place as usize];
    // Clear live epoch first so a contending presenter never falls back to a
    // previous upload during hide; Release pairs with Acquire loads in record,
    // record_one_with, and shown.
    slot.epoch.store(0, Ordering::Release);
    let old = slot.panel.lock().unwrap_or_else(|e| e.into_inner()).take();
    SHOWN.store(SLOTS.iter().any(|s| s.epoch.load(Ordering::Acquire) != 0), Ordering::Release);
    drop(changing);
    drop(old);
}

/// Shows `panel` in the middle from the next present on, in place of the
/// one shown there.
pub fn show(panel: Panel) {
    put(Place::Middle, panel);
}

/// Shows in the middle, from the next present on, the picture `painter`
/// paints for the output (called again on each show and output change).
pub fn show_painted(painter: Painter) {
    put_content(Place::Middle, Content::Painted(painter));
}

/// Shows no panel in the middle from the next present on.
pub fn hide() {
    take_away(Place::Middle);
}

/// Schedules the corner panel for the next present with a completed picture.
pub(crate) fn show_in_corner(panel: Panel) {
    put(Place::Corner, panel);
}

/// Shows no panel in the corner from the next present on.
pub(crate) fn hide_corner() {
    take_away(Place::Corner);
}

/// Schedules the top panel for the next present with a completed picture.
pub(crate) fn show_at_top(panel: Panel) {
    put(Place::Top, panel);
}

/// Shows no panel at the top from the next present on.
pub(crate) fn hide_top() {
    take_away(Place::Top);
}

/// Whether a panel is to be drawn.
pub(crate) fn shown() -> bool {
    SHOWN.load(Ordering::Acquire)
}

/// A cell of the grid before scaling: the smoothed glyph (10 x 18) and a
/// pixel of space on either side and below it.
const CELL_W: u32 = 12;
const GLYPH_H: u32 = 18;
/// Rows' heights before scaling, and the panel's margin.
const ROW_H: u32 = 26;
const TITLE_H: u32 = 34;
const RULE_H: u32 = 12;
const MARGIN: u32 = 20;

/// How a panel is drawn: the scale of its pixels, and its spacing before
/// scaling.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Look {
    /// Pixels of the picture for one before scaling; need not be whole.
    scale: f32,
    /// Around the rows, and between the panel's sides and its text.
    margin: u32,
    /// A plain row's height.
    row: u32,
    /// A line around the panel.
    border: bool,
}

impl Look {
    /// The settings menu's, at a whole scale.
    fn menu(scale: u32) -> Look {
        Look { scale: scale as f32, margin: MARGIN, row: ROW_H, border: true }
    }

    /// The corner panel's: closer set, with no line around it.
    fn corner(scale: f32) -> Look {
        Look { scale, margin: 12, row: 22, border: false }
    }

    /// A length before scaling, in the picture's pixels.
    fn px(&self, v: u32) -> u32 {
        (v as f32 * self.scale).round() as u32
    }
}

const BACKGROUND: [u8; 3] = [16, 18, 24];
const BORDER: [u8; 3] = [58, 74, 102];
const TITLE_BAND: [u8; 3] = [26, 32, 46];
const SELECTED_BAND: [u8; 3] = [36, 54, 86];
const RULE: [u8; 3] = [46, 54, 70];
const MARK: [u8; 3] = [238, 241, 246];

fn tone(tone: Tone) -> [u8; 3] {
    match tone {
        Tone::Heading => [238, 241, 246],
        Tone::Text => [214, 220, 230],
        Tone::Dim => [128, 138, 152],
        Tone::Value => [146, 210, 255],
        Tone::Fixed => [228, 182, 100],
        Tone::Now => [132, 204, 148],
        Tone::Later => [212, 170, 112],
        Tone::Rgb(colour) => colour,
    }
}

fn row_height(band: &Band, look: &Look) -> u32 {
    match band {
        Band::Title => TITLE_H,
        Band::Rule => RULE_H,
        Band::Bars(_) | Band::Head => 2 * look.row,
        Band::Meter { thick, .. } => u32::from(*thick) + 3,
        Band::Plain | Band::Selected => look.row,
    }
}

/// Where the first row starts before scaling: a title row against the
/// border, any other a margin below it.
fn top(panel: &Panel, look: &Look) -> u32 {
    if panel.rows.first().is_some_and(|r| r.band == Band::Title) { 1 } else { look.margin }
}

/// The panel's size in pixels before scaling.
fn size(panel: &Panel, look: &Look) -> (u32, u32) {
    let width = 2 * look.margin + u32::from(panel.columns) * CELL_W;
    let height = top(panel, look) + look.margin + panel.rows.iter().map(|r| row_height(&r.band, look)).sum::<u32>();
    (width, height)
}

/// The largest whole scale at which the menu's panel fits the output, from
/// one for each 1080 rows of it; 0 if it does not fit at 1.
fn scale(panel: &Panel, width: u32, height: u32) -> u32 {
    let (w, h) = size(panel, &Look::menu(1));
    let mut s = (height / 1080).max(1);
    while s > 0 && (w * s > width || h * s > height) {
        s -= 1;
    }
    s
}

/// A panel drawn: `width` x `height` pixels, RGB, rows top to bottom.
pub(crate) struct Picture {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) pixels: Vec<[u8; 3]>,
    /// A painted picture's own pixels with their alpha: blended over the
    /// frame where the pass for it can be made (`blend`).
    pub(crate) rgba: Option<Vec<[u8; 4]>>,
}

fn use_system_font(language: &str) -> bool {
    language == "ru"
}

/// Draws `panel` as `look` has it. An edge is its place before scaling
/// times the look's scale, rounded to a pixel. A glyph's pixels are laid
/// over the picture by how much of each of the picture's they cover, so
/// text keeps its shape at a scale that is not whole; at a whole scale
/// every pixel is covered wholly or not at all.
fn raster(panel: &Panel, look: Look, system_font: bool) -> Picture {
    let (w, h) = size(panel, &look);
    let px = |v: u32| look.px(v);
    let (width, height) = (px(w).max(1), px(h).max(1));
    let one = px(1).max(1);
    let mut pixels = vec![BACKGROUND; (width * height) as usize];
    let mut fill = |x0: u32, y0: u32, x1: u32, y1: u32, colour: [u8; 3]| {
        let (x0, x1) = (x0.min(width), x1.min(width));
        for y in y0..y1.min(height) {
            let row = (y * width) as usize;
            if x0 < x1 {
                pixels[row + x0 as usize..row + x1 as usize].fill(colour);
            }
        }
    };
    if look.border {
        fill(0, 0, width, one, BORDER);
        fill(0, height - one, width, height, BORDER);
        fill(0, 0, one, height, BORDER);
        fill(width - one, 0, width, height, BORDER);
    }
    let mut y = top(panel, &look);
    // Text, drawn once the bands are down: column, top before scaling, the
    // glyphs' size (1, or 2 for a head row's first span), text, colour.
    let mut texts: Vec<(u32, u32, u32, &str, [u8; 3])> = Vec::new();
    for row in &panel.rows {
        let rh = row_height(&row.band, &look);
        let (y0, y1) = (px(y), px(y + rh));
        match &row.band {
            Band::Title => fill(one, y0, width - one, y1, TITLE_BAND),
            Band::Selected => fill(px(look.margin / 2), y0, width - px(look.margin / 2), y1, SELECTED_BAND),
            Band::Rule => {
                let line = px(y + rh / 2);
                fill(px(look.margin), line, width - px(look.margin), line + one, RULE);
            }
            Band::Bars(bars) => {
                // A baseline, and the bars standing on it in slots of three
                // (two of bar, one of gap) before scaling.
                let (left, right) = (look.margin, w - look.margin);
                let base = y + rh - 1;
                fill(px(left), px(base), px(right), y1, RULE);
                let shown = bars.len().min(((right - left) / 3) as usize);
                let mut x = right - shown as u32 * 3;
                for &(tall, tone_of) in &bars[bars.len() - shown..] {
                    let bar = (u32::from(tall) * (rh - 2) / 255).max(u32::from(tall > 0));
                    fill(px(x), px(base - bar), px(x + 2), px(base), tone(tone_of));
                    x += 3;
                }
                y += rh;
                continue;
            }
            Band::Meter { parts, mark, thick } => {
                let (left, right) = (px(look.margin), px(w - look.margin));
                let (top, bottom) = (px(y + 1), px(y + 1 + u32::from(*thick)));
                let bottom = bottom.max(top + 1);
                fill(left, top, right, bottom, RULE);
                let along = |at: u64| left + (at * u64::from(right - left) / u64::from(u16::MAX)) as u32;
                let mut at = 0u64;
                for &(len, colour) in parts {
                    let next = (at + u64::from(len)).min(u64::from(u16::MAX));
                    fill(along(at), top, along(next), bottom, colour);
                    at = next;
                }
                if let Some(mark) = mark {
                    let x = along(u64::from(*mark)).min(right - one);
                    fill(x, y0, x + one, y1, MARK);
                }
                y += rh;
                continue;
            }
            Band::Plain | Band::Head => {}
        }
        // Glyphs sit in the middle of their row. In a head row the first
        // span's are twice the size and the others stand on its baseline (a
        // glyph's is 14 of its 18 rows down).
        let head = row.band == Band::Head;
        let first = y + rh.saturating_sub(GLYPH_H * if head { 2 } else { 1 }) / 2;
        for (n, span) in row.spans.iter().enumerate() {
            let (big, at) = match (head, n) {
                (true, 0) => (2, first),
                (true, _) => (1, first + 14),
                (false, _) => (1, first),
            };
            texts.push((u32::from(span.column), at, big, span.text.as_str(), tone(span.tone)));
        }
        y += rh;
    }

    // Both the bitmap and the system font give the fraction of the pixel covered.
    fn ink(pixel: &mut [u8; 3], colour: [u8; 3], cover: f32) {
        if cover == 1.0 {
            *pixel = colour;
        } else if cover > 0.0 {
            *pixel = std::array::from_fn(|n| {
                let under = f32::from(pixel[n]);
                (under + (f32::from(colour[n]) - under) * cover).round() as u8
            });
        }
    }

    let is_zh_tw = larp_core::i18n::language() == "zh-TW";
    let system_font = cfg!(windows) && system_font;
    for (column, top, big, text, colour) in texts {
        let mut col = column;
        for c in text.chars() {
            let cw = larp_core::i18n::char_width(c) as u32 * big;
            if col + cw > u32::from(panel.columns) {
                break;
            }
            if c == ' ' {
                col += cw;
                continue;
            }
            if c.is_ascii() && !system_font {
                let glyph = font::glyph(c);
                let left = look.margin + col * CELL_W + big;
                // The picture's pixels for one of the glyph's.
                let k = look.scale * big as f32;
                let (x0, y0) = (px(left), px(top));
                let x1 = px(left + glyph[0].len() as u32 * big).min(width);
                let y1 = px(top + GLYPH_H * big).min(height);
                // Each row of the glyph covers the same source columns. Compute their
                // bounds once, in strips so even a large heading needs no heap space.
                const STRIP: usize = 16;
                for left in (x0..x1).step_by(STRIP) {
                    let mut columns = [(0.0, 0.0, 0, 0); STRIP];
                    for (x, bounds) in (left..x1).zip(&mut columns) {
                        let (u0, u1) = ((x - x0) as f32 / k, (x + 1 - x0) as f32 / k);
                        *bounds = (u0, u1, u0 as usize, glyph[0].len().min(u1.ceil() as usize));
                    }
                    for y in y0..y1 {
                        let (v0, v1) = ((y - y0) as f32 / k, (y + 1 - y0) as f32 / k);
                        let row = &mut pixels[(y * width + left) as usize..(y * width + x1) as usize];
                        for (pixel, &(u0, u1, from, to)) in row.iter_mut().zip(&columns) {
                            let mut cover = 0.0f32;
                            for gy in (v0 as usize)..glyph.len().min(v1.ceil() as usize) {
                                let tall = v1.min(gy as f32 + 1.0) - v0.max(gy as f32);
                                for gx in from..to {
                                    if glyph[gy][gx] {
                                        cover += tall * (u1.min(gx as f32 + 1.0) - u0.max(gx as f32));
                                    }
                                }
                            }
                            let cover = (cover / ((u1 - u0) * (v1 - v0))).clamp(0.0, 1.0);
                            ink(pixel, colour, cover);
                        }
                    }
                }
            } else {
                let left = look.margin + col * CELL_W;
                let (x0, y0) = (px(left), px(top));
                let cell_w_px = px(cw * CELL_W).max(1);
                let cell_h_px = px(GLYPH_H * big).max(1);
                if let Some(mask) = font::rasterize_unicode(c, cell_w_px, cell_h_px, is_zh_tw) {
                    let x1 = (x0 + cell_w_px).min(width);
                    let y1 = (y0 + cell_h_px).min(height);
                    for y in y0..y1 {
                        let my = (y - y0) as usize;
                        for x in x0..x1 {
                            let mx = (x - x0) as usize;
                            let alpha = mask[my * cell_w_px as usize + mx];
                            if alpha > 0 {
                                ink(&mut pixels[(y * width + x) as usize], colour, f32::from(alpha) / 255.0);
                            }
                        }
                    }
                }
            }
            col += cw;
        }
    }
    Picture {
        width,
        height,
        pixels,
        rgba: None,
    }
}

/// How a back buffer's texel is laid out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Texel {
    Rgba8,
    Bgra8,
    Rgb10a2,
    /// Four half floats; the colours are made linear.
    Rgba16f,
}

impl Texel {
    pub(crate) fn bytes(self) -> usize {
        if self == Texel::Rgba16f { 8 } else { 4 }
    }
}

/// An f32 in [0, 1] as an IEEE half (normal values and zero only).
fn half(v: f32) -> u16 {
    if v <= 0.0 {
        return 0;
    }
    let bits = v.to_bits();
    let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
    if exp <= 0 {
        return 0;
    }
    ((exp as u16) << 10) | ((bits >> 13) & 0x3FF) as u16
}

/// Writes `picture` into `to`, rows `pitch` bytes apart, as `texel`s.
/// The colours are display values: stored as they are in the eight- and
/// ten-bit formats (which the title's frame fills with display values),
/// made linear for the float one.
///
/// # Safety
/// `to` must be writable for `pitch * picture.height` bytes, and `pitch`
/// at least `picture.width * texel.bytes()`.
pub(crate) unsafe fn encode(picture: &Picture, texel: Texel, to: *mut u8, pitch: usize) {
    // Each input channel is a byte. Convert its 256 possible values only once.
    static LINEAR: std::sync::LazyLock<[u16; 256]> = std::sync::LazyLock::new(|| {
        std::array::from_fn(|i| {
            let c = i as f32 / 255.0;
            half(if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) })
        })
    });
    for y in 0..picture.height as usize {
        let row = &picture.pixels[y * picture.width as usize..(y + 1) * picture.width as usize];
        // SAFETY: inside the caller's rows.
        let out = unsafe { to.add(y * pitch) };
        for (x, &[r, g, b]) in row.iter().enumerate() {
            // SAFETY: as above; `x` is below the width.
            unsafe {
                match texel {
                    Texel::Rgba8 => out
                        .add(4 * x)
                        .cast::<[u8; 4]>()
                        .write_unaligned([r, g, b, 255]),
                    Texel::Bgra8 => out
                        .add(4 * x)
                        .cast::<[u8; 4]>()
                        .write_unaligned([b, g, r, 255]),
                    Texel::Rgb10a2 => {
                        let ten = |v: u8| u32::from(v) * 1023 / 255;
                        let v = ten(r) | ten(g) << 10 | ten(b) << 20 | 3 << 30;
                        out.add(4 * x).cast::<u32>().write_unaligned(v);
                    }
                    Texel::Rgba16f => {
                        let linear = &*LINEAR;
                        let v = [linear[r as usize], linear[g as usize], linear[b as usize], half(1.0)];
                        out.add(8 * x).cast::<[u16; 4]>().write_unaligned(v);
                    }
                }
            }
        }
    }
}

/// `picture` made `fx` as wide and `fy` as high, each pixel the mean of what it covers:
/// the window stretches the swap chain's buffer to another shape (a monitor wider than
/// 16:9), and the title's picture is drawn narrower to make up for it
/// (`planes::aspect_viewport`); so is a panel, or the window would stretch it.
fn squeeze(picture: Picture, fx: f32, fy: f32) -> Picture {
    let (w, h) = (picture.width as usize, picture.height as usize);
    let nw = ((w as f32 * fx).round() as usize).clamp(1, w.max(1));
    let nh = ((h as f32 * fy).round() as usize).clamp(1, h.max(1));
    if nw == w && nh == h {
        return picture;
    }
    /// Flat packed area-filter taps along one axis: `ranges[i] = (start, end)`
    /// into `taps`, avoiding `to` separate `Vec` heap allocations per squeeze.
    fn weights(from: usize, to: usize) -> (Vec<(u32, u32)>, Vec<(u32, f32)>) {
        let step = from as f32 / to as f32;
        let inv_step = 1.0 / step;
        let mut ranges = Vec::with_capacity(to);
        let mut taps = Vec::with_capacity(to * 3);
        for i in 0..to {
            let start = taps.len() as u32;
            let (a, b) = (i as f32 * step, (i + 1) as f32 * step);
            let j0 = a.floor() as usize;
            let j1 = (b.ceil() as usize).min(from);
            for j in j0..j1 {
                let wt = ((j + 1) as f32).min(b) - (j as f32).max(a);
                if wt > 0.0 {
                    taps.push((j as u32, wt * inv_step));
                }
            }
            ranges.push((start, taps.len() as u32));
        }
        (ranges, taps)
    }
    /// Resamples `N`-channel pixels from `w x h` to `nw x nh`, skipping any
    /// identity axis and using row-major sequential accumulation for cache locality.
    fn resample<const N: usize>(from: &[[u8; N]], (w, h): (usize, usize), (nw, nh): (usize, usize)) -> Vec<[u8; N]> {
        if nw == w {
            // Vertical-only resize: row-major sequential accumulation directly from `from`.
            let (yr, yt) = weights(h, nh);
            let mut pixels = vec![[0u8; N]; nw * nh];
            let mut row_acc = vec![[0f32; N]; nw];
            for (y, &(s, e)) in yr.iter().enumerate() {
                row_acc.fill([0f32; N]);
                for &(j, wt) in &yt[s as usize..e as usize] {
                    let src_row = &from[j as usize * nw..(j as usize + 1) * nw];
                    for (acc, p) in row_acc.iter_mut().zip(src_row.iter()) {
                        for n in 0..N {
                            acc[n] += f32::from(p[n]) * wt;
                        }
                    }
                }
                let dst_row = &mut pixels[y * nw..(y + 1) * nw];
                for (dst, acc) in dst_row.iter_mut().zip(row_acc.iter()) {
                    *dst = acc.map(|v| v.round().clamp(0.0, 255.0) as u8);
                }
            }
            return pixels;
        }
        let (xr, xt) = weights(w, nw);
        if nh == h {
            // Horizontal-only resize: write directly to output u8 pixels.
            let mut pixels = vec![[0u8; N]; nw * nh];
            for y in 0..h {
                let src_row = &from[y * w..(y + 1) * w];
                let dst_row = &mut pixels[y * nw..(y + 1) * nw];
                for (dst, &(s, e)) in dst_row.iter_mut().zip(xr.iter()) {
                    let mut sum = [0f32; N];
                    for &(j, wt) in &xt[s as usize..e as usize] {
                        let p = src_row[j as usize];
                        for n in 0..N {
                            sum[n] += f32::from(p[n]) * wt;
                        }
                    }
                    *dst = sum.map(|v| v.round().clamp(0.0, 255.0) as u8);
                }
            }
            return pixels;
        }
        // Both axes resize: horizontal into `across`, then row-major sequential vertical pass.
        let (yr, yt) = weights(h, nh);
        let mut across = vec![[0f32; N]; nw * h];
        for y in 0..h {
            let src_row = &from[y * w..(y + 1) * w];
            let mid_row = &mut across[y * nw..(y + 1) * nw];
            for (mid, &(s, e)) in mid_row.iter_mut().zip(xr.iter()) {
                let mut sum = [0f32; N];
                for &(j, wt) in &xt[s as usize..e as usize] {
                    let p = src_row[j as usize];
                    for n in 0..N {
                        sum[n] += f32::from(p[n]) * wt;
                    }
                }
                *mid = sum;
            }
        }
        let mut pixels = vec![[0u8; N]; nw * nh];
        let mut row_acc = vec![[0f32; N]; nw];
        for (y, &(s, e)) in yr.iter().enumerate() {
            row_acc.fill([0f32; N]);
            for &(j, wt) in &yt[s as usize..e as usize] {
                let mid_row = &across[j as usize * nw..(j as usize + 1) * nw];
                for (acc, p) in row_acc.iter_mut().zip(mid_row.iter()) {
                    for n in 0..N {
                        acc[n] += p[n] * wt;
                    }
                }
            }
            let dst_row = &mut pixels[y * nw..(y + 1) * nw];
            for (dst, acc) in dst_row.iter_mut().zip(row_acc.iter()) {
                *dst = acc.map(|v| v.round().clamp(0.0, 255.0) as u8);
            }
        }
        pixels
    }
    let has_rgb = !picture.pixels.is_empty();
    let rgba = picture.rgba.as_deref().map(|p| resample(p, (w, h), (nw, nh)));
    let pixels = match &rgba {
        Some(rgba) if has_rgb => rgba.iter().map(|&[r, g, b, _]| [r, g, b]).collect(),
        Some(_) => Vec::new(),
        None => resample(&picture.pixels, (w, h), (nw, nh)),
    };
    Picture { width: nw as u32, height: nh as u32, pixels, rgba }
}

/// How much narrower (or lower) a panel is drawn on an output `width` x `height`, so that
/// the window's stretch gives it back its shape, in 4096ths: `(4096, 4096)` when the
/// window has the buffer's shape.
fn squeeze_of(width: u32, height: u32) -> (u32, u32) {
    match crate::planes::aspect_viewport([width, height]) {
        Some(vp) if width > 0 && height > 0 => (
            ((vp.Width / width as f32) * 4096.0).round().clamp(256.0, 4096.0) as u32,
            ((vp.Height / height as f32) * 4096.0).round().clamp(256.0, 4096.0) as u32,
        ),
        _ => (4096, 4096),
    }
}

pub(crate) use copy::record;
pub use copy::{request_stop, shutdown};

/// A painted picture blended over the back buffer by each pixel's alpha:
/// one triangle whose pixel shader reads the picture from an upload
/// buffer (after Darner's see-through pass, host/overlay.rs).
mod blend {
    use std::sync::{Mutex, OnceLock};

    use windows::Win32::Foundation::RECT;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;
    use windows::core::s;

    use crate::host::{Host, transition};

    const SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants=8, b0), SRV(t0)"
cbuffer Set : register(b0) { uint left; uint top; uint pitch; uint linear_light; uint wide; uint high; uint pq; float paper_white; };
ByteAddressBuffer picture : register(t0);
static const float PQ_M1 = 0.1593017578125, PQ_M2 = 78.84375;
static const float PQ_C1 = 0.8359375, PQ_C2 = 18.8515625, PQ_C3 = 18.6875;
static const float3x3 BT709_TO_BT2020 = {
    0.6274039, 0.3292830, 0.0433131,
    0.0690973, 0.9195404, 0.0113623,
    0.0163914, 0.0880133, 0.8955953,
};
[RootSignature(RS)]
float4 corner(uint i : SV_VertexID) : SV_Position {
    return float4(float(i & 1) * 4.0 - 1.0, float(i >> 1) * 4.0 - 1.0, 0.0, 1.0);
}
[RootSignature(RS)]
float4 shade(float4 at : SV_Position) : SV_Target {
    // Kept inside the picture: helper lanes past its edge must not read
    // outside the buffer (a root view has no bounds check).
    uint2 p = uint2(clamp(int2(at.xy) - int2(left, top), int2(0, 0), int2(wide, high) - 1));
    uint word = picture.Load(p.y * pitch + p.x * 4);
    float4 c = float4(word & 255, (word >> 8) & 255, (word >> 16) & 255, word >> 24) / 255.0;
    if (linear_light != 0) {
        float3 lo = c.rgb / 12.92;
        float3 hi = pow((c.rgb + 0.055) / 1.055, 2.4);
        c.rgb = lerp(hi, lo, step(c.rgb, 0.04045));
    }
    if (pq != 0) {
        c.rgb = mul(BT709_TO_BT2020, pow(c.rgb, 2.2)) * (paper_white / 10000.0);
        float3 q = pow(saturate(c.rgb), PQ_M1);
        c.rgb = pow((PQ_C1 + PQ_C2 * q) / (1 + PQ_C3 * q), PQ_M2);
    }
    return c;
}
"#;

    struct Pass {
        root: ID3D12RootSignature,
        vs: Vec<u8>,
        ps: Vec<u8>,
        made: Mutex<Vec<(i32, Option<ID3D12PipelineState>)>>,
    }
    // SAFETY: D3D12 objects are free-threaded.
    unsafe impl Send for Pass {}
    // SAFETY: as above.
    unsafe impl Sync for Pass {}

    fn pass(host: &Host) -> Option<&'static Pass> {
        static PASS: OnceLock<Option<Pass>> = OnceLock::new();
        PASS.get_or_init(|| {
            let made = || -> windows::core::Result<Pass> {
                let vs = crate::host::compile(SOURCE, s!("corner"), s!("vs_5_1"))?;
                let ps = crate::host::compile(SOURCE, s!("shade"), s!("ps_5_1"))?;
                // SAFETY: the root signature is inside the pixel shader.
                let root: ID3D12RootSignature = unsafe { host.device.CreateRootSignature(0, &ps[..])? };
                Ok(Pass { root, vs, ps, made: Mutex::default() })
            };
            made().inspect_err(|e| tracing::warn!(error = %e, "overlay: no blend pass, the menu is drawn solid")).ok()
        })
        .as_ref()
    }

    fn pipeline(host: &Host, pass: &Pass, format: DXGI_FORMAT) -> Option<ID3D12PipelineState> {
        let mut made = pass.made.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, p)) = made.iter().find(|m| m.0 == format.0) {
            return p.clone();
        }
        let code = |bytes: &[u8]| D3D12_SHADER_BYTECODE { pShaderBytecode: bytes.as_ptr().cast(), BytecodeLength: bytes.len() };
        let mut blend = D3D12_BLEND_DESC::default();
        blend.RenderTarget[0] = D3D12_RENDER_TARGET_BLEND_DESC {
            BlendEnable: true.into(),
            SrcBlend: D3D12_BLEND_SRC_ALPHA,
            DestBlend: D3D12_BLEND_INV_SRC_ALPHA,
            BlendOp: D3D12_BLEND_OP_ADD,
            SrcBlendAlpha: D3D12_BLEND_ZERO,
            DestBlendAlpha: D3D12_BLEND_ONE,
            BlendOpAlpha: D3D12_BLEND_OP_ADD,
            RenderTargetWriteMask: 0x7,
            ..Default::default()
        };
        let mut formats = [DXGI_FORMAT(0); 8];
        formats[0] = format;
        // SAFETY: the description points at live data and never releases its pointer.
        let p = unsafe {
            let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&pass.root),
                VS: code(&pass.vs[..]),
                PS: code(&pass.ps[..]),
                BlendState: blend,
                SampleMask: u32::MAX,
                RasterizerState: D3D12_RASTERIZER_DESC {
                    FillMode: D3D12_FILL_MODE_SOLID,
                    CullMode: D3D12_CULL_MODE_NONE,
                    DepthClipEnable: true.into(),
                    ..Default::default()
                },
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                NumRenderTargets: 1,
                RTVFormats: formats,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                ..Default::default()
            };
            host.device.CreateGraphicsPipelineState::<ID3D12PipelineState>(&desc)
        }
        .inspect_err(|e| tracing::warn!(error = %e, format = format.0, "overlay: no blend pipeline for this format"))
        .ok();
        made.push((format.0, p.clone()));
        p
    }

    fn takes(format: DXGI_FORMAT) -> bool {
        [DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_FORMAT_R10G10B10A2_UNORM, DXGI_FORMAT_R16G16B16A16_FLOAT]
            .contains(&format)
    }

    /// Whether a picture can be blended over a back buffer of `format`.
    pub(super) fn ready(host: &Host, format: DXGI_FORMAT) -> bool {
        takes(format) && pass(host).is_some_and(|p| pipeline(host, p, format).is_some())
    }

    /// Records `picture` (RGBA rows `pitch` bytes apart, `size` pixels)
    /// blended over `back` (a copy destination, left so) at `at`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn draw(
        host: &Host,
        list: &ID3D12GraphicsCommandList,
        back: &ID3D12Resource,
        format: DXGI_FORMAT,
        (width, height): (u32, u32),
        picture: &ID3D12Resource,
        pitch: u32,
        at: (u32, u32),
        size: (u32, u32),
    ) -> bool {
        if !takes(format) || at.0 >= width || at.1 >= height {
            return false;
        }
        let Some(pass) = pass(host) else { return false };
        let Some(pipeline) = pipeline(host, pass, format) else { return false };
        let rtv = host.rtv(0, Some(back), None);
        let linear = u32::from(format == DXGI_FORMAT_R16G16B16A16_FLOAT);
        let pq = u32::from(format == DXGI_FORMAT_R10G10B10A2_UNORM && crate::hdr::hdr_active());
        let words = [at.0, at.1, pitch, linear, size.0.max(1), size.1.max(1), pq, crate::hdr::paper_white().to_bits()];
        let rect = RECT {
            left: at.0 as i32,
            top: at.1 as i32,
            right: (at.0 + size.0).min(width) as i32,
            bottom: (at.1 + size.1).min(height) as i32,
        };
        // SAFETY: an open list; live resources; the pass lives as long as the process.
        unsafe {
            list.ResourceBarrier(&[transition(back, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_RENDER_TARGET)]);
            list.SetGraphicsRootSignature(&pass.root);
            list.SetPipelineState(&pipeline);
            list.SetGraphicsRoot32BitConstants(0, words.len() as u32, words.as_ptr().cast(), 0);
            list.SetGraphicsRootShaderResourceView(1, picture.GetGPUVirtualAddress());
            list.OMSetRenderTargets(1, Some(&rtv), false, None);
            list.RSSetViewports(&[D3D12_VIEWPORT {
                TopLeftX: 0.0,
                TopLeftY: 0.0,
                Width: width as f32,
                Height: height as f32,
                MinDepth: 0.0,
                MaxDepth: 1.0,
            }]);
            list.RSSetScissorRects(&[rect]);
            list.IASetPrimitiveTopology(windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY(4));
            list.DrawInstanced(3, 1, 0, 0);
            list.ResourceBarrier(&[transition(back, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_DEST)]);
        }
        true
    }
}

/// The copy of the drawn panel into the back buffer (D3D12).
mod copy {
    use std::sync::{Arc, Mutex, OnceLock, TryLockError, mpsc};

    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;

    use super::{
        Content, Look, PLACES, Panel, Picture, Place, SLOTS, Slot, Texel, encode, raster, scale, size, squeeze,
        squeeze_of, use_system_font,
    };

    // Off-thread panel rasterization and encoding adapted from
    // sousanamain/larp (f1febe15), GPL-3.0-or-later.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Mode {
        Text,
        Solid,
        Blend,
    }

    /// The same key guards the completed CPU bytes and the GPU upload.
    /// Each place has its own cache. Scale and HDR paper white use f32 bits.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct Output {
        width: u32,
        height: u32,
        format: DXGI_FORMAT,
        squeeze: (u32, u32),
        scale: u32,
        hdr: Option<u32>,
        mode: Mode,
        epoch: u64,
        language: &'static str,
    }

    /// Present-target properties known before reading `Slot::panel`.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct Target {
        width: u32,
        height: u32,
        format: DXGI_FORMAT,
        squeeze: (u32, u32),
        hdr: Option<u32>,
        language: &'static str,
    }

    impl Output {
        /// Whether a previously uploaded picture for `self` remains valid and safe
        /// to draw for `target` under `live_epoch` when the presenter encounters
        /// slot or cache contention.
        fn matches_fallback(&self, target: Target, live_epoch: u64) -> bool {
            live_epoch != 0
                && self.epoch == live_epoch
                && self.width == target.width
                && self.height == target.height
                && self.format == target.format
                && self.squeeze == target.squeeze
                && self.hdr == target.hdr
                && self.language == target.language
        }
    }

    #[derive(Clone)]
    struct Job {
        place: Place,
        number: u64,
        content: Arc<Content>,
        output: Output,
    }

    struct Encoded {
        number: u64,
        bytes: Vec<u8>,
        width: u32,
        height: u32,
        pitch: u32,
        inset: u32,
    }

    fn render(job: &Job) -> Option<Encoded> {
        let o = job.output;
        let scale = f32::from_bits(o.scale);
        let painted = |(width, height, pixels): (u32, u32, Vec<[u8; 4]>)| {
            if width == 0 || height == 0 || pixels.len() != width.checked_mul(height)? as usize {
                return None;
            }
            let rgb = if o.mode == Mode::Blend {
                Vec::new()
            } else {
                pixels.iter().map(|&[r, g, b, _]| [r, g, b]).collect()
            };
            Some((Picture { width, height, pixels: rgb, rgba: Some(pixels) }, 0))
        };
        let (picture, inset) = match &*job.content {
            Content::Panel(panel) => {
                draw_place(job.place, panel, (o.width, o.height), scale, use_system_font(o.language))?
            }
            Content::Small(small) => painted(small.paint(o.height, scale))?,
            Content::Painted(paint) => painted(paint(o.width, o.height)?)?,
        };
        let picture = squeeze(picture, o.squeeze.0 as f32 / 4096.0, o.squeeze.1 as f32 / 4096.0);
        let (width, height) = (picture.width, picture.height);
        let (bytes, pitch) = if o.mode == Mode::Blend {
            (picture.rgba?.into_flattened(), width.checked_mul(4)?)
        } else {
            let texel = texel(o.format)?;
            let pitch = width.checked_mul(texel.bytes() as u32)?
                .checked_next_multiple_of(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT)?;
            let mut bytes = vec![0; (pitch as usize).checked_mul(height as usize)?];
            // SAFETY: pitch covers a row of texels and bytes holds all rows.
            unsafe { encode(&picture, texel, bytes.as_mut_ptr(), pitch as usize) };
            (bytes, pitch)
        };
        Some(Encoded { number: job.number, bytes, width, height, pitch, inset })
    }

    /// Only the latest request per place matters. The previous picture may
    /// stay visible across samples, never across output or mode changes.
    const RENDER_RETRY_DELAY: std::time::Duration = std::time::Duration::from_millis(250);

    #[derive(Default)]
    struct Work {
        wanted: Option<(Output, u64)>,
        pending: Option<Job>,
        ready: Option<Arc<Encoded>>,
        retry_after: Option<std::time::Instant>,
    }

    impl Work {
        fn request(&mut self, job: &Job) -> bool {
            self.request_with_now(job, std::time::Instant::now)
        }

        fn request_with_now(
            &mut self,
            job: &Job,
            now: impl FnOnce() -> std::time::Instant,
        ) -> bool {
            if self.wanted == Some((job.output, job.number)) {
                let Some(retry_after) = self.retry_after else {
                    return false;
                };
                if now() < retry_after {
                    return false;
                }
            }
            if self.wanted.is_some_and(|(key, _)| key != job.output) {
                self.ready = None;
            }
            self.wanted = Some((job.output, job.number));
            self.pending = Some(job.clone());
            self.retry_after = None;
            true
        }

        fn keep_newest(&mut self, result: Encoded) {
            if self.ready.as_ref().is_none_or(|ready| ready.number < result.number) {
                self.ready = Some(Arc::new(result));
            }
        }

        fn complete(&mut self, job: &Job, result: Option<Encoded>) {
            self.complete_at(job, result, std::time::Instant::now());
        }

        fn complete_at(&mut self, job: &Job, result: Option<Encoded>, now: std::time::Instant) {
            if self.wanted == Some((job.output, job.number)) {
                if let Some(result) = result {
                    self.keep_newest(result);
                    self.retry_after = None;
                } else {
                    // Keep the last good picture and retry this request later.
                    self.retry_after = Some(now + RENDER_RETRY_DELAY);
                }
            } else if self.wanted.is_some_and(|(key, _)| key == job.output)
                && let Some(result) = result
            {
                // A stale successful raster is still a usable interim picture.
                self.keep_newest(result);
            }
        }
    }

    #[derive(Default)]
    struct State {
        places: [Work; PLACES.len()],
    }

    struct Signal {
        stopping: OnceLock<()>,
        wake: mpsc::SyncSender<()>,
    }

    impl Signal {
        fn wake(&self) {
            // A full channel already has a wake queued. The mailbox holds
            // the jobs, so one wake suffices even for several changes.
            let _ = self.wake.try_send(());
        }

        fn stop(&self) {
            let _ = self.stopping.set(());
            self.wake();
        }
    }

    struct Worker {
        state: Arc<Mutex<State>>,
        signal: Arc<Signal>,
        finished: mpsc::Receiver<()>,
    }

    impl Worker {
        fn new(draw: impl Fn(&Job) -> Option<Encoded> + Send + 'static) -> std::io::Result<Self> {
            let (wake, idle) = mpsc::sync_channel(1);
            let signal = Arc::new(Signal { stopping: OnceLock::new(), wake });
            let state = Arc::new(Mutex::new(State::default()));
            let queue = state.clone();
            let control = signal.clone();
            let (done, finished) = mpsc::channel();
            // Keep the OS default (normal) priority. No device, command list
            // or mapped pointer crosses the thread boundary. The thread owns
            // its mailbox and draw closure even if shutdown stops waiting.
            std::thread::Builder::new().name("larp-overlay".into()).spawn(move || {
                let mut next = 0;
                loop {
                    let mut state = queue.lock().unwrap_or_else(|e| e.into_inner());
                    if control.stopping.get().is_some() {
                        break;
                    }
                    // Rotate so a busy progress panel cannot starve F9 or vice versa.
                    let job = (0..PLACES.len()).find_map(|_| {
                        next = (next + 1) % PLACES.len();
                        state.places[next].pending.take()
                    });
                    drop(state);
                    let Some(job) = job else {
                        if idle.recv().is_err() {
                            break;
                        }
                        continue;
                    };
                    let result = draw(&job);
                    let mut state = queue.lock().unwrap_or_else(|e| e.into_inner());
                    state.places[job.place as usize].complete(&job, result);
                }
                drop(draw);
                drop(queue);
                let _ = done.send(());
            })?;
            Ok(Self { state, signal, finished })
        }

        fn poll(&self, job: &Job) -> Option<Arc<Encoded>> {
            let mut state = self.state.try_lock().ok()?;
            if self.signal.stopping.get().is_some() {
                return None;
            }
            let work = &mut state.places[job.place as usize];
            let changed = work.request(job);
            let result = work.ready.clone();
            drop(state);
            if changed {
                self.signal.wake();
            }
            result
        }
    }

    impl Drop for Worker {
        fn drop(&mut self) {
            self.signal.stop();
        }
    }

    struct Panels {
        // Published only after spawn. A shutdown racing startup can close
        // registration with None without waiting for the presenter.
        signal: OnceLock<Option<Arc<Signal>>>,
        worker: Mutex<Option<Worker>>,
    }

    impl Panels {
        const fn new() -> Self {
            Self { signal: OnceLock::new(), worker: Mutex::new(None) }
        }

        fn latest(&self, job: &Job) -> Option<Arc<Encoded>> {
            // Lock order: service then mailbox. Present never waits for either.
            let mut worker = self.worker.try_lock().ok()?;
            if worker.is_none() && self.signal.get().is_none() {
                match Worker::new(render) {
                    Ok(started) => {
                        // If shutdown won, dropping the unpublished worker
                        // signals it before it can receive any jobs.
                        self.signal.set(Some(started.signal.clone())).ok()?;
                        *worker = Some(started);
                    }
                    Err(error) => {
                        self.request_stop();
                        tracing::warn!(%error, "overlay: cannot start worker, corner and top panels disabled (said once)");
                    }
                }
            }
            worker.as_ref()?.poll(job)
        }

        fn request_stop(&self) {
            if let Some(signal) = self.signal.get_or_init(|| None) {
                signal.stop();
            }
        }

        fn shutdown(&self) -> Result<(), mpsc::RecvTimeoutError> {
            self.shutdown_within(STOP_TIMEOUT)
        }

        fn shutdown_within(&self, timeout: std::time::Duration) -> Result<(), mpsc::RecvTimeoutError> {
            self.request_stop();
            // The stop signal also reaches a worker still in use by a
            // presenter. Never wait for either lock or hold one while waiting.
            let worker = self.worker.try_lock().ok().and_then(|mut slot| slot.take());
            if let Some(worker) = worker {
                worker.finished.recv_timeout(timeout)?;
            }
            Ok(())
        }
    }

    static PANELS: Panels = Panels::new();
    const STOP_TIMEOUT: std::time::Duration = std::time::Duration::from_millis(250);

    fn latest(job: &Job) -> Option<Arc<Encoded>> {
        PANELS.latest(job)
    }

    /// Stops accepting requests and wakes the worker without waiting for it.
    /// Crash reporting must be able to proceed even if GDI never returns.
    pub fn request_stop() {
        PANELS.request_stop();
    }

    /// Gives the worker a bounded grace period on orderly process exit.
    /// Hiding F9 only idles it: a toggle can run on the presenting thread.
    pub fn shutdown() {
        if let Err(mpsc::RecvTimeoutError::Timeout) = PANELS.shutdown() {
            tracing::warn!(
                timeout_ms = STOP_TIMEOUT.as_millis(),
                "overlay: worker still drawing at exit, continuing shutdown (said once)"
            );
        }
    }

    #[cfg(test)]
    mod ahead_tests {
        use super::super::Shown;
        use super::*;
        use std::time::{Duration, Instant};

        const LIMIT: Duration = Duration::from_secs(10);

        fn job() -> Job {
            Job {
                place: Place::Corner,
                number: 1,
                content: Arc::new(Content::Panel(Panel { columns: 8, rows: vec![] })),
                output: Output {
                    width: 1920,
                    height: 1080,
                    format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    squeeze: (4096, 4096),
                    scale: 1.0f32.to_bits(),
                    hdr: None,
                    mode: Mode::Text,
                    epoch: 1,
                    language: "en",
                },
            }
        }

        fn encoded(number: u64, byte: u8) -> Encoded {
            Encoded {
                number,
                bytes: vec![byte],
                width: 1,
                height: 1,
                pitch: 4,
                inset: 0,
            }
        }

        #[test]
        fn failed_raster_keeps_last_good_picture_and_retries_with_backoff() {
            let now = Instant::now();
            let mut work = Work::default();
            let mut job = job();
            assert!(work.request_with_now(&job, || now));
            work.pending.take();
            work.complete_at(&job, Some(encoded(1, 1)), now);
            let last_good = work.ready.clone().unwrap();

            job.number = 2;
            assert!(work.request_with_now(&job, || now));
            work.pending.take();
            work.complete_at(&job, None, now);
            assert!(Arc::ptr_eq(work.ready.as_ref().unwrap(), &last_good));
            assert_eq!(work.retry_after, Some(now + RENDER_RETRY_DELAY));
            assert!(!work.request_with_now(&job, || now + Duration::from_millis(249)));

            assert!(work.request_with_now(&job, || now + RENDER_RETRY_DELAY));
            assert_eq!(work.pending.as_ref().unwrap().number, 2);

            let mut newer = job.clone();
            newer.number = 3;
            assert!(work.request_with_now(&newer, || now + RENDER_RETRY_DELAY));
            work.complete_at(&job, None, now + RENDER_RETRY_DELAY);
            assert!(work.retry_after.is_none());
            assert_eq!(work.pending.as_ref().unwrap().number, 3);
        }

        #[test]
        fn stale_success_does_not_replace_newer_ready_picture() {
            let now = Instant::now();
            let mut work = Work::default();
            let first = job();
            assert!(work.request_with_now(&first, || now));
            work.pending.take();
            work.complete_at(&first, Some(encoded(1, 1)), now);

            let mut newer = first.clone();
            newer.number = 2;
            assert!(work.request_with_now(&newer, || now));
            work.pending.take();
            work.complete_at(&newer, Some(encoded(2, 2)), now);

            work.complete_at(&first, Some(encoded(1, 3)), now);
            let ready = work.ready.as_ref().unwrap();
            assert_eq!(ready.number, 2);
            assert_eq!(ready.bytes, vec![2]);
        }

        // A presenter may skip a busy mailbox. Retry like successive frames
        // until this specific request has been accepted.
        fn submit(worker: &Worker, job: &Job) {
            let start = Instant::now();
            loop {
                worker.poll(job);
                let state = worker.state.lock().unwrap();
                if state.places[job.place as usize].wanted == Some((job.output, job.number)) {
                    return;
                }
                assert!(start.elapsed() < LIMIT, "request was never accepted");
            }
        }

        fn wait_for(worker: &Worker, job: &Job) -> Arc<Encoded> {
            let start = Instant::now();
            loop {
                if let Some(done) = worker.poll(job) {
                    assert_eq!(done.number, job.number);
                    return done;
                }
                assert!(start.elapsed() < LIMIT, "no completed panel for {:?}", job.output);
                std::thread::yield_now();
            }
        }

        #[test]
        fn every_output_change_invalidates_both_caches_and_schedules_the_same_panel_again() {
            let base = job();
            let key = base.output;
            for output in [
                Output { width: 1280, ..key },
                Output { height: 720, ..key },
                Output { format: DXGI_FORMAT_B8G8R8A8_UNORM, ..key },
                Output { scale: 0.75f32.to_bits(), ..key },
                Output { squeeze: (3072, 4096), ..key },
                Output { squeeze: (4096, 3072), ..key },
                Output { hdr: Some(150.0f32.to_bits()), ..key },
                Output { mode: Mode::Blend, ..key },
                Output { epoch: 2, ..key },
                Output { language: "ru", ..key },
            ] {
                let mut slot = Work::default();
                let mut drawn: Drawn = Drawn::new(key);
                drawn.number = base.number;
                assert!(slot.request(&base));
                slot.pending.take();
                slot.complete(&base, render(&base));
                assert!(!slot.request(&base));
                assert!(slot.ready.is_some());
                drawn.for_output(key);
                assert_eq!(drawn.number, base.number);
                let changed = Job { output, ..base.clone() };
                drawn.for_output(output);
                assert_eq!(drawn.number, 0, "{output:?}");
                assert!(slot.request(&changed), "{output:?}");
                slot.complete(&base, render(&base));
                assert!(slot.ready.is_none(), "late completion for {output:?}");
                assert_eq!(slot.pending.as_ref().unwrap().output, output);
            }
        }

        #[test]
        fn present_reuses_only_matching_bytes_while_raster_is_blocked_then_wakes_for_resize() {
            let (started, calls) = mpsc::channel();
            let (resume, gate) = mpsc::channel();
            let worker = Worker::new(move |job| {
                started.send((job.number, job.output.width, std::thread::current().id())).unwrap();
                if job.number == 2 && job.output.width == 1920 {
                    gate.recv_timeout(LIMIT).expect("present must not wait for raster");
                }
                render(job)
            }).unwrap();
            let mut j = job();
            let first = wait_for(&worker, &j);
            let (n, width, thread) = calls.recv_timeout(LIMIT).unwrap();
            assert_eq!((n, width), (1, 1920));
            assert_ne!(thread, std::thread::current().id());
            assert_eq!(&first.bytes[..4], &[16, 18, 24, 255]);
            assert_eq!(first.pitch % 256, 0);
            assert_eq!(first.bytes.len(), first.pitch as usize * first.height as usize);
            j.number = 2;
            submit(&worker, &j);
            assert_eq!(calls.recv_timeout(LIMIT).unwrap(), (2, 1920, thread));
            assert!(Arc::ptr_eq(&worker.poll(&j).unwrap(), &first));
            j.output.width = 1280;
            assert!(worker.poll(&j).is_none());
            resume.send(()).unwrap();
            assert_eq!(calls.recv_timeout(LIMIT).unwrap(), (2, 1280, thread));
            let resized = wait_for(&worker, &j);
            assert!(!Arc::ptr_eq(&resized, &first));
            let _guard = worker.state.lock().unwrap();
            assert!(worker.poll(&j).is_none(), "busy mailbox must be skipped");
        }

        fn running(worker: Worker) -> Panels {
            Panels {
                signal: OnceLock::from(Some(worker.signal.clone())),
                worker: Mutex::new(Some(worker)),
            }
        }

        #[test]
        fn shutdown_returns_before_a_blocked_draw_is_released() {
            for crash in [true, false] {
                let (started, calls) = mpsc::channel();
                let (resume, gate) = mpsc::channel();
                let (returned, result) = mpsc::channel();
                let worker = Worker::new(move |job| {
                    started.send(job.number).unwrap();
                    let _ = gate.recv();
                    None
                }).unwrap();
                let mut j = job();
                submit(&worker, &j);
                assert_eq!(calls.recv_timeout(LIMIT), Ok(1));
                j.number = 2;
                submit(&worker, &j);
                let state = worker.state.clone();
                let signal = worker.signal.clone();
                let panels = Arc::new(running(worker));
                let exit = panels.clone();
                // A crash can interrupt a presenter holding either lock.
                let service = crash.then(|| panels.worker.lock().unwrap());
                let mailbox = state.lock().unwrap();
                std::thread::spawn(move || {
                    let status = if crash {
                        exit.request_stop();
                        Ok(())
                    } else {
                        exit.shutdown()
                    };
                    let _ = returned.send(status);
                });
                // The watchdog only keeps a regression from hanging the suite.
                // Neither path can rely on the draw returning before it does.
                let status = result.recv_timeout(LIMIT);
                drop(mailbox);
                drop(service);
                resume.send(()).unwrap();
                let expected = if crash { Ok(()) } else { Err(mpsc::RecvTimeoutError::Timeout) };
                assert_eq!(status, Ok(expected), "shutdown waited for the blocked draw");
                assert!(signal.stopping.get().is_some());
                assert!(panels.latest(&j).is_none());
                // Dropping the draw closure disconnects the channel. The
                // queued second draw must never start after a late return.
                assert_eq!(calls.recv_timeout(LIMIT), Err(mpsc::RecvTimeoutError::Disconnected));
            }
        }

        #[test]
        fn stop_before_first_present_prevents_worker_startup() {
            let stopped = Panels::new();
            stopped.request_stop();
            let active = Panels::new();
            let j = job();
            stopped.latest(&j);
            active.latest(&j);
            assert!(stopped.worker.lock().unwrap().is_none());
            assert!(active.worker.lock().unwrap().is_some());
            assert_eq!(active.shutdown_within(LIMIT), Ok(()));
            assert!(active.worker.lock().unwrap().is_none());
            assert!(active.latest(&j).is_none());
        }

        #[test]
        fn orderly_shutdown_releases_an_idle_worker_and_cannot_restart_it() {
            let (owned, released) = mpsc::channel::<()>();
            let worker = Worker::new(move |job| {
                let _keep_alive = &owned;
                render(job)
            }).unwrap();
            wait_for(&worker, &job());
            let panels = running(worker);
            assert_eq!(panels.shutdown_within(LIMIT), Ok(()));
            assert_eq!(released.try_recv(), Err(mpsc::TryRecvError::Disconnected));
            assert!(panels.latest(&job()).is_none());
            assert!(panels.worker.lock().unwrap().is_none());
            assert_eq!(panels.shutdown_within(LIMIT), Ok(()));
        }

        #[test]
        fn idle_worker_wakes_on_format_change_without_another_sample() {
            let worker = Worker::new(render).unwrap();
            let mut j = job();
            let first = wait_for(&worker, &j);
            j.output.format = DXGI_FORMAT_B8G8R8A8_UNORM;
            let next = wait_for(&worker, &j);
            assert_eq!(first.number, next.number);
            assert_eq!(&first.bytes[..4], &[16, 18, 24, 255]);
            assert_eq!(&next.bytes[..4], &[24, 18, 16, 255]);
        }

        #[test]
        fn blended_and_solid_pictures_use_distinct_upload_layouts() {
            let mut j = job();
            j.content = Arc::new(Content::Painted(Arc::new(|_, _| Some((1, 1, vec![[5, 6, 7, 42]])))));
            j.output.mode = Mode::Blend;
            let blended = render(&j).unwrap();
            assert_eq!(blended.bytes, [5, 6, 7, 42]);
            assert_eq!(blended.pitch, 4);
            j.output.mode = Mode::Solid;
            let solid = render(&j).unwrap();
            assert_eq!(&solid.bytes[..4], &[5, 6, 7, 255]);
            assert_eq!(solid.pitch, 256);
        }

        fn target() -> Target {
            Target {
                width: 1920,
                height: 1080,
                format: DXGI_FORMAT_R8G8B8A8_UNORM,
                squeeze: (4096, 4096),
                hdr: None,
                language: "en",
            }
        }

        fn footprint(number: u64) -> D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                Offset: number,
                Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                    Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    Width: 8,
                    Height: 8,
                    Depth: 1,
                    RowPitch: 256,
                },
            }
        }

        fn install_upload(d: &mut Drawn<u64>, slot: Arc<u64>, number: u64) {
            d.buffer = Some((slot, footprint(number)));
            d.number = number;
        }

        fn set_slot(slot: &Slot, number: u64, epoch: u64) {
            *slot.panel.lock().unwrap() = Some(Shown {
                number,
                epoch,
                content: Arc::new(Content::Panel(Panel { columns: 8, rows: vec![] })),
            });
            slot.epoch.store(epoch, std::sync::atomic::Ordering::Release);
        }

        fn record_test(
            cache: &Mutex<Cache<u64>>,
            slot: &Slot,
            place: Place,
            target: Target,
            prepare: impl FnOnce(&mut Drawn<u64>, &Job) -> Option<()>,
        ) -> Option<u64> {
            record_one_with(
                cache,
                slot,
                place,
                target,
                |_| (Mode::Text, 1.0),
                prepare,
                |snap| Some(*snap.slot),
            )
        }

        #[test]
        fn slot_contention_keeps_drawing_previous_upload_while_visible_and_hides_on_epoch_change() {
            use std::sync::atomic::Ordering;

            let slot = Slot::empty();
            let cache = Mutex::new(Cache::Available(None));
            let tgt = target();

            set_slot(&slot, 1, 1);
            let first = record_test(&cache, &slot, Place::Corner, tgt, |d, j| {
                install_upload(d, Arc::new(101), j.number);
                Some(())
            });
            assert_eq!(first, Some(101));

            // Entry contention while visible in the same epoch keeps drawing the prior upload.
            let guard = slot.panel.lock().unwrap();
            assert_eq!(
                record_test(&cache, &slot, Place::Corner, tgt, |_, _| {
                    panic!("contended slot must not invoke prepare")
                }),
                Some(101)
            );
            for changed in [
                Target { width: 1280, ..tgt },
                Target { format: DXGI_FORMAT_B8G8R8A8_UNORM, ..tgt },
                Target { hdr: Some(150.0f32.to_bits()), ..tgt },
                Target { language: "ru", ..tgt },
            ] {
                assert_eq!(
                    record_test(&cache, &slot, Place::Corner, changed, |_, _| {
                        panic!("target mismatch under contention must not invoke prepare")
                    }),
                    None,
                    "contended target mismatch must hide stale upload: {changed:?}"
                );
            }
            slot.epoch.store(0, Ordering::Release);
            assert_eq!(
                record_test(&cache, &slot, Place::Corner, tgt, |_, _| {
                    panic!("hidden contended slot must not invoke prepare")
                }),
                None
            );
            slot.epoch.store(2, Ordering::Release);
            assert_eq!(
                record_test(&cache, &slot, Place::Corner, tgt, |_, _| {
                    panic!("epoch-changed contended slot must not invoke prepare")
                }),
                None
            );
            slot.epoch.store(1, Ordering::Release);
            drop(guard);

            // Contention during the post-prepare visibility check draws when epoch still
            // matches and drops when the slot was hidden or reopened mid-prepare.
            for (number, upload, epoch_after, expected) in [
                (2, 102, 1, Some(102)),
                (3, 103, 0, None),
                (4, 104, 2, None),
            ] {
                set_slot(&slot, number, 1);
                let (lock_tx, lock_rx) = mpsc::channel();
                let (locked_tx, locked_rx) = mpsc::channel();
                let (release_tx, release_rx) = mpsc::channel();
                let slot_ref = &slot;
                let got = std::thread::scope(|s| {
                    s.spawn(move || {
                        if lock_rx.recv_timeout(LIMIT).is_err() {
                            return;
                        }
                        let _guard = slot_ref.panel.lock().unwrap();
                        let _ = locked_tx.send(());
                        let _ = release_rx.recv_timeout(LIMIT);
                    });
                    let got = record_test(&cache, &slot, Place::Middle, tgt, |d, j| {
                        install_upload(d, Arc::new(upload), j.number);
                        lock_tx.send(()).unwrap();
                        locked_rx.recv_timeout(LIMIT).unwrap();
                        slot.epoch.store(epoch_after, Ordering::Release);
                        Some(())
                    });
                    let _ = release_tx.send(());
                    got
                });
                assert_eq!(got, expected, "post-prepare contention for epoch {epoch_after}");
            }

            // Explicitly cleared slot never falls back to the cached upload.
            slot.epoch.store(0, Ordering::Release);
            *slot.panel.lock().unwrap() = None;
            assert_eq!(
                record_test(&cache, &slot, Place::Corner, tgt, |_, _| {
                    panic!("empty slot must not invoke prepare")
                }),
                None
            );
        }

        #[test]
        fn busy_cache_keeps_drawing_previous_upload_for_concurrent_presenter() {
            use std::sync::atomic::Ordering;

            let slot = Slot::empty();
            let cache = Mutex::new(Cache::Available(None));
            let tgt = target();

            // Cold first-frame Busy with no prior upload returns None cleanly.
            set_slot(&slot, 1, 1);
            let slot_1 = Arc::new(10u64);
            let first = record_test(&cache, &slot, Place::Middle, tgt, |d, j| {
                assert_eq!(
                    record_test(&cache, &slot, Place::Middle, tgt, |_, _| {
                        panic!("concurrent Busy presenter must not invoke prepare")
                    }),
                    None
                );
                install_upload(d, Arc::clone(&slot_1), j.number);
                Some(())
            });
            assert_eq!(first, Some(10));

            // Subsequent update keeps drawing `slot_1` on concurrent Busy presenter
            // and pins `slot_1` (`strong_count > 1`) until Restore drops.
            set_slot(&slot, 2, 1);
            let second = record_test(&cache, &slot, Place::Middle, tgt, |d, j| {
                assert!(Arc::strong_count(&slot_1) > 1, "Cache::Busy must pin previous upload slot");
                assert_eq!(
                    record_test(&cache, &slot, Place::Middle, tgt, |_, _| {
                        panic!("concurrent Busy presenter must not invoke prepare")
                    }),
                    Some(10)
                );
                assert_eq!(
                    record_test(&cache, &slot, Place::Middle, Target { width: 1280, ..tgt }, |_, _| {
                        panic!("mismatched Busy target must not invoke prepare")
                    }),
                    None
                );
                assert_eq!(
                    record_test(
                        &cache,
                        &slot,
                        Place::Middle,
                        Target { format: DXGI_FORMAT_B8G8R8A8_UNORM, ..tgt },
                        |_, _| panic!("mismatched Busy format must not invoke prepare"),
                    ),
                    None
                );
                slot.epoch.store(0, Ordering::Release);
                assert_eq!(
                    record_test(&cache, &slot, Place::Middle, tgt, |_, _| {
                        panic!("hidden Busy slot must not invoke prepare")
                    }),
                    None
                );
                slot.epoch.store(2, Ordering::Release);
                assert_eq!(
                    record_test(&cache, &slot, Place::Middle, tgt, |_, _| {
                        panic!("reopened Busy slot must not invoke prepare")
                    }),
                    None
                );
                slot.epoch.store(1, Ordering::Release);
                install_upload(d, Arc::new(20), j.number);
                Some(())
            });
            assert_eq!(second, Some(20));
            assert_eq!(Arc::strong_count(&slot_1), 1, "Busy snapshot must release once Restore drops");
            assert_eq!(
                record_test(&cache, &slot, Place::Middle, tgt, |_, _| {
                    panic!("steady frame must reuse upload 20")
                }),
                Some(20)
            );
        }
    }

    /// A reusable upload buffer with its persistent CPU mapping.
    /// Safe to overwrite only when `Arc::strong_count == 1` (no in-flight
    /// command list on either the main queue or the frame-gen queue, and no
    /// concurrent `Cache::Busy` snapshot holds it).
    struct UploadSlot {
        resource: ID3D12Resource,
        data: *mut u8,
        capacity: u64,
    }
    // SAFETY: D3D12 resources and persistent upload mappings are free-threaded;
    // only the presenter owning the pool writes, when `strong_count == 1`.
    unsafe impl Send for UploadSlot {}
    unsafe impl Sync for UploadSlot {}

    /// Token returned to callers (`host.rs`, `dlssfg.rs`) so their retire
    /// queues keep the upload buffer alive until the GPU finishes reading it.
    #[allow(dead_code)]
    pub(crate) struct Held(Arc<UploadSlot>);

    /// Immutable upload state needed by [`record_drawn`] / [`blended`].
    /// Kept in [`Cache::Busy`] while one presenter owns [`Drawn`] so a concurrent
    /// presenter can still draw the previous upload and pin its slot (`strong_count > 1`).
    struct Snapshot<S = UploadSlot> {
        output: Output,
        slot: Arc<S>,
        footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
        inset: u32,
        blend: bool,
    }

    impl<S> Clone for Snapshot<S> {
        fn clone(&self) -> Self {
            Self {
                output: self.output,
                slot: Arc::clone(&self.slot),
                footprint: self.footprint,
                inset: self.inset,
                blend: self.blend,
            }
        }
    }

    /// A place's drawn panel: an upload buffer laid out as a texture of the
    /// back buffer's format, for one output, and the number of the panel in
    /// it. Idle buffers are recycled once all command lists referencing them
    /// have retired (`Arc::strong_count == 1`), avoiding per-refresh kernel
    /// resource creation on the Present thread.
    struct Drawn<S = UploadSlot> {
        output: Output,
        buffer: Option<(Arc<S>, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)>,
        pool: Vec<Arc<S>>,
        number: u64,
        /// How far the picture stands in from the output's edges (the
        /// corner's panel).
        inset: u32,
        /// The buffer holds RGBA blended over the frame, not a texture copied.
        blend: bool,
    }

    /// Pops an idle pooled slot (`Arc::strong_count == 1`) whose capacity fits
    /// `[need, max(2 * need, 64 KiB)]`, evicting idle entries outside that
    /// range so a resize cannot wedge a full pool, while leaving in-flight
    /// entries (`strong_count > 1`) intact until their GPU retirement
    /// completes. Returns `None` when a fresh upload buffer must be allocated.
    pub(super) fn pop_reusable_slot<T>(
        pool: &mut Vec<Arc<T>>,
        need: u64,
        capacity_of: impl Fn(&T) -> u64,
    ) -> Option<Arc<T>> {
        let max_fit = need.saturating_mul(2).max(64 * 1024);
        let mut picked: Option<Arc<T>> = None;
        let mut i = 0;
        while i < pool.len() {
            if Arc::strong_count(&pool[i]) == 1 {
                let cap = capacity_of(&pool[i]);
                if cap > max_fit || cap < need {
                    pool.swap_remove(i);
                    continue;
                }
                if picked.is_none() {
                    picked = Some(pool.swap_remove(i));
                    continue;
                }
            }
            i += 1;
        }
        picked
    }

    impl<S> Drawn<S> {
        fn new(output: Output) -> Self {
            Self { output, buffer: None, pool: Vec::new(), number: 0, inset: 0, blend: false }
        }

        fn for_output(&mut self, output: Output) {
            if self.output != output {
                *self = Self::new(output);
            }
        }

        fn snapshot(&self) -> Option<Snapshot<S>> {
            let (slot, footprint) = self.buffer.as_ref()?;
            Some(Snapshot {
                output: self.output,
                slot: Arc::clone(slot),
                footprint: *footprint,
                inset: self.inset,
                blend: self.blend,
            })
        }
    }

    impl Drawn<UploadSlot> {
        fn upload(&mut self, host: &crate::host::Host, panel: &Encoded) -> Option<()> {
            let slot = self.take_slot(host, panel.bytes.len() as u64)?;
            // SAFETY: take_slot returns an exclusive mapping large enough for
            // all rows. The worker's immutable Vec is a separate allocation.
            unsafe { std::ptr::copy_nonoverlapping(panel.bytes.as_ptr(), slot.data, panel.bytes.len()) };
            self.blend = self.output.mode == Mode::Blend;
            let footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                Offset: 0,
                Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                    Format: if self.blend { DXGI_FORMAT_R8G8B8A8_UNORM } else { self.output.format },
                    Width: panel.width,
                    Height: panel.height,
                    Depth: 1,
                    RowPitch: panel.pitch,
                },
            };
            self.buffer = Some((slot, footprint));
            self.number = panel.number;
            self.inset = panel.inset;
            Some(())
        }

        /// Acquires an upload slot of at least `need` bytes, reusing an idle
        /// pooled slot when available instead of calling `CreateCommittedResource`.
        fn take_slot(&mut self, host: &crate::host::Host, need: u64) -> Option<Arc<UploadSlot>> {
            if let Some((old, _)) = self.buffer.take() {
                self.pool.push(old);
            }
            let reused = pop_reusable_slot(&mut self.pool, need, |s| s.capacity);
            if self.pool.len() > 4 {
                self.pool.truncate(4);
            }
            if let Some(slot) = reused {
                return Some(slot);
            }
            let (resource, data) = host.upload_buffer(crate::hostmem::Pool::Upload, need)?;
            Some(Arc::new(UploadSlot { resource, data, capacity: need }))
        }
    }

    /// Between the corner's panel and the output's edges, before scaling.
    const CORNER_INSET: u32 = 16;

    /// The scale the corner's panel is drawn at: the monitor's scale for
    /// text (its DPI over 96) times how much the picture is stretched into
    /// the window, so that the panel is as large on the screen as the
    /// system's setting asks of text. At 96 DPI it is 3/4: the font's lines
    /// are 18 pixels, a little above the system's own text. In eighths, so
    /// that the panel's edges fall the same from one drawing to the next.
    fn corner_scale(back_height: u32) -> f32 {
        const AT_96_DPI: f32 = 0.75;
        let (dpi, client_height) = crate::host::shown_dpi().unwrap_or((96, back_height));
        let stretch = if client_height > 0 { back_height as f32 / client_height as f32 } else { 1.0 };
        ((dpi as f32 / 96.0 * AT_96_DPI * stretch * 8.0).round() / 8.0).clamp(0.5, 4.0)
    }

    // One presenter owns the upload pool at a time. Neither presenter holds
    // a lock across D3D12 calls or waits for the other to return the pool.
    // While busy, a snapshot of the previous upload lets a concurrent
    // presenter keep drawing it and pins the slot (`strong_count > 1`).
    enum Cache<S = UploadSlot> {
        Available(Option<Drawn<S>>),
        Busy(Option<Snapshot<S>>),
    }
    static DRAWN: [Mutex<Cache>; PLACES.len()] = [const { Mutex::new(Cache::Available(None)) }; PLACES.len()];

    fn texel(format: DXGI_FORMAT) -> Option<Texel> {
        Some(match format {
            DXGI_FORMAT_R8G8B8A8_UNORM => Texel::Rgba8,
            DXGI_FORMAT_B8G8R8A8_UNORM => Texel::Bgra8,
            DXGI_FORMAT_R10G10B10A2_UNORM => Texel::Rgb10a2,
            DXGI_FORMAT_R16G16B16A16_FLOAT => Texel::Rgba16f,
            _ => return None,
        })
    }

    /// Records into `list` the copies of the panels shown into `back` (in
    /// the copy-destination state, `width` x `height` of `format`), drawing
    /// a panel first if it changed. Returns the buffers copied from, which
    /// the caller keeps until the list has run; `None` if nothing was
    /// recorded.
    pub(crate) fn record(
        host: &crate::host::Host,
        list: &ID3D12GraphicsCommandList,
        back: &ID3D12Resource,
        format: DXGI_FORMAT,
        width: u32,
        height: u32,
    ) -> Option<Vec<Held>> {
        texel(format)?;
        let buffers: Vec<Held> = PLACES
            .iter()
            .filter(|&&place| SLOTS[place as usize].epoch.load(std::sync::atomic::Ordering::Acquire) != 0)
            .filter_map(|&place| record_one(host, list, back, format, width, height, place))
            .collect();
        (!buffers.is_empty()).then_some(buffers)
    }

    pub(super) fn draw_place(
        place: Place,
        panel: &Panel,
        output: (u32, u32),
        corner: f32,
        system_font: bool,
    ) -> Option<(Picture, u32)> {
        let (width, height) = output;
        match place {
            Place::Middle => {
                let s = scale(panel, width, height);
                (s > 0).then_some(())?;
                Some((raster(panel, Look::menu(s), system_font), 0))
            }
            Place::Corner | Place::Top => {
                let look = Look::corner(corner);
                let (w, h) = size(panel, &look);
                (look.px(w + 2 * CORNER_INSET) <= width && look.px(h + 2 * CORNER_INSET) <= height).then_some(())?;
                Some((raster(panel, look, system_font), look.px(CORNER_INSET)))
            }
        }
    }

    enum Checkout<S> {
        Owned(Option<Drawn<S>>),
        Busy(Option<Snapshot<S>>),
    }

    struct Restore<'a, S> {
        cache: &'a Mutex<Cache<S>>,
        drawn: Option<Drawn<S>>,
    }

    impl<S> Drop for Restore<'_, S> {
        fn drop(&mut self) {
            let previous = {
                let mut guard = self.cache.lock().unwrap_or_else(|e| e.into_inner());
                std::mem::replace(&mut *guard, Cache::Available(self.drawn.take()))
            };
            // Drop any replaced `Cache::Busy` snapshot (and COM ref) outside the lock.
            drop(previous);
        }
    }

    fn record_one_with<S, H>(
        cache: &Mutex<Cache<S>>,
        slot: &Slot,
        place: Place,
        target: Target,
        style_for: impl FnOnce(&Content) -> (Mode, f32),
        prepare: impl FnOnce(&mut Drawn<S>, &Job) -> Option<()>,
        emit: impl FnOnce(Snapshot<S>) -> Option<H>,
    ) -> Option<H> {
        let checkout = {
            let mut guard = match cache.try_lock() {
                Ok(guard) => guard,
                Err(TryLockError::Poisoned(poisoned)) => poisoned.into_inner(),
                Err(TryLockError::WouldBlock) => return None,
            };
            match &mut *guard {
                Cache::Available(drawn) => {
                    let snapshot = drawn.as_ref().and_then(Drawn::snapshot);
                    let owned = drawn.take();
                    *guard = Cache::Busy(snapshot);
                    Checkout::Owned(owned)
                }
                Cache::Busy(snapshot) => Checkout::Busy(snapshot.clone()),
            }
        };
        match checkout {
            Checkout::Busy(snapshot) => {
                let snapshot = snapshot?;
                let live_epoch = slot.epoch.load(std::sync::atomic::Ordering::Acquire);
                if !snapshot.output.matches_fallback(target, live_epoch) {
                    return None;
                }
                emit(snapshot)
            }
            Checkout::Owned(drawn) => {
                let mut restore = Restore { cache, drawn };
                let shown = match slot.panel.try_lock() {
                    Ok(guard) => Some(guard.clone()?),
                    Err(TryLockError::Poisoned(poisoned)) => Some(poisoned.into_inner().clone()?),
                    Err(TryLockError::WouldBlock) => None,
                };
                let Some(shown) = shown else {
                    let snapshot = restore.drawn.as_ref().and_then(Drawn::snapshot)?;
                    let live_epoch = slot.epoch.load(std::sync::atomic::Ordering::Acquire);
                    if !snapshot.output.matches_fallback(target, live_epoch) {
                        return None;
                    }
                    return emit(snapshot);
                };
                let (mode, scale) = style_for(&shown.content);
                let output = Output {
                    width: target.width,
                    height: target.height,
                    format: target.format,
                    squeeze: target.squeeze,
                    scale: scale.to_bits(),
                    hdr: target.hdr,
                    mode,
                    epoch: shown.epoch,
                    language: target.language,
                };
                let job = Job { place, number: shown.number, content: shown.content, output };
                let d = restore.drawn.get_or_insert_with(|| Drawn::new(output));
                d.for_output(output);
                if d.number != job.number {
                    prepare(d, &job)?;
                }
                // A hide or mode toggle during preparation must not resurrect the previous panel.
                if slot.epoch.load(std::sync::atomic::Ordering::Acquire) != output.epoch {
                    return None;
                }
                let snapshot = d.snapshot()?;
                emit(snapshot)
            }
        }
    }

    /// [`record`] for the panel at `place`.
    fn record_one(
        host: &crate::host::Host,
        list: &ID3D12GraphicsCommandList,
        back: &ID3D12Resource,
        format: DXGI_FORMAT,
        width: u32,
        height: u32,
        place: Place,
    ) -> Option<Held> {
        let target = Target {
            width,
            height,
            format,
            squeeze: squeeze_of(width, height),
            hdr: crate::hdr::hdr_active().then(|| crate::hdr::paper_white().to_bits()),
            language: larp_core::i18n::language(),
        };
        record_one_with(
            &DRAWN[place as usize],
            &SLOTS[place as usize],
            place,
            target,
            |content| {
                let mode = match content {
                    Content::Panel(_) => Mode::Text,
                    _ if super::blend::ready(host, format) => Mode::Blend,
                    _ => Mode::Solid,
                };
                let scale = match content {
                    Content::Small(_) => super::panels::scale(),
                    _ if place == Place::Middle => 1.0,
                    _ => corner_scale(height),
                };
                (mode, scale)
            },
            |d, job| {
                if place == Place::Middle {
                    // The interactive menu must reflect each input immediately.
                    if let Some(done) = render(job) {
                        d.upload(host, &done)?;
                    }
                } else if let Some(done) = latest(job)
                    && done.number > d.number
                {
                    d.upload(host, &done)?;
                }
                Some(())
            },
            |snapshot| record_drawn(host, list, back, snapshot, place),
        )
    }

    fn record_drawn(
        host: &crate::host::Host,
        list: &ID3D12GraphicsCommandList,
        back: &ID3D12Resource,
        snap: Snapshot,
        place: Place,
    ) -> Option<Held> {
        let Output { width, height, .. } = snap.output;
        if snap.blend {
            return blended(host, list, back, snap, place);
        }
        let buffer = &snap.slot.resource;
        let f = snap.footprint.Footprint;
        let inset = snap.inset;
        if f.Width + inset > width || f.Height + inset > height {
            return None;
        }
        let (x, y) = match place {
            Place::Middle => ((width - f.Width) / 2, (height - f.Height) / 2),
            Place::Corner => super::panels::place((f.Width, f.Height), (width, height), inset),
            Place::Top => ((width - f.Width) / 2, inset),
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(buffer) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: snap.footprint },
        };
        let to = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above.
            pResource: unsafe { std::mem::transmute_copy(back) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        // SAFETY: an open list; the back buffer is a copy destination and
        // holds the footprint at (x, y); the caller keeps the buffer until
        // the list has run.
        unsafe { list.CopyTextureRegion(&to, x, y, 0, &from, None) };
        Some(Held(snap.slot))
    }

    /// Blends a painted picture over the middle or the selected corner.
    fn blended(
        host: &crate::host::Host,
        list: &ID3D12GraphicsCommandList,
        back: &ID3D12Resource,
        snap: Snapshot,
        place: Place,
    ) -> Option<Held> {
        let Output { width, height, format, .. } = snap.output;
        let f = snap.footprint.Footprint;
        if f.Width > width || f.Height > height {
            return None;
        }
        let at = match place {
            Place::Corner => super::panels::place((f.Width, f.Height), (width, height), (14 * height).div_ceil(941)),
            _ => ((width - f.Width) / 2, (height - f.Height) / 2),
        };
        super::blend::draw(host, list, back, format, (width, height), &snap.slot.resource, f.RowPitch, at, (f.Width, f.Height))
            .then(|| Held(snap.slot))
    }

}

#[cfg(test)]
mod tests {
    use super::{Band, Panel, Row, Span, Tone};

    fn row(spans: &[(u16, &str)]) -> Row {
        Row {
            band: Band::Plain,
            spans: spans.iter().map(|&(column, text)| Span { column, text: text.into(), tone: Tone::Text }).collect(),
        }
    }

    fn columns(row: &Row) -> Vec<u16> {
        row.spans.iter().map(|s| s.column).collect()
    }

    #[test]
    fn float_overlay_preserves_every_channel_value_and_row_padding() {
        // The original per-channel transfer, evaluated directly for each sample.
        let reference = |v: u8| {
            let c = f32::from(v) / 255.0;
            super::half(if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) })
        };
        let picture = super::Picture {
            width: 128,
            height: 2,
            pixels: (0..=255u8).map(|v| [v, !v, v.rotate_left(3)]).collect(),
            rgba: None,
        };
        let pitch = 128 * 8 + 7;
        let mut actual = vec![0xa5; 1 + pitch * 2];
        let mut expected = actual.clone();
        for (i, &[r, g, b]) in picture.pixels.iter().enumerate() {
            let at = 1 + (i / 128) * pitch + (i % 128) * 8;
            for (k, word) in [reference(r), reference(g), reference(b), 0x3c00].into_iter().enumerate() {
                expected[at + k * 2..at + k * 2 + 2].copy_from_slice(&word.to_le_bytes());
            }
        }
        // SAFETY: the deliberately unaligned destination has two full pitches of writable space.
        unsafe { super::encode(&picture, super::Texel::Rgba16f, actual.as_mut_ptr().add(1), pitch) };
        assert_eq!(actual, expected);
    }

    /// `cargo test --release -p larp-gpu --lib bench_overlay_fp16 -- --ignored --nocapture`
    #[test]
    #[ignore = "benchmark"]
    fn bench_overlay_fp16() {
        use std::hint::black_box;
        let picture = super::Picture {
            width: 288,
            height: 192,
            pixels: (0..288 * 192).map(|i| [i as u8, (i / 5) as u8, (i / 29) as u8]).collect(),
            rgba: None,
        };
        let pitch = picture.width as usize * super::Texel::Rgba16f.bytes();
        let mut output = vec![0; pitch * picture.height as usize];
        let mut encode = || {
            // SAFETY: output holds every row at eight bytes per pixel.
            unsafe { super::encode(black_box(&picture), super::Texel::Rgba16f, output.as_mut_ptr(), pitch) };
            black_box(&output);
        };
        encode();
        let start = std::time::Instant::now();
        for _ in 0..64 {
            encode();
        }
        println!("288 x 192 FP16 overlay in {:?} per encode", start.elapsed() / 64);
    }

    #[test]
    fn a_panel_whose_labels_fit_keeps_its_width() {
        let panel = Panel { columns: 30, rows: vec![row(&[(0, "named by no pool"), (24, "504 MB")])] }.fit(0);
        assert_eq!(panel.columns, 30);
        assert_eq!(columns(&panel.rows[0]), [0, 24]);
    }

    #[test]
    fn a_long_label_widens_the_panel_and_moves_its_value_out() {
        let panel = Panel {
            columns: 30,
            rows: vec![row(&[(0, "não nomeada por nenhum pool"), (24, "504 MB")]), row(&[(0, "RAM"), (24, "6.3 GB")])],
        }
        .fit(0);
        // 27 columns of label, two clear, six of value.
        assert_eq!(panel.columns, 35);
        assert_eq!(columns(&panel.rows[0]), [0, 29]);
        assert_eq!(columns(&panel.rows[1]), [0, 29]);
    }

    #[test]
    fn a_title_past_the_edge_widens_the_panel() {
        let panel = Panel { columns: 40, rows: vec![row(&[(0, "Carregando cache de pipelines"), (27, "46016 / 84251")])] }
            .fit(0);
        assert_eq!(panel.columns, 44);
        assert_eq!(columns(&panel.rows[0]), [0, 31]);
    }

    #[test]
    fn the_width_does_not_fall_under_the_least_asked() {
        let panel = Panel { columns: 30, rows: vec![row(&[(0, "RAM"), (24, "6.3 GB")])] }.fit(33);
        assert_eq!(panel.columns, 33);
        assert_eq!(columns(&panel.rows[0]), [0, 27]);
    }

    #[test]
    fn a_head_rows_large_figure_counts_twice() {
        let head = Row {
            band: Band::Head,
            spans: vec![
                Span { column: 0, text: "144".into(), tone: Tone::Heading },
                Span { column: 7, text: "(288)".into(), tone: Tone::Text },
                Span { column: 13, text: "fps".into(), tone: Tone::Dim },
                Span { column: 23, text: "6.9 ms".into(), tone: Tone::Value },
            ],
        };
        let panel = Panel { columns: 29, rows: vec![head] }.fit(0);
        assert_eq!(panel.columns, 29);
    }

    #[test]
    fn enlarged_bitmap_text_keeps_every_column_of_each_glyph() {
        let panel = Panel { columns: 5, rows: vec![row(&[(0, "W8Q@M")])] };
        let draw = |scale| super::raster(&panel, super::Look::corner(scale), false);
        let small = draw(1.0);
        assert!(small.pixels.iter().any(|&p| p != super::BACKGROUND));
        // At 3x a ten-column glyph crosses a strip boundary and ends partway through the next.
        let large = draw(3.0);
        assert_eq!((large.width, large.height), (3 * small.width, 3 * small.height));
        for (y, line) in large.pixels.chunks_exact(large.width as usize).enumerate() {
            for (x, pixel) in line.iter().enumerate() {
                assert_eq!(*pixel, small.pixels[y / 3 * small.width as usize + x / 3], "at {x}, {y}");
            }
        }
    }

    /// `cargo test --release -p larp-gpu --lib bench_overlay_text -- --ignored --nocapture`
    #[test]
    #[ignore = "benchmark"]
    fn bench_overlay_text() {
        use std::hint::black_box;
        let panel = Panel {
            columns: 24,
            rows: (0..12).map(|_| row(&[(0, "Frame time"), (16, "16.67 ms")])).collect(),
        };
        for scale in [0.75, 1.125, 2.25, 3.0] {
            let draw = || black_box(super::raster(black_box(&panel), super::Look::corner(scale), false));
            drop(draw());
            let start = std::time::Instant::now();
            for _ in 0..24 {
                drop(draw());
            }
            println!("Overlay text at {scale}x in {:?} per panel", start.elapsed() / 24);
        }
    }

    #[test]
    fn squeeze_fast_paths_match_reference_box_filter() {
        let (w, h) = (37u32, 23u32);
        let rgba: Vec<[u8; 4]> = (0..(w * h) as usize)
            .map(|i| [(i * 13 % 256) as u8, (i * 37 % 256) as u8, (i * 71 % 256) as u8, (i * 19 % 256) as u8])
            .collect();
        for (fx, fy) in [(0.75f32, 1.0f32), (1.0, 0.75), (0.73, 0.81), (1.0, 1.0)] {
            let pic = super::Picture { width: w, height: h, pixels: Vec::new(), rgba: Some(rgba.clone()) };
            let out = super::squeeze(pic, fx, fy);
            assert!(out.pixels.is_empty(), "skipped rgb copy must stay empty");
            let nw = ((w as f32 * fx).round() as usize).clamp(1, w as usize);
            let nh = ((h as f32 * fy).round() as usize).clamp(1, h as usize);
            assert_eq!((out.width as usize, out.height as usize), (nw, nh));
            let out_rgba = out.rgba.as_ref().unwrap();
            assert_eq!(out_rgba.len(), nw * nh);
            // Reference 2D box area mean.
            let sx = w as f32 / nw as f32;
            let sy = h as f32 / nh as f32;
            for y in 0..nh {
                let (ya, yb) = (y as f32 * sy, (y + 1) as f32 * sy);
                for x in 0..nw {
                    let (xa, xb) = (x as f32 * sx, (x + 1) as f32 * sx);
                    let mut acc = [0f32; 4];
                    for iy in (ya.floor() as usize)..(yb.ceil() as usize).min(h as usize) {
                        let wy = ((iy + 1) as f32).min(yb) - (iy as f32).max(ya);
                        for ix in (xa.floor() as usize)..(xb.ceil() as usize).min(w as usize) {
                            let wx = ((ix + 1) as f32).min(xb) - (ix as f32).max(xa);
                            let p = rgba[iy * w as usize + ix];
                            for n in 0..4 {
                                acc[n] += f32::from(p[n]) * wx * wy / (sx * sy);
                            }
                        }
                    }
                    let got = out_rgba[y * nw + x];
                    for n in 0..4 {
                        let exp = acc[n].round().clamp(0.0, 255.0) as u8;
                        assert!(got[n].abs_diff(exp) <= 1, "mismatch at ({x},{y}) ch {n}: got {}, exp {exp}", got[n]);
                    }
                }
            }
        }
    }

    #[test]
    fn upload_pool_distinguishes_cold_allocations_from_steady_state_reuse() {
        use std::collections::VecDeque;
        use std::sync::Arc;

        struct MockSlot {
            capacity: u64,
        }

        let need = 512 * 1024u64;
        let mut current: Option<Arc<MockSlot>> = None;
        let mut pool: Vec<Arc<MockSlot>> = Vec::new();
        // Simulate a 2-frame in-flight GPU queue holding `Held(Arc<_>)` tokens
        // (slot retired after 2 subsequent presents, so 3 cold slots cover
        // 2 in-flight frames + 1 newly prepared frame).
        let mut in_flight: VecDeque<Arc<MockSlot>> = VecDeque::new();
        let mut cold_allocs = 0usize;
        let mut steady_allocs = 0usize;

        for refresh in 0..100usize {
            if let Some(old) = current.take()
                && pool.len() < 4
            {
                pool.push(old);
            }
            let slot = match super::copy::pop_reusable_slot(&mut pool, need, |s| s.capacity) {
                Some(reused) => reused,
                None => {
                    if refresh < 3 {
                        cold_allocs += 1;
                    } else {
                        steady_allocs += 1;
                    }
                    Arc::new(MockSlot { capacity: need })
                }
            };
            in_flight.push_back(slot.clone());
            current = Some(slot);
            if in_flight.len() > 2 {
                in_flight.pop_front();
            }
        }
        assert_eq!(cold_allocs, 3, "cold pool needs 3 slots while 2 previous frames remain in flight");
        assert_eq!(steady_allocs, 0, "steady-state refreshes must incur zero new allocations");
    }

    #[test]
    fn upload_pool_evicts_idle_oversized_and_undersized_slots_across_resizes() {
        use std::sync::Arc;
        struct MockSlot {
            capacity: u64,
        }
        let acquire = |pool: &mut Vec<Arc<MockSlot>>, current: &mut Option<Arc<MockSlot>>, need: u64| -> (Arc<MockSlot>, bool) {
            if let Some(old) = current.take() {
                pool.push(old);
            }
            let reused = super::copy::pop_reusable_slot(pool, need, |s| s.capacity);
            if pool.len() > 4 {
                pool.truncate(4);
            }
            match reused {
                Some(slot) => (slot, false),
                None => (Arc::new(MockSlot { capacity: need }), true),
            }
        };

        // Case 1: pool full of 4 idle oversized slots, then `need` shrinks.
        let large = 1024 * 1024u64;
        let small = 16 * 1024u64;
        let mut pool: Vec<Arc<MockSlot>> = (0..4).map(|_| Arc::new(MockSlot { capacity: large })).collect();
        let mut current: Option<Arc<MockSlot>> = Some(Arc::new(MockSlot { capacity: large }));
        let mut first_allocs = 0usize;
        let mut steady_allocs = 0usize;
        for refresh in 0..20usize {
            let (slot, allocated) = acquire(&mut pool, &mut current, small);
            if refresh == 0 {
                first_allocs += usize::from(allocated);
                assert!(pool.is_empty(), "all idle oversized slots must be evicted on shrink");
            } else {
                steady_allocs += usize::from(allocated);
            }
            current = Some(slot);
        }
        assert_eq!(first_allocs, 1, "shrinking below oversized pool allocates one small slot");
        assert_eq!(steady_allocs, 0, "subsequent refreshes reuse the small slot with zero allocations");

        // Case 2: mix of in-flight (strong_count > 1) and idle oversized slots on shrink.
        let in_flight_a = Arc::new(MockSlot { capacity: large });
        let in_flight_b = Arc::new(MockSlot { capacity: large });
        let mut held = vec![in_flight_a.clone(), in_flight_b.clone()];
        let mut pool = vec![
            in_flight_a,
            Arc::new(MockSlot { capacity: large }),
            in_flight_b,
            Arc::new(MockSlot { capacity: large }),
        ];
        let mut current: Option<Arc<MockSlot>> = None;
        let (slot, allocated) = acquire(&mut pool, &mut current, small);
        assert!(allocated);
        assert_eq!(pool.len(), 2, "in-flight oversized entries must remain until GPU retirement");
        assert!(pool.iter().all(|s| Arc::strong_count(s) > 1));
        current = Some(slot);

        // Once the in-flight oversized entries retire, the next refresh evicts them and reuses `small`.
        held.clear();
        let (reused, allocated) = acquire(&mut pool, &mut current, small);
        assert!(!allocated, "idle small slot must be reused");
        assert_eq!(reused.capacity, small);
        assert!(pool.is_empty(), "retired oversized slots must be evicted once strong_count == 1");

        // Case 3: pool full of 4 idle undersized slots, then `need` grows.
        let mut pool: Vec<Arc<MockSlot>> = (0..4).map(|_| Arc::new(MockSlot { capacity: small })).collect();
        let mut current: Option<Arc<MockSlot>> = Some(Arc::new(MockSlot { capacity: small }));
        let (slot, allocated) = acquire(&mut pool, &mut current, large);
        assert!(allocated);
        assert!(pool.is_empty(), "idle undersized slots must be evicted on growth");
        current = Some(slot);
        let (_, allocated_next) = acquire(&mut pool, &mut current, large);
        assert!(!allocated_next, "steady-state refresh after growth must reuse without allocating");
    }

    #[test]
    #[ignore = "microbenchmark: run in --release with -- --ignored --nocapture"]
    fn bench_squeeze_old_vs_new() {
        fn old_squeeze_rgba(from: &[[u8; 4]], (w, h): (usize, usize), (nw, nh): (usize, usize)) -> Vec<[u8; 4]> {
            fn weights(from: usize, to: usize) -> Vec<Vec<(usize, f32)>> {
                let step = from as f32 / to as f32;
                (0..to)
                    .map(|i| {
                        let (a, b) = (i as f32 * step, (i + 1) as f32 * step);
                        (a.floor() as usize..(b.ceil() as usize).min(from))
                            .filter_map(|j| {
                                let w = ((j + 1) as f32).min(b) - (j as f32).max(a);
                                (w > 0.0).then_some((j, w / step))
                            })
                            .collect()
                    })
                    .collect()
            }
            let (xs, ys) = (weights(w, nw), weights(h, nh));
            let mut across = vec![[0f32; 4]; nw * h];
            for y in 0..h {
                for (x, taps) in xs.iter().enumerate() {
                    let mut sum = [0f32; 4];
                    for &(j, wt) in taps {
                        let p = from[y * w + j];
                        for n in 0..4 {
                            sum[n] += f32::from(p[n]) * wt;
                        }
                    }
                    across[y * nw + x] = sum;
                }
            }
            let mut pixels = vec![[0u8; 4]; nw * nh];
            for (y, taps) in ys.iter().enumerate() {
                for x in 0..nw {
                    let mut sum = [0f32; 4];
                    for &(j, wt) in taps {
                        let p = across[j * nw + x];
                        for n in 0..4 {
                            sum[n] += p[n] * wt;
                        }
                    }
                    pixels[y * nw + x] = sum.map(|v| v.round().clamp(0.0, 255.0) as u8);
                }
            }
            pixels
        }

        let (w, h) = (640u32, 480u32);
        let rgba: Vec<[u8; 4]> = (0..(w * h) as usize)
            .map(|i| [(i * 13 % 256) as u8, (i * 37 % 256) as u8, (i * 71 % 256) as u8, (i * 19 % 256) as u8])
            .collect();
        let iters = 200usize;
        for (label, fx, fy) in [
            ("2D 640x480 -> 480x360", 0.75f32, 0.75f32),
            ("X-only 640x480 -> 480x480", 0.75f32, 1.0f32),
            ("Y-only 640x480 -> 640x360", 1.0f32, 0.75f32),
        ] {
            let nw = ((w as f32 * fx).round() as usize).clamp(1, w as usize);
            let nh = ((h as f32 * fy).round() as usize).clamp(1, h as usize);
            let old_inputs: Vec<Vec<[u8; 4]>> = (0..iters).map(|_| rgba.clone()).collect();
            let t0 = std::time::Instant::now();
            for buf in old_inputs {
                let out = old_squeeze_rgba(std::hint::black_box(&buf), (w as usize, h as usize), (nw, nh));
                std::hint::black_box(out[0]);
            }
            let old_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

            let new_inputs: Vec<super::Picture> = (0..iters)
                .map(|_| super::Picture { width: w, height: h, pixels: Vec::new(), rgba: Some(rgba.clone()) })
                .collect();
            let t1 = std::time::Instant::now();
            for pic in new_inputs {
                let out = super::squeeze(std::hint::black_box(pic), fx, fy);
                std::hint::black_box(out.rgba.as_ref().unwrap()[0]);
            }
            let new_us = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;
            eprintln!("{label}: old={old_us:7.1} us, new={new_us:7.1} us ({:.2}x)", old_us / new_us);
        }
    }

    #[test]
    fn russian_system_font_applies_to_all_places() {
        assert!(super::use_system_font("ru"));
        for tag in ["en", "de", "uk", "zh-CN"] {
            assert!(!super::use_system_font(tag), "unexpected system_font for {tag}");
        }

        let panel = Panel {
            columns: 36,
            rows: vec![
                row(&[(0, "FPS 144"), (14, "6.9 ms")]),
                row(&[(0, "Память"), (14, "6.3 GB")]),
            ],
        };
        let mut corner_pic = None;
        let mut top_pic = None;
        for place in [super::Place::Middle, super::Place::Corner, super::Place::Top] {
            let (ru_pic, ru_inset) = super::copy::draw_place(place, &panel, (1920, 1080), 0.75, true).expect("fits");
            let (bitmap_pic, bitmap_inset) = super::copy::draw_place(place, &panel, (1920, 1080), 0.75, false).expect("fits");
            assert_eq!(ru_inset, bitmap_inset);
            assert!(ru_pic.pixels.iter().any(|&p| p != super::BACKGROUND), "{place:?} drew nothing");
            if cfg!(windows) {
                assert_ne!(
                    ru_pic.pixels, bitmap_pic.pixels,
                    "{place:?} must switch ASCII cells to the system font when enabled"
                );
            } else {
                assert_eq!(ru_pic.pixels, bitmap_pic.pixels);
            }
            if place == super::Place::Corner {
                corner_pic = Some(ru_pic.pixels);
            } else if place == super::Place::Top {
                top_pic = Some(ru_pic.pixels);
            }
        }
        assert_eq!(corner_pic, top_pic, "Corner and Top should share identical raster styling");

        let ascii_only = Panel { columns: 16, rows: vec![row(&[(0, "VRAM 144 FPS")])] };
        let ru_ascii = super::raster(&ascii_only, super::Look::corner(0.75), true);
        let bmp_ascii = super::raster(&ascii_only, super::Look::corner(0.75), false);
        assert!(bmp_ascii.pixels.iter().any(|&p| p != super::BACKGROUND));
        if cfg!(windows) {
            assert_ne!(ru_ascii.pixels, bmp_ascii.pixels);
        }
    }
}
