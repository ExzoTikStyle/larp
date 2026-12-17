// Aim and spin handling adapted from jfmmm/larp, GPL-3.0-or-later.
use std::time::{Duration, Instant};

const AIM_MIN: f32 = 0.4;
const AIM_FULL_RATE: f32 = 1500.0;
const AIM_HOLD: Duration = Duration::from_millis(60);
const AIM_SMOOTH: f32 = 0.5;
const TIP_RANGE: f32 = 120.0;
const TIP_EASE: f32 = 0.3;
const TIP_HOLD_MAX_MS: f32 = 1800.0;
const TIP_PRESS_CENTRE: Duration = Duration::from_millis(120);

#[derive(Clone, Copy, Debug, Default)]
pub struct Frame {
    pub dx: i32,
    pub dy: i32,
    pub tip: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Out {
    pub aim_x: f32,
    pub left: Option<[f32; 2]>,
    pub tip_hold: bool,
}

#[derive(Debug, Default)]
pub struct Pool {
    tip: [f32; 2],
    tip_at: [f32; 2],
    tip_was: bool,
    tip_released: Option<Instant>,
    tip_pressed: Option<Instant>,
    aim_rate: f32,
    last_step: Option<Instant>,
    last_moved: Option<Instant>,
}

impl Pool {
    pub const fn new() -> Self {
        Self { tip: [0.0; 2], tip_at: [0.0; 2], tip_was: false, tip_released: None, tip_pressed: None, aim_rate: 0.0, last_step: None, last_moved: None }
    }

    pub fn reset(&mut self) { *self = Self::default(); }

    fn ease_tip(&mut self, step: f32) {
        let d = [self.tip[0] - self.tip_at[0], self.tip[1] - self.tip_at[1]];
        let dist = d[0].hypot(d[1]);
        if dist <= step { self.tip_at = self.tip; }
        else { self.tip_at = [self.tip_at[0] + d[0] / dist * step, self.tip_at[1] + d[1] / dist * step]; }
    }

    fn aim(&mut self, dx: i32, now: Instant) -> f32 {
        let dt = self.last_step.map_or(0.016, |t| now.saturating_duration_since(t).as_secs_f32()).clamp(0.004, 0.1);
        if dx != 0 { self.last_moved = Some(now); }
        let inst = dx as f32 / dt;
        let hist = if inst * self.aim_rate < 0.0 { 0.0 } else { self.aim_rate };
        self.aim_rate = hist + (inst - hist) * AIM_SMOOTH;
        let moving = self.last_moved.is_some_and(|t| now.saturating_duration_since(t) <= AIM_HOLD);
        if !moving || self.aim_rate == 0.0 { self.aim_rate = 0.0; return 0.0; }
        let speed = (self.aim_rate.abs() / AIM_FULL_RATE).min(1.0);
        self.aim_rate.signum() * (AIM_MIN + (1.0 - AIM_MIN) * speed)
    }

    pub fn step(&mut self, f: Frame, now: Instant) -> Out {
        let mut out = Out::default();
        let dt = self.last_step.map_or(0.016, |t| now.saturating_duration_since(t).as_secs_f32()).clamp(0.004, 0.1);
        if f.tip && !self.tip_was {
            (self.tip, self.tip_at, self.tip_released, self.tip_pressed) = ([0.0; 2], [0.0; 2], None, Some(now));
        }
        if f.tip {
            self.tip[0] += f.dx as f32 / TIP_RANGE;
            self.tip[1] += f.dy as f32 / TIP_RANGE;
            let len = self.tip[0].hypot(self.tip[1]);
            if len > 1.0 { self.tip = [self.tip[0] / len, self.tip[1] / len]; }
            self.ease_tip(TIP_EASE * dt);
            self.tip_released = None;
            let settling = self.tip_pressed.is_some_and(|t| now.saturating_duration_since(t) < TIP_PRESS_CENTRE);
            if settling { self.tip_at = [0.0; 2]; }
            out.left = Some(if settling { [0.0; 2] } else { self.tip });
        } else if self.tip_was || self.tip_released.is_some() {
            let since = *self.tip_released.get_or_insert(now);
            self.ease_tip(TIP_EASE * dt);
            if self.tip_at == self.tip || now.saturating_duration_since(since).as_secs_f32() * 1000.0 > TIP_HOLD_MAX_MS {
                self.tip_released = None;
                self.tip_at = self.tip;
            } else {
                out.tip_hold = true;
                out.left = Some(self.tip);
            }
        }
        self.tip_was = f.tip;
        if !f.tip { out.aim_x = self.aim(f.dx, now); }
        self.last_step = Some(now);
        out
    }
}
