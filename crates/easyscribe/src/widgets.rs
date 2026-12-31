//! The shared controls: buttons, switches, cards, rows, icons.

use rune::{Color, Cursor, El, LoopSpec, Shape, col, el, row, text};

use crate::theme::{Theme, metric, type_};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ButtonKind {
    /// A small bordered button inside the page.
    Plain,
    /// A bordered button in the bottom bar.
    Big,
    /// The one filled button of a screen, in the bottom bar.
    Primary,
    /// The same, for recording.
    PrimaryRecord,
}

impl ButtonKind {
    fn big(self) -> bool {
        self != Self::Plain
    }
}

pub fn button<S: 'static>(
    t: &Theme,
    label: impl Into<String>,
    kind: ButtonKind,
    enabled: bool,
    on_press: impl Fn(&mut S) + 'static,
) -> El {
    button_with(t, None, label, kind, enabled, on_press)
}

/// A button with an icon before its label.
pub fn button_with<S: 'static>(
    t: &Theme,
    icon: Option<Icon>,
    label: impl Into<String>,
    kind: ButtonKind,
    enabled: bool,
    on_press: impl Fn(&mut S) + 'static,
) -> El {
    let label = label.into();
    let (fill, hover, ink, border) = match kind {
        ButtonKind::Primary => (t.teal, t.teal_hover, Color::WHITE, None),
        ButtonKind::PrimaryRecord => (t.coral, t.coral_hover, Color::WHITE, None),
        _ => (t.surface, t.surface_alt, t.ink, Some(t.border_strong)),
    };
    let ink = if enabled { ink } else { t.faint };
    let mut b = row()
        .role("button")
        .label(label.clone())
        .shrink_by(0.0)
        .h(if kind.big() { 46.0 } else { 36.0 })
        .px(if kind.big() { 24.0 } else { 16.0 })
        .gap(8.0)
        .center()
        .justify_center()
        .radius(metric::RADIUS_MD)
        .fill(if enabled || border.is_some() {
            fill
        } else {
            t.secondary
        })
        .disabled(!enabled)
        .focusable(enabled);
    if let Some(border) = border {
        b = b.border(1.0, if enabled { border } else { t.border });
    } else {
        b = b.min_w(180.0);
    }
    if enabled {
        b = b
            .hover(hover)
            .press(Color::BLACK.alpha(0.05))
            .cursor(Cursor::Pointer)
            .focus_ring(
                2.0,
                2.0,
                if kind == ButtonKind::PrimaryRecord {
                    t.coral
                } else {
                    t.teal
                },
            )
            .on_press(on_press);
    }
    if let Some(icon) = icon {
        b = b.child(icon.draw(18.0, ink));
    }
    let font = match kind {
        ButtonKind::Plain => type_::BODY,
        ButtonKind::Big => type_::BIG,
        _ => type_::BIG_STRONG,
    };
    b.child(text(label).font(font).color(ink).max_lines(1))
}

/// An underlined text button. `name` is what a screen reader says.
pub fn link<S: 'static>(
    t: &Theme,
    label: &'static str,
    name: impl Into<String>,
    on_press: impl Fn(&mut S) + 'static,
) -> El {
    col()
        .role("button")
        .label(name.into())
        .shrink_by(0.0)
        .px(4.0)
        .py(4.0)
        .radius(metric::RADIUS_SM)
        .focusable(true)
        .hover(t.surface_alt)
        .press(Color::BLACK.alpha(0.05))
        .cursor(Cursor::Pointer)
        .focus_ring(2.0, 0.0, t.teal)
        .on_press(on_press)
        .child(text(label).font(type_::BODY).color(t.teal_ink).max_lines(1))
        .child(el().w_full().h(1.0).fill(t.teal_ink))
}

/// An on/off switch. The whole row it sits in is not pressable: only the switch.
pub fn switch<S: 'static>(
    t: &Theme,
    name: &str,
    on: bool,
    enabled: bool,
    on_toggle: impl Fn(&mut S) + 'static,
) -> El {
    let track = match (on, enabled) {
        (true, true) => t.teal,

        (false, true) => t.muted,
        (_, false) => t.border,
    };
    let mut s = row()
        .role("switch")
        .label(name.to_owned())
        .checked(on)
        .disabled(!enabled)
        .shrink_by(0.0)
        .size(42.0, 24.0)
        .radius(12.0)
        .fill(track)
        .focusable(enabled)
        .child(
            el().size(18.0, 18.0)
                .radius(9.0)
                .fill(Color::WHITE)
                .absolute(if on { 21.0 } else { 3.0 }, 3.0),
        );
    if enabled {
        s = s
            .cursor(Cursor::Pointer)
            .focus_ring(2.0, 2.0, t.teal)
            .on_press(on_toggle);
    }
    s
}

/// A white box with the page's standard border.
pub fn panel(t: &Theme) -> El {
    col()
        .w_full()
        .fill(t.surface)
        .radius(metric::RADIUS_LG)
        .border(1.0, t.border)
}

/// A panel of rows with a thin line between them.
pub fn card(t: &Theme, rows: Vec<El>) -> El {
    let mut body = panel(t).px(18.0).py(4.0).shrink_by(0.0);
    for (i, line) in rows.into_iter().enumerate() {
        if i > 0 {
            body = body.child(divider(t));
        }
        body = body.child(line);
    }
    body
}

pub fn divider(t: &Theme) -> El {
    el().w_full().h(1.0).shrink_by(0.0).fill(t.secondary)
}

/// One line of a card.
pub fn line() -> El {
    row().w_full().min_h(52.0).py(8.0).gap(14.0).center_y()
}

pub fn heading(t: &Theme, value: impl Into<String>) -> El {
    text(value.into()).font(type_::HEADING).color(t.ink).wrap()
}

pub fn body(value: impl Into<String>, color: Color) -> El {
    text(value.into()).font(type_::BODY).color(color)
}

pub fn strong(value: impl Into<String>, color: Color) -> El {
    text(value.into()).font(type_::STRONG).color(color)
}

/// Text that takes the free space of a row and is cut in the middle when too long.
pub fn stretch(value: impl Into<String>, color: Color) -> El {
    body(value, color)
        .grow(1.0)
        .min_w(0.0)
        .max_lines(1)
        .truncate_middle()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Icon {
    Document,
    Microphone,
    List,
    Gear,
    Play,
    Check,
    Chevron,
}

impl Icon {
    /// The icon as line art, drawn on an 18-point grid.
    pub fn draw(self, size: f32, color: Color) -> El {
        let k = size / 18.0;
        let lines: Vec<Vec<[f32; 2]>> = match self {
            Self::Document => vec![vec![
                [10.5, 2.0],
                [4.0, 2.0],
                [4.0, 16.0],
                [14.0, 16.0],
                [14.0, 5.5],
                [10.5, 2.0],
                [10.5, 5.5],
                [14.0, 5.5],
            ]],
            Self::Microphone => vec![
                capsule(9.0, 1.8, 2.6, 9.4),
                arc(9.0, 8.4, 5.2, 0.0, 180.0),
                vec![[9.0, 13.6], [9.0, 16.4]],
                vec![[6.2, 16.4], [11.8, 16.4]],
            ],
            Self::List => [4.0, 9.0, 14.0]
                .into_iter()
                .flat_map(|y| [vec![[1.8, y], [2.6, y]], vec![[5.6, y], [16.2, y]]])
                .collect(),
            Self::Gear => vec![gear(), arc(9.0, 9.0, 2.5, 0.0, 360.0)],
            Self::Play => vec![vec![[5.0, 3.0], [14.5, 9.0], [5.0, 15.0], [5.0, 3.0]]],
            Self::Check => vec![vec![[3.0, 9.5], [7.2, 13.7], [15.2, 4.8]]],
            Self::Chevron => vec![vec![[4.0, 6.5], [9.0, 11.5], [14.0, 6.5]]],
        };
        let width = if self == Self::Check { 2.2 } else { 1.4 };
        let shape = lines.into_iter().fold(Shape::new(), |shape, points| {
            let points: Vec<[f32; 2]> = points.into_iter().map(|[x, y]| [x * k, y * k]).collect();
            shape.stroke(points, width * k, color)
        });
        el().size(size, size).shrink_by(0.0).shape(shape)
    }
}

/// Points along a circle, clockwise from `from` to `to` degrees (0 is right).
fn arc(cx: f32, cy: f32, r: f32, from: f32, to: f32) -> Vec<[f32; 2]> {
    const STEPS: i32 = 20;
    (0..=STEPS)
        .map(|i| {
            let a = (from + (to - from) * i as f32 / STEPS as f32).to_radians();
            [cx + r * a.cos(), cy + r * a.sin()]
        })
        .collect()
}

fn capsule(cx: f32, top: f32, r: f32, height: f32) -> Vec<[f32; 2]> {
    let mut points = arc(cx, top + r, r, 180.0, 360.0);
    points.extend(arc(cx, top + height - r, r, 0.0, 180.0));
    points.push(points[0]);
    points
}

fn gear() -> Vec<[f32; 2]> {
    const TEETH: i32 = 8;
    let mut points: Vec<[f32; 2]> = (0..TEETH)
        .flat_map(|tooth| {
            let middle = tooth as f32 * 360.0 / TEETH as f32;
            [(-14.0, 5.6), (-8.0, 7.6), (8.0, 7.6), (14.0, 5.6)].map(|(turn, r): (f32, f32)| {
                let a = (middle + turn).to_radians();
                [9.0 + r * a.cos(), 9.0 + r * a.sin()]
            })
        })
        .collect();
    points.push(points[0]);
    points
}

/// A progress bar. `None` moves without a number.
pub fn progress_bar(t: &Theme, name: &str, value: Option<f32>, color: Color) -> El {
    let track = row()
        .role("progressbar")
        .label(name.to_owned())
        .w_full()
        .h(12.0)
        .shrink_by(0.0)
        .radius(6.0)
        .fill(t.border)
        .clip_rounded(6.0);
    let fill = el().h_full().radius(6.0).fill(color);
    match value.map(|v| v.clamp(0.0, 1.0)) {
        Some(v) if v > 0.0 => track
            .range_value(f64::from(v), 0.0, 1.0)
            .child(fill.w_frac(v)),
        Some(v) => track.range_value(f64::from(v), 0.0, 1.0),
        // The offsets are in widths of the moving part: from just before the
        // track to just after it.
        None => track.child(fill.w_frac(0.25).looping(LoopSpec::slide(
            1.4,
            [-1.0, 0.0],
            [4.0, 0.0],
        ))),
    }
}

pub fn message_banner(t: &Theme, value: &str, error: bool) -> El {
    col()
        .w_full()
        .shrink_by(0.0)
        .radius(metric::RADIUS_MD)
        .fill(if error { t.crimson_soft } else { t.surface_alt })
        .px(14.0)
        .py(10.0)
        .child(body(value, if error { t.crimson } else { t.ink }).wrap())
}

pub fn logo(size: f32) -> El {
    let scale = size / 40.0;
    let bar_w = 3.6 * scale;
    let gap = 2.8 * scale;
    let left = (size - (bar_w * 5.0 + gap * 4.0)) / 2.0;
    let heights = [8.8, 18.4, 24.8, 15.2, 7.2];
    let mut tile = el()
        .key("logo")
        .size(size, size)
        .radius(size * 0.28)
        .fill(crate::theme::hx("#0B7A75"))
        .clip_rounded(size * 0.28);
    for (i, height) in heights.iter().enumerate() {
        let x = left + i as f32 * (bar_w + gap);
        let y = (size - height * scale) / 2.0;
        tile = tile.child(
            el().w(bar_w)
                .h(height * scale)
                .radius(bar_w / 2.0)
                .fill(Color::WHITE)
                .absolute(x, y),
        );
    }
    tile
}
