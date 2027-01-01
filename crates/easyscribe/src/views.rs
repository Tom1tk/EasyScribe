//! The window: tabs on top, one screen in the middle, the actions at the bottom.
//! A pure function of [`AppState`]. Each screen has one filled button, bottom right.

mod files;
mod log;
mod record;
mod results;

use easyscribe_core::outputs;
use rune::{Color, Cursor, El, ScrollSpec, col, el, row, text};

use crate::app::{AppState, Mode, Phase, PreparingState};
use crate::settings_view::settings_overlay;
use crate::theme::{C, metric, type_};
use crate::widgets::{
    ButtonKind, Icon, body, button, button_with, heading, logo, message_banner, panel, plain,
    progress_bar, strong,
};

pub fn view(s: &AppState) -> El {
    if let Some(preparing) = &s.preparing {
        return preparing_view(preparing);
    }
    let (screen, left, buttons) = match s.phase() {
        Phase::SetUp if s.mode == Mode::Files => files::set_up(s),
        Phase::SetUp => record::set_up(s),
        Phase::Working => results::working(s),
        Phase::Naming => results::naming(s),
        Phase::Recording => record::recording(s),
        Phase::Finished(outcome) => results::finished(s, outcome),
    };
    let window = col()
        .key("window")
        .w_full()
        .h_full()
        .fill(C.bg)
        .child(top_bar(s))
        .child(if s.log_open { log::view(s) } else { screen })
        .child(bottom_bar(left, buttons));
    let mut root = el().key("root").w_full().h_full().child(window);
    if s.mic_menu_open && s.mode == Mode::Record && s.idle() && !s.log_open {
        root = root
            .child(
                el().key("mic-scrim")
                    .pin(Some(0.0), Some(0.0), Some(0.0), Some(0.0))
                    .on_press(|s: &mut AppState| s.mic_menu_open = false),
            )
            .child(record::mic_menu(s));
    }
    root.children(s.settings_open.then(|| settings_overlay(s)))
}

/// The middle of the window, the words at the left of the bottom bar, and the
/// buttons at its right.
type Screen = (El, El, Vec<El>);

/// A screen that scrolls when the window is too short for it.
fn page(key: &'static str, parts: Vec<El>) -> El {
    col()
        .key(key)
        .w_full()
        .grow(1.0)
        .min_h(0.0)
        .scroll(ScrollSpec::default())
        .child(
            col()
                .w_full()
                .padding(metric::GUTTER)
                .gap(16.0)
                .children(parts),
        )
}

/// A screen whose last part takes the free height.
fn full_page(key: &'static str, parts: Vec<El>) -> El {
    col()
        .key(key)
        .w_full()
        .grow(1.0)
        .min_h(0.0)
        .padding(metric::GUTTER)
        .gap(16.0)
        .children(parts)
}

fn top_bar(s: &AppState) -> El {
    let log_label = if s.log_open { "Close log" } else { "Log" };
    let mut log = button_with(Some(Icon::List), log_label, ButtonKind::Plain, true, |s| {
        s.log_open = !s.log_open;
        s.mic_menu_open = false;
    })
    .key("toggle-details");
    if s.log_open {
        log = log.fill(C.teal_soft).border(1.0, C.teal);
    }
    let bar = row()
        .w_full()
        .h(60.0)
        .shrink_by(0.0)
        .px(metric::GUTTER)
        .gap(10.0)
        .center_y()
        .child(
            row()
                .role("tablist")
                .label("What to transcribe")
                .h_full()
                .focus_group()
                .child(tab(s, Mode::Files))
                .child(tab(s, Mode::Record)),
        )
        .child(el().grow(1.0))
        .child(log)
        .child(
            button_with(
                Some(Icon::Gear),
                "Settings",
                ButtonKind::Plain,
                true,
                AppState::open_settings,
            )
            .key("open-settings"),
        );
    col()
        .w_full()
        .shrink_by(0.0)
        .fill(C.surface)
        .child(bar)
        .child(el().w_full().h(1.0).fill(C.border))
}

fn tab(s: &AppState, mode: Mode) -> El {
    let (key, label, icon, ink, line) = match mode {
        Mode::Files => ("mode-files", "Files", Icon::Document, C.teal_ink, C.teal),
        Mode::Record => (
            "mode-record",
            "Record",
            Icon::Microphone,
            C.coral_ink,
            C.coral,
        ),
    };
    let active = s.mode == mode;
    let enabled = active || s.idle();
    let (ink, font) = match (active, enabled) {
        (true, _) => (ink, type_::TAB_ON),
        (false, true) => (C.muted, type_::TAB),
        (false, false) => (C.faint, type_::TAB),
    };
    let mut tab = col()
        .key(key)
        .role("tab")
        .label(label)
        .checked(active)
        .disabled(!enabled)
        .focusable(enabled)
        .h_full()
        .child(
            row()
                .grow(1.0)
                .px(24.0)
                .gap(10.0)
                .center_y()
                .child(icon.draw(18.0, ink))
                .child(text(label).font(font).color(ink).max_lines(1)),
        )
        .child(
            el().w_full()
                .h(4.0)
                .fill(if active { line } else { Color::TRANSPARENT }),
        );
    if enabled {
        tab = tab
            .cursor(Cursor::Pointer)
            .focus_ring(2.0, -3.0, line)
            .on_press(move |s: &mut AppState| s.switch_mode(mode));
    }
    if enabled && !active {
        tab = tab.hover(C.surface_alt);
    }
    tab
}

/// A button of the bottom bar. The bar's buttons change meaning in place, so a
/// second click that lands just after a change is ignored.
fn action(
    key: &'static str,
    label: &'static str,
    kind: ButtonKind,
    enabled: bool,
    run: impl Fn(&mut AppState) + 'static,
) -> El {
    button(label, kind, enabled, move |s| {
        if s.settled() {
            run(s);
        }
    })
    .key(key)
}

fn bottom_bar(left: El, buttons: Vec<El>) -> El {
    let bar = row()
        .key("actions")
        .w_full()
        .h(74.0)
        .shrink_by(0.0)
        .px(metric::GUTTER)
        .gap(12.0)
        .center_y()
        .child(row().grow(1.0).min_w(0.0).child(left))
        .children(buttons);
    col()
        .w_full()
        .shrink_by(0.0)
        .fill(C.surface)
        .child(el().w_full().h(1.0).fill(C.border))
        .child(bar)
}

/// The muted words at the left of the bottom bar.
fn note(value: impl Into<String>) -> El {
    body(value, C.muted).max_lines(1).truncate_middle()
}

fn preparing_view(preparing: &PreparingState) -> El {
    let message = if preparing.error.is_some() {
        "EasyScribe could not unpack its program files."
    } else {
        "Unpacking the speech engine. This happens once; later launches start straight away."
    };
    let title = row()
        .gap(14.0)
        .center_y()
        .child(logo(38.0))
        .child(heading("Preparing EasyScribe"));
    let rest = if let Some(error) = &preparing.error {
        vec![
            message_banner(error, true),
            row()
                .w_full()
                .justify_end()
                .gap(10.0)
                .child(plain("Quit", |_| std::process::exit(1)).key("prepare-quit"))
                .child(plain("Try again", AppState::begin_prepare).key("prepare-retry")),
        ]
    } else {
        let done = preparing.progress;
        vec![
            row()
                .w_full()
                .justify_between()
                .child(strong(preparing.stage.clone(), C.ink))
                .child(strong(percent(done), C.ink)),
            progress_bar("Preparing EasyScribe", Some(done), C.teal),
            body(
                "Your recordings stay on this computer. EasyScribe never connects to the internet.",
                C.muted,
            )
            .wrap(),
        ]
    };
    let card = panel()
        .key("preparing-card")
        .w(560.0)
        .padding(26.0)
        .gap(14.0)
        .child(title)
        .child(body(message, C.muted).wrap())
        .children(rest);
    col()
        .key("preparing")
        .w_full()
        .h_full()
        .fill(C.bg)
        .center()
        .justify_center()
        .child(card)
}

fn percent(value: f32) -> String {
    format!("{}%", (value * 100.0).round() as i32)
}

fn recordings(n: usize) -> String {
    outputs::plural(n, "recording")
}
