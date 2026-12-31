//! The window: tabs on top, one screen in the middle, the actions at the bottom.
//! A pure function of [`AppState`]. Each screen has one filled button, bottom right.

mod files;
mod log;
mod record;
mod results;

use easyscribe_core::outputs;
use rune::{Color, Cursor, El, ScrollSpec, col, el, row, text};

use crate::app::{AppState, Job, Mode, Outcome, Phase, PreparingState};
use crate::theme::{Theme, metric, type_};
use crate::widgets::{
    ButtonKind, Icon, body, button, button_with, logo, message_banner, panel, progress_bar, strong,
};

pub fn view(s: &AppState) -> El {
    let t = &s.theme;
    if let Some(preparing) = &s.preparing {
        return preparing_view(t, preparing);
    }
    let middle = if s.log_open {
        log::view(s)
    } else {
        match s.phase() {
            Phase::SetUp if s.mode == Mode::Files => files::set_up(s),
            Phase::SetUp => record::set_up(s),
            Phase::Working => results::working(s),
            Phase::Naming => results::naming(s),
            Phase::Recording => record::recording(s),
            Phase::Finished(outcome) => results::finished(s, outcome),
        }
    };
    let window = col()
        .key("window")
        .w_full()
        .h_full()
        .fill(t.bg)
        .child(top_bar(s))
        .child(middle)
        .child(bottom_bar(s));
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
    if s.settings_open {
        root = root.child(crate::settings_view::settings_overlay(s));
    }
    root
}

/// A screen that scrolls when the window is too short for it.
fn page(key: &'static str, parts: Vec<El>) -> El {
    let content = col().w_full().padding(metric::GUTTER).gap(16.0);
    col()
        .key(key)
        .w_full()
        .grow(1.0)
        .min_h(0.0)
        .scroll(ScrollSpec {
            stick_bottom: false,
        })
        .child(parts.into_iter().fold(content, El::child))
}

/// A screen whose last part takes the free height.
fn full_page(key: &'static str, parts: Vec<El>) -> El {
    let content = col()
        .key(key)
        .w_full()
        .grow(1.0)
        .min_h(0.0)
        .padding(metric::GUTTER)
        .gap(16.0);
    parts.into_iter().fold(content, El::child)
}

fn top_bar(s: &AppState) -> El {
    let t = &s.theme;
    let log_label = if s.log_open { "Close log" } else { "Log" };
    let mut log = button_with(
        t,
        Some(Icon::List),
        log_label,
        ButtonKind::Plain,
        true,
        |s: &mut AppState| {
            s.log_open = !s.log_open;
            s.mic_menu_open = false;
        },
    )
    .key("toggle-details");
    if s.log_open {
        log = log.fill(t.teal_soft).border(1.0, t.teal);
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
                t,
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
        .fill(t.surface)
        .child(bar)
        .child(el().w_full().h(1.0).fill(t.border))
}

fn tab(s: &AppState, mode: Mode) -> El {
    let t = &s.theme;
    let (key, label, icon, ink, line) = match mode {
        Mode::Files => ("mode-files", "Files", Icon::Document, t.teal_ink, t.teal),
        Mode::Record => (
            "mode-record",
            "Record",
            Icon::Microphone,
            t.coral_ink,
            t.coral,
        ),
    };
    let active = s.mode == mode;
    let enabled = active || s.idle();
    let (ink, font) = match (active, enabled) {
        (true, _) => (ink, type_::TAB_ON),
        (false, true) => (t.muted, type_::TAB),
        (false, false) => (t.faint, type_::TAB),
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
        tab = tab.hover(t.surface_alt);
    }
    tab
}

/// A button of the bottom bar. The bar's buttons change meaning in place, so a
/// second click that lands just after a change is ignored.
fn action(
    s: &AppState,
    key: &'static str,
    label: &'static str,
    kind: ButtonKind,
    enabled: bool,
    run: impl Fn(&mut AppState) + 'static,
) -> El {
    button(&s.theme, label, kind, enabled, move |s: &mut AppState| {
        if s.settled() {
            run(s);
        }
    })
    .key(key)
}

fn bottom_bar(s: &AppState) -> El {
    let t = &s.theme;
    let (left, buttons) = match s.phase() {
        Phase::SetUp if s.mode == Mode::Files => files::actions(s),
        Phase::SetUp => record::set_up_actions(s),
        Phase::Working => results::working_actions(s),
        Phase::Naming => results::naming_actions(s),
        Phase::Recording => record::recording_actions(s),
        Phase::Finished(outcome) => finished_actions(s, outcome),
    };
    let bar = row()
        .key("actions")
        .w_full()
        .h(74.0)
        .shrink_by(0.0)
        .px(metric::GUTTER)
        .gap(12.0)
        .center_y()
        .child(row().grow(1.0).min_w(0.0).child(left));
    col()
        .w_full()
        .shrink_by(0.0)
        .fill(t.surface)
        .child(el().w_full().h(1.0).fill(t.border))
        .child(buttons.into_iter().fold(bar, El::child))
}

fn finished_actions(s: &AppState, outcome: Outcome) -> (El, Vec<El>) {
    use ButtonKind::{Big, Primary};
    let again = if s.job == Job::Files {
        "Transcribe more"
    } else {
        "New recording"
    };
    let left = action(s, "start-over", again, Big, true, AppState::start_over);
    let has_folder = s.last_output_folder.is_some();
    let done = outcome == Outcome::Done;
    let one = done && s.last_transcript.is_some() && !(s.job == Job::Files && s.outputs.len() > 1);
    let mut buttons = Vec::new();
    if !s.log_open && matches!(outcome, Outcome::Failed | Outcome::Fatal) {
        buttons.push(action(s, "open-log", "Open log", Big, true, |s| {
            s.log_open = true;
        }));
    }
    if has_folder && outcome != Outcome::Fatal {
        let kind = if done && !one { Primary } else { Big };
        buttons.push(action(s, "open-folder", "Open folder", kind, true, |s| {
            s.open_folder();
        }));
    }
    if one {
        buttons.push(action(
            s,
            "open-transcript",
            "Open transcript",
            Primary,
            true,
            |s| s.open_transcript(),
        ));
    } else if !done && s.can_retry() {
        let label = if outcome == Outcome::Partial {
            "Try failed again"
        } else {
            "Try again"
        };
        buttons.push(action(
            s,
            "try-again",
            label,
            Primary,
            true,
            AppState::retry,
        ));
    }
    (left, buttons)
}

/// The muted words at the left of the bottom bar.
fn note(t: &Theme, value: impl Into<String>) -> El {
    body(value, t.muted).max_lines(1).truncate_middle()
}

fn preparing_view(t: &Theme, preparing: &PreparingState) -> El {
    let message = if preparing.error.is_some() {
        "EasyScribe could not unpack its program files."
    } else {
        "Unpacking the speech engine. This happens once; later launches start straight away."
    };
    let mut card = panel(t)
        .key("preparing-card")
        .w(560.0)
        .padding(26.0)
        .gap(14.0)
        .child(
            row().gap(14.0).center_y().child(logo(38.0)).child(
                text("Preparing EasyScribe")
                    .font(type_::HEADING)
                    .color(t.ink),
            ),
        )
        .child(body(message, t.muted).wrap());
    if let Some(error) = &preparing.error {
        card = card.child(message_banner(t, error, true)).child(
            row()
                .w_full()
                .justify_end()
                .gap(10.0)
                .child(
                    button(t, "Quit", ButtonKind::Plain, true, |_: &mut AppState| {
                        std::process::exit(1)
                    })
                    .key("prepare-quit"),
                )
                .child(
                    button(
                        t,
                        "Try again",
                        ButtonKind::Plain,
                        true,
                        |s: &mut AppState| s.begin_prepare(),
                    )
                    .key("prepare-retry"),
                ),
        );
    } else {
        let done = preparing.progress;
        card = card
            .child(
                row()
                    .w_full()
                    .justify_between()
                    .child(strong(preparing.stage.clone(), t.ink))
                    .child(strong(percent(done), t.ink)),
            )
            .child(progress_bar(t, "Preparing EasyScribe", Some(done), t.teal))
            .child(
                body(
                    "Your recordings stay on this computer. EasyScribe never connects to the internet.",
                    t.muted,
                )
                .wrap(),
            );
    }
    col()
        .key("preparing")
        .w_full()
        .h_full()
        .fill(t.bg)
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
