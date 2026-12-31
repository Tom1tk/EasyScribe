//! The Record tab: set-up, the microphone menu and the recording itself.

use easyscribe_core::outputs;
use rune::{Color, Cursor, El, ScrollSpec, col, row, text};

use super::files::save_to;
use super::{action, full_page, note, page};
use crate::app::{AppState, MessageKind, RecordMode};
use crate::theme::{metric, type_};
use crate::widgets::{
    ButtonKind, Icon, body, card, heading, line, message_banner, panel, progress_bar,
};

const MIC_W: f32 = 320.0;

pub fn set_up(s: &AppState) -> El {
    let t = &s.theme;
    let mic = line()
        .child(text("Microphone").font(type_::TITLE).color(t.ink).grow(1.0))
        .child(mic_select(s));
    let kinds = row()
        .role("radiogroup")
        .label("Kind of recording")
        .w_full()
        .gap(16.0)
        .items_stretch()
        .focus_group()
        .child(kind(s, RecordMode::Best))
        .child(kind(s, RecordMode::Live));
    let folder = save_to(
        s,
        s.effective_recordings_dir().display().to_string(),
        s.recordings_dir.is_some(),
        AppState::reset_recordings_folder,
        AppState::choose_recordings_folder,
    );
    page(
        "record-set-up",
        vec![card(t, vec![mic]), kinds, card(t, vec![folder])],
    )
}

pub fn set_up_actions(s: &AppState) -> (El, Vec<El>) {
    (
        note(&s.theme, "Ready to record"),
        vec![action(
            s,
            "record-button",
            "Start recording",
            ButtonKind::PrimaryRecord,
            true,
            AppState::toggle_recording,
        )],
    )
}

fn kind(s: &AppState, mode: RecordMode) -> El {
    let t = &s.theme;
    let (key, title, about) = match mode {
        RecordMode::Best => (
            "record-best",
            "Best quality",
            "The transcript is made after you stop.",
        ),
        RecordMode::Live => (
            "record-live",
            "Live words",
            "See text as you speak. Less accurate.",
        ),
    };
    let on = s.record_mode == mode;
    let (border, line, fill) = if on {
        (2.0, t.coral, t.coral_soft)
    } else {
        (1.0, t.border, t.surface)
    };
    let mut choice = col()
        .key(key)
        .role("radio")
        .label(format!("{title}. {about}"))
        .checked(on)
        .focusable(true)
        .grow(1.0)
        .min_w(0.0)
        .padding(18.0)
        .gap(2.0)
        .radius(metric::RADIUS_LG)
        .fill(fill)
        .border(border, line)
        .cursor(Cursor::Pointer)
        .focus_ring(2.0, 2.0, t.coral)
        .on_press(move |s: &mut AppState| s.record_mode = mode);
    if !on {
        choice = choice.hover(t.surface_alt);
    }
    choice
        .child(text(title).font(type_::TITLE).color(t.ink))
        .child(body(about, t.muted).wrap())
}

fn mic_label(s: &AppState) -> String {
    s.mic_choices
        .get(s.selected_mic)
        .map_or_else(|| "Default microphone".into(), |mic| mic.label.clone())
}

fn mic_select(s: &AppState) -> El {
    let t = &s.theme;
    row()
        .key("mic-select")
        .role("combobox")
        .label("Microphone")
        .expanded(s.mic_menu_open)
        .focusable(true)
        .w(MIC_W)
        .h(36.0)
        .px(12.0)
        .gap(8.0)
        .center_y()
        .radius(metric::RADIUS_MD)
        .fill(t.surface)
        .border(1.0, t.border_strong)
        .hover(t.surface_alt)
        .cursor(Cursor::Pointer)
        .focus_ring(2.0, 2.0, t.coral)
        .on_press(|s: &mut AppState| s.mic_menu_open = !s.mic_menu_open)
        .child(crate::widgets::stretch(mic_label(s), t.ink))
        .child(Icon::Chevron.draw(16.0, t.muted))
}

pub fn mic_menu(s: &AppState) -> El {
    let t = &s.theme;
    let menu = col()
        .key("mic-menu")
        .w(MIC_W)
        .radius(metric::RADIUS_MD)
        .fill(t.surface)
        .border(1.0, t.border_strong)
        .shadow(6.0, 18.0, t.shadow)
        .padding(4.0)
        .focus_group()
        .anchored("mic-select", rune::Side::Bottom, rune::Align::Start, 4.0);
    s.mic_choices
        .iter()
        .enumerate()
        .fold(menu, |menu, (index, mic)| {
            let on = index == s.selected_mic;
            menu.child(
                row()
                    .key(format!("mic-{index}"))
                    .role("option")
                    .label(mic.label.clone())
                    .focusable(true)
                    .focus_selected(on)
                    .position_in_set(index + 1, s.mic_choices.len())
                    .w_full()
                    .h(36.0)
                    .px(10.0)
                    .center_y()
                    .radius(metric::RADIUS_SM)
                    .fill(if on { t.coral_soft } else { Color::TRANSPARENT })
                    .hover(t.coral_soft)
                    .focus_ring(2.0, 1.0, t.coral)
                    .cursor(Cursor::Pointer)
                    .on_press(move |s: &mut AppState| {
                        s.selected_mic = index;
                        s.mic_menu_open = false;
                    })
                    .child(crate::widgets::stretch(
                        mic.label.clone(),
                        if on { t.coral_ink } else { t.ink },
                    )),
            )
        })
}

pub fn recording(s: &AppState) -> El {
    let t = &s.theme;
    let mut parts = vec![if s.record_capturing && !s.stopping() {
        meter(s)
    } else {
        col()
            .w_full()
            .gap(16.0)
            .child(heading(t, title(s)))
            .child(progress_bar(t, &title(s), None, t.coral))
    }];
    if let Some((message, kind)) = s.activity.as_ref().and_then(|a| a.message.as_ref()) {
        parts.push(message_banner(t, message, *kind == MessageKind::Error));
    }
    if s.record_mode == RecordMode::Live {
        parts.push(live_words(s).grow(1.0).min_h(0.0));
    } else {
        parts.push(body("The transcript is made after you stop.", t.muted).wrap());
    }
    full_page("recording", parts)
}

/// What the recorder is doing, for the heading and the bottom bar.
fn title(s: &AppState) -> String {
    if s.record_paused {
        return "Paused".into();
    }
    match &s.activity {
        Some(activity) => activity.title.trim_end_matches('…').to_owned(),
        None => "Recording".into(),
    }
}

fn meter(s: &AppState) -> El {
    let t = &s.theme;
    let (ink, level) = if s.record_paused {
        (t.amber_ink, 0.0)
    } else {
        (t.coral_ink, s.level)
    };
    row()
        .w_full()
        .gap(20.0)
        .center_y()
        .child(
            text(outputs::fmt_timer(s.timer_seconds))
                .font(type_::TIMER)
                .color(ink)
                .shrink_by(0.0),
        )
        .child(
            col()
                .grow(1.0)
                .child(progress_bar(t, "Microphone level", Some(level), t.coral)),
        )
        .child(
            body(mic_label(s), t.muted)
                .max_w(240.0)
                .max_lines(1)
                .truncate_middle(),
        )
}

/// The words so far. The last row is still being heard and may change.
pub fn live_words(s: &AppState) -> El {
    let t = &s.theme;
    let rows = col().key("live-rows").w_full().virtual_rows(
        s.live.len() + 1,
        type_::LIVE.line_height,
        |_: &AppState, i| i.to_string().into(),
        |s: &AppState, i| {
            let t = &s.theme;
            let (words, ink) = match s.live.get(i) {
                Some(words) => (words.as_str(), t.ink),
                None if s.live.is_empty() && s.live_open.is_empty() => {
                    ("Your words appear here.", t.muted)
                }
                None => (s.live_open.as_str(), t.ink),
            };
            text(words.to_owned())
                .font(type_::LIVE)
                .color(ink)
                .w_full()
                .wrap()
                .selectable(true)
                .selection_group(true)
        },
    );
    panel(t).padding(4.0).child(
        col()
            .key("live-words")
            .w_full()
            .grow(1.0)
            .min_h(0.0)
            .px(14.0)
            .py(12.0)
            .scroll(ScrollSpec { stick_bottom: true })
            .child(rows),
    )
}

pub fn recording_actions(s: &AppState) -> (El, Vec<El>) {
    let running = !s.stopping();
    let mut words = title(s);
    // The log hides the timer.
    if s.log_open && s.record_capturing {
        words = format!("{words}  {}", outputs::fmt_timer(s.timer_seconds));
    }
    (
        note(&s.theme, words),
        vec![
            action(
                s,
                "pause-button",
                if s.record_paused { "Resume" } else { "Pause" },
                ButtonKind::Big,
                running && s.record_capturing,
                AppState::toggle_pause,
            ),
            action(
                s,
                "record-button",
                "Stop recording",
                ButtonKind::PrimaryRecord,
                running,
                AppState::toggle_recording,
            ),
        ],
    )
}
