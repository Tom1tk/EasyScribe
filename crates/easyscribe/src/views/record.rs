//! The Record tab: set-up, the microphone menu and the recording itself.

use easyscribe_core::outputs;
use rune::{Color, Cursor, El, ScrollSpec, col, row, text};

use super::files::save_to;
use super::{Screen, action, full_page, note, page};
use crate::app::{AppState, MessageKind, RecordMode};
use crate::theme::{C, metric, type_};
use crate::widgets::{
    ButtonKind, Icon, body, card, heading, line, message_banner, panel, progress_bar, radio,
    stretch,
};

const MIC_W: f32 = 320.0;

pub fn set_up(s: &AppState) -> Screen {
    let mic = line()
        .child(text("Microphone").font(type_::TITLE).color(C.ink).grow(1.0))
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
        s.effective_recordings_dir().display().to_string(),
        s.recordings_dir.is_some(),
        AppState::reset_recordings_folder,
        AppState::choose_recordings_folder,
    );
    let start = action(
        "record-button",
        "Start recording",
        ButtonKind::PrimaryRecord,
        true,
        AppState::toggle_recording,
    );
    (
        page("record-set-up", vec![card([mic]), kinds, card([folder])]),
        note("Ready to record"),
        vec![start],
    )
}

fn kind(s: &AppState, mode: RecordMode) -> El {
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
    radio(
        format!("{title}. {about}"),
        s.record_mode == mode,
        C.coral,
        C.coral_soft,
    )
    .key(key)
    .grow(1.0)
    .min_w(0.0)
    .padding(18.0)
    .gap(2.0)
    .radius(metric::RADIUS_LG)
    .on_press(move |s: &mut AppState| s.record_mode = mode)
    .child(text(title).font(type_::TITLE).color(C.ink))
    .child(body(about, C.muted).wrap())
}

fn mic_label(s: &AppState) -> String {
    s.mic_choices
        .get(s.selected_mic)
        .map_or_else(|| "Default microphone".into(), |mic| mic.label.clone())
}

fn mic_select(s: &AppState) -> El {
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
        .fill(C.surface)
        .border(1.0, C.border_strong)
        .hover(C.surface_alt)
        .cursor(Cursor::Pointer)
        .focus_ring(2.0, 2.0, C.coral)
        .on_press(|s: &mut AppState| s.mic_menu_open = !s.mic_menu_open)
        .child(stretch(mic_label(s), C.ink))
        .child(Icon::Chevron.draw(16.0, C.muted))
}

pub fn mic_menu(s: &AppState) -> El {
    let menu = col()
        .key("mic-menu")
        .w(MIC_W)
        .radius(metric::RADIUS_MD)
        .fill(C.surface)
        .border(1.0, C.border_strong)
        .shadow(6.0, 18.0, C.ink.alpha(0.055))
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
                    .fill(if on { C.coral_soft } else { Color::TRANSPARENT })
                    .hover(C.coral_soft)
                    .focus_ring(2.0, 1.0, C.coral)
                    .cursor(Cursor::Pointer)
                    .on_press(move |s: &mut AppState| {
                        s.selected_mic = index;
                        s.mic_menu_open = false;
                    })
                    .child(stretch(
                        mic.label.clone(),
                        if on { C.coral_ink } else { C.ink },
                    )),
            )
        })
}

pub fn recording(s: &AppState) -> Screen {
    let running = !s.stopping();
    let title = title(s);
    let mut parts = vec![if s.record_capturing && running {
        meter(s)
    } else {
        col()
            .w_full()
            .gap(16.0)
            .child(heading(title.clone()))
            .child(progress_bar(&title, None, C.coral))
    }];
    if let Some((message, kind)) = s.activity.as_ref().and_then(|a| a.message.as_ref()) {
        parts.push(message_banner(message, *kind == MessageKind::Error));
    }
    parts.push(if s.record_mode == RecordMode::Live {
        live_words(s).grow(1.0).min_h(0.0)
    } else {
        body("The transcript is made after you stop.", C.muted).wrap()
    });
    // The log hides the timer.
    let words = if s.log_open && s.record_capturing {
        format!("{title}  {}", outputs::fmt_timer(s.timer_seconds))
    } else {
        title
    };
    let pause = if s.record_paused() { "Resume" } else { "Pause" };
    (
        full_page("recording", parts),
        note(words),
        vec![
            action(
                "pause-button",
                pause,
                ButtonKind::Big,
                running && s.record_capturing,
                AppState::toggle_pause,
            ),
            action(
                "record-button",
                "Stop recording",
                ButtonKind::PrimaryRecord,
                running,
                AppState::toggle_recording,
            ),
        ],
    )
}

/// What the recorder is doing, for the heading and the bottom bar.
fn title(s: &AppState) -> String {
    if s.record_paused() {
        return "Paused".into();
    }
    match &s.activity {
        Some(activity) => activity.title.trim_end_matches('…').to_owned(),
        None => "Recording".into(),
    }
}

fn meter(s: &AppState) -> El {
    let (ink, level) = if s.record_paused() {
        (C.amber_ink, 0.0)
    } else {
        (C.coral_ink, s.level)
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
                .child(progress_bar("Microphone level", Some(level), C.coral)),
        )
        .child(
            body(mic_label(s), C.muted)
                .max_w(240.0)
                .max_lines(1)
                .truncate_middle(),
        )
}

/// The words so far. The last row is still being heard and may change.
pub fn live_words(s: &AppState) -> El {
    let rows = col().key("live-rows").w_full().virtual_rows(
        s.live.len() + 1,
        type_::LIVE.line_height,
        |_: &AppState, i| i.to_string().into(),
        |s: &AppState, i| {
            let (words, ink) = match s.live.get(i) {
                Some(words) => (words.as_str(), C.ink),
                None if s.live.is_empty() && s.live_open.is_empty() => {
                    ("Your words appear here.", C.muted)
                }
                None => (s.live_open.as_str(), C.ink),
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
    panel().padding(4.0).child(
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
