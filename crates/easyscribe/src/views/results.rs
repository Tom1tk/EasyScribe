//! A job that is running, its speaker names, and its result.

use easyscribe_core::Status;
use easyscribe_core::outputs;
use rune::{El, col, row, text, text_input};

use super::files::{file_list, state_word};
use super::record::live_words;
use super::{action, note, page, percent, recordings};
use crate::app::{
    Activity, AppState, BarMode, FileEntry, FileState, Job, MessageKind, NOT_READABLE, NamingRow,
    Outcome, Tone, file_name,
};
use crate::theme::{metric, type_};
use crate::widgets::{
    ButtonKind, Icon, body, button, button_with, card, heading, line, message_banner, panel,
    progress_bar, strong,
};

/// The file being worked on, short enough for a heading.
fn current_name(s: &AppState) -> Option<String> {
    let working = s.files.iter().find(|f| f.state == FileState::Working);
    match (s.job, working) {
        (Job::Files, Some(file)) => Some(file.name()),
        (Job::Files, None) => None,
        _ => s.last_recording.as_deref().map(file_name),
    }
    .map(|name| outputs::shorten(&name, 48))
}

fn working_title(s: &AppState, activity: &Activity) -> String {
    let name = current_name(s);
    match (activity.status, name) {
        (Status::ExtractingAudio, Some(name)) => format!("Getting {name} ready"),
        (Status::Transcribing | Status::WritingTranscript, Some(name)) => {
            format!("Transcribing {name}")
        }
        (Status::IdentifyingSpeakers, Some(name)) => format!("Finding the speakers in {name}"),
        _ => activity.title.trim_end_matches('…').to_owned(),
    }
}

fn working_percent(s: &AppState, activity: &Activity) -> Option<f32> {
    (activity.bar == BarMode::Determinate && !s.stopping()).then_some(activity.progress)
}

pub fn working(s: &AppState) -> El {
    let t = &s.theme;
    let Some(activity) = &s.activity else {
        return page("working", Vec::new());
    };
    let title = working_title(s, activity);
    let done = working_percent(s, activity);
    let mut top = row()
        .w_full()
        .gap(16.0)
        .items_start()
        .child(heading(t, title.clone()).grow(1.0).min_w(0.0));
    if let Some(done) = done {
        top = top.child(text(percent(done)).font(type_::HEADING).color(t.ink));
    }
    let mut parts = vec![
        top,
        progress_bar(
            t,
            &title,
            done,
            if activity.tone == Tone::Amber {
                t.amber
            } else {
                t.teal
            },
        ),
    ];
    parts.extend(message(s, activity));
    if s.shows_file_rows() {
        parts.push(file_card(s));
    }
    page("working", parts)
}

pub fn working_actions(s: &AppState) -> (El, Vec<El>) {
    let finished = s.count(FileState::Done) + s.count(FileState::Failed);
    let words = match &s.activity {
        // The log hides the heading.
        Some(activity) if s.log_open => {
            let done = working_percent(s, activity).map(|v| format!("  {}", percent(v)));
            working_title(s, activity) + &done.unwrap_or_default()
        }
        _ if s.shows_file_rows() => format!(
            "{} of {}",
            (finished + 1).min(s.files.len()),
            recordings(s.files.len())
        ),
        _ => String::new(),
    };
    (
        note(&s.theme, words),
        vec![action(
            s,
            "stop",
            "Stop",
            ButtonKind::Big,
            !s.stopping(),
            AppState::cancel_job,
        )],
    )
}

fn message(s: &AppState, activity: &Activity) -> Option<El> {
    let (words, kind) = activity.message.as_ref()?;
    Some(message_banner(&s.theme, words, *kind == MessageKind::Error))
}

fn file_card(s: &AppState) -> El {
    panel(&s.theme)
        .px(18.0)
        .py(4.0)
        .child(file_list(s, result_row))
}

fn result_row(s: &AppState, file: &FileEntry) -> El {
    let t = &s.theme;
    let mut words = col().grow(1.0).min_w(0.0).child(
        body(file.name(), t.ink)
            .w_full()
            .max_lines(1)
            .truncate_middle(),
    );
    if file.state == FileState::Failed {
        words = words.child(body(NOT_READABLE, t.crimson).w_full().wrap());
    }
    let row = line().child(words);
    match file.state {
        FileState::Waiting => row.child(body("Waiting", t.muted)),
        FileState::Working => row.child(state_word("Transcribing", t.teal_ink)),
        FileState::Stopped => row.child(state_word("Stopped", t.muted)),
        FileState::Failed => row.child(state_word("Failed", t.crimson)),
        FileState::Done => {
            let row = row.child(state_word("Done", t.green_ink));
            match s.outputs.get(&file.path).cloned() {
                Some(output) => row.child(
                    button(
                        t,
                        "Open",
                        ButtonKind::Plain,
                        true,
                        move |s: &mut AppState| s.open_file(&output),
                    )
                    .label(format!("Open the transcript of {}", file.name())),
                ),
                None => row,
            }
        }
    }
}

pub fn finished(s: &AppState, outcome: Outcome) -> El {
    let t = &s.theme;
    let Some(activity) = &s.activity else {
        return page("finished", Vec::new());
    };
    let ink = match outcome {
        Outcome::Done => t.green_ink,
        Outcome::Partial | Outcome::Stopped => t.ink,
        Outcome::Failed | Outcome::Fatal => t.crimson,
    };
    let mut title = row().w_full().gap(8.0).center_y();
    if outcome == Outcome::Done {
        title = title.child(Icon::Check.draw(20.0, ink));
    }
    title = title.child(
        heading(t, activity.title.clone())
            .color(ink)
            .grow(1.0)
            .min_w(0.0),
    );
    let mut top = col().w_full().gap(4.0).child(title);
    if !activity.detail.is_empty() {
        top = top.child(
            body(activity.detail.clone(), t.muted)
                .w_full()
                .wrap_anywhere(),
        );
    }
    let mut parts = vec![top];
    parts.extend(message(s, activity));
    if s.shows_file_rows() {
        parts.push(file_card(s));
    }
    if s.rename_visible {
        parts.push(rename(s));
    }
    if let Some(find) = &s.find_card {
        parts.push(offer(
            s,
            "Find out who said what",
            &format!("{}, rough estimate. {}", find.estimate, find.basis),
            ("find-speakers", "Find speakers"),
            AppState::start_find_speakers,
        ));
    }
    if s.offers_best_quality() {
        parts.push(offer(
            s,
            "Make a best quality transcript",
            "More accurate, with times. Your live transcript is kept.",
            ("make-best", "Make transcript"),
            AppState::start_best_quality,
        ));
    }
    if s.job == Job::Record && !s.live.is_empty() {
        parts.push(live_words(s).h(260.0));
    }
    page("finished", parts)
}

fn offer(
    s: &AppState,
    title: &str,
    about: &str,
    (key, label): (&'static str, &'static str),
    run: fn(&mut AppState),
) -> El {
    let t = &s.theme;
    let words = col()
        .grow(1.0)
        .min_w(0.0)
        .gap(2.0)
        .child(text(title.to_owned()).font(type_::TITLE).color(t.ink))
        .child(body(about, t.muted).w_full().wrap());
    card(
        t,
        vec![
            line()
                .py(12.0)
                .child(words)
                .child(button(t, label, ButtonKind::Plain, s.idle(), run).key(key)),
        ],
    )
}

fn field(s: &AppState, input: El) -> El {
    let t = &s.theme;
    row()
        .grow(1.0)
        .min_w(0.0)
        .h(36.0)
        .px(12.0)
        .center_y()
        .radius(metric::RADIUS_MD)
        .fill(t.surface)
        .border(1.0, t.border_strong)
        .child(
            input
                .w_full()
                .single_line()
                .color(t.ink)
                .caret(t.ink, t.teal_soft),
        )
}

fn rename(s: &AppState) -> El {
    let t = &s.theme;
    let input = text_input(&s.rename_edit, type_::BODY)
        .key("rename-input")
        .label("New name")
        .placeholder("Type a new name", t.muted)
        .on_edit(|s: &mut AppState| &mut s.rename_edit)
        .on_submit(|s: &mut AppState, _tx| s.commit_rename());
    let row = line()
        .child(body("Name", t.ink))
        .child(field(s, input))
        .child(
            button(
                t,
                "Rename",
                ButtonKind::Plain,
                s.idle(),
                AppState::commit_rename,
            )
            .key("rename-button"),
        );
    let mut rows = col().w_full().child(row);
    if !s.rename_note.is_empty() {
        rows = rows.child(
            body(s.rename_note.clone(), s.rename_note_tone.color(t))
                .w_full()
                .wrap()
                .pb(12.0),
        );
    }
    card(t, vec![rows])
}

pub fn naming(s: &AppState) -> El {
    let t = &s.theme;
    let Some(naming) = &s.naming else {
        return page("naming", Vec::new());
    };
    let top = col()
        .w_full()
        .gap(4.0)
        .child(heading(
            t,
            format!("We found {}", outputs::plural(naming.rows.len(), "speaker")),
        ))
        .child(
            body(
                "Play a sample of each voice, then type the name. Leave a box empty to keep “Speaker 1”.",
                t.muted,
            )
            .w_full()
            .wrap(),
        );
    let rows = naming.rows.iter().enumerate();
    page(
        "naming",
        vec![top, card(t, rows.map(|(i, r)| speaker(s, i, r)).collect())],
    )
}

fn speaker(s: &AppState, index: usize, speaker: &NamingRow) -> El {
    let t = &s.theme;
    let clip = speaker.clip.clone();
    let (label, icon) = match clip {
        Some(_) => ("Play sample", Some(Icon::Play)),
        None => ("No sample", None),
    };
    let sample = button_with(
        t,
        icon,
        label,
        ButtonKind::Plain,
        clip.is_some(),
        move |s: &mut AppState| s.play_clip(clip.as_ref()),
    )
    .w(136.0)
    .label(format!("{label}, {}", speaker.default_name));
    let input = text_input(&speaker.edit, type_::BODY)
        .key(format!("speaker-name-{index}"))
        .label(format!("Name for {}", speaker.default_name))
        .placeholder("Type a name", t.muted)
        .on_edit(move |s: &mut AppState| {
            &mut s.naming.as_mut().expect("naming panel").rows[index].edit
        })
        .on_submit(|s: &mut AppState, _tx| s.save_naming());
    let row = line()
        .key(format!("speaker-{index}"))
        .child(
            strong(speaker.default_name.clone(), t.amber_ink)
                .min_w(80.0)
                .shrink_by(0.0),
        )
        .child(sample)
        .child(field(s, input));
    match speaker.share {
        Some(share) => row.child(
            body(
                format!(
                    "{}% of the talking",
                    (share * 100.0).round_ties_even() as i32
                ),
                t.muted,
            )
            .min_w(118.0),
        ),
        None => row,
    }
}

pub fn naming_actions(s: &AppState) -> (El, Vec<El>) {
    (
        note(&s.theme, current_name(s).unwrap_or_default()),
        vec![
            action(
                s,
                "skip-names",
                "Skip names",
                ButtonKind::Big,
                true,
                AppState::skip_naming,
            ),
            action(
                s,
                "save-names",
                "Save with names",
                ButtonKind::Primary,
                true,
                AppState::save_naming,
            ),
        ],
    )
}
