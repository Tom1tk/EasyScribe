//! A job that is running, its speaker names, and its result.

use easyscribe_core::Status;
use easyscribe_core::outputs;
use rune::{El, col, row, text, text_input};

use super::files::{file_list, state_word};
use super::record::live_words;
use super::{Screen, action, note, page, percent, recordings};
use crate::app::{
    Activity, AppState, BarMode, FileEntry, FileState, Job, MessageKind, NOT_READABLE, NamingRow,
    Outcome, file_name,
};
use crate::theme::{C, metric, type_};
use crate::widgets::{
    ButtonKind, Icon, body, button, button_with, card, heading, line, message_banner, panel, plain,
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

pub fn working(s: &AppState) -> Screen {
    let stop = action(
        "stop",
        "Stop",
        ButtonKind::Big,
        !s.stopping(),
        AppState::cancel_job,
    );
    let Some(activity) = &s.activity else {
        return (page("working", Vec::new()), note(""), vec![stop]);
    };
    let title = working_title(s, activity);
    let done = working_percent(s, activity);
    let count = s.files.len();
    let words = if s.log_open {
        // The log hides the heading.
        let done = done.map(|v| format!("  {}", percent(v)));
        title.clone() + &done.unwrap_or_default()
    } else if s.shows_file_rows() {
        let finished = s.count(FileState::Done) + s.count(FileState::Failed);
        format!("{} of {}", (finished + 1).min(count), recordings(count))
    } else {
        String::new()
    };
    let finding_speakers = matches!(
        activity.status,
        Status::IdentifyingSpeakers | Status::NamingSpeakers
    );
    let color = if finding_speakers { C.amber } else { C.teal };
    let bar = progress_bar(&title, done, color);
    let top = row()
        .w_full()
        .gap(16.0)
        .items_start()
        .child(heading(title).grow(1.0).min_w(0.0))
        .children(done.map(|v| text(percent(v)).font(type_::HEADING).color(C.ink)));
    let mut parts = vec![top, bar];
    parts.extend(message(activity));
    parts.extend(file_card(s));
    (page("working", parts), note(words), vec![stop])
}

fn message(activity: &Activity) -> Option<El> {
    let (words, kind) = activity.message.as_ref()?;
    Some(message_banner(words, *kind == MessageKind::Error))
}

fn file_card(s: &AppState) -> Option<El> {
    s.shows_file_rows()
        .then(|| panel().px(18.0).py(4.0).child(file_list(s, result_row)))
}

fn result_row(s: &AppState, file: &FileEntry) -> El {
    let mut words = col().grow(1.0).min_w(0.0).child(
        body(file.name(), C.ink)
            .w_full()
            .max_lines(1)
            .truncate_middle(),
    );
    if file.state == FileState::Failed {
        words = words.child(body(NOT_READABLE, C.crimson).w_full().wrap());
    }
    let row = line().child(words);
    match file.state {
        FileState::Waiting => row.child(body("Waiting", C.muted)),
        FileState::Working => row.child(state_word("Transcribing", C.teal_ink)),
        FileState::Stopped => row.child(state_word("Stopped", C.muted)),
        FileState::Failed => row.child(state_word("Failed", C.crimson)),
        FileState::Done => {
            let row = row.child(state_word("Done", C.green_ink));
            match s.outputs.get(&file.path).cloned() {
                Some(output) => row.child(
                    plain("Open", move |s| s.open_file(&output))
                        .label(format!("Open the transcript of {}", file.name())),
                ),
                None => row,
            }
        }
    }
}

pub fn finished(s: &AppState, outcome: Outcome) -> Screen {
    let (left, buttons) = finished_actions(s, outcome);
    let Some(activity) = &s.activity else {
        return (page("finished", Vec::new()), left, buttons);
    };
    let ink = match outcome {
        Outcome::Done => C.green_ink,
        Outcome::Partial | Outcome::Stopped => C.ink,
        Outcome::Failed | Outcome::Fatal => C.crimson,
    };
    let title = row()
        .w_full()
        .gap(8.0)
        .center_y()
        .children((outcome == Outcome::Done).then(|| Icon::Check.draw(20.0, ink)))
        .child(
            heading(activity.title.clone())
                .color(ink)
                .grow(1.0)
                .min_w(0.0),
        );
    let detail = (!activity.detail.is_empty()).then(|| {
        body(activity.detail.clone(), C.muted)
            .w_full()
            .wrap_anywhere()
    });
    let mut parts = vec![col().w_full().gap(4.0).child(title).children(detail)];
    parts.extend(message(activity));
    parts.extend(file_card(s));
    parts.extend(s.rename_visible().then(|| rename(s)));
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
    (page("finished", parts), left, buttons)
}

fn finished_actions(s: &AppState, outcome: Outcome) -> (El, Vec<El>) {
    use ButtonKind::{Big, Primary};
    let again = if s.job == Job::Files {
        "Transcribe more"
    } else {
        "New recording"
    };
    let left = action("start-over", again, Big, true, AppState::start_over);
    let has_folder = s.last_output_folder.is_some();
    let done = outcome == Outcome::Done;
    let one = done && s.last_transcript.is_some() && !(s.job == Job::Files && s.outputs.len() > 1);
    let mut buttons = Vec::new();
    if !s.log_open && matches!(outcome, Outcome::Failed | Outcome::Fatal) {
        buttons.push(action("open-log", "Open log", Big, true, |s| {
            s.log_open = true;
        }));
    }
    if has_folder && outcome != Outcome::Fatal {
        let kind = if done && !one { Primary } else { Big };
        buttons.push(action("open-folder", "Open folder", kind, true, |s| {
            s.open_folder();
        }));
    }
    if one {
        buttons.push(action(
            "open-transcript",
            "Open transcript",
            Primary,
            true,
            AppState::open_transcript,
        ));
    } else if !done && s.can_retry() {
        let label = if outcome == Outcome::Partial {
            "Try failed again"
        } else {
            "Try again"
        };
        buttons.push(action("try-again", label, Primary, true, AppState::retry));
    }
    (left, buttons)
}

fn offer(
    s: &AppState,
    title: &str,
    about: &str,
    (key, label): (&'static str, &'static str),
    run: fn(&mut AppState),
) -> El {
    let words = col()
        .grow(1.0)
        .min_w(0.0)
        .gap(2.0)
        .child(text(title.to_owned()).font(type_::TITLE).color(C.ink))
        .child(body(about, C.muted).w_full().wrap());
    card([line()
        .py(12.0)
        .child(words)
        .child(button(label, ButtonKind::Plain, s.idle(), run).key(key))])
}

fn field(input: El) -> El {
    row()
        .grow(1.0)
        .min_w(0.0)
        .h(36.0)
        .px(12.0)
        .center_y()
        .radius(metric::RADIUS_MD)
        .fill(C.surface)
        .border(1.0, C.border_strong)
        .child(
            input
                .w_full()
                .single_line()
                .color(C.ink)
                .caret(C.ink, C.teal_soft),
        )
}

fn rename(s: &AppState) -> El {
    let input = text_input(&s.rename_edit, type_::BODY)
        .key("rename-input")
        .label("New name")
        .placeholder("Type a new name", C.muted)
        .on_edit(|s: &mut AppState| &mut s.rename_edit)
        .on_submit(|s: &mut AppState, _tx| s.commit_rename());
    let row = line().child(body("Name", C.ink)).child(field(input)).child(
        button(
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
            body(s.rename_note.clone(), s.rename_note_tone.color())
                .w_full()
                .wrap()
                .pb(12.0),
        );
    }
    card([rows])
}

pub fn naming(s: &AppState) -> Screen {
    let left = note(current_name(s).unwrap_or_default());
    let buttons = vec![
        action(
            "skip-names",
            "Skip names",
            ButtonKind::Big,
            true,
            AppState::skip_naming,
        ),
        action(
            "save-names",
            "Save with names",
            ButtonKind::Primary,
            true,
            AppState::save_naming,
        ),
    ];
    let Some(naming) = &s.naming else {
        return (page("naming", Vec::new()), left, buttons);
    };
    let found = outputs::plural(naming.rows.len(), "speaker");
    let top = col()
        .w_full()
        .gap(4.0)
        .child(heading(format!("We found {found}")))
        .child(
            body(
                "Play a sample of each voice, then type the name. Leave a box empty to keep “Speaker 1”.",
                C.muted,
            )
            .w_full()
            .wrap(),
        );
    let rows = naming
        .rows
        .iter()
        .enumerate()
        .map(|(i, row)| speaker(i, row));
    (page("naming", vec![top, card(rows)]), left, buttons)
}

fn speaker(index: usize, speaker: &NamingRow) -> El {
    let clip = speaker.clip.clone();
    let (label, icon) = match clip {
        Some(_) => ("Play sample", Some(Icon::Play)),
        None => ("No sample", None),
    };
    let sample = button_with(icon, label, ButtonKind::Plain, clip.is_some(), move |s| {
        s.play_clip(clip.as_ref());
    })
    .w(136.0)
    .label(format!("{label}, {}", speaker.default_name));
    let input = text_input(&speaker.edit, type_::BODY)
        .key(format!("speaker-name-{index}"))
        .label(format!("Name for {}", speaker.default_name))
        .placeholder("Type a name", C.muted)
        .on_edit(move |s: &mut AppState| {
            &mut s.naming.as_mut().expect("naming panel").rows[index].edit
        })
        .on_submit(|s: &mut AppState, _tx| s.save_naming());
    let row = line()
        .key(format!("speaker-{index}"))
        .child(
            strong(speaker.default_name.clone(), C.amber_ink)
                .min_w(80.0)
                .shrink_by(0.0),
        )
        .child(sample)
        .child(field(input));
    match speaker.share {
        Some(share) => row.child(
            body(
                format!(
                    "{}% of the talking",
                    (share * 100.0).round_ties_even() as i32
                ),
                C.muted,
            )
            .min_w(118.0),
        ),
        None => row,
    }
}
