//! The Files tab before a job starts, and the list of files.

use std::borrow::Cow;
use std::path::PathBuf;

use easyscribe_core::outputs;
use rune::{El, ScrollSpec, col, row, text};

use super::{action, note, page, recordings};
use crate::app::{AppState, FileEntry, Mode};
use crate::theme::{metric, type_};
use crate::widgets::{
    ButtonKind, body, button, card, divider, line, link, panel, stretch, strong, switch,
};

/// Rows shown before the list gets its own scroll bar.
const SHOWN: usize = 6;
const ROW_H: f32 = 53.0;

pub fn set_up(s: &AppState) -> El {
    let mut parts = vec![drop_area(s)];
    if let Some(note) = &s.drop_note {
        parts.push(body(note.clone(), s.theme.crimson).wrap());
    }
    if !s.files.is_empty() {
        parts.push(chosen(s));
    }
    parts.push(options(s));
    page("files-set-up", parts)
        .accepts_files(outputs::is_supported_media)
        .on_drop_files(|s: &mut AppState, paths: &[PathBuf], _tx| s.add_files(paths.to_vec()))
        .on_drop_rejected(|s: &mut AppState, paths: &[PathBuf], _tx| s.add_files(paths.to_vec()))
        .on_drop_hover(|s: &mut AppState, over, _tx| {
            s.files_over = over && s.idle() && s.mode == Mode::Files;
        })
}

pub fn actions(s: &AppState) -> (El, Vec<El>) {
    let ready = s.files.len();
    let words = if ready == 0 {
        "Add a recording to start".to_owned()
    } else {
        format!("{} ready", recordings(ready))
    };
    (
        note(&s.theme, words),
        vec![action(
            s,
            "start-transcribe",
            "Transcribe",
            ButtonKind::Primary,
            ready > 0,
            AppState::start,
        )],
    )
}

fn drop_area(s: &AppState) -> El {
    let t = &s.theme;
    let empty = s.files.is_empty();
    let (fill, line, ink) = if s.files_over {
        (t.teal_soft, t.teal, t.teal_ink)
    } else {
        (t.surface, t.border_strong, t.ink)
    };
    let mut words = col().grow(1.0).gap(2.0).child(
        text("Drop recordings here")
            .font(type_::BIG)
            .color(ink)
            .max_lines(1),
    );
    if empty {
        words = words.child(body("MP3, WAV, M4A, MP4 and more.", t.muted));
    }
    row()
        .key("drop-zone")
        .w_full()
        .px(20.0)
        .py(if empty { 40.0 } else { 20.0 })
        .gap(14.0)
        .center_y()
        .radius(metric::RADIUS_LG)
        .fill(fill)
        .border(2.0, line)
        .border_dash(6.0, 4.0)
        .child(words)
        .child(
            button(
                t,
                "Choose files",
                ButtonKind::Plain,
                true,
                AppState::choose_files,
            )
            .key("choose-files"),
        )
}

fn chosen(s: &AppState) -> El {
    let t = &s.theme;
    let title = line()
        .child(
            text(recordings(s.files.len()))
                .font(type_::TITLE)
                .color(t.ink)
                .grow(1.0),
        )
        .child(
            link(
                t,
                "Clear all",
                "Clear all recordings",
                AppState::clear_files,
            )
            .key("clear-all"),
        );
    panel(t)
        .px(18.0)
        .py(4.0)
        .child(title)
        .child(divider(t))
        .child(file_list(s, chosen_row))
}

/// The files, one row each. A long list scrolls by itself and only builds the
/// rows on screen.
pub fn file_list(s: &AppState, build: fn(&AppState, &FileEntry) -> El) -> El {
    let count = s.files.len();
    let with_line = move |s: &AppState, i: usize| {
        let mut item = col().w_full();
        if i > 0 {
            item = item.child(divider(&s.theme));
        }
        item.child(build(s, &s.files[i]))
    };
    if count <= SHOWN {
        return (0..count).fold(col().w_full(), |list, i| list.child(with_line(s, i)));
    }
    let rows = col().key("file-rows").w_full().virtual_rows(
        count,
        ROW_H,
        |s: &AppState, i| -> Cow<'_, str> { s.files[i].path.to_string_lossy() },
        with_line,
    );
    col()
        .key("file-list")
        .w_full()
        .h(ROW_H * SHOWN as f32)
        .scroll(ScrollSpec {
            stick_bottom: false,
        })
        .child(rows)
}

fn chosen_row(s: &AppState, file: &FileEntry) -> El {
    let t = &s.theme;
    let size = match file.size {
        Some(size) => body(outputs::fmt_size(size), t.muted),
        None => body("Not found", t.crimson),
    };
    let path = file.path.clone();
    line()
        .child(stretch(file.name(), t.ink))
        .child(size)
        .child(link(
            t,
            "Remove",
            format!("Remove {}", file.name()),
            move |s: &mut AppState| {
                if let Some(index) = s.files.iter().position(|f| f.path == path) {
                    s.remove_file(index);
                }
            },
        ))
}

fn options(s: &AppState) -> El {
    let t = &s.theme;
    let option = |key: &'static str, name: &'static str, on, enabled, flip: fn(&mut AppState)| {
        line()
            .child(body(name, t.ink).grow(1.0))
            .child(switch(t, name, on, enabled, flip).key(key))
    };
    let folder = match &s.output_folder {
        Some(folder) => folder.display().to_string(),
        None => "Next to each recording".into(),
    };
    card(
        t,
        vec![
            option(
                "timestamp-toggle",
                "Add timestamps",
                s.timestamps,
                true,
                |s| s.timestamps = !s.timestamps,
            ),
            option(
                "speaker-toggle",
                "Name the speakers",
                s.name_speakers && s.diarization_available,
                s.diarization_available,
                |s| s.name_speakers = !s.name_speakers,
            ),
            save_to(
                s,
                folder,
                s.output_folder.is_some(),
                |s| s.output_folder = None,
                AppState::choose_output_folder,
            ),
        ],
    )
}

/// "Save to", the folder, and the buttons that change it.
pub fn save_to(
    s: &AppState,
    folder: String,
    chosen: bool,
    reset: fn(&mut AppState),
    choose: fn(&mut AppState),
) -> El {
    let t = &s.theme;
    let mut row = line()
        .child(body("Save to", t.ink))
        .child(stretch(folder, t.muted));
    if chosen {
        row =
            row.child(link(t, "Use default", "Use the default folder", reset).key("folder-reset"));
    }
    row.child(button(t, "Change folder", ButtonKind::Plain, true, choose).key("change-folder"))
}

/// The right-hand word of a file row.
pub fn state_word(word: &'static str, color: rune::Color) -> El {
    strong(word, color).max_lines(1).shrink_by(0.0)
}
