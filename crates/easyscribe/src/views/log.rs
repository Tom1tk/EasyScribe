//! The log: technical lines, for when something goes wrong.

use rune::{El, ScrollSpec, col, row, text};

use super::full_page;
use crate::app::AppState;
use crate::theme::type_;
use crate::widgets::{ButtonKind, button, heading, panel};

pub fn view(s: &AppState) -> El {
    let t = &s.theme;
    let title = row()
        .w_full()
        .center_y()
        .child(heading(t, "Log").grow(1.0))
        .child(
            button(
                t,
                "Copy",
                ButtonKind::Plain,
                !s.log.is_empty(),
                |_: &mut AppState| {},
            )
            .on_press(|s: &mut AppState, tx: &mut rune::Tx| tx.copy(s.log.join("\n")))
            .key("copy-log"),
        );
    let rows = col().key("log-rows").w_full().virtual_rows(
        s.log.len().max(1),
        type_::MONO.line_height,
        |_: &AppState, i| i.to_string().into(),
        |s: &AppState, i| {
            let (words, ink) = match s.log.get(i) {
                Some(words) => (words.as_str(), s.theme.ink),
                None => ("Nothing has happened yet.", s.theme.muted),
            };
            text(words.to_owned())
                .font(type_::MONO)
                .color(ink)
                .w_full()
                .wrap_anywhere()
                .selectable(true)
                .selection_group(true)
        },
    );
    let lines = panel(t).grow(1.0).min_h(0.0).padding(4.0).child(
        col()
            .key("log-lines")
            .w_full()
            .grow(1.0)
            .min_h(0.0)
            .padding(12.0)
            .scroll(ScrollSpec { stick_bottom: true })
            .child(rows),
    );
    full_page("log", vec![title, lines])
}
