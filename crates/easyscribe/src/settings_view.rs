//! The Settings window: "Speech" (what transcribes files), "AI agents" (agent
//! access and how to connect, see `docs/AGENT_API.md`) and "Privacy" (where
//! data is saved).

use easyscribe_core::gpu::SpeechDevice;
use rune::{Color, Cursor, El, ScrollSpec, col, row, text};

use crate::app::{AppState, SettingsTab};
use crate::theme::{metric, type_};
use crate::widgets::{ButtonKind, button, switch};

pub fn settings_overlay(s: &AppState) -> El {
    let t = &s.theme;
    let body = match s.settings_tab {
        SettingsTab::Speech => speech_tab(s),
        SettingsTab::Agents => agents_tab(s),
        SettingsTab::Privacy => privacy_tab(s),
    };
    let card_body = col()
        .key("settings-card")
        .w(620.0)
        .radius(metric::RADIUS_LG)
        .fill(t.bg)
        .border(1.0, t.border)
        .shadow(18.0, 48.0, Color::BLACK.alpha(0.18))
        .padding(24.0)
        .pt(22.0)
        .pb(22.0)
        .gap(14.0)
        .child(text("Settings").font(type_::HEADING).color(t.ink))
        .min_h(0.0)
        .shrink()
        .child(tab_switch(s))
        // Short windows scroll the tab content; the title, tabs and buttons stay.
        .child(
            col()
                .key("settings-body")
                .w_full()
                .min_h(0.0)
                .shrink()
                .scroll(ScrollSpec {
                    stick_bottom: false,
                })
                .child(body),
        )
        .child(tab_buttons(s));

    // A column with padding, so a short window shrinks the card (down to the
    // scrolling tab content) instead of cutting it off.
    col()
        .key("settings-scrim")
        .pin(Some(0.0), Some(0.0), Some(0.0), Some(0.0))
        .padding(16.0)
        .fill(t.scrim)
        .center()
        .modal(true, |s: &mut AppState| s.close_settings())
        .on_press(|s: &mut AppState| s.close_settings())
        .child(
            col()
                .min_h(0.0)
                .shrink()
                .on_press(|_: &mut AppState| {})
                .child(card_body),
        )
}

fn tab_switch(s: &AppState) -> El {
    let t = &s.theme;
    let mut container = row()
        .key("settings-tabs")
        .role("tablist")
        .h(38.0)
        .radius(metric::RADIUS_MD)
        .fill(t.surface_alt)
        .padding(4.0)
        .gap(4.0)
        .self_start();
    for (tab, label, key) in [
        (SettingsTab::Speech, "Speech", "settings-tab-speech"),
        (SettingsTab::Agents, "AI agents", "settings-tab-agents"),
        (SettingsTab::Privacy, "Privacy", "settings-tab-privacy"),
    ] {
        let selected = s.settings_tab == tab;
        let segment = row()
            .key(key)
            .role("tab")
            .label(label)
            .checked(selected)
            .h(30.0)
            .px(16.0)
            .radius(8.0)
            .center()
            .fill(if selected { t.teal } else { Color::TRANSPARENT })
            .focusable(true)
            .hover(if selected {
                t.teal_hover
            } else {
                t.secondary_hover
            })
            .cursor(Cursor::Pointer)
            .focus_ring(2.0, 2.0, t.teal)
            .on_press(move |s: &mut AppState| s.set_settings_tab(tab));
        container = container.child(
            segment.child(
                text(label.to_owned())
                    .font(type_::STRONG)
                    .color(if selected { Color::WHITE } else { t.ink })
                    .max_lines(1),
            ),
        );
    }
    container
}

/// Why the last change was not saved.
fn save_problem(s: &AppState) -> Option<El> {
    let note = s.settings_note.clone()?;
    Some(text(note).font(type_::SMALL).color(s.theme.crimson).wrap())
}

fn speech_tab(s: &AppState) -> El {
    let t = &s.theme;
    let cards = s.cards.as_deref().unwrap_or_default();
    let mut choices = vec![(
        SpeechDevice::Auto,
        "Auto".to_owned(),
        "Uses your separate graphics card if there is one, otherwise the processor.",
    )];
    choices.extend(cards.iter().map(|card| {
        let about = if card.integrated {
            "Graphics built into the processor. Usually the slowest."
        } else {
            "Graphics card"
        };
        (
            SpeechDevice::Card(card.name.clone()),
            card.name.clone(),
            about,
        )
    }));
    // A card that was removed stays visible, so the choice is never a mystery.
    if let (SpeechDevice::Card(name), Some(_)) = (&s.speech_device, &s.cards)
        && !cards.iter().any(|card| card.name == *name)
    {
        choices.push((
            s.speech_device.clone(),
            name.clone(),
            "Not found on this computer. Auto is used instead.",
        ));
    }
    choices.push((
        SpeechDevice::Processor,
        "Processor".to_owned(),
        "Works on every computer.",
    ));

    let mut group = col()
        .key("speech-devices")
        .role("radiogroup")
        .label("Transcribe files with")
        .w_full()
        .gap(8.0)
        .focus_group();
    for (index, (device, title, about)) in choices.into_iter().enumerate() {
        group = group.child(device_choice(s, index, device, title, about));
    }

    let mut tab = col()
        .key("settings-speech")
        .w_full()
        .gap(14.0)
        // Room for the focus ring inside the scrolling area.
        .padding(4.0)
        .child(
            text("Transcribe files with")
                .font(type_::STRONG)
                .color(t.ink),
        )
        .child(group);
    if let Some(note) = save_problem(s) {
        tab = tab.child(note);
    }
    tab.child(
        text(if s.cards.is_some() {
            "A change applies from the next file. If a graphics card fails, the processor takes over. Live words always use the processor."
        } else {
            "Looking for graphics cards…"
        })
        .font(type_::BODY)
        .color(t.muted)
        .wrap(),
    )
}

fn device_choice(
    s: &AppState,
    index: usize,
    device: SpeechDevice,
    title: String,
    about: &'static str,
) -> El {
    let t = &s.theme;
    let on = s.speech_device == device;
    let (border, line, fill) = if on {
        (2.0, t.teal, t.teal_soft)
    } else {
        (1.0, t.border, t.surface)
    };
    let choice = col()
        .key(format!("speech-device-{index}"))
        .role("radio")
        .label(format!("{title}. {about}"))
        .checked(on)
        .focusable(true)
        .w_full()
        .py(10.0)
        .px(14.0)
        .radius(metric::RADIUS_MD)
        .fill(fill)
        .border(border, line)
        .cursor(Cursor::Pointer)
        .focus_ring(2.0, 2.0, t.teal)
        .hover(if on { fill } else { t.surface_alt })
        .on_press(move |s: &mut AppState| s.choose_speech_device(device.clone()))
        .child(text(title).font(type_::STRONG).color(t.ink).wrap());
    choice.child(text(about).font(type_::BODY).color(t.muted).wrap())
}

fn agents_tab(s: &AppState) -> El {
    let t = &s.theme;
    let on = s.agent_access;
    let toggle = row()
        .key("agent-access")
        .gap(10.0)
        .center_y()
        .child(
            switch(
                t,
                "Let AI agents use EasyScribe",
                on,
                true,
                AppState::toggle_agent_access,
            )
            .key("agent-access-checkbox"),
        )
        .child(
            text("Let AI agents use EasyScribe")
                .font(type_::STRONG)
                .color(t.ink)
                .cursor(Cursor::Pointer)
                .on_press(|s: &mut AppState| s.toggle_agent_access()),
        );

    let (state_fill, state_ink, state_text) = if on {
        (t.green_soft, t.green_ink, "Agent access is on.")
    } else {
        (
            t.surface_alt,
            t.muted,
            "Agent access is off. Agents that connect are asked to check with you first.",
        )
    };

    let mut tab = col()
        .key("settings-agents")
        .w_full()
        .gap(14.0)
        .child(toggle);
    if let Some(note) = save_problem(s) {
        tab = tab.child(note);
    }
    tab.child(
        text("AI apps on this computer, such as Claude, can then transcribe audio and video files, choose the same options you can, and read the technical logs. They connect to EasyScribe directly on this computer. Nothing goes online.")
            .font(type_::BODY)
            .color(t.muted)
            .wrap(),
    )
    .child(
        col()
            .key("agent-access-state")
            .w_full()
            .radius(metric::RADIUS_MD)
            .fill(state_fill)
            .padding(10.0)
            .px(12.0)
            .child(text(state_text).font(type_::BODY).color(state_ink).wrap()),
    )
    .child(
        col()
            .w_full()
            .gap(4.0)
            .child(text("Connect an AI app").font(type_::STRONG).color(t.ink))
            .child(
                text("Add EasyScribe as an MCP server in your AI app, with this command:")
                    .font(type_::BODY)
                    .color(t.muted)
                    .wrap(),
            ),
    )
    .child(
        col()
            .w_full()
            .gap(6.0)
            .child(
                col()
                    .key("agent-command")
                    .w_full()
                    .radius(metric::RADIUS_MD)
                    .fill(t.surface)
                    .border(1.0, t.border)
                    .padding(12.0)
                    .child(
                        text(s.agent_command())
                            .font(type_::MONO)
                            .color(t.ink)
                            .wrap_anywhere()
                            .selectable(true),
                    ),
            )
            .child(
                text(if s.agent_copy.is_some() {
                    "This path stays the same when you update or move EasyScribe."
                } else {
                    "If you move EasyScribe, update the path in your AI app."
                })
                .font(type_::SMALL)
                .color(t.muted),
            ),
    )
}

fn privacy_tab(s: &AppState) -> El {
    let t = &s.theme;
    let logs = s.paths.logs_dir.display().to_string();
    let recordings = s.paths.default_recordings_dir.display().to_string();

    let mut rows = col().w_full().gap(10.0);
    for (title, body) in [
        (
            "Transcripts",
            "Next to each recording, or in the folder you choose.".to_owned(),
        ),
        (
            "Recordings",
            format!("{recordings}, or the folder you choose."),
        ),
        (
            "Temporary audio",
            "Deleted after each file, and again when EasyScribe closes.".to_owned(),
        ),
        (
            "Technical logs",
            format!(
                "{logs}\nFile names and progress only, never the transcript text. Only the last 10 are kept."
            ),
        ),
        (
            "AI agents",
            "Only when you turn on agent access. Agents get transcripts on this computer, through EasyScribe's own connection. Nothing goes online.".to_owned(),
        ),
    ] {
        rows = rows.child(
            row()
                .w_full()
                .gap(16.0)
                .items_start()
                .child(
                    text(title.to_owned())
                        .font(type_::STRONG)
                        .color(t.ink)
                        .w(150.0),
                )
                .child(
                    text(body)
                        .font(type_::BODY)
                        .color(t.muted)
                        .grow(1.0)
                        .wrap_anywhere(),
                ),
        );
    }

    col()
        .key("settings-privacy")
        .w_full()
        .gap(14.0)
        .child(
            col()
                .w_full()
                .radius(metric::RADIUS_MD)
                .fill(t.green_soft)
                .padding(10.0)
                .px(12.0)
                .child(
                    text("EasyScribe works fully offline. It never connects to the internet. Nothing is uploaded, shared or tracked. There are no accounts, analytics or update checks.")
                        .font(type_::BODY)
                        .color(t.green_ink)
                        .wrap(),
                ),
        )
        .child(text("Where your data is saved").font(type_::STRONG).color(t.ink))
        .child(
            col()
                .w_full()
                .radius(metric::RADIUS_LG)
                .fill(t.surface)
                .border(1.0, t.border)
                .padding(16.0)
                .child(rows),
        )
        .child(
            text("To remove everything, delete the transcripts you made and the EasyScribe folder. Nothing is stored anywhere else.")
                .font(type_::BODY)
                .color(t.muted)
                .wrap(),
        )
}

/// The tab's buttons, kept in view under the scrolling content.
fn tab_buttons(s: &AppState) -> El {
    let t = &s.theme;
    let first = match s.settings_tab {
        SettingsTab::Speech => None,
        SettingsTab::Agents => Some(
            button(
                t,
                if s.settings_copied {
                    "Copied"
                } else {
                    "Copy setup"
                },
                ButtonKind::Plain,
                true,
                |_: &mut AppState| {},
            )
            .on_press(|s: &mut AppState, tx: &mut rune::Tx| {
                tx.copy(s.agent_config());
                s.settings_copied = true;
            })
            .key("copy-agent-setup"),
        ),
        SettingsTab::Privacy => Some(button(
            t,
            "Open logs folder",
            ButtonKind::Plain,
            true,
            |s: &mut AppState| s.open_logs_folder(),
        )),
    };
    let mut buttons = row().w_full().justify_end().gap(8.0).pt(4.0);
    if let Some(first) = first {
        buttons = buttons.child(first);
    }
    buttons.child(close_button(s))
}

fn close_button(s: &AppState) -> El {
    button(
        &s.theme,
        "Close",
        ButtonKind::Plain,
        true,
        |s: &mut AppState| s.close_settings(),
    )
    .key("close-settings")
}
