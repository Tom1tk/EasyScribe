//! The Settings window: "Speech" (what transcribes files), "AI agents" (agent
//! access and how to connect, see `docs/AGENT_API.md`) and "Privacy" (where
//! data is saved).

use easyscribe_core::gpu::SpeechDevice;
use rune::{Color, Cursor, El, ScrollSpec, col, row, text};

use crate::app::{AppState, SettingsTab};
use crate::theme::{C, metric, type_};
use crate::widgets::{body, heading, notice, panel, plain, radio, strong, switch};

pub fn settings_overlay(s: &AppState) -> El {
    let tab = match s.settings_tab {
        SettingsTab::Speech => speech_tab(s),
        SettingsTab::Agents => agents_tab(s),
        SettingsTab::Privacy => privacy_tab(s),
    };
    let card_body = col()
        .key("settings-card")
        .w(620.0)
        .radius(metric::RADIUS_LG)
        .fill(C.bg)
        .border(1.0, C.border)
        .shadow(18.0, 48.0, Color::BLACK.alpha(0.18))
        .padding(24.0)
        .pt(22.0)
        .pb(22.0)
        .gap(14.0)
        .child(heading("Settings"))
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
                .scroll(ScrollSpec::default())
                .child(tab),
        )
        .child(tab_buttons(s));

    // A column with padding, so a short window shrinks the card (down to the
    // scrolling tab content) instead of cutting it off.
    col()
        .key("settings-scrim")
        .pin(Some(0.0), Some(0.0), Some(0.0), Some(0.0))
        .padding(16.0)
        .fill(Color::BLACK.alpha(0.24))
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
    let tabs = [
        (SettingsTab::Speech, "Speech", "settings-tab-speech"),
        (SettingsTab::Agents, "AI agents", "settings-tab-agents"),
        (SettingsTab::Privacy, "Privacy", "settings-tab-privacy"),
    ];
    row()
        .key("settings-tabs")
        .role("tablist")
        .h(38.0)
        .radius(metric::RADIUS_MD)
        .fill(C.surface_alt)
        .padding(4.0)
        .gap(4.0)
        .self_start()
        .children(tabs.map(|(tab, label, key)| {
            let on = s.settings_tab == tab;
            let (fill, hover, ink) = if on {
                (C.teal, C.teal_hover, Color::WHITE)
            } else {
                (Color::TRANSPARENT, C.secondary_hover, C.ink)
            };
            row()
                .key(key)
                .role("tab")
                .label(label)
                .checked(on)
                .h(30.0)
                .px(16.0)
                .radius(8.0)
                .center()
                .fill(fill)
                .focusable(true)
                .hover(hover)
                .cursor(Cursor::Pointer)
                .focus_ring(2.0, 2.0, C.teal)
                .on_press(move |s: &mut AppState| s.set_settings_tab(tab))
                .child(strong(label, ink).max_lines(1))
        }))
}

/// The content of a tab, top to bottom.
fn tab_body(key: &'static str) -> El {
    col().key(key).w_full().gap(14.0)
}

/// Why the last change was not saved.
fn save_problem(s: &AppState) -> Option<El> {
    let note = s.settings_note.clone()?;
    Some(text(note).font(type_::SMALL).color(C.crimson).wrap())
}

/// The devices to choose from, each with its name and what to know about it.
fn devices(s: &AppState) -> Vec<(SpeechDevice, String, &'static str)> {
    let mut devices = vec![(
        SpeechDevice::Auto,
        "Auto".to_owned(),
        "Uses your separate graphics card if there is one, otherwise the processor.",
    )];
    if let Some(cards) = &s.cards {
        devices.extend(cards.iter().map(|card| {
            let about = if card.integrated {
                "Graphics built into the processor. Usually the slowest."
            } else {
                "Graphics card"
            };
            let name = card.name.clone();
            (SpeechDevice::Card(name.clone()), name, about)
        }));
        // A card that was removed stays visible, so the choice is never a mystery.
        if let SpeechDevice::Card(name) = &s.speech_device
            && !cards.iter().any(|card| card.name == *name)
        {
            devices.push((
                s.speech_device.clone(),
                name.clone(),
                "Not found on this computer. Auto is used instead.",
            ));
        }
    }
    devices.push((
        SpeechDevice::Processor,
        "Processor".to_owned(),
        "Works on every computer.",
    ));
    devices
}

fn speech_tab(s: &AppState) -> El {
    let choices = devices(s).into_iter().enumerate();
    let group = col()
        .key("speech-devices")
        .role("radiogroup")
        .label("Transcribe files with")
        .w_full()
        .gap(8.0)
        .focus_group()
        .children(choices.map(|(index, (device, title, about))| {
            let name = format!("{title}. {about}");
            radio(name, s.speech_device == device, C.teal, C.teal_soft)
                .key(format!("speech-device-{index}"))
                .w_full()
                .py(10.0)
                .px(14.0)
                .radius(metric::RADIUS_MD)
                .on_press(move |s: &mut AppState| s.choose_speech_device(device.clone()))
                .child(strong(title, C.ink).wrap())
                .child(body(about, C.muted).wrap())
        }));
    let note = if s.cards.is_some() {
        "A change applies from the next file. If a graphics card fails, the processor takes over. Live words always use the processor."
    } else {
        "Looking for graphics cards…"
    };
    tab_body("settings-speech")
        // Room for the focus ring inside the scrolling area.
        .padding(4.0)
        .child(strong("Transcribe files with", C.ink))
        .child(group)
        .children(save_problem(s))
        .child(body(note, C.muted).wrap())
}

fn agents_tab(s: &AppState) -> El {
    const NAME: &str = "Let AI agents use EasyScribe";
    let toggle = row()
        .key("agent-access")
        .gap(10.0)
        .center_y()
        .child(
            switch(NAME, s.agent_access, true, AppState::toggle_agent_access)
                .key("agent-access-checkbox"),
        )
        .child(
            strong(NAME, C.ink)
                .cursor(Cursor::Pointer)
                .on_press(AppState::toggle_agent_access),
        );
    let state = if s.agent_access {
        notice("Agent access is on.", C.green_soft, C.green_ink)
    } else {
        notice(
            "Agent access is off. Agents that connect are asked to check with you first.",
            C.surface_alt,
            C.muted,
        )
    };
    let command = text(s.agent_command())
        .font(type_::MONO)
        .color(C.ink)
        .wrap_anywhere()
        .selectable(true);
    let path_note = if s.agent_copy.is_some() {
        "This path stays the same when you update or move EasyScribe."
    } else {
        "If you move EasyScribe, update the path in your AI app."
    };
    tab_body("settings-agents")
        .child(toggle)
        .children(save_problem(s))
        .child(body("AI apps on this computer, such as Claude, can then transcribe audio and video files, choose the same options you can, and read the technical logs. They connect to EasyScribe directly on this computer. Nothing goes online.", C.muted).wrap())
        .child(state.key("agent-access-state"))
        .child(
            col()
                .w_full()
                .gap(4.0)
                .child(strong("Connect an AI app", C.ink))
                .child(body("Add EasyScribe as an MCP server in your AI app, with this command:", C.muted).wrap()),
        )
        .child(
            col()
                .w_full()
                .gap(6.0)
                .child(
                    panel()
                        .key("agent-command")
                        .radius(metric::RADIUS_MD)
                        .padding(12.0)
                        .child(command),
                )
                .child(text(path_note).font(type_::SMALL).color(C.muted)),
        )
}

fn privacy_tab(s: &AppState) -> El {
    let recordings = s.paths.default_recordings_dir.display();
    let logs = s.paths.logs_dir.display();
    let rows = [
        ("Transcripts", "Next to each recording, or in the folder you choose.".to_owned()),
        ("Recordings", format!("{recordings}, or the folder you choose.")),
        ("Temporary audio", "Deleted after each file, and again when EasyScribe closes.".to_owned()),
        ("Technical logs", format!("{logs}\nFile names and progress only, never the transcript text. Only the last 10 are kept.")),
        ("AI agents", "Only when you turn on agent access. Agents get transcripts on this computer, through EasyScribe's own connection. Nothing goes online.".to_owned()),
    ]
    .map(|(title, about)| {
        row()
            .w_full()
            .gap(16.0)
            .items_start()
            .child(strong(title, C.ink).w(150.0))
            .child(body(about, C.muted).grow(1.0).wrap_anywhere())
    });
    tab_body("settings-privacy")
        .child(notice("EasyScribe works fully offline. It never connects to the internet. Nothing is uploaded, shared or tracked. There are no accounts, analytics or update checks.", C.green_soft, C.green_ink))
        .child(strong("Where your data is saved", C.ink))
        .child(panel().padding(16.0).child(col().w_full().gap(10.0).children(rows)))
        .child(body("To remove everything, delete the transcripts you made and the EasyScribe folder. Nothing is stored anywhere else.", C.muted).wrap())
}

/// The tab's buttons, kept in view under the scrolling content.
fn tab_buttons(s: &AppState) -> El {
    let first = match s.settings_tab {
        SettingsTab::Speech => None,
        SettingsTab::Agents => {
            let label = if s.settings_copied {
                "Copied"
            } else {
                "Copy setup"
            };
            Some(
                plain(label, |_| {})
                    .on_press(|s: &mut AppState, tx: &mut rune::Tx| {
                        tx.copy(s.agent_config());
                        s.settings_copied = true;
                    })
                    .key("copy-agent-setup"),
            )
        }
        SettingsTab::Privacy => Some(plain("Open logs folder", AppState::open_logs_folder)),
    };
    row()
        .w_full()
        .justify_end()
        .gap(8.0)
        .pt(4.0)
        .children(first)
        .child(plain("Close", AppState::close_settings).key("close-settings"))
}
