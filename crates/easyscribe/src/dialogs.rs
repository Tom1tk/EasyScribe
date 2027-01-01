//! Native file/folder pickers and message dialogs.
//!
//! File/folder selection uses Rusty File Dialog. It opens the
//! system's own dialogs; on Linux through the desktop portal. Headless tests never call these functions.

use std::path::{Path, PathBuf};

use easyscribe_core::config::SUPPORTED_EXTENSIONS;
use rfd::{MessageButtons, MessageDialog, MessageDialogResult, MessageLevel};

pub fn pick_files() -> Vec<PathBuf> {
    rfd::FileDialog::new()
        .set_title("Choose recordings to transcribe")
        .add_filter("Audio and video files", SUPPORTED_EXTENSIONS)
        .add_filter("All files", &["*"])
        .pick_files()
        .unwrap_or_default()
}

pub fn pick_folder(title: &str, initial: Option<&Path>) -> Option<PathBuf> {
    let mut dialog = rfd::FileDialog::new().set_title(title);
    if let Some(initial) = initial {
        dialog = dialog.set_directory(initial);
    }
    dialog.pick_folder()
}

fn message(
    level: MessageLevel,
    buttons: MessageButtons,
    title: &str,
    text: &str,
) -> MessageDialogResult {
    MessageDialog::new()
        .set_title(title)
        .set_description(text)
        .set_level(level)
        .set_buttons(buttons)
        .show()
}

pub fn info(title: &str, text: &str) {
    message(MessageLevel::Info, MessageButtons::Ok, title, text);
}

pub fn error(title: &str, text: &str) {
    message(MessageLevel::Error, MessageButtons::Ok, title, text);
}

pub fn confirm(title: &str, text: &str) -> bool {
    let answer = message(MessageLevel::Warning, MessageButtons::YesNo, title, text);
    matches!(answer, MessageDialogResult::Yes)
}
