//! Small platform services: opening files and folders, WAV playback, the Windows
//! app identity and window icon, and the processor check.

use std::path::Path;
#[cfg(not(windows))]
use std::process::Command;
use std::sync::{Arc, Mutex};

/// A string as Windows system calls take it: UTF-16 ending in a zero.
#[cfg(windows)]
fn wide(text: impl AsRef<std::ffi::OsStr>) -> Vec<u16> {
    use std::os::windows::ffi::OsStrExt;
    text.as_ref().encode_wide().chain([0]).collect()
}

pub fn set_app_identity() {
    #[cfg(windows)]
    {
        #[link(name = "shell32")]
        unsafe extern "system" {
            fn SetCurrentProcessExplicitAppUserModelID(id: *const u16) -> i32;
        }
        let id = wide("EasyScribe.App");
        // SAFETY: `id` ends in a zero and outlives the call.
        unsafe { SetCurrentProcessExplicitAppUserModelID(id.as_ptr()) };
    }
}

/// Give the window the EasyScribe logo in its title bar and on the taskbar.
/// Winit leaves the class's generic icon in place; the icon itself is already
/// embedded in the executable by `build.rs` as resource id 1.
#[cfg(windows)]
pub fn set_window_icon(window: &rune::WindowHandle) {
    let _ = window.with_raw_handle(|handle| {
        let rune::raw_window_handle::RawWindowHandle::Win32(win32) = handle.as_raw() else {
            return;
        };
        let hwnd = win32.hwnd.get() as *mut std::ffi::c_void;
        #[link(name = "user32")]
        unsafe extern "system" {
            fn LoadImageW(
                instance: *mut std::ffi::c_void,
                name: *const u16,
                kind: u32,
                cx: i32,
                cy: i32,
                flags: u32,
            ) -> *mut std::ffi::c_void;
            fn SendMessageW(
                hwnd: *mut std::ffi::c_void,
                message: u32,
                wparam: usize,
                lparam: isize,
            ) -> isize;
            fn GetSystemMetrics(index: i32) -> i32;
        }
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetModuleHandleW(name: *const u16) -> *mut std::ffi::c_void;
        }
        const IMAGE_ICON: u32 = 1;
        const LR_SHARED: u32 = 0x8000;
        const WM_SETICON: u32 = 0x0080;
        const ICON_SMALL: usize = 0;
        const ICON_BIG: usize = 1;
        const SM_CXICON: i32 = 11;
        const SM_CYICON: i32 = 12;
        const SM_CXSMICON: i32 = 49;
        const SM_CYSMICON: i32 = 50;
        for (which, width, height) in [
            (ICON_BIG, SM_CXICON, SM_CYICON),
            (ICON_SMALL, SM_CXSMICON, SM_CYSMICON),
        ] {
            // SAFETY: `hwnd` is the live window of this callback. The icon is shared, so
            // it stays valid after this block.
            unsafe {
                let icon = LoadImageW(
                    GetModuleHandleW(std::ptr::null()),
                    std::ptr::without_provenance(1), // MAKEINTRESOURCEW(1)
                    IMAGE_ICON,
                    GetSystemMetrics(width),
                    GetSystemMetrics(height),
                    LR_SHARED,
                );
                if !icon.is_null() {
                    SendMessageW(hwnd, WM_SETICON, which, icon as isize);
                }
            }
        }
    });
}

#[cfg(not(windows))]
pub fn set_window_icon(_window: &rune::WindowHandle) {}

pub fn open_path(path: &Path) -> Result<(), String> {
    #[cfg(windows)]
    {
        #[link(name = "shell32")]
        unsafe extern "system" {
            fn ShellExecuteW(
                hwnd: *mut std::ffi::c_void,
                operation: *const u16,
                file: *const u16,
                parameters: *const u16,
                directory: *const u16,
                show: i32,
            ) -> *mut std::ffi::c_void;
        }
        let (verb, file) = (wide("open"), wide(path));
        let (window, none) = (std::ptr::null_mut(), std::ptr::null());
        // SAFETY: both strings end in a zero and outlive the call; the other pointers may
        // be null. A result above 32 means success.
        let result = unsafe { ShellExecuteW(window, verb.as_ptr(), file.as_ptr(), none, none, 1) };
        if result as isize > 32 {
            Ok(())
        } else {
            Err(format!("Could not open {}", path.display()))
        }
    }
    #[cfg(not(windows))]
    {
        let opener = if cfg!(target_os = "macos") {
            "open"
        } else {
            "xdg-open"
        };
        Command::new(opener)
            .arg(path)
            .spawn()
            .map(|_| ())
            .map_err(|e| e.to_string())
    }
}

/// The sample currently playing in the naming panel. Holding `Arc<Player>`
/// lets the panel stop it when it closes; the playback thread owns the device
/// sink and exits after `sleep_until_end`.
static SAMPLE_PLAYER: Mutex<Option<Arc<rodio::Player>>> = Mutex::new(None);

pub fn play_wav(path: &Path) {
    stop_playback();
    let path = path.to_path_buf();
    let _ = std::thread::Builder::new()
        .name("SamplePlayback".into())
        .spawn(move || {
            let Ok(stream) = rodio::DeviceSinkBuilder::open_default_sink() else {
                return;
            };
            let player = Arc::new(rodio::Player::connect_new(stream.mixer()));
            if let Ok(mut current) = SAMPLE_PLAYER.lock() {
                *current = Some(player.clone());
            }
            let Ok(file) = std::fs::File::open(&path) else {
                return;
            };
            let Ok(decoder) = rodio::Decoder::try_from(file) else {
                return;
            };
            player.append(decoder);
            player.sleep_until_end();
            if let Ok(mut current) = SAMPLE_PLAYER.lock()
                && current
                    .as_ref()
                    .is_some_and(|playing| Arc::ptr_eq(playing, &player))
            {
                *current = None;
            }
        });
}

/// Stop the speaker sample, if one is playing. Called when the naming panel
/// closes so a clip never outlives the names it belongs to.
pub fn stop_playback() {
    if let Ok(mut current) = SAMPLE_PLAYER.lock()
        && let Some(player) = current.take()
    {
        player.stop();
    }
}

/// The CPU floor for the speech model's GGML build. Without these the first
/// decode dies with an illegal instruction on old x86 CPUs.
pub fn processor_problem() -> Option<String> {
    #[cfg(target_arch = "x86_64")]
    {
        let missing: Vec<&str> = [
            ("AVX2", std::is_x86_feature_detected!("avx2")),
            ("FMA", std::is_x86_feature_detected!("fma")),
            ("F16C", std::is_x86_feature_detected!("f16c")),
            ("BMI2", std::is_x86_feature_detected!("bmi2")),
        ]
        .into_iter()
        .filter_map(|(name, present)| (!present).then_some(name))
        .collect();
        (!missing.is_empty()).then(|| {
            format!(
                "This computer's processor is missing features EasyScribe needs ({}). Please use a newer computer or a CPU-only build of EasyScribe.",
                missing.join(", ")
            )
        })
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        None
    }
}
