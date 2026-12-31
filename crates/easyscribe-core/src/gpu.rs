//! Names of the graphics cards, for the choice in Settings. The speech program
//! can use one card only by its Vulkan number, and it does not report names.

use std::ffi::{CStr, c_char, c_void};
use std::path::Path;
use std::sync::OnceLock;

use crate::{Paths, Result};

/// What decodes files.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum SpeechDevice {
    /// A separate graphics card if there is one, otherwise the processor.
    #[default]
    Auto,
    Processor,
    /// A graphics card, by name: its number can change between starts.
    Card(String),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Card {
    /// Position in Vulkan's own list, as `GGML_VK_VISIBLE_DEVICES` counts.
    pub index: usize,
    pub name: String,
    /// Built into the processor, not a separate card.
    pub integrated: bool,
}

/// The graphics cards of this computer, read once. The first call can take a
/// moment, because it wakes a sleeping card.
pub fn cards(paths: &Paths) -> &'static [Card] {
    static CARDS: OnceLock<Vec<Card>> = OnceLock::new();
    CARDS.get_or_init(|| {
        read_cards(paths.openasr_bin.parent()).unwrap_or_else(|error| {
            log::info!("No list of graphics cards: {error}");
            Vec::new()
        })
    })
}

type Handle = *mut c_void;
type CreateInstance =
    unsafe extern "system" fn(*const InstanceInfo, *const c_void, *mut Handle) -> i32;
type DestroyInstance = unsafe extern "system" fn(Handle, *const c_void);
type ListDevices = unsafe extern "system" fn(Handle, *mut u32, *mut Handle) -> i32;
type DeviceProperties = unsafe extern "system" fn(Handle, *mut Properties);

/// `VkInstanceCreateInfo`, with nothing asked for.
#[repr(C)]
struct InstanceInfo {
    kind: i32,
    next: *const c_void,
    flags: u32,
    app: *const c_void,
    layer_count: u32,
    layers: *const c_void,
    extension_count: u32,
    extensions: *const c_void,
}

/// The start of `VkPhysicalDeviceProperties`. The rest is limits, 824 bytes in
/// all, so `rest` leaves more room than Vulkan writes.
#[repr(C, align(8))]
struct Properties {
    versions_and_ids: [u32; 4],
    kind: i32,
    name: [c_char; 256],
    rest: [u8; 1024],
}

fn read_cards(engine_dir: Option<&Path>) -> Result<Vec<Card>> {
    const FILE: &str = if cfg!(windows) {
        "vulkan-1.dll"
    } else {
        "libvulkan.so.1"
    };
    const KIND_INSTANCE_INFO: i32 = 1;
    const INTEGRATED: i32 = 1;
    const SEPARATE: i32 = 2;
    let failed = |what: String| crate::Error::Transcription(what);

    // The speech program loads the file beside it first, so read the same one:
    // the numbers must match.
    let beside = engine_dir
        .map(|dir| dir.join(FILE))
        .filter(|file| file.is_file());
    let file = beside.unwrap_or_else(|| FILE.into());
    let mut found = Vec::new();
    // SAFETY: the signatures and structs above are Vulkan 1.0's, and every
    // handle is used before the instance is destroyed.
    unsafe {
        let library = libloading::Library::new(&file).map_err(|e| failed(e.to_string()))?;
        // Never unloaded: some graphics drivers crash when they are.
        let library = Box::leak(Box::new(library));
        let missing = |e: libloading::Error| failed(e.to_string());
        let create = library
            .get::<CreateInstance>(b"vkCreateInstance\0")
            .map_err(missing)?;
        let destroy = library
            .get::<DestroyInstance>(b"vkDestroyInstance\0")
            .map_err(missing)?;
        let list = library
            .get::<ListDevices>(b"vkEnumeratePhysicalDevices\0")
            .map_err(missing)?;
        let read = library
            .get::<DeviceProperties>(b"vkGetPhysicalDeviceProperties\0")
            .map_err(missing)?;

        let info = InstanceInfo {
            kind: KIND_INSTANCE_INFO,
            ..std::mem::zeroed()
        };
        let mut instance = std::ptr::null_mut();
        let code = create(&info, std::ptr::null(), &mut instance);
        if code != 0 {
            return Err(failed(format!("Vulkan did not start ({code})")));
        }
        let mut count = 0;
        list(instance, &mut count, std::ptr::null_mut());
        let mut devices = vec![std::ptr::null_mut(); count as usize];
        list(instance, &mut count, devices.as_mut_ptr());
        for (index, device) in devices.into_iter().take(count as usize).enumerate() {
            let mut properties: Properties = std::mem::zeroed();
            read(device, &mut properties);
            // The others are emulated or virtual cards.
            if matches!(properties.kind, INTEGRATED | SEPARATE) {
                found.push(Card {
                    index,
                    name: CStr::from_ptr(properties.name.as_ptr())
                        .to_string_lossy()
                        .trim()
                        .to_owned(),
                    integrated: properties.kind == INTEGRATED,
                });
            }
        }
        destroy(instance, std::ptr::null());
    }
    Ok(first_of_each_name(found))
}

/// One card can be listed by two drivers, and the choice is by name.
fn first_of_each_name(cards: Vec<Card>) -> Vec<Card> {
    let mut names = std::collections::HashSet::new();
    cards
        .into_iter()
        .filter(|card| names.insert(card.name.clone()))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_card_listed_twice_keeps_its_first_number() {
        let card = |index, name: &str| Card {
            index,
            name: name.into(),
            integrated: false,
        };
        let cards = first_of_each_name(vec![card(0, "A"), card(1, "B"), card(2, "A")]);
        assert_eq!(cards, [card(0, "A"), card(1, "B")]);
    }

    /// Needs no card: it must return, with names, whatever the computer has.
    #[test]
    fn reading_the_cards_is_safe_on_any_computer() {
        for card in read_cards(None).unwrap_or_default() {
            println!("{card:?}");
            assert!(!card.name.is_empty());
        }
    }
}
