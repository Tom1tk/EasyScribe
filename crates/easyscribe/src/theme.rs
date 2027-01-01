//! The palette, type scale and shared metrics. The light theme is fixed:
//! the product has no dark mode, so no OS appearance is consulted.

use std::sync::LazyLock;

use rune::Color;
use rune::tok::{Family, TextStyle};

macro_rules! palette {
    ($($name:ident $rgb:literal)*) => {
        pub struct Palette { $(pub $name: Color),* }
        /// The colours of the window.
        pub static C: LazyLock<Palette> = LazyLock::new(|| Palette { $($name: Color::srgb($rgb)),* });
    };
}

palette! {
    bg 0xF4F6FB
    surface 0xFFFFFF
    surface_alt 0xEEF1F7
    border 0xDCE1EC
    border_strong 0xC3CAD9
    ink 0x131A2B
    muted 0x55607A
    faint 0x9AA3B8
    secondary 0xE8ECF4
    secondary_hover 0xDCE1EC
    teal 0x0B7A75
    teal_hover 0x08625E
    teal_soft 0xDDF3F1
    teal_ink 0x075E5A
    coral 0xC8402A
    coral_hover 0xA8341F
    coral_soft 0xFDE7E1
    coral_ink 0xA3341C
    amber 0xB87400
    amber_ink 0x8A5300
    green_soft 0xE1F4E8
    green_ink 0x16613A
    crimson 0xA61F35
    crimson_soft 0xFCE8EB
}

pub mod type_ {
    use super::*;

    pub const HEADING: TextStyle = TextStyle::new(22.0, 700.0).lh(30.0);
    pub const TAB: TextStyle = TextStyle::new(18.0, 400.0).lh(24.0);
    pub const TAB_ON: TextStyle = TextStyle::new(18.0, 700.0).lh(24.0);
    pub const TITLE: TextStyle = TextStyle::new(15.0, 700.0).lh(21.0);
    pub const BIG: TextStyle = TextStyle::new(16.0, 400.0).lh(23.0);
    pub const BIG_STRONG: TextStyle = TextStyle::new(16.0, 700.0).lh(23.0);
    pub const BODY: TextStyle = TextStyle::new(14.0, 400.0).lh(20.0);
    pub const STRONG: TextStyle = TextStyle::new(14.0, 700.0).lh(20.0);
    pub const SMALL: TextStyle = TextStyle::new(13.0, 400.0).lh(18.5);
    pub const LIVE: TextStyle = TextStyle::new(17.0, 400.0).lh(29.0);
    pub const MONO: TextStyle = TextStyle::new(13.0, 400.0)
        .lh(20.0)
        .family(Family::SystemMono);
    pub const TIMER: TextStyle = TextStyle::new(36.0, 700.0)
        .lh(44.0)
        .family(Family::SystemMono);
}

pub mod metric {
    pub const GUTTER: f32 = 24.0;
    pub const RADIUS_SM: f32 = 6.0;
    pub const RADIUS_MD: f32 = 8.0;
    pub const RADIUS_LG: f32 = 12.0;
}
