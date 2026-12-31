//! The palette, type scale and shared metrics. The light theme is fixed:
//! the product has no dark mode, so no OS appearance is consulted.

use rune::Color;
use rune::tok::{Family, TextStyle};

pub fn hx(value: &str) -> Color {
    rune::color::hex(value).expect("valid theme hex")
}

#[derive(Clone, Debug)]
pub struct Theme {
    pub bg: Color,
    pub surface: Color,
    pub surface_alt: Color,
    pub border: Color,
    pub border_strong: Color,
    pub ink: Color,
    pub muted: Color,
    pub faint: Color,
    pub secondary: Color,
    pub secondary_hover: Color,

    pub teal: Color,
    pub teal_hover: Color,
    pub teal_soft: Color,
    pub teal_ink: Color,

    pub coral: Color,
    pub coral_hover: Color,
    pub coral_soft: Color,
    pub coral_ink: Color,

    pub amber: Color,
    pub amber_ink: Color,

    pub green_soft: Color,
    pub green_ink: Color,

    pub crimson: Color,
    pub crimson_soft: Color,

    pub shadow: Color,
    pub scrim: Color,
}

impl Default for Theme {
    fn default() -> Self {
        Self {
            bg: hx("#F4F6FB"),
            surface: hx("#FFFFFF"),
            surface_alt: hx("#EEF1F7"),
            border: hx("#DCE1EC"),
            border_strong: hx("#C3CAD9"),
            ink: hx("#131A2B"),
            muted: hx("#55607A"),
            faint: hx("#9AA3B8"),
            secondary: hx("#E8ECF4"),
            secondary_hover: hx("#DCE1EC"),
            teal: hx("#0B7A75"),
            teal_hover: hx("#08625E"),
            teal_soft: hx("#DDF3F1"),
            teal_ink: hx("#075E5A"),
            coral: hx("#C8402A"),
            coral_hover: hx("#A8341F"),
            coral_soft: hx("#FDE7E1"),
            coral_ink: hx("#A3341C"),
            amber: hx("#B87400"),
            amber_ink: hx("#8A5300"),
            green_soft: hx("#E1F4E8"),
            green_ink: hx("#16613A"),
            crimson: hx("#A61F35"),
            crimson_soft: hx("#FCE8EB"),
            shadow: hx("#131A2B").alpha(0.055),
            scrim: Color {
                r: 0.0,
                g: 0.0,
                b: 0.0,
                a: 0.24,
            },
        }
    }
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
