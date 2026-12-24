//! Text on top of the picture: titles and the names of players.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::StageProject;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TitleFont {
    /// The pixel letters of the game.
    #[default]
    Minecraft,
    Plain,
    /// A `.ttf` or `.otf` file, named in [`Title::font_file`].
    File,
}

impl TitleFont {
    pub const ALL: [Self; 3] = [Self::Minecraft, Self::Plain, Self::File];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Minecraft => "Minecraft",
            Self::Plain => "Plain",
            Self::File => "Font file",
        }
    }
}

/// Text that is shown for a while.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Title {
    pub id: String,
    pub text: String,
    pub start_secs: f64,
    pub end_secs: f64,
    /// Where the middle of the text is, from 0 at the left to 1 at the right.
    pub x: f32,
    /// From 0 at the top to 1 at the bottom.
    pub y: f32,
    /// Height of a line as a share of the picture's height.
    pub size: f32,
    pub color: [u8; 3],
    pub font: TitleFont,
    pub font_file: Option<PathBuf>,
    /// How long the text takes to appear, and again to vanish.
    pub fade_secs: f64,
    pub shadow: bool,
}

impl Default for Title {
    fn default() -> Self {
        Self {
            id: String::new(),
            text: "Title".into(),
            start_secs: 0.0,
            end_secs: 4.0,
            x: 0.5,
            y: 0.5,
            size: 0.12,
            color: [255; 3],
            font: TitleFont::Minecraft,
            font_file: None,
            fade_secs: 0.5,
            shadow: true,
        }
    }
}

impl Title {
    /// How visible the title is at `time`, from 0 to 1.
    pub fn opacity(&self, time: f64) -> f32 {
        if time < self.start_secs || time >= self.end_secs {
            return 0.0;
        }
        let fade = self
            .fade_secs
            .min((self.end_secs - self.start_secs) * 0.5)
            .max(0.0);
        if fade < 1e-6 {
            return 1.0;
        }
        let edge = (time - self.start_secs).min(self.end_secs - time);
        (edge / fade).clamp(0.0, 1.0) as f32
    }

    /// Whether every number makes sense.
    pub fn is_valid(&self) -> bool {
        let shares = [self.x, self.y, self.size];
        self.start_secs.is_finite()
            && self.end_secs.is_finite()
            && self.fade_secs.is_finite()
            && self.start_secs >= 0.0
            && self.end_secs > self.start_secs
            && self.fade_secs >= 0.0
            && shares.iter().all(|share| (0.0..=1.0).contains(share))
            && self.size >= 0.005
    }
}

impl StageProject {
    /// Adds a title at the playhead. `None` at the very end of the video.
    pub fn add_title(&mut self) -> Option<usize> {
        let start = self.timeline.snap_time(self.timeline.playhead_secs);
        let end = (start + 4.0).min(self.timeline.target_duration_secs);
        if end - start < self.timeline.frame_duration() {
            return None;
        }
        self.titles.push(Title {
            id: self.new_title_id(),
            start_secs: start,
            end_secs: end,
            ..Title::default()
        });
        Some(self.titles.len() - 1)
    }

    pub fn new_title_id(&self) -> String {
        let taken = |id: &String| self.titles.iter().any(|title| title.id == *id);
        (1..)
            .map(|number| format!("title_{number}"))
            .find(|id| !taken(id))
            .unwrap_or_default()
    }
}

/// The part of a picture that text covers, as sRGB with the color multiplied by alpha.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct OverlayPicture {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn titles_fade_at_both_ends() {
        let title = Title {
            start_secs: 1.0,
            end_secs: 3.0,
            fade_secs: 0.5,
            ..Title::default()
        };
        let seen = [0.9, 1.0, 1.25, 2.0, 2.75, 3.0].map(|time| title.opacity(time));
        assert_eq!(seen, [0.0, 0.0, 0.5, 1.0, 0.5, 0.0]);
        let sudden = Title {
            fade_secs: 0.0,
            ..title.clone()
        };
        assert_eq!(sudden.opacity(1.0), 1.0);
        // A fade never takes longer than half of the time.
        let short = Title {
            fade_secs: 9.0,
            ..title
        };
        assert_eq!(short.opacity(2.0), 1.0);
    }
}
