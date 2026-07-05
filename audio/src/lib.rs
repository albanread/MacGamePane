//! Portable (non-Cocoa-touching) audio half of MacGamePane: a software SFX
//! synthesizer, an ABC-notation tune parser, and WAV/SMF file I/O.
//!
//! Ported from MacModula2's `Audio.mod`/`Abc.mod`/`WavFile.mod`/
//! `SmfFile.mod` (see `library/sharedmod/` and `library/shareddef/` in the
//! MacModula2 sister repo). [`synth`] renders sound effects and tones to a
//! PCM buffer; [`abc`] parses ABC music notation into timed MIDI events;
//! [`wav`] and [`smf`] read/write the two on-disk formats those two
//! subsystems produce.

pub mod abc;
pub mod playback;
pub mod smf;
pub mod synth;
pub mod voice;
pub mod wav;
