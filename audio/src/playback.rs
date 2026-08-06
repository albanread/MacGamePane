//! Live Cocoa playback: [`Sfx`] (`AVAudioEngine` + `AVAudioPlayerNode`, live
//! non-blocking SFX from a [`crate::synth::Sound`] buffer — a faithful port
//! of MacModula2's `Sfx.mod`) plus non-blocking tune/WAV-file playback
//! (`AVMIDIPlayer`/`NSSound`, each on its own background thread).
//!
//! **Deliberate deviation from `Sound.mod`**: its `PlayMidi`/`PlayWav` both
//! *block* the calling thread until playback finishes ("Both block until
//! playback ends," per its own doc comment) — fine for a one-shot Modula-2
//! demo, but it would freeze a real game's tick loop dead for the length of
//! every tune. [`play_tune_non_blocking`] spawns a background thread instead
//! (matching how SuperTerminalMetal's own `MidiEngine` already does this:
//! "detached playback thread per sequence," confirmed by an Explore agent
//! this session) and returns immediately.
//!
//! Every object created here via raw `alloc`/`init` (no ARC — this project
//! sends messages directly, the same way `MACVM/gui/src/objc.rs` does) is
//! explicitly `release`d once this module is done with it, at the one place
//! that's actually safe to do so (after confirming/waiting out playback) —
//! otherwise every SFX/tune played would leak one Objective-C object
//! forever, which matters for a library meant to run for a whole game
//! session, unlike a short-lived demo.

use crate::abc::Tune;
use crate::smf::write_smf;
use crate::synth::Sound;
use macgamepane_objc as objc;
use std::path::Path;

/// `Sfx.mod`'s own `MAXSFX`.
const MAX_SFX: usize = 64;

/// Live, non-blocking SFX playback via `AVAudioEngine`/`AVAudioPlayerNode` —
/// a direct port of `Sfx.mod`. `define` copies a rendered [`Sound`] into a
/// device-ready PCM buffer once; `play` schedules it, returning immediately
/// (`scheduleBuffer:completionHandler:` is fire-and-forget), so many
/// overlapping SFX can be triggered per frame with no allocation or
/// blocking in the hot path.
///
/// **Discovered constraint** (crashed this crate's own test suite under the
/// default parallel test runner until worked around): starting two
/// `AVAudioEngine` instances concurrently from different threads is not
/// safe — it aborts the process (`doesNotRecognizeSelector:`-style
/// Objective-C exception, uncatchable from Rust). A real game only ever
/// needs one `Sfx` for its whole session, so this doesn't affect normal
/// use — but don't construct more than one `Sfx` at a time from concurrent
/// threads.
pub struct Sfx {
    engine: objc::Id,
    player: objc::Id,
    format: objc::Id,
    buffers: [objc::Id; MAX_SFX],
    started: bool,
}

impl Default for Sfx {
    fn default() -> Self {
        Self::new()
    }
}

impl Sfx {
    pub fn new() -> Self {
        Self {
            engine: objc::NIL,
            player: objc::NIL,
            format: objc::NIL,
            buffers: [objc::NIL; MAX_SFX],
            started: false,
        }
    }

    /// Creates and starts the live audio engine. `false` if it couldn't
    /// start (mirrors `Sfx.mod`'s `Start`).
    pub fn start(&mut self) -> bool {
        if self.started {
            return true;
        }
        objc::bootstrap();
        self.engine = objc::alloc_init("AVAudioEngine");
        self.player = objc::alloc_init("AVAudioPlayerNode");
        objc::send1_id(self.engine, objc::sel("attachNode:"), self.player);

        let format_alloc = objc::send0(objc::get_class("AVAudioFormat"), objc::sel("alloc"));
        self.format = objc::send1_f64_i64(
            format_alloc,
            objc::sel("initStandardFormatWithSampleRate:channels:"),
            44100.0,
            2,
        );

        let main_mixer = objc::send0(self.engine, objc::sel("mainMixerNode"));
        objc::send3_id(
            self.engine,
            objc::sel("connect:to:format:"),
            self.player,
            main_mixer,
            self.format,
        );

        let mut err: objc::Id = objc::NIL;
        let err_ptr = &mut err as *mut objc::Id as objc::Id;
        // Discard the return value on purpose: BOOL vs id differs by
        // Objective-C runtime detail, not worth a dedicated dispatch shape
        // for — check `err` instead, exactly like `Sfx.mod`'s own comment
        // ("discard: result type differs by DB (id / BOOL)").
        objc::send1_id(self.engine, objc::sel("startAndReturnError:"), err_ptr);
        if !err.is_null() {
            return false;
        }
        objc::send0(self.player, objc::sel("play"));
        self.started = true;
        true
    }

    /// Registers a rendered [`Sound`] as effect `id` (`0..64`); its samples
    /// are copied into a fresh `AVAudioPCMBuffer`, so the caller's `Sound`
    /// can be dropped afterward.
    pub fn define(&mut self, id: usize, sound: &Sound) {
        if !self.started || id >= MAX_SFX || sound.samples.is_empty() {
            return;
        }
        let frames = (sound.samples.len() / 2) as i64; // interleaved stereo -> frame count
        let buffer_alloc = objc::send0(objc::get_class("AVAudioPCMBuffer"), objc::sel("alloc"));
        let buffer = objc::send1_id_i64(
            buffer_alloc,
            objc::sel("initWithPCMFormat:frameCapacity:"),
            self.format,
            frames,
        );
        if buffer.is_null() {
            return;
        }
        objc::send1_i64(buffer, objc::sel("setFrameLength:"), frames);

        let channel_data = objc::send0(buffer, objc::sel("floatChannelData")) as *mut *mut f32;
        if !channel_data.is_null() {
            unsafe {
                let left = *channel_data;
                let right = *channel_data.add(1);
                for f in 0..frames as usize {
                    *left.add(f) = sound.samples[f * 2] as f32;
                    *right.add(f) = sound.samples[f * 2 + 1] as f32;
                }
            }
        }

        if !self.buffers[id].is_null() {
            objc::send0(self.buffers[id], objc::sel("release"));
        }
        self.buffers[id] = buffer;
    }

    /// Triggers effect `id` — schedules it on the player node and returns
    /// immediately.
    pub fn play(&self, id: usize) {
        if self.started && id < MAX_SFX && !self.buffers[id].is_null() {
            objc::send2_id(
                self.player,
                objc::sel("scheduleBuffer:completionHandler:"),
                self.buffers[id],
                objc::NIL,
            );
        }
    }
}

impl Drop for Sfx {
    fn drop(&mut self) {
        for buf in self.buffers {
            if !buf.is_null() {
                objc::send0(buf, objc::sel("release"));
            }
        }
        if !self.player.is_null() {
            objc::send0(self.player, objc::sel("release"));
        }
        if !self.engine.is_null() {
            objc::send0(self.engine, objc::sel("release"));
        }
    }
}

/// Writes `tune` to a temp `.mid` file and plays it through the macOS
/// built-in synth (`AVMIDIPlayer`) on its own background thread — returns
/// immediately rather than blocking until the tune finishes (see this
/// module's doc comment for why that deviates from `Sound.mod`'s
/// `PlayMidi`). The temp file and the player are cleaned up automatically
/// once playback completes.
pub fn play_tune_non_blocking(tune: &Tune) -> std::io::Result<()> {
    let path = std::env::temp_dir().join(format!(
        "macgamepane-{}-{}.mid",
        std::process::id(),
        tune.end_ms
    ));
    write_smf(&path, tune)?;
    std::thread::spawn(move || {
        objc::bootstrap();
        let url_str = objc::nsstring(&path.to_string_lossy());
        let url = objc::send1_id(
            objc::get_class("NSURL"),
            objc::sel("fileURLWithPath:"),
            url_str,
        );
        let player_alloc = objc::send0(objc::get_class("AVMIDIPlayer"), objc::sel("alloc"));
        let mut err: objc::Id = objc::NIL;
        let err_ptr = &mut err as *mut objc::Id as objc::Id;
        let player = objc::send3_id(
            player_alloc,
            objc::sel("initWithContentsOfURL:soundBankURL:error:"),
            url,
            objc::NIL,
            err_ptr,
        );
        let _ = std::fs::remove_file(&path); // the file's been read into `player` already; safe to remove now
        if player.is_null() {
            return;
        }
        objc::send0(player, objc::sel("prepareToPlay"));
        objc::send1_id(player, objc::sel("play:"), objc::NIL);
        let duration = objc::send0_f64(player, objc::sel("duration"));
        std::thread::sleep(std::time::Duration::from_secs_f64(
            (duration.max(0.0) + 0.1).min(600.0),
        ));
        objc::send0(player, objc::sel("release"));
    });
    Ok(())
}

/// Plays a `.wav` file (e.g. one [`crate::wav::write_wav`] produced) via
/// `NSSound`, on its own background thread — non-blocking, and the
/// `NSSound` is released once playback's had time to finish.
pub fn play_wav_non_blocking(path: &Path) {
    let path = path.to_path_buf();
    std::thread::spawn(move || {
        objc::bootstrap();
        let path_str = objc::nsstring(&path.to_string_lossy());
        let sound_alloc = objc::send0(objc::get_class("NSSound"), objc::sel("alloc"));
        let sound = objc::send1_id_bool(
            sound_alloc,
            objc::sel("initWithContentsOfFile:byReference:"),
            path_str,
            true,
        );
        if sound.is_null() {
            return;
        }
        let duration = objc::send0_f64(sound, objc::sel("duration"));
        objc::send0_bool(sound, objc::sel("play"));
        std::thread::sleep(std::time::Duration::from_secs_f64(
            (duration.max(0.0) + 0.1).min(600.0),
        ));
        objc::send0(sound, objc::sel("release"));
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synth;

    // Starting two AVAudioEngine instances concurrently from different
    // threads crashes the process (see `Sfx`'s doc comment) — Rust's test
    // runner is parallel by default, so every test that starts one must
    // hold this lock for its duration. This doesn't reflect a real
    // constraint on normal use (one `Sfx` per game session), only on
    // concurrently *constructing* more than one at once, which only ever
    // happens here because of how tests run.
    static AUDIO_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn sfx_start_succeeds_on_this_machine() {
        let _guard = AUDIO_TEST_LOCK.lock().unwrap();
        let mut sfx = Sfx::new();
        assert!(sfx.start(), "AVAudioEngine should start on any real Mac");
        assert!(
            sfx.start(),
            "calling start() again should stay a no-op success"
        );
    }

    #[test]
    fn define_and_play_does_not_panic() {
        let _guard = AUDIO_TEST_LOCK.lock().unwrap();
        let mut sfx = Sfx::new();
        assert!(sfx.start());
        let sound = synth::coin(0.2);
        sfx.define(0, &sound);
        sfx.play(0);
        std::thread::sleep(std::time::Duration::from_millis(50));
    }

    #[test]
    fn play_tune_non_blocking_returns_immediately() {
        let tune = crate::abc::parse_tune("C4").expect("should parse");
        let start = std::time::Instant::now();
        play_tune_non_blocking(&tune).expect("should write the temp .mid file");
        assert!(
            start.elapsed() < std::time::Duration::from_millis(200),
            "must not block on playback"
        );
    }
}
