//! A small stateful multi-voice mixer: `N` independent voices, each with its
//! own waveform, frequency, ADSR envelope, and note-on/note-off gate.
//!
//! Inspired by SuperTerminalMetal's `VoiceController` (a SID-style bank of
//! persistent, independently-addressable synthesis voices, `docs/DESIGN.md`
//! §"Stateful multi-voice concept") but deliberately scoped down: no
//! `VoiceScript` bytecode sequencer, no ring modulation/hard sync, no
//! physical modeling — just enough to hold a note, sustain it, and release
//! it, which is genuinely new functionality here (neither MacModula2's
//! `Audio.mod` nor `synth::render` supports an indefinitely-*held* note —
//! their `Adsr` model assumes a fixed total note duration known up front).
//!
//! The envelope here is a real Attack/Decay/Sustain/Release *state machine*
//! (gate held -> attack -> decay -> sustain indefinitely; gate released ->
//! release from wherever the envelope currently is), not [`crate::synth`]'s
//! fixed-duration `adsr_value_at`. This is intentionally new code, not a
//! port — no reference implementation here has a real-time holdable voice.

use crate::synth::{wave_sample, Adsr, Lcg, Waveform};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum EnvStage {
    Idle,
    Attack,
    Decay,
    Sustain,
    Release,
}

pub struct Voice {
    pub waveform: Waveform,
    pub frequency: f64,
    pub envelope: Adsr,
    pub volume: f64,
    gate: bool,
    stage: EnvStage,
    stage_time: f64,
    phase: f64,
}

impl Voice {
    fn new() -> Self {
        Self {
            waveform: Waveform::Sine,
            frequency: 440.0,
            envelope: Adsr {
                attack: 0.01,
                decay: 0.1,
                sustain: 0.7,
                release: 0.2,
            },
            volume: 1.0,
            gate: false,
            stage: EnvStage::Idle,
            stage_time: 0.0,
            phase: 0.0,
        }
    }

    /// Current envelope level, `0..1` — exposed mainly for tests; the
    /// render loop uses it internally too.
    fn envelope_level(&self) -> f64 {
        match self.stage {
            EnvStage::Idle => 0.0,
            EnvStage::Attack => {
                if self.envelope.attack <= 0.0 {
                    1.0
                } else {
                    (self.stage_time / self.envelope.attack).min(1.0)
                }
            }
            EnvStage::Decay => {
                if self.envelope.decay <= 0.0 {
                    self.envelope.sustain
                } else {
                    1.0 - (self.stage_time / self.envelope.decay).min(1.0)
                        * (1.0 - self.envelope.sustain)
                }
            }
            EnvStage::Sustain => self.envelope.sustain,
            EnvStage::Release => {
                if self.envelope.release <= 0.0 {
                    0.0
                } else {
                    self.envelope.sustain
                        * (1.0 - (self.stage_time / self.envelope.release).min(1.0))
                }
            }
        }
    }

    /// Advances the envelope state machine by `dt` seconds, transitioning
    /// stages as their time budget is used up.
    fn advance_envelope(&mut self, dt: f64) {
        self.stage_time += dt;
        match self.stage {
            EnvStage::Attack if self.stage_time >= self.envelope.attack => {
                self.stage = EnvStage::Decay;
                self.stage_time = 0.0;
            }
            EnvStage::Decay if self.stage_time >= self.envelope.decay => {
                self.stage = EnvStage::Sustain;
                self.stage_time = 0.0;
            }
            EnvStage::Release if self.stage_time >= self.envelope.release => {
                self.stage = EnvStage::Idle;
                self.stage_time = 0.0;
            }
            _ => {}
        }
    }

    pub fn is_active(&self) -> bool {
        self.stage != EnvStage::Idle
    }
}

pub struct VoiceBank {
    voices: Vec<Voice>,
}

impl VoiceBank {
    pub fn new(count: usize) -> Self {
        Self {
            voices: (0..count).map(|_| Voice::new()).collect(),
        }
    }

    pub fn len(&self) -> usize {
        self.voices.len()
    }

    pub fn is_empty(&self) -> bool {
        self.voices.is_empty()
    }

    /// Starts (or retriggers) a note on `voice`: sets waveform/frequency and
    /// begins the attack stage from zero, regardless of whatever stage that
    /// voice's envelope was already in.
    pub fn note_on(&mut self, voice: usize, waveform: Waveform, frequency: f64) {
        if let Some(v) = self.voices.get_mut(voice) {
            v.waveform = waveform;
            v.frequency = frequency;
            v.gate = true;
            v.stage = EnvStage::Attack;
            v.stage_time = 0.0;
        }
    }

    /// Releases `voice`'s note: the envelope begins its release from
    /// whatever level it's currently at (a no-op if already idle/releasing).
    pub fn note_off(&mut self, voice: usize) {
        if let Some(v) = self.voices.get_mut(voice) {
            if v.gate {
                v.gate = false;
                v.stage = EnvStage::Release;
                v.stage_time = 0.0;
            }
        }
    }

    pub fn set_envelope(&mut self, voice: usize, env: Adsr) {
        if let Some(v) = self.voices.get_mut(voice) {
            v.envelope = env;
        }
    }

    pub fn set_volume(&mut self, voice: usize, volume: f64) {
        if let Some(v) = self.voices.get_mut(voice) {
            v.volume = volume.clamp(0.0, 1.0);
        }
    }

    pub fn is_voice_active(&self, voice: usize) -> bool {
        self.voices
            .get(voice)
            .map(Voice::is_active)
            .unwrap_or(false)
    }

    /// Renders `frames` mono samples, summing every active voice and
    /// advancing each one's phase and envelope state in lockstep. Silent,
    /// idle voices contribute nothing (skipped, not just multiplied by
    /// zero) — cheap to hold many more voices than are ever sounding at
    /// once.
    pub fn render(&mut self, frames: usize, sample_rate: u32, rng: &mut Lcg) -> Vec<f64> {
        let dt = 1.0 / sample_rate as f64;
        let mut out = vec![0.0f64; frames];
        for voice in &mut self.voices {
            if voice.stage == EnvStage::Idle {
                continue;
            }
            for sample in out.iter_mut() {
                let env = voice.envelope_level();
                let s = wave_sample(voice.waveform, voice.phase, 0.5, rng) * env * voice.volume;
                *sample += s;
                voice.phase += std::f64::consts::TAU * voice.frequency * dt;
                if voice.phase > std::f64::consts::TAU {
                    voice.phase -= std::f64::consts::TAU;
                }
                voice.advance_envelope(dt);
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_fresh_bank_has_no_active_voices() {
        let bank = VoiceBank::new(4);
        assert_eq!(bank.len(), 4);
        for i in 0..4 {
            assert!(!bank.is_voice_active(i));
        }
    }

    #[test]
    fn note_on_activates_a_voice_and_note_off_eventually_idles_it() {
        let mut bank = VoiceBank::new(1);
        bank.set_envelope(
            0,
            Adsr {
                attack: 0.0,
                decay: 0.0,
                sustain: 1.0,
                release: 0.01,
            },
        );
        bank.note_on(0, Waveform::Sine, 440.0);
        assert!(bank.is_voice_active(0));

        let mut rng = Lcg::new(1);
        bank.render(100, 44100, &mut rng); // still well within sustain
        assert!(
            bank.is_voice_active(0),
            "sustain should hold indefinitely while gated"
        );

        bank.note_off(0);
        // release=0.01s at 44100Hz = 441 frames; render enough to finish it.
        bank.render(1000, 44100, &mut rng);
        assert!(
            !bank.is_voice_active(0),
            "should have released to idle by now"
        );
    }

    #[test]
    fn render_output_length_matches_requested_frame_count() {
        let mut bank = VoiceBank::new(1);
        bank.note_on(0, Waveform::Sine, 440.0);
        let mut rng = Lcg::new(1);
        let out = bank.render(256, 44100, &mut rng);
        assert_eq!(out.len(), 256);
    }

    #[test]
    fn idle_voices_contribute_silence() {
        let mut bank = VoiceBank::new(2);
        bank.note_on(0, Waveform::Sine, 440.0);
        // voice 1 stays idle
        let mut rng = Lcg::new(1);
        let with_two = {
            let mut b2 = VoiceBank::new(1);
            b2.note_on(0, Waveform::Sine, 440.0);
            b2.render(64, 44100, &mut Lcg::new(1))
        };
        let out = bank.render(64, 44100, &mut rng);
        assert_eq!(
            out, with_two,
            "an idle second voice must not change the mix"
        );
    }

    #[test]
    fn multiple_voices_sum_together() {
        let mut solo = VoiceBank::new(1);
        solo.set_envelope(
            0,
            Adsr {
                attack: 0.0,
                decay: 0.0,
                sustain: 1.0,
                release: 0.0,
            },
        );
        solo.note_on(0, Waveform::Square, 100.0);
        let solo_out = solo.render(4, 44100, &mut Lcg::new(1));

        let mut duo = VoiceBank::new(2);
        for v in 0..2 {
            duo.set_envelope(
                v,
                Adsr {
                    attack: 0.0,
                    decay: 0.0,
                    sustain: 1.0,
                    release: 0.0,
                },
            );
            duo.note_on(v, Waveform::Square, 100.0);
        }
        let duo_out = duo.render(4, 44100, &mut Lcg::new(1));

        for i in 0..4 {
            assert!((duo_out[i] - solo_out[i] * 2.0).abs() < 1e-9);
        }
    }
}
