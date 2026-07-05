//! Canonical PCM RIFF/WAVE read/write for [`crate::synth::Sound`] buffers,
//! ported from MacModula2's `WavFile.mod`/`WavFile.def`.
//!
//! [`write_wav`] always emits 16-bit little-endian PCM (the universal
//! interchange format); [`read_wav`] accepts 8/16/24/32-bit linear PCM with 1
//! or 2 channels, skipping ancillary chunks. Pure file I/O, no external
//! crates — manual byte packing via `std::fs`/`std::io`.

use std::io::{self, Read, Write};
use std::path::Path;

use crate::synth::Sound;

fn clamp(x: f64, lo: f64, hi: f64) -> f64 {
    if x < lo {
        lo
    } else if x > hi {
        hi
    } else {
        x
    }
}

/// Sample -> signed 16-bit, rounded half away from zero (`ToI16`).
fn to_i16(x: f64, gain: f64) -> i16 {
    let scaled = clamp(x * gain, -1.0, 1.0) * 32767.0;
    let rounded = if scaled >= 0.0 {
        (scaled + 0.5).trunc()
    } else {
        (scaled - 0.5).trunc()
    };
    rounded as i16
}

/// Write `sound` as a 16-bit PCM `.wav` file. Every sample is multiplied by
/// `volume` (negative values are clamped to 0), clamped to `[-1,1]`, scaled
/// by 32767 and rounded (`WriteWav`).
pub fn write_wav(path: &Path, sound: &Sound, volume: f64) -> io::Result<()> {
    if sound.samples.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "cannot write a WAV file with zero samples",
        ));
    }
    let gain = if volume < 0.0 { 0.0 } else { volume };
    let data_size = (sound.samples.len() * 2) as u32;
    let byte_rate = sound.sample_rate * sound.channels * 2;
    let block_align = (sound.channels * 2) as u16;
    let total = 44 + data_size as usize;

    let mut buf = Vec::with_capacity(total);
    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&(36 + data_size).to_le_bytes());
    buf.extend_from_slice(b"WAVE");
    buf.extend_from_slice(b"fmt ");
    buf.extend_from_slice(&16u32.to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes()); // PCM
    buf.extend_from_slice(&(sound.channels as u16).to_le_bytes());
    buf.extend_from_slice(&sound.sample_rate.to_le_bytes());
    buf.extend_from_slice(&byte_rate.to_le_bytes());
    buf.extend_from_slice(&block_align.to_le_bytes());
    buf.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&data_size.to_le_bytes());

    for &s in &sound.samples {
        let v = to_i16(s, gain);
        buf.extend_from_slice(&v.to_le_bytes());
    }

    let mut file = std::fs::File::create(path)?;
    file.write_all(&buf)
}

/// Read a PCM `.wav` file into a [`Sound`]. Errors on file I/O failure or an
/// unsupported format (`ReadWav`).
pub fn read_wav(path: &Path) -> io::Result<Sound> {
    let mut buf = Vec::new();
    std::fs::File::open(path)?.read_to_end(&mut buf)?;
    let got = buf.len();
    if got < 44 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "WAV file too short for a canonical header",
        ));
    }
    if &buf[0..4] != b"RIFF" || &buf[8..12] != b"WAVE" {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "not a RIFF/WAVE file",
        ));
    }

    let get_u16 = |b: &[u8], off: usize| -> u32 { u16::from_le_bytes([b[off], b[off + 1]]) as u32 };
    let get_u32 = |b: &[u8], off: usize| -> u32 {
        u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
    };

    let (mut have_fmt, mut have_data) = (false, false);
    let (mut fmt_off, mut data_off, mut data_len) = (0usize, 0usize, 0usize);
    let mut pos = 12usize;
    while pos + 8 <= got {
        let chunk_size = get_u32(&buf, pos + 4) as usize;
        if &buf[pos..pos + 2] == b"fm" {
            fmt_off = pos + 8;
            have_fmt = true;
        } else if &buf[pos..pos + 2] == b"da" {
            data_off = pos + 8;
            data_len = chunk_size;
            have_data = true;
        }
        pos += 8 + chunk_size + (chunk_size & 1); // honour odd-size pad
    }
    if !(have_fmt && have_data) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "missing fmt or data chunk",
        ));
    }

    let tag = get_u16(&buf, fmt_off);
    let channels = get_u16(&buf, fmt_off + 2);
    let sr = get_u32(&buf, fmt_off + 4);
    let bits = get_u16(&buf, fmt_off + 14);
    if tag != 1 || (channels != 1 && channels != 2) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "unsupported WAV format tag or channel count",
        ));
    }
    if bits != 8 && bits != 16 && bits != 24 && bits != 32 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "unsupported WAV bit depth",
        ));
    }
    if data_off + data_len > got {
        data_len = got - data_off;
    }
    let bytes_per_sample = (bits / 8) as usize;
    let n = data_len / bytes_per_sample;

    let mut samples = Vec::with_capacity(n);
    for i in 0..n {
        let p = data_off + i * bytes_per_sample;
        let sample = match bits {
            8 => (buf[p] as f64 - 128.0) / 128.0,
            16 => {
                let raw = get_u16(&buf, p) as i32;
                let val = if raw >= 32768 { raw - 65536 } else { raw };
                val as f64 / 32768.0
            }
            24 => {
                let c0 = buf[p] as i32;
                let c1 = buf[p + 1] as i32;
                let c2 = buf[p + 2] as i32;
                let mut val = c0 + c1 * 256 + c2 * 65536;
                if val >= 8_388_608 {
                    val -= 16_777_216;
                }
                val as f64 / 8_388_608.0
            }
            _ => {
                // 32-bit
                let val = get_u32(&buf, p) as i32;
                val as f64 / 2_147_483_648.0
            }
        };
        samples.push(sample);
    }

    Ok(Sound {
        sample_rate: sr,
        channels,
        samples,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synth::{render, Effect, Lcg, Waveform};

    #[test]
    fn round_trip_preserves_samples_within_quantization_tolerance() {
        let mut e = Effect::new(0.2);
        e.add_osc(Waveform::Sine, 440.0, 0.5);
        let sound = render(&e, &mut Lcg::new(1));

        let mut path = std::env::temp_dir();
        path.push(format!("macgamepane_audio_test_{}.wav", std::process::id()));

        write_wav(&path, &sound, 1.0).expect("write_wav should succeed");
        let read_back = read_wav(&path).expect("read_wav should succeed");

        assert_eq!(read_back.sample_rate, sound.sample_rate);
        assert_eq!(read_back.channels, sound.channels);
        assert_eq!(read_back.samples.len(), sound.samples.len());

        // int16 quantization step is 1/32768; allow a bit of slack for the
        // rounding mode.
        let tolerance = 1.0 / 32768.0 + 1e-6;
        for (a, b) in sound.samples.iter().zip(read_back.samples.iter()) {
            assert!(
                (a - b).abs() <= tolerance,
                "sample mismatch: {a} vs {b} (tolerance {tolerance})"
            );
        }

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn write_wav_rejects_empty_sound() {
        let sound = Sound {
            sample_rate: 44100,
            channels: 2,
            samples: vec![],
        };
        let mut path = std::env::temp_dir();
        path.push(format!(
            "macgamepane_audio_test_empty_{}.wav",
            std::process::id()
        ));
        assert!(write_wav(&path, &sound, 1.0).is_err());
    }

    #[test]
    fn volume_scales_output_amplitude() {
        let sound = Sound {
            sample_rate: 44100,
            channels: 1,
            samples: vec![0.5, -0.5, 0.25],
        };
        let mut path = std::env::temp_dir();
        path.push(format!(
            "macgamepane_audio_test_volume_{}.wav",
            std::process::id()
        ));
        write_wav(&path, &sound, 0.5).expect("write should succeed");
        let read_back = read_wav(&path).expect("read should succeed");
        // half volume: 0.5 -> ~0.25
        assert!((read_back.samples[0] - 0.25).abs() < 0.01);
        let _ = std::fs::remove_file(&path);
    }
}
