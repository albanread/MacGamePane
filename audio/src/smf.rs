//! Export an [`crate::abc::Tune`] to a Standard MIDI File, ported from
//! MacModula2's `SmfFile.mod`/`SmfFile.def`.
//!
//! Format 0 (one track, all channels), 480 ticks per quarter note, with a
//! Set-Tempo meta event so a DAW reproduces the exact wall-clock timing. The
//! tune's absolute-ms event times convert to ticks via `tick = round(ms *
//! bpm / 125)`, which recovers clean values (a quarter note lands on exactly
//! 480 ticks). Pure file I/O, no external crates.

use std::io::{self, Write};
use std::path::Path;

use crate::abc::Tune;

/// Variable-length quantity: 7-bit big-endian groups, continuation bit set
/// on every byte but the last (`PutVLQ`).
fn put_vlq(buf: &mut Vec<u8>, value: u32) {
    let mut groups = [0u8; 4];
    let mut count = 0usize;
    let mut v = value;
    groups[0] = (v & 0x7F) as u8;
    v /= 128;
    count += 1;
    while v > 0 {
        groups[count] = ((v & 0x7F) | 0x80) as u8;
        v /= 128;
        count += 1;
    }
    for i in (0..count).rev() {
        buf.push(groups[i]);
    }
}

/// Absolute ms -> ticks at 480 ticks/quarter: `round(ms * bpm / 125)`
/// (`TickOf`).
fn tick_of(ms: u32, bpm: u32) -> u32 {
    (ms as f64 * bpm as f64 / 125.0 + 0.5).trunc() as u32
}

/// Write `tune` as a format-0 `.mid` file (`WriteSmf`).
pub fn write_smf(path: &Path, tune: &Tune) -> io::Result<()> {
    if tune.events.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "cannot write an SMF with zero events",
        ));
    }
    let bpm = if tune.bpm == 0 { 120 } else { tune.bpm };

    let mut buf = Vec::new();
    // MThd: format 0, 1 track, 480 ppq.
    buf.extend_from_slice(b"MThd");
    buf.extend_from_slice(&6u32.to_be_bytes());
    buf.extend_from_slice(&0u16.to_be_bytes()); // format 0
    buf.extend_from_slice(&1u16.to_be_bytes()); // 1 track
    buf.extend_from_slice(&480u16.to_be_bytes()); // division

    // MTrk (length backpatched once the track body is known).
    buf.extend_from_slice(b"MTrk");
    let len_at = buf.len();
    buf.extend_from_slice(&0u32.to_be_bytes());
    let trk_start = buf.len();

    // Tempo meta at delta 0: FF 51 03 mpq(3 bytes BE).
    let mpq = 60_000_000u32 / bpm;
    put_vlq(&mut buf, 0);
    buf.push(0xFF);
    buf.push(0x51);
    buf.push(0x03);
    buf.push(((mpq >> 16) & 0xFF) as u8);
    buf.push(((mpq >> 8) & 0xFF) as u8);
    buf.push((mpq & 0xFF) as u8);

    // Events (already time-sorted).
    let mut last_tick: u32 = 0;
    for ev in &tune.events {
        let tk = tick_of(ev.time_ms, bpm);
        let delta = tk - last_tick;
        last_tick = tk;
        put_vlq(&mut buf, delta);
        let status_byte = ev.status | (ev.chan & 0x0F);
        buf.push(status_byte);
        buf.push(ev.d1);
        if ev.status != 0xC0 {
            // program change has no data2
            buf.push(ev.d2);
        }
    }

    // End of track.
    put_vlq(&mut buf, 0);
    buf.push(0xFF);
    buf.push(0x2F);
    buf.push(0x00);

    let trk_len = (buf.len() - trk_start) as u32;
    buf[len_at..len_at + 4].copy_from_slice(&trk_len.to_be_bytes());

    let mut file = std::fs::File::create(path)?;
    file.write_all(&buf)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::abc::parse_tune;

    #[test]
    fn structural_fields_and_tempo_meta_present() {
        let tune = parse_tune("C C G G A A G2 F F E E D D C2").expect("should parse");

        let mut path = std::env::temp_dir();
        path.push(format!("macgamepane_audio_test_{}.mid", std::process::id()));
        write_smf(&path, &tune).expect("write_smf should succeed");

        let bytes = std::fs::read(&path).expect("should be able to read back the file");
        let _ = std::fs::remove_file(&path);

        // MThd header.
        assert_eq!(&bytes[0..4], b"MThd");
        let hdr_len = u32::from_be_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        assert_eq!(hdr_len, 6);
        let format = u16::from_be_bytes([bytes[8], bytes[9]]);
        assert_eq!(format, 0, "format 0 (single track, all channels)");
        let ntrks = u16::from_be_bytes([bytes[10], bytes[11]]);
        assert_eq!(ntrks, 1);
        let division = u16::from_be_bytes([bytes[12], bytes[13]]);
        assert_eq!(division, 480, "480 ticks per quarter note");

        // MTrk chunk follows immediately.
        assert_eq!(&bytes[14..18], b"MTrk");

        // A Set-Tempo meta event (FF 51 03) must appear somewhere in the
        // byte stream (right after the initial VLQ(0) delta-time byte).
        let has_tempo_meta = bytes.windows(3).any(|w| w == [0xFF, 0x51, 0x03]);
        assert!(has_tempo_meta, "expected an FF 51 03 Set-Tempo meta event");

        // And an End-of-Track meta event (FF 2F 00).
        let has_eot = bytes.windows(3).any(|w| w == [0xFF, 0x2F, 0x00]);
        assert!(has_eot, "expected an FF 2F 00 End-of-Track meta event");
    }

    #[test]
    fn write_smf_rejects_empty_tune() {
        let tune = Tune::default();
        let mut path = std::env::temp_dir();
        path.push(format!(
            "macgamepane_audio_test_empty_{}.mid",
            std::process::id()
        ));
        assert!(write_smf(&path, &tune).is_err());
    }

    #[test]
    fn vlq_round_trips_multi_byte_values() {
        // 0x80 (128) needs two VLQ bytes: 0x81 0x00.
        let mut buf = Vec::new();
        put_vlq(&mut buf, 128);
        assert_eq!(buf, vec![0x81, 0x00]);

        // 0 is a single zero byte.
        let mut buf2 = Vec::new();
        put_vlq(&mut buf2, 0);
        assert_eq!(buf2, vec![0x00]);

        // A value under 128 is a single byte with no continuation bit.
        let mut buf3 = Vec::new();
        put_vlq(&mut buf3, 100);
        assert_eq!(buf3, vec![100]);
    }
}
