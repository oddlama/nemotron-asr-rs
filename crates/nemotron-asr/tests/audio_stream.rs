//! Audio that arrives in pieces: the streaming resampler and G.711.

use anyhow::Result;
use nemotron_asr::audio::{StreamResampler, alaw, mulaw, resample};

fn sine(rate: u32, seconds: f32, hz: f32) -> Vec<f32> {
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]
    let n = (rate as f32 * seconds) as usize;
    #[allow(clippy::cast_precision_loss)]
    (0..n)
        .map(|i| (std::f32::consts::TAU * hz * i as f32 / rate as f32).sin() * 0.5)
        .collect()
}

fn streamed(samples: &[f32], from: u32, to: u32) -> Result<Vec<f32>> {
    let mut resampler = StreamResampler::new(from, to)?;
    let mut out = Vec::new();
    let mut start = 0;
    for size in [1, 7, 480, 3000, 160, 1024, 1025, 4096].iter().cycle() {
        if start >= samples.len() {
            break;
        }
        let end = (start + size).min(samples.len());
        out.extend(resampler.push(samples.get(start..end).unwrap_or_default())?);
        start = end;
    }
    out.extend(resampler.flush()?);
    Ok(out)
}

#[test]
fn streamed_resampling_matches_the_whole_clip() -> Result<()> {
    for (from, to) in [(24_000, 16_000), (8_000, 16_000), (44_100, 16_000)] {
        let input = sine(from, 2.3, 440.0);
        let ours = streamed(&input, from, to)?;
        let whole = resample(&input, from, to)?;
        let expected = sine(to, 2.3, 440.0);
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            clippy::cast_precision_loss
        )]
        let length = (input.len() as f64 * f64::from(to) / f64::from(from)).round() as usize;
        assert_eq!(ours.len(), length, "{from} -> {to}");
        assert!(
            whole.len().abs_diff(length) <= 1,
            "{from} -> {to}: {}",
            whole.len()
        );
        // Away from the edges: what resampling the whole clip gives (no delay, no glitches at
        // piece borders), and close to the ideal sine (rubato's fractional delay for 44.1 kHz
        // costs 1.6 %).
        let worst = |reference: &[f32]| {
            ours.iter()
                .zip(reference)
                .skip(200)
                .take(length - 400)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max)
        };
        let (from_whole, from_ideal) = (worst(&whole), worst(&expected));
        assert!(
            from_whole < 1e-3,
            "{from} -> {to}: {from_whole} from the whole clip"
        );
        assert!(
            from_ideal < 2e-2,
            "{from} -> {to}: {from_ideal} from the sine"
        );
    }
    Ok(())
}

#[test]
fn passes_matching_rates_through() -> Result<()> {
    let input = sine(16_000, 0.5, 300.0);
    assert_eq!(streamed(&input, 16_000, 16_000)?, input);
    Ok(())
}

#[test]
fn decodes_g711() {
    // Silence, the loudest positive and negative codes, per ITU-T G.711.
    assert_eq!(mulaw(&[0xff, 0x7f]), [0.0, 0.0]);
    assert_eq!(mulaw(&[0x80]), [32124.0 / 32768.0]);
    assert_eq!(mulaw(&[0x00]), [-32124.0 / 32768.0]);
    assert_eq!(alaw(&[0xd5, 0x55]), [8.0 / 32768.0, -8.0 / 32768.0]);
    assert_eq!(alaw(&[0xaa]), [32256.0 / 32768.0]);
    assert_eq!(alaw(&[0x2a]), [-32256.0 / 32768.0]);
}
