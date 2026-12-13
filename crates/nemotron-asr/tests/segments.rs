//! Splitting long audio and grouping tokens into segments.

use nemotron_asr::model::split_at_quiet_points;
use nemotron_asr::{TimedToken, Transcript};

const RATE: u32 = 16_000;

/// A 440 Hz tone, with silence where `quiet` says so (per sample index).
fn tone(seconds: usize, quiet: impl Fn(usize) -> bool) -> Vec<f32> {
    (0..seconds * RATE as usize)
        .map(|i| {
            if quiet(i) {
                0.0
            } else {
                #[allow(clippy::cast_precision_loss)]
                let t = i as f32 / RATE as f32;
                (t * 440.0 * std::f32::consts::TAU).sin() * 0.5
            }
        })
        .collect()
}

#[test]
fn short_audio_is_one_segment() {
    let samples = tone(10, |_| false);
    assert_eq!(
        split_at_quiet_points(&samples, RATE, 60.0),
        vec![0..samples.len()]
    );
}

#[test]
fn long_audio_is_cut_in_the_quiet() {
    // 100 s of tone with one second of silence at 42 s: the cut lands in that second.
    let silence = 42 * RATE as usize..43 * RATE as usize;
    let samples = tone(100, |i| silence.contains(&i));
    let ranges = split_at_quiet_points(&samples, RATE, 60.0);
    assert_eq!(ranges.len(), 2, "{ranges:?}");
    let cut = ranges.first().map(|r| r.end).unwrap_or_default();
    assert!(silence.contains(&cut), "cut at {cut}, silence {silence:?}");
    assert_eq!(ranges.last().map(|r| r.end), Some(samples.len()));
    assert!(ranges.iter().all(|r| r.len() <= 60 * RATE as usize));
}

#[test]
fn ranges_cover_everything_in_order() {
    let samples = tone(300, |i| i % (7 * RATE as usize) < 4000);
    let ranges = split_at_quiet_points(&samples, RATE, 30.0);
    assert!(ranges.len() >= 10);
    let mut expected_start = 0;
    for r in &ranges {
        assert_eq!(r.start, expected_start);
        assert!(r.len() <= 30 * RATE as usize);
        expected_start = r.end;
    }
    assert_eq!(expected_start, samples.len());
}

fn token(text: &str, time: f32) -> TimedToken {
    TimedToken {
        id: 0,
        text: text.to_owned(),
        time,
    }
}

#[test]
fn segments_end_at_sentences_and_at_the_length_limit() {
    let transcript = Transcript {
        text: String::new(),
        tokens: vec![
            token(" Hello", 0.0),
            token(" there.", 0.5),
            token(" A", 1.0),
            token(" long", 2.0),
            token("er", 2.1),
            token(" one", 9.0),
            token(" goes", 9.5),
            token(" on", 10.0),
        ],
        duration: 11.0,
    };
    let segments = transcript.segments(7.0);
    let texts: Vec<&str> = segments.iter().map(|s| s.text.as_str()).collect();
    assert_eq!(texts, ["Hello there.", "A longer", "one goes on"]);
    let times: Vec<(f32, f32)> = segments.iter().map(|s| (s.start, s.end)).collect();
    assert_eq!(times, [(0.0, 1.0), (1.0, 9.0), (9.0, 11.0)]);
}
