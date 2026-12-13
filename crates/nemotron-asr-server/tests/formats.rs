//! Subtitle and word formatting of transcripts.

use nemotron_asr::{Segment, TimedToken};
use nemotron_asr_server::openai::{srt, vtt, words};

fn segment(start: f32, end: f32, text: &str) -> Segment {
    Segment {
        start,
        end,
        text: text.to_owned(),
    }
}

#[test]
fn srt_numbers_cues_with_comma_milliseconds() {
    let out = srt(&[
        segment(0.64, 7.68, "Hello there."),
        segment(7.68, 3725.5, "Bye."),
    ]);
    assert_eq!(
        out,
        "1\n00:00:00,640 --> 00:00:07,680\nHello there.\n\n2\n00:00:07,680 --> 01:02:05,500\nBye.\n\n"
    );
}

#[test]
fn vtt_has_a_header_and_dot_milliseconds() {
    assert_eq!(
        vtt(&[segment(1.0, 2.25, "Hi.")]),
        "WEBVTT\n\n00:00:01.000 --> 00:00:02.250\nHi.\n\n"
    );
}

#[test]
fn words_join_pieces_and_end_at_the_next_word() {
    let token = |text: &str, time: f32| TimedToken {
        id: 0,
        text: text.to_owned(),
        time,
    };
    let tokens = [
        token(" Ge", 0.5),
        token("dan", 0.6),
        token("ken,", 0.7),
        token(" und", 1.2),
    ];
    assert_eq!(
        words(&tokens, 2.0),
        vec![
            ("Gedanken,".to_owned(), 0.5, 1.2),
            ("und".to_owned(), 1.2, 2.0)
        ]
    );
}
