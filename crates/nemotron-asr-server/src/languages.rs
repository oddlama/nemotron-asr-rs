//! The languages the model is trained on, per its model card. The prompt dictionary has
//! more entries (it's shared with other NVIDIA models); only these are advertised.

/// ISO 639-1 codes and English names of the 25 supported languages.
pub const SUPPORTED: [(&str, &str); 25] = [
    ("bg", "bulgarian"),
    ("cs", "czech"),
    ("da", "danish"),
    ("de", "german"),
    ("el", "greek"),
    ("en", "english"),
    ("es", "spanish"),
    ("et", "estonian"),
    ("fi", "finnish"),
    ("fr", "french"),
    ("hr", "croatian"),
    ("hu", "hungarian"),
    ("it", "italian"),
    ("lt", "lithuanian"),
    ("lv", "latvian"),
    ("mt", "maltese"),
    ("nl", "dutch"),
    ("pl", "polish"),
    ("pt", "portuguese"),
    ("ro", "romanian"),
    ("ru", "russian"),
    ("sk", "slovak"),
    ("sl", "slovenian"),
    ("sv", "swedish"),
    ("uk", "ukrainian"),
];

/// The supported codes.
pub fn codes() -> impl Iterator<Item = &'static str> {
    SUPPORTED.iter().map(|(code, _)| *code)
}

/// The English name of a supported language code, as `OpenAI`'s `verbose_json` reports it.
#[must_use]
pub fn name(code: &str) -> Option<&'static str> {
    SUPPORTED
        .iter()
        .find(|(c, _)| *c == code)
        .map(|(_, name)| *name)
}
