//! Errors of converting, loading and running the model.

use std::path::PathBuf;

/// Everything that can go wrong while converting, loading or running the model.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// A file couldn't be read or written.
    #[error("{action} {path}: {source}")]
    Io {
        /// What was being done, e.g. "reading".
        action: &'static str,
        /// The file or directory.
        path: PathBuf,
        /// The underlying error.
        source: std::io::Error,
    },
    /// A tensor operation failed (shape mismatch, device error, missing weight).
    #[error(transparent)]
    Candle(#[from] candle_core::Error),
    /// The model configuration is missing something or doesn't match this implementation.
    #[error("model config: {0}")]
    Config(String),
    /// The `.nemo` archive lacks a member or holds something unexpected.
    #[error("{path}: {message}")]
    Archive {
        /// The archive.
        path: PathBuf,
        /// What's wrong with it.
        message: String,
    },
    /// The input audio can't be used (too short, wrong rate, empty).
    #[error("audio: {0}")]
    Audio(String),
    /// The requested language has no prompt in this model.
    #[error("unknown language {0:?}; see the model's prompt dictionary")]
    UnknownLanguage(String),
}

impl Error {
    pub(crate) fn io(
        action: &'static str,
        path: impl Into<PathBuf>,
        source: std::io::Error,
    ) -> Self {
        Self::Io {
            action,
            path: path.into(),
            source,
        }
    }
}

/// Shorthand for results with this crate's [`Error`].
pub type Result<T, E = Error> = std::result::Result<T, E>;
