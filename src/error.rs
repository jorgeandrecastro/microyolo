//! Error type shared by the whole crate.

use core::fmt;

/// Errors returned by the decoding functions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    /// The [`DecodeConfig`](crate::decode::DecodeConfig) is inconsistent
    /// (for example zero classes or a zero-sized input image).
    InvalidConfig(&'static str),
    /// The raw output tensor is smaller than the configuration requires.
    BufferTooSmall {
        /// Number of elements required by the configuration.
        needed: usize,
        /// Number of elements actually provided.
        got: usize,
    },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::InvalidConfig(msg) => write!(f, "invalid decode configuration: {msg}"),
            Error::BufferTooSmall { needed, got } => {
                write!(
                    f,
                    "output buffer too small: need {needed} elements, got {got}"
                )
            }
        }
    }
}

impl core::error::Error for Error {}
