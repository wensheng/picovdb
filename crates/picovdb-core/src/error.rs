use std::fmt;
use std::io;

/// Everything that can go wrong inside the storage and search core.
#[derive(Debug)]
pub enum Error {
    /// Bad input or an inconsistent store; surfaces as `ValueError` in Python.
    Invalid(String),
    /// Filesystem failure; surfaces as `OSError` in Python.
    Io(io::Error),
    /// The FAISS library reported an error.
    Faiss(String),
}

pub type Result<T> = std::result::Result<T, Error>;

impl Error {
    pub fn invalid(msg: impl Into<String>) -> Self {
        Error::Invalid(msg.into())
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Invalid(m) => f.write_str(m),
            Error::Io(e) => e.fmt(f),
            Error::Faiss(m) => write!(f, "FAISS error: {m}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<io::Error> for Error {
    fn from(e: io::Error) -> Self {
        Error::Io(e)
    }
}
