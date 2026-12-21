use std::fmt;

/// Every error the Phonon pack toolchain raises. Messages name the offending section /
/// tensor / codec so `ph verify` output is actionable.
#[derive(Debug)]
pub enum PhError {
    /// Preheader magic bytes are not `PHONONPKG1`.
    Magic,
    /// Format version the reader does not accept (readers take N and N−1).
    Version {
        found: u32,
    },
    /// `header_len` exceeds the file or disagrees with the JSON extent.
    HeaderLen(u64),
    /// Header JSON failed to parse / re-serialize.
    Json(String),
    Io(std::io::Error),
    /// A section's dual hash does not match its header record.
    HashMismatch {
        section: String,
        which: &'static str,
        expected: String,
        found: String,
    },
    /// Structural bound violated (tensor/expert offset+size outside its
    /// section, section overlap, …).
    Bounds {
        what: String,
    },
    UnknownSection(String),
    /// A tensor name is not in the header's tensor map.
    UnknownTensor(String),
    UnknownCodec(u16),
    /// Model-map / quant-config cross-check failure (importer-side).
    Config(String),
}

impl fmt::Display for PhError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PhError::Magic => write!(f, "bad magic: expected PHONONPKG1"),
            PhError::Version { found } => write!(f, "unsupported format version {found}"),
            PhError::HeaderLen(n) => write!(f, "bad header_len: {n}"),
            PhError::Json(e) => write!(f, "header JSON error: {e}"),
            PhError::Io(e) => write!(f, "io error: {e}"),
            PhError::HashMismatch {
                section,
                which,
                expected,
                found,
            } => write!(
                f,
                "section '{section}' {which} mismatch: expected {expected}, found {found}"
            ),
            PhError::Bounds { what } => write!(f, "bounds violation: {what}"),
            PhError::UnknownSection(name) => write!(f, "unknown section: {name}"),
            PhError::UnknownTensor(name) => write!(f, "unknown tensor: {name}"),
            PhError::UnknownCodec(id) => write!(f, "unknown codec id: {id}"),
            PhError::Config(e) => write!(f, "config error: {e}"),
        }
    }
}

impl std::error::Error for PhError {}

impl From<std::io::Error> for PhError {
    fn from(e: std::io::Error) -> Self {
        PhError::Io(e)
    }
}

impl From<serde_json::Error> for PhError {
    fn from(e: serde_json::Error) -> Self {
        PhError::Json(e.to_string())
    }
}

pub type Result<T> = std::result::Result<T, PhError>;
