use std::fmt;

/// Every error the BP1 toolchain raises. Messages name the offending section /
/// tensor / codec so `bp verify` output is actionable.
#[derive(Debug)]
pub enum BpError {
    /// Preheader magic bytes are not `BAREPKG1`.
    Magic,
    /// Format version the reader does not accept (readers take N and N−1).
    Version { found: u32 },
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
    Bounds { what: String },
    UnknownSection(String),
    /// A tensor name is not in the header's tensor map.
    UnknownTensor(String),
    UnknownCodec(u16),
    /// Model-map / quant-config cross-check failure (importer-side).
    Config(String),
}

impl fmt::Display for BpError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BpError::Magic => write!(f, "bad magic: expected BAREPKG1"),
            BpError::Version { found } => write!(f, "unsupported format version {found}"),
            BpError::HeaderLen(n) => write!(f, "bad header_len: {n}"),
            BpError::Json(e) => write!(f, "header JSON error: {e}"),
            BpError::Io(e) => write!(f, "io error: {e}"),
            BpError::HashMismatch {
                section,
                which,
                expected,
                found,
            } => write!(
                f,
                "section '{section}' {which} mismatch: expected {expected}, found {found}"
            ),
            BpError::Bounds { what } => write!(f, "bounds violation: {what}"),
            BpError::UnknownSection(name) => write!(f, "unknown section: {name}"),
            BpError::UnknownTensor(name) => write!(f, "unknown tensor: {name}"),
            BpError::UnknownCodec(id) => write!(f, "unknown codec id: {id}"),
            BpError::Config(e) => write!(f, "config error: {e}"),
        }
    }
}

impl std::error::Error for BpError {}

impl From<std::io::Error> for BpError {
    fn from(e: std::io::Error) -> Self {
        BpError::Io(e)
    }
}

impl From<serde_json::Error> for BpError {
    fn from(e: serde_json::Error) -> Self {
        BpError::Json(e.to_string())
    }
}

pub type Result<T> = std::result::Result<T, BpError>;
