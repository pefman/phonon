//! Zero-copy Phonon format v1 pack reader: mmap the file, parse the header once, serve
//! sections/tensors as slices, and verify every section's dual hashes.

mod pack;

pub use pack::{extension_warning, Pack, VerifyReport};
