//! Dual hashing: BLAKE3 + SHA-256 over the same bytes (PLAN.md §2 — Phonon format v1
//! dual hash). Every section and the pack_id carry both.

use sha2::Digest as _;

/// Streaming dual hasher: feed bytes once, get both hex digests.
pub struct DualHasher {
    blake3: blake3::Hasher,
    sha256: sha2::Sha256,
}

impl DualHasher {
    pub fn new() -> Self {
        Self {
            blake3: blake3::Hasher::new(),
            sha256: sha2::Sha256::new(),
        }
    }

    pub fn update(&mut self, data: &[u8]) {
        self.blake3.update(data);
        sha2::Digest::update(&mut self.sha256, data);
    }

    /// `(blake3 64-hex, sha256 64-hex)`.
    pub fn finish(self) -> (String, String) {
        let b3 = self.blake3.finalize();
        let sha = self.sha256.finalize();
        (
            b3.to_hex().to_string(),
            sha.iter().map(|b| format!("{b:02x}")).collect(),
        )
    }
}

impl Default for DualHasher {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Debug for DualHasher {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DualHasher").finish_non_exhaustive()
    }
}

/// One-shot dual hash of a byte slice.
pub fn dual_hash(data: &[u8]) -> (String, String) {
    let mut h = DualHasher::new();
    h.update(data);
    h.finish()
}

/// BLAKE3-128: first 16 bytes of the BLAKE3 digest, 32 hex chars. This is the
/// `pack_id` primitive.
pub fn blake3_128_hex(data: &[u8]) -> String {
    let out = blake3::hash(data);
    out.as_bytes()[..16]
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}
