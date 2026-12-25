//! Two-phase pack writer.
//!
//! Phase 1 (`create`): solve the header fixed-point (section offsets depend on
//! the JSON length, which depends on the offsets' digit widths), write the
//! preheader + zero-padded JSON header.
//! Phase 2 (`write_section` / `finish`): stream sections at their resolved
//! offsets, then rewrite the header **in place** with the real dual hashes —
//! fixed-width 64-hex placeholders guarantee the JSON length never changes,
//! so the file length is stable from `create` onward.

use std::fs::File;
use std::io::{Seek, SeekFrom, Write};
use std::path::Path;

use crate::error::{PhError, Result};
use crate::hash::DualHasher;
use crate::header::Header;
use crate::{
    FLAGS_V1, FORMAT_VERSION_V3, HEADER_ALIGN, MAGIC, SECTION_ALIGN, align_up,
    is_supported_version,
};

const ZERO64: &str = "0000000000000000000000000000000000000000000000000000000000000000";
const MAX_CONVERGE_ITERS: usize = 8;

#[derive(Debug)]
struct SectionPlan {
    name: String,
    #[allow(dead_code)] // carried for parity with the header record
    tier: String,
    offset: usize,
    size: usize,
    /// End of the zero-fill region following this section's data (the next
    /// section's offset, or the section end for the last section).
    padded_end: usize,
    hasher: DualHasher,
}

#[derive(Debug)]
pub struct PackWriter {
    file: File,
    header: Header,
    plans: Vec<SectionPlan>,
    header_padded_len: usize,
    header_json_len: usize,
    next_section: usize,
}

impl PackWriter {
    /// Create (truncate) the pack file at `path` and write the converged
    /// header. `header.sections` must carry correct `name`/`tier`/`size` with
    /// `offset == 0` and placeholder hashes (`"0"`×64); offsets and hashes are
    /// resolved/overwritten here.
    pub fn create(path: &Path, header: Header) -> Result<Self> {
        let mut header = header;
        if !is_supported_version(header.version) {
            return Err(PhError::Version {
                found: header.version,
            });
        }
        if let Some(ref prof) = header.expert_profile {
            if header.version < FORMAT_VERSION_V3 {
                return Err(PhError::Config(format!(
                    "expert_profile requires format version >= {FORMAT_VERSION_V3} (got {})",
                    header.version
                )));
            }
            prof.verify()?;
        }
        for s in &header.sections {
            if s.offset != 0 || s.blake3 != ZERO64 || s.sha256 != ZERO64 {
                return Err(PhError::Config(format!(
                    "section '{}' must start zeroed (offset 0, placeholder hashes)",
                    s.name
                )));
            }
        }
        header.finalize_pack_id()?;

        let mut plans: Vec<SectionPlan> = header
            .sections
            .iter()
            .map(|s| SectionPlan {
                name: s.name.clone(),
                tier: s.tier.clone(),
                offset: 0,
                size: s.size,
                padded_end: 0,
                hasher: DualHasher::new(),
            })
            .collect();

        // Fixed-point: offsets ← f(json length) ← g(offsets). Digit widths
        // stabilize after a round or two; bail loudly if they don't.
        let mut json = header.canonical_json()?;
        let mut prev_len = json.len();
        let mut converged = false;
        for _ in 0..MAX_CONVERGE_ITERS {
            let padded = align_up(json.len(), HEADER_ALIGN);
            let mut off = align_up(22 + padded, SECTION_ALIGN);
            for p in plans.iter_mut() {
                p.offset = off;
                off = align_up(off + p.size, SECTION_ALIGN);
            }
            for (s, p) in header.sections.iter_mut().zip(plans.iter()) {
                s.offset = p.offset;
            }
            let json2 = header.canonical_json()?;
            converged = json2.len() == prev_len;
            json = json2;
            if converged {
                break;
            }
            prev_len = json.len();
        }
        if !converged {
            return Err(PhError::Config("header length did not converge".into()));
        }

        let n = plans.len();
        for i in 0..n {
            plans[i].padded_end = if i + 1 < n {
                plans[i + 1].offset
            } else {
                plans[i].offset + plans[i].size
            };
        }

        let header_padded_len = align_up(json.len(), HEADER_ALIGN);
        let header_json_len = json.len();
        let mut file = File::create(path)?;
        let mut pre = Vec::with_capacity(22);
        pre.extend_from_slice(&MAGIC);
        pre.extend_from_slice(&header.version.to_le_bytes());
        pre.extend_from_slice(&(header_json_len as u32).to_le_bytes());
        pre.extend_from_slice(&FLAGS_V1.to_le_bytes());
        file.write_all(&pre)?;
        file.write_all(&json)?;
        file.write_all(&vec![0u8; header_padded_len - json.len()])?;

        Ok(Self {
            file,
            header,
            plans,
            header_padded_len,
            header_json_len,
            next_section: 0,
        })
    }

    /// Write one section's chunks at its resolved offset, in header order.
    /// The inter-section gap up to the next section's offset is zero-filled.
    pub fn write_section(&mut self, name: &str, chunks: &[&[u8]]) -> Result<()> {
        let idx = self.next_section;
        if idx >= self.plans.len() || self.plans[idx].name != name {
            let expected = self
                .plans
                .get(idx)
                .map(|p| p.name.as_str())
                .unwrap_or("<none left>");
            return Err(PhError::Config(format!(
                "section '{name}' written out of header order (expected '{expected}')"
            )));
        }
        let (offset, size, padded_end) = {
            let p = &self.plans[idx];
            (p.offset, p.size, p.padded_end)
        };
        let total: usize = chunks.iter().map(|c| c.len()).sum();
        if total != size {
            return Err(PhError::Bounds {
                what: format!("section '{name}': chunks total {total} bytes, planned {size}"),
            });
        }
        self.file.seek(SeekFrom::Start(offset as u64))?;
        for c in chunks {
            self.file.write_all(c)?;
            self.plans[idx].hasher.update(c);
        }
        if padded_end > offset + size {
            self.file.seek(SeekFrom::Start((offset + size) as u64))?;
            self.file
                .write_all(&vec![0u8; padded_end - offset - size])?;
        }
        self.next_section += 1;
        Ok(())
    }

    /// Begin writing one section in streaming fashion (chunks fed via
    /// write_section_chunk and finalized via end_section).
    pub fn begin_section(&mut self, name: &str) -> Result<usize> {
        let idx = self.next_section;
        if idx >= self.plans.len() || self.plans[idx].name != name {
            let expected = self
                .plans
                .get(idx)
                .map(|p| p.name.as_str())
                .unwrap_or("<none left>");
            return Err(PhError::Config(format!(
                "section '{name}' written out of header order (expected '{expected}')"
            )));
        }
        let offset = self.plans[idx].offset;
        let size = self.plans[idx].size;
        self.file.seek(SeekFrom::Start(offset as u64))?;
        Ok(size)
    }

    /// Stream one chunk into the section opened by begin_section.
    pub fn write_section_chunk(&mut self, chunk: &[u8]) -> Result<()> {
        let idx = self.next_section;
        self.file.write_all(chunk)?;
        self.plans[idx].hasher.update(chunk);
        Ok(())
    }

    /// Finalize a section opened by begin_section: verify exact byte count
    /// and zero-fill any inter-section padding.
    pub fn end_section(&mut self, written: usize) -> Result<()> {
        let idx = self.next_section;
        let (name, offset, size, padded_end) = {
            let p = &self.plans[idx];
            (p.name.clone(), p.offset, p.size, p.padded_end)
        };
        if written != size {
            return Err(PhError::Bounds {
                what: format!("section '{name}': streamed {written} bytes, planned {size}"),
            });
        }
        if padded_end > offset + size {
            self.file.seek(SeekFrom::Start((offset + size) as u64))?;
            self.file
                .write_all(&vec![0u8; padded_end - offset - size])?;
        }
        self.next_section += 1;
        Ok(())
    }

    /// Rewrite the header in place with the real section dual hashes. The
    /// canonical JSON length is provably unchanged (fixed-width hashes, same
    /// offsets), so the file length never moves.
    pub fn finish(&mut self) -> Result<()> {
        if self.next_section != self.plans.len() {
            return Err(PhError::Config(format!(
                "{}/{} sections written at finish",
                self.next_section,
                self.plans.len()
            )));
        }
        for (s, p) in self.header.sections.iter_mut().zip(self.plans.iter_mut()) {
            let (b3, sha) = std::mem::take(&mut p.hasher).finish();
            s.blake3 = b3;
            s.sha256 = sha;
        }
        self.header.finalize_pack_id()?;
        let json = self.header.canonical_json()?;
        if json.len() != self.header_json_len {
            return Err(PhError::Config(format!(
                "header length changed during finish: {} != {} (fixed-width hashes broken)",
                json.len(),
                self.header_json_len
            )));
        }
        self.file.seek(SeekFrom::Start(22))?;
        self.file.write_all(&json)?;
        self.file
            .write_all(&vec![0u8; self.header_padded_len - json.len()])?;
        Ok(())
    }
}
