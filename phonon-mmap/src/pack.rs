//! Pack open/read/verify.

use std::fs::File;
use std::path::Path;

use phonon_core::header::Header;
use phonon_core::SectionRecord;
use phonon_core::TensorRecord;
use phonon_core::{
    align_up, PhError, Result, FLAGS_V1, FORMAT_VERSION, HEADER_ALIGN, MAGIC, SECTION_ALIGN,
};
use memmap2::Mmap;

const MAX_HEADER_LEN: usize = 64 * 1024 * 1024; // generous; 60 MiB for 1.2k tensors

/// Per-pack verification outcome counts.
#[derive(Debug)]
pub struct VerifyReport {
    pub sections: usize,
    pub tensors: usize,
    pub experts: usize,
}

/// An open Phonon format v1 pack: one mmap of the whole file, header parsed once.
#[derive(Debug)]
pub struct Pack {
    mmap: Mmap,
    header: Header,
    /// Exact JSON extent of the header (preheader `header_len`), kept for the
    /// byte-level canonical check in `verify`.
    header_json_len: usize,
}

/// Warning text for a pack path whose name does not end in `.phonon`, else `None`.
pub fn extension_warning(path: &Path) -> Option<String> {
    let name = path.file_name()?.to_string_lossy();
    if name.ends_with(".phonon") {
        return None;
    }
    Some(format!(
        "warning: {} does not use the .phonon extension; the old .pp1 name is deprecated — rename it to .phonon",
        path.display()
    ))
}

impl Pack {
    /// Open `path`: preheader checks → JSON header → section span checks.
    /// Only the header decides validity; a name not ending in `.phonon`
    /// (e.g. the deprecated `.pp1`) still loads but prints one stderr warning.
    pub fn open(path: &Path) -> Result<Pack> {
        if let Some(w) = extension_warning(path) {
            eprintln!("{w}");
        }
        let file = File::open(path)?;
        let mmap = unsafe { Mmap::map(&file)? };
        let len = mmap.len();

        // 22-byte preheader.
        if len < 22 {
            return Err(PhError::Magic);
        }
        if &mmap[0..10] != MAGIC {
            return Err(PhError::Magic);
        }
        let version = u32::from_le_bytes(mmap[10..14].try_into().unwrap());
        // Readers accept N and N−1 (plain u32 compare — `as`-cast + `<` in one
        // condition trips a rustc parse quirk; keep it simple).
        if version < FORMAT_VERSION - 1 || version > FORMAT_VERSION {
            return Err(PhError::Version { found: version });
        }
        let flags = u32::from_le_bytes(mmap[18..22].try_into().unwrap());
        if flags != FLAGS_V1 {
            return Err(PhError::Config(format!("unknown flags {flags:#x}")));
        }
        let header_len = u32::from_le_bytes(mmap[14..18].try_into().unwrap()) as usize;
        if header_len == 0 || header_len > MAX_HEADER_LEN || header_len > len - 22 {
            return Err(PhError::HeaderLen(header_len as u64));
        }

        let header: Header = serde_json::from_slice(&mmap[22..22 + header_len])?;

        if header.version != version {
            return Err(PhError::Config(format!(
                "header version {} != preheader {version}",
                header.version
            )));
        }

        // Every section must span inside the file, aligned.
        let padded_header = align_up(header_len, HEADER_ALIGN);
        let mut expected_next = align_up(22 + padded_header, SECTION_ALIGN);
        for s in &header.sections {
            if s.offset % SECTION_ALIGN != 0 {
                return Err(PhError::Bounds {
                    what: format!(
                        "section '{}': offset {} not {SECTION_ALIGN}-aligned",
                        s.name, s.offset
                    ),
                });
            }
            if s.offset < expected_next {
                return Err(PhError::Bounds {
                    what: format!(
                        "section '{}': offset {} overlaps preceding layout (next free {})",
                        s.name, s.offset, expected_next
                    ),
                });
            }
            let end = s.offset + s.size;
            if end > len {
                return Err(PhError::Bounds {
                    what: format!(
                        "section '{}' spans [{}, {}) past EOF {len}",
                        s.name, s.offset, end
                    ),
                });
            }
            expected_next = align_up(end, SECTION_ALIGN);
        }

        Ok(Pack {
            mmap,
            header,
            header_json_len: header_len,
        })
    }

    pub fn header(&self) -> &Header {
        &self.header
    }

    pub fn sections(&self) -> &[SectionRecord] {
        &self.header.sections
    }

    pub fn tensor(&self, name: &str) -> Result<&TensorRecord> {
        let t = self
            .header
            .tensors
            .get(name)
            .ok_or_else(|| PhError::UnknownTensor(name.to_string()))?;
        let sec = self
            .header
            .sections
            .iter()
            .find(|s| s.name == t.section)
            .ok_or_else(|| PhError::UnknownSection(t.section.clone()))?;
        let end = t
            .offset
            .checked_add(t.size)
            .ok_or_else(|| PhError::Bounds {
                what: format!("tensor '{name}': offset+size overflows"),
            })?;
        if end > sec.size {
            return Err(PhError::Bounds {
                what: format!(
                    "tensor '{name}': [{}, {}) past section '{}' size {}",
                    t.offset, end, sec.name, sec.size
                ),
            });
        }
        Ok(t)
    }

    pub fn section(&self, name: &str) -> Result<&[u8]> {
        let rec = self
            .header
            .sections
            .iter()
            .find(|s| s.name == name)
            .ok_or_else(|| PhError::UnknownSection(name.to_string()))?;
        Ok(&self.mmap[rec.offset..rec.offset + rec.size])
    }

    /// Verify: per-section dual hashes → structural resolution (every tensor,
    /// every expert projection inside its section) → byte-level canonical
    /// re-serialization of the header.
    pub fn verify(&self) -> Result<VerifyReport> {
        // 1. Section hashes.
        for s in &self.header.sections {
            let data = self.section(&s.name)?;
            let (b3, sha) = phonon_core::dual_hash(data);
            if b3 != s.blake3 {
                return Err(PhError::HashMismatch {
                    section: s.name.clone(),
                    which: "blake3",
                    expected: s.blake3.clone(),
                    found: b3,
                });
            }
            if sha != s.sha256 {
                return Err(PhError::HashMismatch {
                    section: s.name.clone(),
                    which: "sha256",
                    expected: s.sha256.clone(),
                    found: sha,
                });
            }
        }

        // 2. Structural: every tensor resolves within its section.
        for name in self.header.tensors.keys() {
            self.tensor(name)?;
        }

        // 3. Structural: every expert projection lives inside the experts
        //    section (pack-absolute offsets).
        if !self.header.experts_layout.is_empty() {
            let exp = self
                .header
                .sections
                .iter()
                .find(|s| s.name == "experts")
                .ok_or_else(|| PhError::Bounds {
                    what: "experts_layout present but no 'experts' section".into(),
                })?;
            let span = (exp.offset, exp.offset + exp.size);
            for e in &self.header.experts_layout {
                for (which, p) in [
                    ("gate", &e.gate),
                    ("up", &e.up),
                    ("down", &e.down),
                ] {
                    for (kind, off, len) in [
                        ("codes", p.codes_off, p.codes_len),
                        ("scales", p.scales_off, p.scales_len),
                    ] {
                        let end = off.checked_add(len).ok_or_else(|| PhError::Bounds {
                            what: format!(
                                "expert {}/{} {kind} {which}: offset+size overflows",
                                e.layer, e.expert
                            ),
                        })?;
                        if off < span.0 || end > span.1 {
                            return Err(PhError::Bounds {
                                what: format!(
                                    "expert {}/{} {kind} {which}: [{off}, {end}) outside experts section [{}, {})",
                                    e.layer, e.expert, span.0, span.1
                                ),
                            });
                        }
                    }
                }
            }
        }

        // 4. Byte-level canonical check: re-serializing the parsed header must
        //    reproduce the on-disk JSON extent exactly.
        let canon = self.header.canonical_json()?;
        let on_disk = &self.mmap[22..22 + self.header_json_len];
        if canon.len() != on_disk.len() || !canon.eq(on_disk) {
            return Err(PhError::Config(
                "header JSON is not canonical (re-serialization differs from disk)".into(),
            ));
        }

        Ok(VerifyReport {
            sections: self.header.sections.len(),
            tensors: self.header.tensors.len(),
            experts: self.header.experts_layout.len(),
        })
    }
}
