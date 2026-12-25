//! Streaming byte-for-byte repack of an existing `.phonon` pack to Format v3.
//!
//! Copies every section verbatim without re-quantizing or reordering experts,
//! updates the header to `version = 3` with an optional embedded
//! `expert_profile`, resolves section + expert offsets, recomputes `pack_id`,
//! and verifies that every section's BLAKE3 and SHA-256 match the source pack.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use phonon_core::{
    ExpertProfileHeader, FORMAT_VERSION_V3, HEADER_ALIGN, PackWriter, PhError, Result,
    SECTION_ALIGN, align_up,
};
use phonon_mmap::Pack;

const ZERO64: &str = "0000000000000000000000000000000000000000000000000000000000000000";
const STREAM_BUF_BYTES: usize = 8 * 1024 * 1024;

#[derive(Debug, Clone)]
pub struct RepackReport {
    pub in_version: u32,
    pub out_version: u32,
    pub sections: usize,
    pub tensors: usize,
    pub experts: usize,
    pub pack_id: String,
    pub has_expert_profile: bool,
    pub bytes: u64,
}

#[derive(Clone, Copy)]
struct RelProj {
    codes_rel: usize,
    scales_rel: usize,
}

#[derive(Clone, Copy)]
struct RelExpert {
    gate: RelProj,
    up: RelProj,
    down: RelProj,
}

/// Repack `in_path` (Format v1, v2, or v3) to Format v3 at `out_path`,
/// optionally embedding `expert_profile` in the v3 header.
pub fn repack_to_v3(
    in_path: &Path,
    out_path: &Path,
    expert_profile: Option<ExpertProfileHeader>,
) -> Result<RepackReport> {
    if let (Ok(a), Ok(b)) = (std::fs::canonicalize(in_path), std::fs::canonicalize(out_path))
        && a == b
    {
        return Err(PhError::Config(
            "repack input and output paths must be different files".into(),
        ));
    }

    let in_pack = Pack::open(in_path)?;
    let in_hdr = in_pack.header();
    let in_version = in_hdr.version;

    if let Some(ref prof) = expert_profile {
        prof.verify()?;
        for e in &in_hdr.experts_layout {
            if (e.layer as usize) >= prof.layers
                || (e.expert as usize) >= prof.experts_per_layer
            {
                return Err(PhError::Bounds {
                    what: format!(
                        "expert {}/{} exceeds expert_profile dimensions {}x{}",
                        e.layer, e.expert, prof.layers, prof.experts_per_layer
                    ),
                });
            }
        }
    }

    let src_sections: Vec<(String, usize, usize, String, String)> = in_hdr
        .sections
        .iter()
        .map(|s| {
            (
                s.name.clone(),
                s.offset,
                s.size,
                s.blake3.clone(),
                s.sha256.clone(),
            )
        })
        .collect();

    // Capture section-relative offsets for experts_layout so we can rebase them
    // if the experts section moves due to a larger v3 header.
    let old_experts_off = in_hdr
        .sections
        .iter()
        .find(|s| s.name == "experts")
        .map(|s| s.offset);
    let rel_experts: Vec<RelExpert> = if let Some(base) = old_experts_off {
        in_hdr
            .experts_layout
            .iter()
            .map(|e| RelExpert {
                gate: RelProj {
                    codes_rel: e.gate.codes_off.saturating_sub(base),
                    scales_rel: e.gate.scales_off.saturating_sub(base),
                },
                up: RelProj {
                    codes_rel: e.up.codes_off.saturating_sub(base),
                    scales_rel: e.up.scales_off.saturating_sub(base),
                },
                down: RelProj {
                    codes_rel: e.down.codes_off.saturating_sub(base),
                    scales_rel: e.down.scales_off.saturating_sub(base),
                },
            })
            .collect()
    } else {
        Vec::new()
    };

    let mut out_hdr = in_hdr.clone();
    out_hdr.version = FORMAT_VERSION_V3;
    out_hdr.pack_id = "0".repeat(32);
    out_hdr.expert_profile = expert_profile;
    for s in &mut out_hdr.sections {
        s.offset = 0;
        s.blake3 = ZERO64.to_string();
        s.sha256 = ZERO64.to_string();
    }

    // Fixed-point convergence mirroring PackWriter::create, updating both
    // section offsets and pack-absolute experts_layout offsets together.
    let mut prev_len = out_hdr.canonical_json()?.len();
    let mut converged = false;
    for _ in 0..8 {
        let padded = align_up(prev_len, HEADER_ALIGN);
        let mut off = align_up(22 + padded, SECTION_ALIGN);
        let mut new_experts_off: Option<usize> = None;
        for s in &mut out_hdr.sections {
            s.offset = off;
            if s.name == "experts" {
                new_experts_off = Some(off);
            }
            off = align_up(off + s.size, SECTION_ALIGN);
        }
        if let Some(base) = new_experts_off {
            for (e, r) in out_hdr.experts_layout.iter_mut().zip(rel_experts.iter()) {
                e.gate.codes_off = base + r.gate.codes_rel;
                e.gate.scales_off = base + r.gate.scales_rel;
                e.up.codes_off = base + r.up.codes_rel;
                e.up.scales_off = base + r.up.scales_rel;
                e.down.codes_off = base + r.down.codes_rel;
                e.down.scales_off = base + r.down.scales_rel;
            }
        }
        let next_len = out_hdr.canonical_json()?.len();
        if next_len == prev_len {
            converged = true;
            break;
        }
        prev_len = next_len;
    }
    if !converged {
        return Err(PhError::Config(
            "repack header offset fixed-point did not converge".into(),
        ));
    }
    // PackWriter::create expects section offsets to start at 0 (it re-solves
    // the exact same offsets on iteration 1).
    for s in &mut out_hdr.sections {
        s.offset = 0;
    }

    // Release the mmap before streaming so we do not hold extra mappings.
    drop(in_pack);

    let mut writer = PackWriter::create(out_path, out_hdr)?;
    let mut src_file = File::open(in_path)?;
    let mut buf = vec![0u8; STREAM_BUF_BYTES];

    for (name, src_off, size, _, _) in &src_sections {
        let planned = writer.begin_section(name)?;
        if planned != *size {
            return Err(PhError::Bounds {
                what: format!("repack section '{name}': planned {planned} != source {size}"),
            });
        }
        src_file.seek(SeekFrom::Start(*src_off as u64))?;
        let mut remaining = *size;
        let mut written = 0usize;
        while remaining > 0 {
            let want = remaining.min(buf.len());
            src_file.read_exact(&mut buf[..want])?;
            writer.write_section_chunk(&buf[..want])?;
            remaining -= want;
            written += want;
        }
        writer.end_section(written)?;
    }
    writer.finish()?;

    // Re-open the repacked file and verify section hashes match the source
    // pack byte-for-byte, plus header canonicality, pack_id, and profile.
    let out_pack = Pack::open(out_path)?;
    let out_h = out_pack.header();
    for (s, (src_name, _, _, src_b3, src_sha)) in out_h.sections.iter().zip(src_sections.iter()) {
        if s.name != *src_name {
            return Err(PhError::Config(format!(
                "repack section order mismatch: '{}' != '{src_name}'",
                s.name
            )));
        }
        if s.blake3 != *src_b3 {
            return Err(PhError::HashMismatch {
                section: s.name.clone(),
                which: "blake3 (vs source)",
                expected: src_b3.clone(),
                found: s.blake3.clone(),
            });
        }
        if s.sha256 != *src_sha {
            return Err(PhError::HashMismatch {
                section: s.name.clone(),
                which: "sha256 (vs source)",
                expected: src_sha.clone(),
                found: s.sha256.clone(),
            });
        }
    }
    if let Some(ref prof) = out_h.expert_profile {
        prof.verify()?;
    }
    let mut expected_hdr = out_h.clone();
    expected_hdr.finalize_pack_id()?;
    if expected_hdr.pack_id != out_h.pack_id {
        return Err(PhError::HashMismatch {
            section: "header".into(),
            which: "pack_id",
            expected: out_h.pack_id.clone(),
            found: expected_hdr.pack_id,
        });
    }

    let bytes = std::fs::metadata(out_path)?.len();
    Ok(RepackReport {
        in_version,
        out_version: out_h.version,
        sections: out_h.sections.len(),
        tensors: out_h.tensors.len(),
        experts: out_h.experts_layout.len(),
        pack_id: out_h.pack_id.clone(),
        has_expert_profile: out_h.expert_profile.is_some(),
        bytes,
    })
}
