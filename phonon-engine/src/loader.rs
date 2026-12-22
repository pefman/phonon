//! Phonon format v1 pack loader and fixed-placement map (PLAN.md §7, design doc §5.2).
//!
//! Placement is a constant on the RTX 5080 dev box:
//! - `dense` (`hot` tier, ~5.65 GiB): targeted for VRAM (resident BF16).
//! - `experts` (`warm` tier, ~18.1 GiB): page-locked host RAM via `libc::mlock`
//!   directly on the read-only mmap (zero-copy — avoids doubling RSS on a 62 GiB box).
//! - `ngram` (`cold` tier, ~20.5 GiB): page-locked host RAM via `libc::mlock`.
//! - `mtp` (`mtp.*` records, 31 tensors): parsed in header, **never mapped** (§9.1).

use std::collections::BTreeMap;
use std::fs::File;
use std::path::Path;

use phonon_core::header::{ExpertRecord, NgramInfo, ProjectionRecord, TensorRecord};
use phonon_mmap::Pack;

use crate::{EngineError, EngineResult};

/// KV-cache representation for the 10 QSA attention layers (PLAN.md §9.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KvMode {
    /// Default v0.2.0 path: NVFP4 quantize-on-write / dequant-on-read.
    #[default]
    Nvfp4,
    /// Debug switch (`--kv-cache bf16`): store raw BF16/f32 K/V without NVFP4 quantization.
    Bf16,
}

/// Loader placement options.
#[derive(Debug, Clone, Copy)]
pub struct PlacementOpts {
    pub kv_mode: KvMode,
    /// Call `libc::mlock` on the `experts` and `ngram` mmap spans.
    pub mlock_host: bool,
}

impl Default for PlacementOpts {
    fn default() -> Self {
        Self {
            kv_mode: KvMode::Nvfp4,
            mlock_host: false,
        }
    }
}

/// Logical placement of each tensor record in the pack.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Placement {
    /// Resident in GPU VRAM (`dense` / `hot` tier).
    Vram,
    /// Resident in page-locked host RAM (`experts` / `ngram` tiers).
    LockedRam { offset: usize, size: usize },
    /// Intentionally unmapped (`mtp.*` records, PLAN.md §9.1).
    Unmapped,
}

/// Loaded Phonon format v1 pack with placement table and fast expert/tensor accessors.
pub struct EngineWeights {
    pack: Pack,
    pack_file: Option<File>,
    placements: BTreeMap<String, Placement>,
    experts_section_pack_offset: usize,
    ngram_section_pack_offset: usize,
    ngram_section_bytes: usize,
    /// `expert_index[layer][expert]` -> index into `pack.header().experts_layout`.
    expert_index: Vec<Vec<Option<usize>>>,
    mlocked_experts_bytes: usize,
    mlocked_ngram_bytes: usize,
    opts: PlacementOpts,
}

impl EngineWeights {
    /// Open a Phonon format v1 pack from `path` and apply the fixed placement policy.
    pub fn open(path: &Path, opts: &PlacementOpts) -> EngineResult<Self> {
        let pack = Pack::open(path)?;
        let file = File::open(path)?;
        let mut w = Self::from_pack(pack, opts)?;
        w.pack_file = Some(file);
        Ok(w)
    }

    /// Build `EngineWeights` from an already-opened `Pack`.
    pub fn from_pack(pack: Pack, opts: &PlacementOpts) -> EngineResult<Self> {
        let header = pack.header();

        // Map section name -> (tier, pack_offset, size)
        let mut section_meta: BTreeMap<&str, (&str, usize, usize)> = BTreeMap::new();
        for s in &header.sections {
            section_meta.insert(s.name.as_str(), (s.tier.as_str(), s.offset, s.size));
        }

        let mut placements = BTreeMap::new();
        for (name, rec) in &header.tensors {
            if name.starts_with("mtp.") || rec.section == "mtp" {
                placements.insert(name.clone(), Placement::Unmapped);
                continue;
            }
            let tier = section_meta
                .get(rec.section.as_str())
                .map(|(t, _, _)| *t)
                .unwrap_or("unknown");
            let placement = match (rec.section.as_str(), tier) {
                ("dense", _) | (_, "hot") => Placement::Vram,
                ("experts", _) | ("ngram", _) | (_, "warm") | (_, "cold") => Placement::LockedRam {
                    offset: rec.offset,
                    size: rec.size,
                },
                _ => Placement::Unmapped,
            };
            placements.insert(name.clone(), placement);
        }

        let experts_section_pack_offset = section_meta
            .get("experts")
            .map(|(_, off, _)| *off)
            .unwrap_or(0);
        let (ngram_section_pack_offset, ngram_section_bytes) = section_meta
            .get("ngram")
            .map(|(_, off, sz)| (*off, *sz))
            .unwrap_or((0, 0));

        // Build (layer, expert) -> layout index lookup table.
        let max_layer = header
            .experts_layout
            .iter()
            .map(|e| e.layer as usize)
            .max()
            .map(|m| m + 1)
            .unwrap_or(0);
        let max_expert = header
            .experts_layout
            .iter()
            .map(|e| e.expert as usize)
            .max()
            .map(|m| m + 1)
            .unwrap_or(0);
        let mut expert_index = vec![vec![None; max_expert]; max_layer];
        for (idx, rec) in header.experts_layout.iter().enumerate() {
            expert_index[rec.layer as usize][rec.expert as usize] = Some(idx);
        }

        let mut mlocked_experts_bytes = 0usize;
        let mut mlocked_ngram_bytes = 0usize;
        if opts.mlock_host {
            if let Ok(sec) = pack.section("experts")
                && !sec.is_empty()
            {
                mlock_slice(sec)?;
                mlocked_experts_bytes = sec.len();
            }
            if let Ok(sec) = pack.section("ngram")
                && !sec.is_empty()
            {
                mlock_slice(sec)?;
                mlocked_ngram_bytes = sec.len();
            }
        }

        Ok(Self {
            pack,
            pack_file: None,
            placements,
            experts_section_pack_offset,
            ngram_section_pack_offset,
            ngram_section_bytes,
            expert_index,
            mlocked_experts_bytes,
            mlocked_ngram_bytes,
            opts: *opts,
        })
    }

    pub fn pack(&self) -> &Pack {
        &self.pack
    }

    pub fn pack_file(&self) -> Option<&File> {
        self.pack_file.as_ref()
    }

    pub fn experts_section_pack_offset(&self) -> usize {
        self.experts_section_pack_offset
    }

    pub fn ngram_section_pack_offset(&self) -> usize {
        self.ngram_section_pack_offset
    }

    pub fn ngram_section_bytes(&self) -> usize {
        self.ngram_section_bytes
    }

    pub fn has_drafter(&self) -> bool {
        self.pack.header().drafter.is_some()
            && self
                .pack
                .header()
                .sections
                .iter()
                .any(|s| s.name == "drafter" && s.size > 0)
    }

    pub fn drafter_info(&self) -> Option<&phonon_core::header::DrafterInfo> {
        self.pack.header().drafter.as_ref()
    }

    pub fn drafter_section_bytes(&self) -> usize {
        self.pack
            .header()
            .sections
            .iter()
            .find(|s| s.name == "drafter")
            .map(|s| s.size)
            .unwrap_or(0)
    }

    pub fn drafter_tensor_bytes(&self, raw_name: &str) -> EngineResult<(&TensorRecord, &[u8])> {
        let full = format!("drafter.{raw_name}");
        let rec = self
            .pack
            .header()
            .tensors
            .get(&full)
            .ok_or_else(|| EngineError::Invalid(full.clone()))?;
        let sec = self
            .pack
            .section(&rec.section)
            .map_err(|e| EngineError::Invalid(format!("drafter section {}: {e}", rec.section)))?;
        let end = rec.offset + rec.size;
        if end > sec.len() {
            return Err(EngineError::Invalid(format!(
                "drafter tensor {full} out of bounds ({end} > {})",
                sec.len()
            )));
        }
        Ok((rec, &sec[rec.offset..end]))
    }

    /// Hint to the OS to drop file-backed page cache for the experts mmap section.
    pub fn advise_dontneed_experts(&self) {
        if self.mlocked_experts_bytes > 0 {
            return;
        }
        if let Ok(sec) = self.pack.section("experts")
            && !sec.is_empty()
        {
            unsafe {
                libc::madvise(
                    sec.as_ptr() as *mut libc::c_void,
                    sec.len(),
                    libc::MADV_DONTNEED,
                );
            }
        }
    }

    /// Hint to the OS to drop file-backed page cache for the ngram mmap section.
    pub fn advise_willneed_section(&self, name: &str) {
        #[cfg(unix)]
        if let Some(f) = self.pack_file() {
            use std::os::unix::io::AsRawFd;
            if let Some(sec) = self.pack.header().sections.iter().find(|s| s.name == name) {
                unsafe {
                    libc::posix_fadvise(
                        f.as_raw_fd(),
                        sec.offset as libc::off_t,
                        sec.size as libc::off_t,
                        libc::POSIX_FADV_WILLNEED,
                    );
                }
            }
        }
        #[cfg(not(unix))]
        let _ = name;
    }

    pub fn advise_sequential_range(&self, offset: u64, len: u64) {
        #[cfg(unix)]
        if let Some(f) = self.pack_file() {
            use std::os::unix::io::AsRawFd;
            unsafe {
                libc::posix_fadvise(
                    f.as_raw_fd(),
                    offset as libc::off_t,
                    len as libc::off_t,
                    libc::POSIX_FADV_SEQUENTIAL,
                );
            }
        }
        #[cfg(not(unix))]
        let _ = (offset, len);
    }

    pub fn advise_dontneed_range(&self, offset: u64, len: u64) {
        #[cfg(unix)]
        if let Some(f) = self.pack_file() {
            use std::os::unix::io::AsRawFd;
            unsafe {
                libc::posix_fadvise(
                    f.as_raw_fd(),
                    offset as libc::off_t,
                    len as libc::off_t,
                    libc::POSIX_FADV_DONTNEED,
                );
            }
        }
        #[cfg(not(unix))]
        let _ = (offset, len);
    }

    pub fn advise_dontneed_ngram(&self) {
        if self.mlocked_ngram_bytes > 0 {
            return;
        }
        if let Ok(sec) = self.pack.section("ngram")
            && !sec.is_empty()
        {
            unsafe {
                libc::madvise(
                    sec.as_ptr() as *mut libc::c_void,
                    sec.len(),
                    libc::MADV_DONTNEED,
                );
            }
        }
    }

    pub fn opts(&self) -> &PlacementOpts {
        &self.opts
    }

    pub fn placements(&self) -> &BTreeMap<String, Placement> {
        &self.placements
    }

    pub fn mlocked_experts_bytes(&self) -> usize {
        self.mlocked_experts_bytes
    }

    pub fn mlocked_ngram_bytes(&self) -> usize {
        self.mlocked_ngram_bytes
    }

    pub fn ngram_info(&self) -> Option<&NgramInfo> {
        self.pack.header().ngram.as_ref()
    }

    /// Borrow the raw bytes and record metadata of a named tensor.
    pub fn tensor_bytes(&self, name: &str) -> EngineResult<(&TensorRecord, &[u8])> {
        if matches!(self.placements.get(name), Some(Placement::Unmapped)) {
            return Err(EngineError::Invalid(format!(
                "tensor '{name}' is intentionally unmapped"
            )));
        }
        let rec = self.pack.tensor(name)?;
        let sec = self.pack.section(&rec.section)?;
        Ok((rec, &sec[rec.offset..rec.offset + rec.size]))
    }

    /// Look up the `ExpertRecord` for `(layer, expert)`.
    pub fn expert_record(&self, layer: usize, expert: usize) -> Option<&ExpertRecord> {
        let idx = *self.expert_index.get(layer)?.get(expert)?;
        self.pack.header().experts_layout.get(idx?)
    }

    /// Return `(codes, scales_tiled)` slices for one expert projection directly
    /// from the locked `experts` section using pack-absolute offsets.
    pub fn expert_slices<'a>(
        &'a self,
        proj: &ProjectionRecord,
    ) -> EngineResult<(&'a [u8], &'a [u8])> {
        let sec = self.pack.section("experts")?;
        let base = self.experts_section_pack_offset;
        let c_start = proj.codes_off.checked_sub(base).ok_or_else(|| {
            EngineError::Invalid("expert codes_off before experts section".into())
        })?;
        let c_end = c_start + proj.codes_len;
        let s_start = proj.scales_off.checked_sub(base).ok_or_else(|| {
            EngineError::Invalid("expert scales_off before experts section".into())
        })?;
        let s_end = s_start + proj.scales_len;
        if c_end > sec.len() || s_end > sec.len() {
            return Err(EngineError::Invalid(
                "expert projection slice out of bounds".into(),
            ));
        }
        Ok((&sec[c_start..c_end], &sec[s_start..s_end]))
    }
}

impl Drop for EngineWeights {
    fn drop(&mut self) {
        if self.mlocked_experts_bytes > 0
            && let Ok(sec) = self.pack.section("experts")
        {
            let _ = munlock_slice(sec);
        }
        if self.mlocked_ngram_bytes > 0
            && let Ok(sec) = self.pack.section("ngram")
        {
            let _ = munlock_slice(sec);
        }
    }
}

fn mlock_slice(buf: &[u8]) -> EngineResult<()> {
    let rc = unsafe { libc::mlock(buf.as_ptr() as *const libc::c_void, buf.len()) };
    if rc != 0 {
        let err = std::io::Error::last_os_error();
        return Err(EngineError::Io(std::io::Error::new(
            err.kind(),
            format!("mlock({} bytes) failed: {err}", buf.len()),
        )));
    }
    Ok(())
}

fn munlock_slice(buf: &[u8]) -> EngineResult<()> {
    let rc = unsafe { libc::munlock(buf.as_ptr() as *const libc::c_void, buf.len()) };
    if rc != 0 {
        return Err(EngineError::Io(std::io::Error::last_os_error()));
    }
    Ok(())
}
