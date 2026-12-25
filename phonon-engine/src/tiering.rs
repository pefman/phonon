//! Auto-sizing 3-tier memory placement planner (v0.4.0, PLAN.md §2 Q3).
//!
//! Priority order:
//! 1. Dense weights + GPU workspaces + KV cache budget + VRAM safety reserve (default 1 GiB).
//! 2. Remaining free VRAM -> hottest experts (zero-copy in grouped NVFP4 GEMM).
//! 3. Page-locked host RAM (cudaMallocHost) -> remaining experts (zero per-token staging copy).
//! 4. SSD (pread + optional POSIX_FADV_DONTNEED) -> overflow experts and n-gram table when RAM is tight.

use std::cmp::Reverse;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::loader::KvMode;
use crate::{EngineError, EngineResult};

pub const MIB: usize = 1024 * 1024;
pub const DEFAULT_VRAM_RESERVE_MIB: usize = 1024;
pub const DEFAULT_NGRAM_CACHE_MIB: usize = 64;
/// Exact packed size of one Qwen4-35B-A3B NVFP4 expert in ExpertSlotLayout(2048, 512).
pub const DEFAULT_EXPERT_STRIDE_BYTES: usize = 1_769_472;

/// Memory tier assigned to one (layer, expert) pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ExpertTier {
    Vram,
    PinnedRam,
    Ssd,
}

/// Active n-gram table storage mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum NgramMode {
    Ram,
    Ssd,
}

impl NgramMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            NgramMode::Ram => "ram",
            NgramMode::Ssd => "ssd",
        }
    }
}

/// CLI / env option for n-gram table storage mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum NgramModeOpt {
    #[default]
    Auto,
    Ram,
    Ssd,
}

impl NgramModeOpt {
    pub fn parse(s: &str) -> EngineResult<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "ram" => Ok(Self::Ram),
            "ssd" => Ok(Self::Ssd),
            other => Err(EngineError::Invalid(format!(
                "invalid --ngram-location '{other}' (expected auto|ram|ssd)"
            ))),
        }
    }
}

/// User-facing tiering options (CLI flags or PHONON_* environment variables).
#[derive(Debug, Clone)]
pub struct TierOpts {
    pub vram_reserve_mib: usize,
    pub max_vram_mib: Option<usize>,
    pub ram_reserve_mib: Option<usize>,
    pub max_ram_mib: Option<usize>,
    pub vram_experts: Option<usize>,
    pub ram_experts: Option<usize>,
    pub ngram_mode: NgramModeOpt,
    pub ngram_cache_mib: usize,
    pub expert_profile: Option<PathBuf>,
    pub dump_expert_profile: Option<PathBuf>,
    pub calibrate: bool,
}

impl Default for TierOpts {
    fn default() -> Self {
        Self {
            vram_reserve_mib: DEFAULT_VRAM_RESERVE_MIB,
            max_vram_mib: None,
            ram_reserve_mib: None,
            max_ram_mib: None,
            vram_experts: None,
            ram_experts: None,
            ngram_mode: NgramModeOpt::Auto,
            ngram_cache_mib: DEFAULT_NGRAM_CACHE_MIB,
            expert_profile: None,
            dump_expert_profile: None,
            calibrate: false,
        }
    }
}

/// Parse a memory size string into MiB.
///
/// Accepts plain integers (interpreted as MiB for backward compatibility) or
/// decimal/integer values with case-insensitive binary suffixes:
/// `K`/`KB`/`KiB`, `M`/`MB`/`MiB`, `G`/`GB`/`GiB`, `T`/`TB`/`TiB`.
/// Examples: `"1024"` -> 1024, `"512M"` -> 512, `"12G"` -> 12288, `"1.5G"` -> 1536.
pub fn parse_size_mib(raw: &str) -> EngineResult<usize> {
    let s = raw.trim();
    if s.is_empty() {
        return Err(EngineError::Invalid("empty memory size".into()));
    }
    let split = s
        .find(|c: char| !c.is_ascii_digit() && c != '.')
        .unwrap_or(s.len());
    let (num_str, unit_raw) = s.split_at(split);
    if num_str.is_empty() {
        return Err(EngineError::Invalid(format!(
            "invalid memory size '{raw}' (expected e.g. 512M, 12G, 1.5G, or plain MiB)"
        )));
    }
    let unit = unit_raw.trim().to_ascii_lowercase();
    if unit.is_empty() {
        return num_str.parse::<usize>().map_err(|_| {
            EngineError::Invalid(format!(
                "invalid memory size '{raw}' (plain numbers must be non-negative integer MiB)"
            ))
        });
    }
    let val: f64 = num_str.parse().map_err(|_| {
        EngineError::Invalid(format!(
            "invalid memory size '{raw}' (bad numeric part '{num_str}')"
        ))
    })?;
    if !val.is_finite() || val < 0.0 {
        return Err(EngineError::Invalid(format!(
            "invalid memory size '{raw}' (must be a non-negative finite number)"
        )));
    }
    let mult_mib: f64 = match unit.as_str() {
        "k" | "kb" | "kib" => 1.0 / 1024.0,
        "m" | "mb" | "mib" => 1.0,
        "g" | "gb" | "gib" => 1024.0,
        "t" | "tb" | "tib" => 1024.0 * 1024.0,
        _ => {
            return Err(EngineError::Invalid(format!(
                "invalid memory size unit '{unit_raw}' in '{raw}' (expected K, M, G, or T)"
            )));
        }
    };
    let mib = (val * mult_mib).round();
    if !mib.is_finite() || mib < 0.0 || mib > (usize::MAX as f64) {
        return Err(EngineError::Invalid(format!(
            "memory size '{raw}' overflows usize MiB"
        )));
    }
    Ok(mib as usize)
}

fn parse_size_env(name: &str, v: &str) -> EngineResult<usize> {
    parse_size_mib(v).map_err(|e| EngineError::Invalid(format!("invalid {name}='{v}': {e}")))
}

impl TierOpts {
    /// Load tiering defaults overlaid with PHONON_* environment variables.
    pub fn from_env() -> EngineResult<Self> {
        let mut opts = Self::default();
        if let Ok(v) = std::env::var("PHONON_VRAM_RESERVE")
            && !v.is_empty()
        {
            opts.vram_reserve_mib = parse_size_env("PHONON_VRAM_RESERVE", &v)?;
        }
        if let Ok(v) = std::env::var("PHONON_MAX_VRAM")
            && !v.is_empty()
        {
            opts.max_vram_mib = Some(parse_size_env("PHONON_MAX_VRAM", &v)?);
        }
        if let Ok(v) = std::env::var("PHONON_RAM_RESERVE")
            && !v.is_empty()
        {
            opts.ram_reserve_mib = Some(parse_size_env("PHONON_RAM_RESERVE", &v)?);
        }
        if let Ok(v) = std::env::var("PHONON_MAX_RAM")
            && !v.is_empty()
        {
            opts.max_ram_mib = Some(parse_size_env("PHONON_MAX_RAM", &v)?);
        }
        if let Ok(v) = std::env::var("PHONON_VRAM_EXPERTS")
            && !v.is_empty()
        {
            opts.vram_experts = Some(parse_usize_env("PHONON_VRAM_EXPERTS", &v)?);
        }
        if let Ok(v) = std::env::var("PHONON_RAM_EXPERTS")
            && !v.is_empty()
        {
            opts.ram_experts = Some(parse_usize_env("PHONON_RAM_EXPERTS", &v)?);
        }
        if let Ok(v) = std::env::var("PHONON_NGRAM_LOCATION")
            && !v.is_empty()
        {
            opts.ngram_mode = NgramModeOpt::parse(&v)?;
        }
        if let Ok(v) = std::env::var("PHONON_NGRAM_CACHE")
            && !v.is_empty()
        {
            opts.ngram_cache_mib = parse_size_env("PHONON_NGRAM_CACHE", &v)?;
        }
        if let Ok(v) = std::env::var("PHONON_EXPERT_PROFILE")
            && !v.is_empty()
        {
            opts.expert_profile = Some(PathBuf::from(v));
        }
        if let Ok(v) = std::env::var("PHONON_CALIBRATE")
            && !v.is_empty()
        {
            opts.calibrate = matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            );
        }
        Ok(opts)
    }
}

fn parse_usize_env(name: &str, val: &str) -> EngineResult<usize> {
    val.trim()
        .parse::<usize>()
        .map_err(|e| EngineError::Invalid(format!("invalid {name}='{val}': {e}")))
}

/// Snapshot of system GPU + host memory capacities used as pure input to plan_tiers.
#[derive(Debug, Clone, Copy)]
pub struct SystemMemoryProbe {
    /// Post-dense free VRAM in bytes (from cudaMemGetInfo).
    pub vram_free_bytes: usize,
    /// CUDA-visible total VRAM in bytes (from cudaMemGetInfo).
    pub vram_total_bytes: usize,
    /// Phonon's own baseline VRAM usage in bytes (dense weights + workspaces + CUDA ctx).
    pub phonon_vram_used_bytes: usize,
    /// Host MemAvailable in bytes (from /proc/meminfo).
    pub ram_available_bytes: usize,
    /// Host MemTotal in bytes (from /proc/meminfo).
    pub ram_total_bytes: usize,
    /// Soft RLIMIT_MEMLOCK in bytes, or None if RLIM_INFINITY.
    pub memlock_limit_bytes: Option<usize>,
}

impl SystemMemoryProbe {
    /// Probe Linux /proc/meminfo and RLIMIT_MEMLOCK, paired with caller-supplied CUDA VRAM stats.
    pub fn probe_linux(
        vram_free_bytes: usize,
        vram_total_bytes: usize,
        phonon_vram_used_bytes: usize,
    ) -> Self {
        let (host_total, host_avail) =
            read_proc_meminfo().unwrap_or((16 * 1024 * MIB, 12 * 1024 * MIB));
        let (ram_total_bytes, ram_available_bytes) =
            apply_cgroup_memory_cap(host_total, host_avail, read_cgroup_memory_limit_and_usage());
        let memlock_limit_bytes = read_rlimit_memlock();
        Self {
            vram_free_bytes,
            vram_total_bytes,
            phonon_vram_used_bytes,
            ram_available_bytes,
            ram_total_bytes,
            memlock_limit_bytes,
        }
    }
}

/// Parse MemTotal and MemAvailable (in bytes) from Linux /proc/meminfo.
pub fn read_proc_meminfo() -> std::io::Result<(usize, usize)> {
    let text = std::fs::read_to_string("/proc/meminfo")?;
    let mut total_kb = 0usize;
    let mut avail_kb = 0usize;
    let mut free_kb = 0usize;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            total_kb = parse_meminfo_kb(rest);
        } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
            avail_kb = parse_meminfo_kb(rest);
        } else if let Some(rest) = line.strip_prefix("MemFree:") {
            free_kb = parse_meminfo_kb(rest);
        }
    }
    let avail = if avail_kb > 0 { avail_kb } else { free_kb };
    Ok((total_kb.saturating_mul(1024), avail.saturating_mul(1024)))
}

fn parse_meminfo_kb(rest: &str) -> usize {
    rest.split_whitespace()
        .next()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(0)
}

/// Read Linux container cgroup memory (limit, current_usage) in bytes, if a finite cap is set.
pub fn read_cgroup_memory_limit_and_usage() -> Option<(usize, usize)> {
    // cgroup v2: memory.max lives in the process's own cgroup directory. The mount
    // root only has it when the process sits in the root cgroup (for example inside
    // a container with a cgroup namespace). Walk from the process cgroup up to the
    // mount root and keep the tightest finite limit, with that cgroup's usage.
    if let Some(found) = read_cgroup_v2_limit_for_process() {
        return Some(found);
    }
    // cgroup v2 fallback: mount root (process in the root cgroup).
    if let Some(found) = read_cgroup_limit_files(
        std::path::Path::new("/sys/fs/cgroup/memory.max"),
        std::path::Path::new("/sys/fs/cgroup/memory.current"),
    ) {
        return Some(found);
    }
    // cgroup v1
    read_cgroup_limit_files(
        std::path::Path::new("/sys/fs/cgroup/memory/memory.limit_in_bytes"),
        std::path::Path::new("/sys/fs/cgroup/memory/memory.usage_in_bytes"),
    )
}

fn read_cgroup_limit_files(limit_path: &std::path::Path, usage_path: &std::path::Path) -> Option<(usize, usize)> {
    let s = std::fs::read_to_string(limit_path).ok()?;
    let s = s.trim();
    if s == "max" {
        return None;
    }
    let limit = s.parse::<usize>().ok()?;
    if limit == 0 || limit >= (1usize << 60) {
        return None;
    }
    let cur = std::fs::read_to_string(usage_path)
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(0);
    Some((limit, cur))
}

/// cgroup v2 path of this process from /proc/self/cgroup ("0::<path>"), if present.
fn cgroup_v2_process_path(proc_cgroup: &str) -> Option<String> {
    proc_cgroup
        .lines()
        .find_map(|l| l.strip_prefix("0::").map(|p| p.trim().to_string()))
}

fn read_cgroup_v2_limit_for_process() -> Option<(usize, usize)> {
    let proc_cgroup = std::fs::read_to_string("/proc/self/cgroup").ok()?;
    let rel = cgroup_v2_process_path(&proc_cgroup)?;
    let root = std::path::PathBuf::from("/sys/fs/cgroup");
    let mut dir = root.join(rel.trim_start_matches('/'));
    // A cgroup namespace can show paths that do not exist under the mount; fall back.
    if !dir.starts_with(&root) || !dir.is_dir() {
        dir = root.clone();
    }
    let mut best: Option<(usize, usize)> = None;
    loop {
        if let Some((limit, cur)) =
            read_cgroup_limit_files(&dir.join("memory.max"), &dir.join("memory.current"))
            && best.is_none_or(|(b, _)| limit < b)
        {
            best = Some((limit, cur));
        }
        if dir == root {
            break;
        }
        match dir.parent() {
            Some(p) if p.starts_with(&root) => dir = p.to_path_buf(),
            _ => break,
        }
    }
    best
}

/// Clamp host (total, available) RAM to container cgroup memory limits when present.
pub fn apply_cgroup_memory_cap(
    host_total: usize,
    host_avail: usize,
    cgroup: Option<(usize, usize)>,
) -> (usize, usize) {
    let Some((limit, usage)) = cgroup else {
        return (host_total, host_avail);
    };
    let total = host_total.min(limit);
    let cgroup_avail = limit.saturating_sub(usage);
    let avail = host_avail.min(cgroup_avail).min(total);
    (total, avail)
}

/// Read current process soft RLIMIT_MEMLOCK. Returns None when unlimited.
pub fn read_rlimit_memlock() -> Option<usize> {
    let mut rl = libc::rlimit {
        rlim_cur: 0,
        rlim_max: 0,
    };
    let rc = unsafe { libc::getrlimit(libc::RLIMIT_MEMLOCK, &mut rl) };
    if rc != 0 || rl.rlim_cur == libc::RLIM_INFINITY {
        None
    } else {
        Some(rl.rlim_cur as usize)
    }
}

/// Compute KV cache VRAM budget in bytes for Qwen4-35B-A3B (10 QSA layers, 2 KV heads, d=256).
pub fn kv_vram_budget_bytes(
    num_qsa_layers: usize,
    num_kv_heads: usize,
    head_dim: usize,
    max_seq_len: usize,
    kv_mode: KvMode,
) -> usize {
    let per_tok_per_layer = match kv_mode {
        // K + V: codes (head_dim/2 bytes) + scales (head_dim/16 bytes) + 4-byte tensor scale
        KvMode::Nvfp4 => {
            let codes = num_kv_heads * (head_dim / 2);
            let scales = num_kv_heads * (head_dim / 16);
            2 * (codes + scales + 32)
        }
        // K + V in BF16 (2 bytes/elem)
        KvMode::Bf16 => 2 * num_kv_heads * head_dim * 2,
    };
    num_qsa_layers
        .saturating_mul(per_tok_per_layer)
        .saturating_mul(max_seq_len)
}

/// Model memory dimensions fed into plan_tiers.
#[derive(Debug, Clone, Copy)]
pub struct ModelMemDims {
    pub num_layers: usize,
    pub experts_per_layer: usize,
    pub expert_stride_bytes: usize,
    pub kv_vram_budget_bytes: usize,
    pub host_baseline_bytes: usize,
    pub ngram_section_bytes: usize,
}

impl ModelMemDims {
    pub fn total_experts(&self) -> usize {
        self.num_layers * self.experts_per_layer
    }
}

/// Static JSON expert routing frequency profile.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ExpertProfile {
    pub layers: usize,
    pub experts_per_layer: usize,
    pub counts: Vec<Vec<u64>>,
}

impl ExpertProfile {
    pub fn new(layers: usize, experts_per_layer: usize) -> Self {
        Self {
            layers,
            experts_per_layer,
            counts: vec![vec![0u64; experts_per_layer]; layers],
        }
    }

    pub fn record(&mut self, layer: usize, expert: usize, delta: u64) {
        if let Some(row) = self.counts.get_mut(layer)
            && let Some(slot) = row.get_mut(expert)
        {
            *slot = slot.saturating_add(delta);
        }
    }

    pub fn count(&self, layer: usize, expert: usize) -> u64 {
        self.counts
            .get(layer)
            .and_then(|r| r.get(expert))
            .copied()
            .unwrap_or(0)
    }

    pub fn total_count(&self) -> u64 {
        self.counts
            .iter()
            .flat_map(|r| r.iter())
            .copied()
            .fold(0u64, u64::saturating_add)
    }

    pub fn load(path: &Path) -> EngineResult<Self> {
        let data = std::fs::read_to_string(path)?;
        let prof: Self = serde_json::from_str(&data)?;
        if prof.counts.len() != prof.layers
            || prof
                .counts
                .iter()
                .any(|r| r.len() != prof.experts_per_layer)
        {
            return Err(EngineError::Invalid(format!(
                "expert profile '{}' has mismatched dimensions ({}x{})",
                path.display(),
                prof.layers,
                prof.experts_per_layer
            )));
        }
        Ok(prof)
    }

    pub fn save(&self, path: &Path) -> EngineResult<()> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let json = serde_json::to_string_pretty(self)?;
        std::fs::write(path, json)?;
        Ok(())
    }
}

/// Complete placement plan produced by plan_tiers.
#[derive(Debug, Clone)]
pub struct TierPlan {
    pub num_layers: usize,
    pub experts_per_layer: usize,
    pub expert_stride_bytes: usize,
    pub assignments: Vec<Vec<ExpertTier>>,
    /// Ordered list of (layer, expert) assigned to VRAM (hottest first).
    pub vram_order: Vec<(usize, usize)>,
    /// Ordered list of (layer, expert) assigned to PinnedRam (hottest first).
    pub ram_order: Vec<(usize, usize)>,
    /// Ordered list of (layer, expert) assigned to Ssd.
    pub ssd_order: Vec<(usize, usize)>,
    pub n_vram_experts: usize,
    pub n_ram_experts: usize,
    pub n_ssd_experts: usize,
    pub vram_reserve_bytes: usize,
    pub kv_vram_budget_bytes: usize,
    pub ngram_mode: NgramMode,
    pub ngram_cache_mib: usize,
    pub ram_capped: bool,
    pub warnings: Vec<String>,
}

impl TierPlan {
    pub fn total_experts(&self) -> usize {
        self.num_layers * self.experts_per_layer
    }

    pub fn tier_of(&self, layer: usize, expert: usize) -> ExpertTier {
        self.assignments
            .get(layer)
            .and_then(|r| r.get(expert))
            .copied()
            .unwrap_or(ExpertTier::Ssd)
    }

    pub fn vram_expert_bytes(&self) -> usize {
        self.n_vram_experts * self.expert_stride_bytes
    }

    pub fn ram_expert_bytes(&self) -> usize {
        self.n_ram_experts * self.expert_stride_bytes
    }

    pub fn summary_line(&self) -> String {
        let total = self.total_experts();
        let vram_gib = self.vram_expert_bytes() as f64 / (1024.0 * 1024.0 * 1024.0);
        let res_gib = self.vram_reserve_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
        let ram_gib = self.ram_expert_bytes() as f64 / (1024.0 * 1024.0 * 1024.0);
        format!(
            "tiering: VRAM {}/{total} ({vram_gib:.2} GiB, reserve {res_gib:.2} GiB) | RAM {}/{total} ({ram_gib:.2} GiB pinned) | SSD {}/{total} | ngram={}",
            self.n_vram_experts,
            self.n_ram_experts,
            self.n_ssd_experts,
            self.ngram_mode.as_str()
        )
    }
}

/// Pre-dense VRAM sanity check before allocating dense BF16 weights on GPU.
pub fn check_pre_dense_vram(
    pre_dense_free_bytes: usize,
    dense_and_workspace_bytes: usize,
    kv_budget_bytes: usize,
    opts: &TierOpts,
) -> EngineResult<()> {
    let reserve = opts.vram_reserve_mib.saturating_mul(MIB);
    let required = dense_and_workspace_bytes
        .saturating_add(kv_budget_bytes)
        .saturating_add(reserve);
    if pre_dense_free_bytes < required {
        return Err(EngineError::InsufficientVram(format!(
            "insufficient VRAM before dense upload: free {:.2} GiB < required {:.2} GiB (dense+ws {:.2} GiB + KV {:.2} MiB + reserve {:.2} GiB); lower --vram-reserve or free GPU memory",
            pre_dense_free_bytes as f64 / (1024.0 * MIB as f64),
            required as f64 / (1024.0 * MIB as f64),
            dense_and_workspace_bytes as f64 / (1024.0 * MIB as f64),
            kv_budget_bytes as f64 / (MIB as f64),
            reserve as f64 / (1024.0 * MIB as f64),
        )));
    }
    Ok(())
}

/// Pure, deterministic 3-tier placement planner.
pub fn plan_tiers(
    probe: &SystemMemoryProbe,
    dims: &ModelMemDims,
    opts: &TierOpts,
    profile: Option<&ExpertProfile>,
) -> EngineResult<TierPlan> {
    let total_experts = dims.total_experts();
    let vram_reserve_bytes = opts.vram_reserve_mib.saturating_mul(MIB);
    let mut warnings = Vec::new();

    // 1. Compute effective post-dense free VRAM.
    let non_phonon_vram = probe
        .vram_total_bytes
        .saturating_sub(probe.vram_free_bytes)
        .saturating_sub(probe.phonon_vram_used_bytes);

    let effective_free_vram = if let Some(cap_mib) = opts.max_vram_mib {
        let cap_bytes = cap_mib.saturating_mul(MIB);
        let floor_needed = probe
            .phonon_vram_used_bytes
            .saturating_add(dims.kv_vram_budget_bytes)
            .saturating_add(vram_reserve_bytes);
        if cap_bytes < floor_needed {
            return Err(EngineError::InsufficientVram(format!(
                "VRAM cap {cap_mib} MiB is smaller than dense+workspaces+KV+reserve ({} MiB)",
                floor_needed / MIB
            )));
        }
        let cap_free = cap_bytes
            .saturating_sub(probe.phonon_vram_used_bytes)
            .saturating_sub(non_phonon_vram);
        probe.vram_free_bytes.min(cap_free)
    } else {
        probe.vram_free_bytes
    };

    let min_vram_after_dense = dims.kv_vram_budget_bytes.saturating_add(vram_reserve_bytes);
    if effective_free_vram < min_vram_after_dense {
        return Err(EngineError::InsufficientVram(format!(
            "insufficient VRAM after dense weights: effective free {} MiB < KV+reserve {} MiB (try lowering --vram-reserve)",
            effective_free_vram / MIB,
            min_vram_after_dense / MIB,
        )));
    }

    let vram_for_experts = effective_free_vram.saturating_sub(min_vram_after_dense);
    let auto_vram_experts = vram_for_experts
        .checked_div(dims.expert_stride_bytes)
        .map_or(0, |n| n.min(total_experts));
    let n_vram_experts = opts
        .vram_experts
        .map(|n| n.min(total_experts))
        .unwrap_or(auto_vram_experts);

    // 2. Compute pinned host RAM budget.
    let ram_capped = opts.max_ram_mib.is_some();
    let effective_ram_total = opts
        .max_ram_mib
        .map(|m| m.saturating_mul(MIB).min(probe.ram_total_bytes))
        .unwrap_or(probe.ram_total_bytes);
    let ram_reserve_bytes = opts
        .ram_reserve_mib
        .map(|m| m.saturating_mul(MIB))
        .unwrap_or_else(|| (4096 * MIB).min(effective_ram_total / 4));

    let avail_ram_after_baseline = if let Some(cap_mib) = opts.max_ram_mib {
        let cap_bytes = cap_mib.saturating_mul(MIB);
        probe
            .ram_available_bytes
            .min(cap_bytes.saturating_sub(dims.host_baseline_bytes))
    } else {
        probe
            .ram_available_bytes
            .saturating_sub(dims.host_baseline_bytes)
    };

    let ram_after_reserve = avail_ram_after_baseline.saturating_sub(ram_reserve_bytes);
    // On tight host RAM (<= 24 GiB), cap pinned slabs at ~53.1% (17/32) of total RAM
    // so the kernel keeps comfortable page-cache / OS headroom (e.g. 8,704 MiB on 16 GiB).
    let mut ram_for_experts = if effective_ram_total <= 24 * 1024 * MIB {
        ram_after_reserve.min(effective_ram_total.saturating_mul(17) / 32)
    } else {
        ram_after_reserve
    };

    let remaining_after_vram = total_experts.saturating_sub(n_vram_experts);

    // Clamp pinned RAM to RLIMIT_MEMLOCK (leaving 64 MiB headroom for CUDA runtime).
    let mut memlock_clamped = false;
    if let Some(limit) = probe.memlock_limit_bytes {
        let usable_limit = limit.saturating_sub(64 * MIB);
        if ram_for_experts > usable_limit {
            if remaining_after_vram > 0 {
                warnings.push(format!(
                    "RLIMIT_MEMLOCK ({} MiB) clamps pinned RAM experts from {} MiB to {} MiB; raise 'ulimit -l unlimited' for full RAM tiering",
                    limit / MIB,
                    ram_for_experts / MIB,
                    usable_limit / MIB
                ));
            }
            ram_for_experts = usable_limit;
            memlock_clamped = true;
        }
    }
    let auto_ram_experts = ram_for_experts
        .checked_div(dims.expert_stride_bytes)
        .map_or(0, |n| n.min(remaining_after_vram));
    let n_ram_experts = opts
        .ram_experts
        .map(|n| n.min(remaining_after_vram))
        .unwrap_or(auto_ram_experts);
    let n_ssd_experts = remaining_after_vram.saturating_sub(n_ram_experts);

    // 3. Decide n-gram mode.
    let rem_ram_after_experts =
        ram_after_reserve.saturating_sub(n_ram_experts * dims.expert_stride_bytes);
    let ngram_mode = match opts.ngram_mode {
        NgramModeOpt::Ram => NgramMode::Ram,
        NgramModeOpt::Ssd => NgramMode::Ssd,
        NgramModeOpt::Auto => {
            if rem_ram_after_experts >= dims.ngram_section_bytes {
                NgramMode::Ram
            } else {
                NgramMode::Ssd
            }
        }
    };

    // 4. Rank (layer, expert) pairs.
    let mut ranked: Vec<(usize, usize)> = Vec::with_capacity(total_experts);
    if let Some(prof) = profile {
        for l in 0..dims.num_layers {
            for e in 0..dims.experts_per_layer {
                ranked.push((l, e));
            }
        }
        ranked.sort_by_key(|&(l, e)| (Reverse(prof.count(l, e)), l, e));
    } else {
        // Layer-balanced uniform: interleave across all layers so every layer gets equal VRAM %.
        for e in 0..dims.experts_per_layer {
            for l in 0..dims.num_layers {
                ranked.push((l, e));
            }
        }
    }

    let mut assignments = vec![vec![ExpertTier::Ssd; dims.experts_per_layer]; dims.num_layers];
    let mut vram_order = Vec::with_capacity(n_vram_experts);
    let mut ram_order = Vec::with_capacity(n_ram_experts);
    let mut ssd_order = Vec::with_capacity(n_ssd_experts);

    for (idx, &(l, e)) in ranked.iter().enumerate() {
        let tier = if idx < n_vram_experts {
            vram_order.push((l, e));
            ExpertTier::Vram
        } else if idx < n_vram_experts + n_ram_experts {
            ram_order.push((l, e));
            ExpertTier::PinnedRam
        } else {
            ssd_order.push((l, e));
            ExpertTier::Ssd
        };
        assignments[l][e] = tier;
    }

    Ok(TierPlan {
        num_layers: dims.num_layers,
        experts_per_layer: dims.experts_per_layer,
        expert_stride_bytes: dims.expert_stride_bytes,
        assignments,
        vram_order,
        ram_order,
        ssd_order,
        n_vram_experts,
        n_ram_experts,
        n_ssd_experts,
        vram_reserve_bytes,
        kv_vram_budget_bytes: dims.kv_vram_budget_bytes,
        ngram_mode,
        ngram_cache_mib: opts.ngram_cache_mib,
        ram_capped: ram_capped || memlock_clamped || effective_ram_total <= 24 * 1024 * MIB,
        warnings,
    })
}

#[cfg(test)]
mod size_parser_tests {
    use super::parse_size_mib;

    #[test]
    fn host_parses_plain_and_human_units() {
        assert_eq!(parse_size_mib("0").unwrap(), 0);
        assert_eq!(parse_size_mib("1024").unwrap(), 1024);
        assert_eq!(parse_size_mib("512M").unwrap(), 512);
        assert_eq!(parse_size_mib("512m").unwrap(), 512);
        assert_eq!(parse_size_mib("512MiB").unwrap(), 512);
        assert_eq!(parse_size_mib("12G").unwrap(), 12288);
        assert_eq!(parse_size_mib("16g").unwrap(), 16384);
        assert_eq!(parse_size_mib("1.5G").unwrap(), 1536);
        assert_eq!(parse_size_mib("1.5gib").unwrap(), 1536);
        assert_eq!(parse_size_mib("2048K").unwrap(), 2);
        assert_eq!(parse_size_mib("1T").unwrap(), 1024 * 1024);
        assert_eq!(parse_size_mib("  12G  ").unwrap(), 12288);
    }

    #[test]
    fn host_rejects_invalid_sizes() {
        assert!(parse_size_mib("").is_err());
        assert!(parse_size_mib("   ").is_err());
        assert!(parse_size_mib("-1G").is_err());
        assert!(parse_size_mib("-5").is_err());
        assert!(parse_size_mib("12GX").is_err());
        assert!(parse_size_mib("abc").is_err());
        assert!(parse_size_mib("G").is_err());
        assert!(parse_size_mib("1.5").is_err());
    }

    #[test]
    fn cgroup_v2_process_path_is_parsed() {
        use super::cgroup_v2_process_path;
        assert_eq!(
            cgroup_v2_process_path("0::/user.slice/user-1000.slice/run-x.scope\n").as_deref(),
            Some("/user.slice/user-1000.slice/run-x.scope")
        );
        assert_eq!(cgroup_v2_process_path("0::/\n").as_deref(), Some("/"));
        assert_eq!(cgroup_v2_process_path("4:memory:/docker/abc\n"), None);
    }

    #[test]
    fn host_cgroup_memory_cap_clamps_total_and_avail() {
        use super::{MIB, apply_cgroup_memory_cap};
        let host_total = 503 * 1024 * MIB;
        let host_avail = 384 * 1024 * MIB;
        assert_eq!(
            apply_cgroup_memory_cap(host_total, host_avail, None),
            (host_total, host_avail)
        );
        let cg_lim = 56 * 1024 * MIB;
        let cg_use = 10 * 1024 * MIB;
        assert_eq!(
            apply_cgroup_memory_cap(host_total, host_avail, Some((cg_lim, cg_use))),
            (cg_lim, 46 * 1024 * MIB)
        );
    }
}
