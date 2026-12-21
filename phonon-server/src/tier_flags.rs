//! Memory-tiering flags shared by `phonon serve`, `phonon chat` and `phonon run`.
//! Each flag overrides its PHONON_* environment variable (read by `TierOpts::from_env`).

use std::path::PathBuf;

use phonon_engine::tiering::{NgramModeOpt, TierOpts, parse_size_mib};

/// Help lines for the tiering flags (same text in every command).
pub const TIER_FLAGS_HELP: &str = "  --vram-reserve <SIZE>          Free VRAM headroom kept untouched, e.g. 1G, 512M (default: 1G; env PHONON_VRAM_RESERVE)
  --max-vram <SIZE>              Cap total VRAM budget, e.g. 12G (env PHONON_MAX_VRAM)
  --ram-reserve <SIZE>           Host RAM headroom kept for OS, e.g. 2G (env PHONON_RAM_RESERVE)
  --max-ram <SIZE>               Cap total host RAM budget, e.g. 16G (env PHONON_MAX_RAM)
  --vram-experts <N>             Explicit expert count in VRAM (env PHONON_VRAM_EXPERTS)
  --ram-experts <N>              Explicit expert count in pinned RAM (env PHONON_RAM_EXPERTS)
  --ngram-location <auto|ram|ssd> N-gram table placement (default: auto; env PHONON_NGRAM_LOCATION)
  --ngram-cache <SIZE>           LRU row cache size in SSD mode, e.g. 64M (default: 64M; env PHONON_NGRAM_CACHE)
  --expert-profile <PATH>        Static JSON expert frequency profile (env PHONON_EXPERT_PROFILE)
  --calibrate                    Run short startup prefill pass (~1-2 s) to rank hot experts (env PHONON_CALIBRATE)";

const VALUED: &[(&str, &str)] = &[
    ("--vram-reserve", "a size (e.g. 1G, 512M)"),
    ("--max-vram", "a size (e.g. 12G)"),
    ("--ram-reserve", "a size (e.g. 2G)"),
    ("--max-ram", "a size (e.g. 16G)"),
    ("--vram-experts", "an integer"),
    ("--ram-experts", "an integer"),
    ("--ngram-location", "auto|ram|ssd"),
    ("--ngram-cache", "a size (e.g. 64M)"),
    ("--expert-profile", "a path"),
    ("--save-expert-profile", "a path"),
];

/// If `args[*i]` is a tiering flag, apply it to `tier`, advance `*i` and return `Ok(true)`.
/// Returns `Ok(false)` for any other argument.
pub fn parse_tier_flag(
    args: &[String],
    i: &mut usize,
    tier: &mut TierOpts,
) -> Result<bool, String> {
    let flag = args[*i].as_str();
    if flag == "--calibrate" {
        tier.calibrate = true;
        *i += 1;
        return Ok(true);
    }
    let Some(&(_, what)) = VALUED.iter().find(|(f, _)| *f == flag) else {
        return Ok(false);
    };
    let val = args
        .get(*i + 1)
        .ok_or_else(|| format!("{flag} requires {what}"))?;
    let size = |v: &str| parse_size_mib(v).map_err(|e| format!("invalid {flag} '{v}': {e}"));
    let int = |v: &str| {
        v.parse::<usize>()
            .map_err(|_| format!("invalid {flag}: {v}"))
    };
    match flag {
        "--vram-reserve" => tier.vram_reserve_mib = size(val)?,
        "--max-vram" => tier.max_vram_mib = Some(size(val)?),
        "--ram-reserve" => tier.ram_reserve_mib = Some(size(val)?),
        "--max-ram" => tier.max_ram_mib = Some(size(val)?),
        "--vram-experts" => tier.vram_experts = Some(int(val)?),
        "--ram-experts" => tier.ram_experts = Some(int(val)?),
        "--ngram-location" => {
            tier.ngram_mode = NgramModeOpt::parse(val).map_err(|e| e.to_string())?
        }
        "--ngram-cache" => tier.ngram_cache_mib = size(val)?,
        "--expert-profile" => tier.expert_profile = Some(PathBuf::from(val)),
        "--save-expert-profile" => tier.dump_expert_profile = Some(PathBuf::from(val)),
        _ => unreachable!(),
    }
    *i += 2;
    Ok(true)
}
