//! Phonon pack commands (`phonon convert|inspect|verify|card`), also used by the
//! CUDA-free `ph` compat binary. This crate must never depend on phonon-engine or
//! phonon-kernels, so `ph` keeps working on machines without CUDA.
//!
//! Hand-rolled arg parsing (no clap — zero-dep lean, consistent with the
//! phase-0 launcher choice; owner-veto-able). Exit codes: 0 ok, 1 error
//! (one line per error to stderr).

use std::collections::BTreeMap;
use std::path::Path;

use phonon_codecs::{tile_scales, untile_scales};
use phonon_convert::model::header_from;
use phonon_convert::{
    PackProfile, SafetensorsDir, build_plan_with_v3_options, convert_plan, parse_quant_config,
};
use phonon_core::header::Header;
use phonon_core::{
    ExpertProfileCalibration, ExpertProfileHeader, PhError, TensorRecord, codec_name,
};
use phonon_mmap::Pack;

mod card;
pub mod repack;

const USAGE: &str = "usage: phonon convert <source-dir> <out.phonon> [--profile compact|v2|v3|v1] [--drafter <DIR>] [--expert-profile <PATH>] [--profile-tokens <N>] [--profile-mix <DESC>] [--slice LAYER,EXPERT] [--dense-subset NAME[,NAME…]]\n       phonon repack <in.phonon> <out.phonon> --to v3 [--expert-profile <PATH>] [--profile-tokens <N>] [--profile-mix <DESC>]\n       phonon inspect <pack.phonon> [--json]\n       phonon verify <pack.phonon> [--sample N]\n       phonon card <pack.phonon> [--verify] [--sample N]\n       phonon --version";

/// Run a pack command; `args[0]` is the command (convert|inspect|verify|card).
/// Errors go to stderr as one line; the exit code is 1 on error.
pub fn main_with(args: &[String]) -> std::process::ExitCode {
    if let Err(e) = run(args) {
        eprintln!("{e}");
        return std::process::ExitCode::from(1);
    }
    std::process::ExitCode::SUCCESS
}

fn run(args: &[String]) -> phonon_core::Result<()> {
    let (cmd, rest) = args.split_first().ok_or(PhError::Config(USAGE.into()))?;
    if matches!(cmd.as_str(), "convert" | "repack" | "inspect" | "verify" | "card")
        && rest.iter().any(|a| a == "-h" || a == "--help")
    {
        println!("{USAGE}");
        return Ok(());
    }
    match cmd.as_str() {
        "-V" | "--version" => {
            println!("phonon {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        "-h" | "--help" => {
            println!(
                "phonon {}
{USAGE}",
                env!("CARGO_PKG_VERSION")
            );
            Ok(())
        }
        "convert" => convert(rest),
        "repack" => repack_cmd(rest),
        "inspect" => inspect(rest),
        "verify" => verify(rest),
        "card" => card_cmd(rest),
        _ => Err(PhError::Config(format!("unknown command: {cmd}\n{USAGE}"))),
    }
}

/// Split a positional/flag word list into positionals + `--flag value`
/// pairs. Unknown `--flags` are collected for the caller to reject.
struct Flags {
    positional: Vec<String>,
    flags: Vec<(String, Option<String>)>,
}

fn parse_args(args: &[String]) -> Flags {
    let mut positional = Vec::new();
    let mut flags = Vec::new();
    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        if let Some(name) = a.strip_prefix("--") {
            // `--flag value` unless the next word looks like a flag or the
            // flag is boolean (no value consumed for bare `--json`).
            let value = args
                .get(i + 1)
                .filter(|v| !v.starts_with("--"))
                .filter(|_| name != "json" && name != "verify")
                .cloned();
            if value.is_some() {
                i += 1;
            }
            flags.push((name.to_string(), value));
        } else {
            positional.push(a.clone());
        }
        i += 1;
    }
    Flags { positional, flags }
}

/// `None` = flag absent; `Some(None)` = bare flag; `Some(Some(v))` = with
/// value.
fn flag(flags: &Flags, name: &str) -> Option<Option<String>> {
    flags
        .flags
        .iter()
        .find(|(f, _)| f == name)
        .map(|(_, v)| v.clone())
}

// ---------------------------------------------------------------- convert

fn convert(args: &[String]) -> phonon_core::Result<()> {
    let f = parse_args(args);
    let mut slice = None;
    let mut dense_subset = None;
    let mut profile = PackProfile::Compact;
    let mut drafter_dir: Option<String> = None;
    let mut expert_profile_path: Option<String> = None;
    let mut profile_tokens: Option<u64> = None;
    let mut profile_mix: Option<String> = None;
    for (name, value) in &f.flags {
        match name.as_str() {
            "slice" => slice = Some(parse_slice(value.as_deref().unwrap_or(""))?),
            "dense-subset" => {
                let v = value.as_deref().unwrap_or("");
                dense_subset = Some(
                    v.split(',')
                        .map(str::to_string)
                        .filter(|s| !s.is_empty())
                        .collect::<Vec<_>>(),
                );
            }
            "profile" => {
                profile = match value.as_deref().unwrap_or("") {
                    "v1" => PackProfile::V1,
                    "compact" | "v2" => PackProfile::Compact,
                    "v3" => PackProfile::V3,
                    other => {
                        return Err(PhError::Config(format!(
                            "unknown --profile '{other}' (expected compact, v2, v3, or v1)\n{USAGE}"
                        )));
                    }
                };
            }
            "drafter" => {
                let v = value.as_deref().unwrap_or("");
                if v.is_empty() {
                    return Err(PhError::Config(format!(
                        "--drafter requires a directory\n{USAGE}"
                    )));
                }
                drafter_dir = Some(v.to_string());
            }
            "expert-profile" => {
                let v = value.as_deref().unwrap_or("");
                if v.is_empty() {
                    return Err(PhError::Config(format!(
                        "--expert-profile requires a path\n{USAGE}"
                    )));
                }
                expert_profile_path = Some(v.to_string());
            }
            "profile-tokens" => {
                let v = value.as_deref().unwrap_or("");
                profile_tokens = Some(v.parse().map_err(|_| {
                    PhError::Config(format!("--profile-tokens expects a u64, got {v:?}"))
                })?);
            }
            "profile-mix" => {
                let v = value.as_deref().unwrap_or("");
                if v.is_empty() {
                    return Err(PhError::Config("--profile-mix requires a value".into()));
                }
                profile_mix = Some(v.to_string());
            }
            other => return Err(PhError::Config(format!("unknown flag --{other}\n{USAGE}"))),
        }
    }
    if f.positional.len() != 2 {
        return Err(PhError::Config(format!(
            "convert takes <source-dir> <out.phonon>\n{USAGE}"
        )));
    }
    let src = Path::new(&f.positional[0]);
    let out = Path::new(&f.positional[1]);

    let qc_value: serde_json::Value =
        serde_json::from_slice(&std::fs::read(src.join("hf_quant_config.json"))?)?;
    let qc = parse_quant_config(&qc_value)?;
    let st = SafetensorsDir::open(src)?;
    let embedded_profile = match expert_profile_path.as_deref() {
        Some(p) => Some(load_expert_profile_header(
            Path::new(p),
            profile_tokens,
            profile_mix.as_deref(),
        )?),
        None => None,
    };
    let plan = build_plan_with_v3_options(
        &st,
        &qc,
        slice,
        dense_subset.as_deref(),
        profile,
        drafter_dir.as_deref().map(Path::new),
        embedded_profile,
    )?;
    convert_plan(&st, &plan, out)?;

    let header = header_from(&plan);
    let bytes = std::fs::metadata(out)?.len();
    // Quality card ships with every pack: full verification of the fresh pack.
    let pack = Pack::open(out)?;
    pack.verify()?;
    println!(
        "wrote {} ({} bytes, {} tensors, {} sections)",
        out.display(),
        bytes,
        header.tensors.len(),
        header.sections.len()
    );
    write_card(
        &pack,
        out,
        card::Checks {
            hashes_verified: true,
            sampled_experts: 0,
        },
    )?;
    Ok(())
}

fn parse_slice(s: &str) -> phonon_core::Result<(u32, u32)> {
    let mut it = s.split(',');
    let layer = it
        .next()
        .and_then(|x| x.trim().parse().ok())
        .ok_or_else(|| PhError::Config(format!("--slice expects LAYER,EXPERT, got {s:?}")))?;
    let expert = it
        .next()
        .and_then(|x| x.trim().parse().ok())
        .ok_or_else(|| PhError::Config(format!("--slice expects LAYER,EXPERT, got {s:?}")))?;
    if it.next().is_some() {
        return Err(PhError::Config(format!(
            "--slice expects LAYER,EXPERT, got {s:?}"
        )));
    }
    Ok((layer, expert))
}

fn load_expert_profile_header(
    path: &Path,
    tokens_override: Option<u64>,
    mix_override: Option<&str>,
) -> phonon_core::Result<ExpertProfileHeader> {
    let raw = std::fs::read_to_string(path)?;
    let tmp_cal = ExpertProfileCalibration {
        tokens: tokens_override.unwrap_or(0),
        mix: mix_override
            .unwrap_or("diverse multi-domain calibration corpus")
            .to_string(),
        generator: format!("phonon {}", env!("CARGO_PKG_VERSION")),
    };
    let mut prof = ExpertProfileHeader::from_sidecar_json(&raw, tmp_cal)?;
    if tokens_override.is_none() && prof.layers > 0 {
        prof.calibration.tokens = prof.total_hits() / (prof.layers as u64 * 8);
    }
    Ok(prof)
}

// ----------------------------------------------------------------- repack

fn repack_cmd(args: &[String]) -> phonon_core::Result<()> {
    let f = parse_args(args);
    let mut to: Option<String> = None;
    let mut expert_profile_path: Option<String> = None;
    let mut profile_tokens: Option<u64> = None;
    let mut profile_mix: Option<String> = None;
    for (name, value) in &f.flags {
        match name.as_str() {
            "to" => {
                let v = value.as_deref().unwrap_or("");
                if v.is_empty() {
                    return Err(PhError::Config(format!("--to requires a target version (v3)\n{USAGE}")));
                }
                to = Some(v.to_string());
            }
            "expert-profile" => {
                let v = value.as_deref().unwrap_or("");
                if v.is_empty() {
                    return Err(PhError::Config(format!("--expert-profile requires a path\n{USAGE}")));
                }
                expert_profile_path = Some(v.to_string());
            }
            "profile-tokens" => {
                let v = value.as_deref().unwrap_or("");
                profile_tokens = Some(v.parse().map_err(|_| {
                    PhError::Config(format!("--profile-tokens expects a u64, got {v:?}"))
                })?);
            }
            "profile-mix" => {
                let v = value.as_deref().unwrap_or("");
                if v.is_empty() {
                    return Err(PhError::Config("--profile-mix requires a value".into()));
                }
                profile_mix = Some(v.to_string());
            }
            other => return Err(PhError::Config(format!("unknown flag --{other}\n{USAGE}"))),
        }
    }
    if f.positional.len() != 2 {
        return Err(PhError::Config(format!(
            "repack takes <in.phonon> <out.phonon> --to v3\n{USAGE}"
        )));
    }
    match to.as_deref() {
        Some("v3") | Some("3") => {}
        Some(other) => {
            return Err(PhError::Config(format!(
                "unsupported --to target '{other}' (expected v3)\n{USAGE}"
            )));
        }
        None => {
            return Err(PhError::Config(format!("repack requires --to v3\n{USAGE}")));
        }
    }
    let embedded_profile = match expert_profile_path.as_deref() {
        Some(p) => Some(load_expert_profile_header(
            Path::new(p),
            profile_tokens,
            profile_mix.as_deref(),
        )?),
        None => None,
    };
    let src = Path::new(&f.positional[0]);
    let dst = Path::new(&f.positional[1]);
    let report = repack::repack_to_v3(src, dst, embedded_profile)?;
    let pack = Pack::open(dst)?;
    println!(
        "repacked {} (v{}) -> {} (v{}, {} bytes, {} sections, {} tensors, {} experts, profile={})",
        src.display(),
        report.in_version,
        dst.display(),
        report.out_version,
        report.bytes,
        report.sections,
        report.tensors,
        report.experts,
        if report.has_expert_profile { "embedded" } else { "none" }
    );
    write_card(
        &pack,
        dst,
        card::Checks {
            hashes_verified: true,
            sampled_experts: 0,
        },
    )?;
    Ok(())
}

// ---------------------------------------------------------------- inspect

fn inspect(args: &[String]) -> phonon_core::Result<()> {
    let f = parse_args(args);
    let json = f.flags.iter().any(|(name, _)| name == "json");
    for (name, _) in &f.flags {
        if name != "json" {
            return Err(PhError::Config(format!("unknown flag --{name}\n{USAGE}")));
        }
    }
    if f.positional.len() != 1 {
        return Err(PhError::Config(format!(
            "inspect takes <pack.phonon>\n{USAGE}"
        )));
    }
    let pack = Pack::open(Path::new(&f.positional[0]))?;
    let h = pack.header();

    if json {
        println!("{}", String::from_utf8_lossy(&h.canonical_json()?));
        return Ok(());
    }

    println!("version: {}", h.version);
    println!("pack_id: {}", h.pack_id);
    println!(
        "model:   {} — {} ({})",
        h.model.name, h.model.arch, h.model.license
    );
    if let Some(d) = &h.drafter {
        println!(
            "drafter: {} — {} ({}, {} layers, block={}, window={})",
            d.kind, d.source, d.license, d.num_hidden_layers, d.block_size, d.sliding_window
        );
    }
    if let Some(p) = &h.expert_profile {
        println!(
            "profile: {}x{} ({} hits, {} tokens, {}, {}, blake3={}…)",
            p.layers,
            p.experts_per_layer,
            p.total_hits(),
            p.calibration.tokens,
            p.calibration.mix,
            p.calibration.generator,
            &p.blake3[..12.min(p.blake3.len())]
        );
    }
    println!("sections:");
    for s in &h.sections {
        println!(
            "  {:<8} {:<5} offset={:<12} size={:<14} blake3={}…",
            s.name,
            s.tier,
            s.offset,
            s.size,
            &s.blake3[..12]
        );
    }
    let mut per_codec: BTreeMap<u16, usize> = BTreeMap::new();
    for t in h.tensors.values() {
        *per_codec.entry(t.codec).or_default() += 1;
    }
    for (id, count) in &per_codec {
        println!("codec {id} ({}): {count} tensors", codec_name(*id));
    }
    println!("tensors: {}", h.tensors.len());
    println!("experts: {}", h.experts_layout.len());
    Ok(())
}

// ----------------------------------------------------------------- verify

fn verify(args: &[String]) -> phonon_core::Result<()> {
    let f = parse_args(args);
    let sample = match flag(&f, "sample") {
        Some(Some(v)) => v
            .parse()
            .map_err(|_| PhError::Config(format!("--sample expects a usize, got {v:?}")))?,
        Some(None) => return Err(PhError::Config("--sample requires a value".into())),
        None => 0,
    };
    for (name, _) in &f.flags {
        if name != "sample" {
            return Err(PhError::Config(format!("unknown flag --{name}\n{USAGE}")));
        }
    }
    if f.positional.len() != 1 {
        return Err(PhError::Config(format!(
            "verify takes <pack.phonon>\n{USAGE}"
        )));
    }
    let pack = Pack::open(Path::new(&f.positional[0]))?;
    let h = pack.header();
    let report = pack.verify()?;

    if sample > 0 && !h.experts_layout.is_empty() {
        sample_experts(&pack, h, sample)?;
    }

    println!(
        "OK: {} sections, {} tensors, {} experts",
        report.sections, report.tensors, report.experts
    );
    Ok(())
}

/// Sample `n` experts (stride over `experts_layout`): for every
/// projection, untile the stored scales → re-tile → the bytes must come
/// back identical. Proves the 128×4 tiling is invertible on real bytes.
fn sample_experts(pack: &Pack, h: &Header, n: usize) -> phonon_core::Result<()> {
    let exp = h
        .sections
        .iter()
        .find(|s| s.name == "experts")
        .ok_or_else(|| PhError::Bounds {
            what: "experts_layout present but no 'experts' section".into(),
        })?;
    let data = pack.section("experts")?;

    // Join tensor records to projections by pack-absolute offset — no
    // tensor-name parsing.
    let mut by_off: BTreeMap<usize, (&str, &TensorRecord)> = BTreeMap::new();
    for (name, t) in &h.tensors {
        if t.section == "experts" {
            by_off.insert(exp.offset + t.offset, (name.as_str(), t));
        }
    }

    let len = h.experts_layout.len();
    let step = (len / n).max(1);
    let mut taken = 0;
    for (i, e) in h.experts_layout.iter().enumerate() {
        if taken >= n {
            break;
        }
        if i % step != 0 {
            continue;
        }
        taken += 1;
        for (which, p) in [("gate", &e.gate), ("up", &e.up), ("down", &e.down)] {
            let codes = by_off.get(&p.codes_off).ok_or_else(|| PhError::Bounds {
                what: format!(
                    "expert {}/{} {which}: no tensor record at codes_off {}",
                    e.layer, e.expert, p.codes_off
                ),
            })?;
            let scales = by_off.get(&p.scales_off).ok_or_else(|| PhError::Bounds {
                what: format!(
                    "expert {}/{} {which}: no tensor record at scales_off {}",
                    e.layer, e.expert, p.scales_off
                ),
            })?;
            let rows = codes.1.shape[0];
            let k2 = codes.1.shape[1];
            if k2 % 8 != 0 || scales.1.shape.len() != 2 || scales.1.shape[0] != rows {
                return Err(PhError::Bounds {
                    what: format!(
                        "expert {}/{} {which}: codes shape {:?} / scales shape {:?} inconsistent",
                        e.layer, e.expert, codes.1.shape, scales.1.shape
                    ),
                });
            }
            let k16 = k2 / 8;
            let s_off = p.scales_off - exp.offset;
            let tiled = &data[s_off..s_off + p.scales_len];
            let untiled = untile_scales(tiled, rows, k16);
            let retilled = tile_scales(&untiled, rows, k16);
            if retilled != tiled {
                return Err(PhError::Bounds {
                    what: format!(
                        "expert {}/{} {which}: untile→re-tile not byte-identical",
                        e.layer, e.expert
                    ),
                });
            }
        }
    }
    Ok(())
}

// ------------------------------------------------------------------- card

fn write_card(pack: &Pack, path: &Path, checks: card::Checks) -> phonon_core::Result<()> {
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let bytes = std::fs::metadata(path)?.len();
    let v = card::card_json(pack, &name, bytes, &checks)?;
    let (md, js) = card::card_paths(path);
    std::fs::write(&js, serde_json::to_string_pretty(&v)? + "\n")?;
    std::fs::write(&md, card::card_markdown(&v))?;
    println!("card: {} / {}", md.display(), js.display());
    Ok(())
}

/// `ph card`: write `<pack>.card.md` + `<pack>.card.json`. Header-only by
/// default (cheap); `--verify` recomputes all section hashes, `--sample N`
/// adds the scale re-tile check on N experts.
fn card_cmd(args: &[String]) -> phonon_core::Result<()> {
    let f = parse_args(args);
    let mut hashes = false;
    let mut sample = 0usize;
    for (name, value) in &f.flags {
        match name.as_str() {
            "verify" if value.is_none() => hashes = true,
            "sample" => {
                let v = value
                    .as_deref()
                    .ok_or(PhError::Config("--sample requires a value".into()))?;
                sample = v
                    .parse()
                    .map_err(|_| PhError::Config(format!("--sample expects a usize, got {v:?}")))?;
            }
            other => return Err(PhError::Config(format!("unknown flag --{other}\n{USAGE}"))),
        }
    }
    if f.positional.len() != 1 {
        return Err(PhError::Config(format!(
            "card takes <pack.phonon>\n{USAGE}"
        )));
    }
    let path = Path::new(&f.positional[0]);
    let pack = Pack::open(path)?;
    if hashes {
        pack.verify()?;
    }
    let h = pack.header();
    let sampled = if sample > 0 && !h.experts_layout.is_empty() {
        sample_experts(&pack, h, sample)?;
        sample.min(h.experts_layout.len())
    } else {
        0
    };
    write_card(
        &pack,
        path,
        card::Checks {
            hashes_verified: hashes,
            sampled_experts: sampled,
        },
    )
}
