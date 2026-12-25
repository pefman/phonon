//! PackWriter: two-phase write with in-place header finalization.
//! Determinism pins: same logical pack → byte-identical file.

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

use phonon_core::header::Header;
use phonon_core::{HEADER_ALIGN, SECTION_ALIGN};
use phonon_core::{ModelInfo, PackWriter, PhError, SectionRecord, align_up};

/// Deterministic pseudo-random bytes: LCG (Knuth multiplier), high byte.
fn lcg_bytes(n: usize, seed: u64) -> Vec<u8> {
    let mut state = seed;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        out.push((state >> 56) as u8);
    }
    out
}

fn header_3_sections() -> Header {
    let sections = vec![
        SectionRecord {
            name: "dense".into(),
            tier: "hot".into(),
            offset: 0,
            size: 100_000,
            blake3: "0".repeat(64),
            sha256: "0".repeat(64),
        },
        SectionRecord {
            name: "experts".into(),
            tier: "warm".into(),
            offset: 0,
            size: 3_000_000,
            blake3: "0".repeat(64),
            sha256: "0".repeat(64),
        },
        SectionRecord {
            name: "ngram".into(),
            tier: "cold".into(),
            offset: 0,
            size: 7,
            blake3: "0".repeat(64),
            sha256: "0".repeat(64),
        },
    ];
    Header {
        version: 1,
        pack_id: "0".repeat(32),
        model: ModelInfo {
            arch: "Qwen4MoeForConditionalGeneration".into(),
            name: "test/model".into(),
            license: "Apache-2.0".into(),
        },
        codecs: BTreeMap::new(),
        tensors: BTreeMap::new(),
        sections,
        experts_layout: vec![],
        ngram: None,
        drafter: None,
        expert_profile: None,
    }
}

static COUNTER: AtomicUsize = AtomicUsize::new(0);

fn tmp_path(tag: &str) -> PathBuf {
    let n = COUNTER.fetch_add(1, Ordering::SeqCst);
    std::env::temp_dir().join(format!(
        "ph-writer-{}-{}-{}.phonon",
        std::process::id(),
        tag,
        n
    ))
}

fn write_pack(path: &std::path::Path, dense: &[u8], experts: &[u8], ngram: &[u8]) {
    let mut w = PackWriter::create(path, header_3_sections()).unwrap();
    // dense in two chunks — exercises multi-chunk hashing order.
    let split = dense.len() / 2;
    w.write_section("dense", &[&dense[..split], &dense[split..]])
        .unwrap();
    w.write_section("experts", &[experts]).unwrap();
    w.write_section("ngram", &[ngram]).unwrap();
    w.finish().unwrap();
}

fn read_header(bytes: &[u8]) -> Header {
    assert_eq!(&bytes[0..10], b"PHONONPKG1", "magic");
    assert_eq!(
        u32::from_le_bytes(bytes[10..14].try_into().unwrap()),
        1,
        "version"
    );
    let header_len = u32::from_le_bytes(bytes[14..18].try_into().unwrap()) as usize;
    assert_eq!(
        u32::from_le_bytes(bytes[18..22].try_into().unwrap()),
        0,
        "flags"
    );
    serde_json::from_slice(&bytes[22..22 + header_len]).expect("header JSON parses")
}

#[test]
fn two_writes_identical_bytes() {
    let d = lcg_bytes(100_000, 11);
    let e = lcg_bytes(3_000_000, 22);
    let g = lcg_bytes(7, 33);
    let p1 = tmp_path("a");
    let p2 = tmp_path("b");
    write_pack(&p1, &d, &e, &g);
    write_pack(&p2, &d, &e, &g);
    let b1 = fs::read(&p1).unwrap();
    let b2 = fs::read(&p2).unwrap();
    assert_eq!(b1.len(), b2.len());
    for (i, (x, y)) in b1.iter().zip(b2.iter()).enumerate() {
        assert_eq!(x, y, "byte {i} differs — pack must be byte-stable");
    }
    fs::remove_file(&p1).ok();
    fs::remove_file(&p2).ok();
}

#[test]
fn sections_2mib_aligned_and_header_padded() {
    let p = tmp_path("align");
    write_pack(
        &p,
        &lcg_bytes(100_000, 1),
        &lcg_bytes(3_000_000, 2),
        &lcg_bytes(7, 3),
    );
    let bytes = fs::read(&p).unwrap();
    let h = read_header(&bytes);
    let header_len = u32::from_le_bytes(bytes[14..18].try_into().unwrap()) as usize;
    assert_eq!(
        h.canonical_json().unwrap().len(),
        header_len,
        "header_len is the exact JSON extent"
    );

    // Header is zero-padded to HEADER_ALIGN; first section starts at the next
    // SECTION_ALIGN boundary after 22 + padded header.
    let padded = align_up(header_len, HEADER_ALIGN);
    let first = align_up(22 + padded, SECTION_ALIGN);
    assert_eq!(h.sections[0].offset, first, "first section offset");
    assert!(first.is_multiple_of(SECTION_ALIGN));

    // Sizes match the plan; offsets chain with 2 MiB alignment.
    assert_eq!(h.sections[0].size, 100_000);
    assert_eq!(h.sections[1].size, 3_000_000);
    assert_eq!(h.sections[2].size, 7);
    assert_eq!(
        h.sections[1].offset,
        align_up(h.sections[0].offset + h.sections[0].size, SECTION_ALIGN)
    );
    assert_eq!(
        h.sections[2].offset,
        align_up(h.sections[1].offset + h.sections[1].size, SECTION_ALIGN)
    );
    for s in &h.sections {
        assert_eq!(s.offset % SECTION_ALIGN, 0, "section '{}' aligned", s.name);
    }
    fs::remove_file(&p).ok();
}

#[test]
fn finish_rewrites_header_in_place() {
    let p = tmp_path("inplace");
    let d = lcg_bytes(100_000, 4);
    let e = lcg_bytes(3_000_000, 5);
    let g = lcg_bytes(7, 6);
    let mut w = PackWriter::create(&p, header_3_sections()).unwrap();
    w.write_section("dense", &[&d]).unwrap();
    w.write_section("experts", &[&e]).unwrap();
    w.write_section("ngram", &[&g]).unwrap();

    let len_before = fs::metadata(&p).unwrap().len();
    let bytes_mid = fs::read(&p).unwrap();
    let h_mid = read_header(&bytes_mid);
    let offsets_before: Vec<usize> = h_mid.sections.iter().map(|s| s.offset).collect();
    for s in &h_mid.sections {
        assert_eq!(
            s.blake3,
            "0".repeat(64),
            "pre-finish hashes are placeholders"
        );
    }

    w.finish().unwrap();

    assert_eq!(
        fs::metadata(&p).unwrap().len(),
        len_before,
        "finish never changes file length"
    );
    let bytes = fs::read(&p).unwrap();
    let h = read_header(&bytes);
    let offsets_after: Vec<usize> = h.sections.iter().map(|s| s.offset).collect();
    assert_eq!(
        offsets_before, offsets_after,
        "section offsets identical before/after finish"
    );
    for (s, data) in h.sections.iter().zip([&d, &e, &g]) {
        assert_ne!(
            s.blake3,
            "0".repeat(64),
            "section '{}' has a real blake3",
            s.name
        );
        assert_ne!(
            s.sha256,
            "0".repeat(64),
            "section '{}' has a real sha256",
            s.name
        );
        let (b3, sha) = phonon_core::dual_hash(data);
        assert_eq!(s.blake3, b3, "section '{}' blake3 matches content", s.name);
        assert_eq!(s.sha256, sha, "section '{}' sha256 matches content", s.name);
    }
    fs::remove_file(&p).ok();
}

#[test]
fn wrong_section_order_errors() {
    let p = tmp_path("order");
    let mut w = PackWriter::create(&p, header_3_sections()).unwrap();
    let err = w.write_section("experts", &[&[0u8; 16]]).unwrap_err();
    assert!(
        matches!(err, PhError::Config(_)),
        "out-of-order write → Config, got {err:?}"
    );

    // Re-writing an already-written section is also out of order.
    let mut w2 = PackWriter::create(&p, header_3_sections()).unwrap();
    w2.write_section("dense", &[&lcg_bytes(100_000, 7)])
        .unwrap();
    let err = w2.write_section("dense", &[&[0u8; 16]]).unwrap_err();
    assert!(
        matches!(err, PhError::Config(_)),
        "duplicate write → Config, got {err:?}"
    );
    fs::remove_file(&p).ok();
}

#[test]
fn section_size_mismatch_errors() {
    let p = tmp_path("size");
    let mut w = PackWriter::create(&p, header_3_sections()).unwrap();
    let err = w
        .write_section("dense", &[&lcg_bytes(99_999, 8)])
        .unwrap_err();
    assert!(
        matches!(err, PhError::Bounds { .. }),
        "size mismatch → Bounds, got {err:?}"
    );
    fs::remove_file(&p).ok();
}

#[test]
fn create_rejects_nonzeroed_sections() {
    let p = tmp_path("zeroed");
    let mut h = header_3_sections();
    h.sections[0].offset = 42;
    let err = PackWriter::create(&p, h).unwrap_err();
    assert!(
        matches!(err, PhError::Config(_)),
        "non-zeroed section → Config, got {err:?}"
    );
    fs::remove_file(&p).ok();
}
