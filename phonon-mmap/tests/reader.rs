//! Pack reader: open checks, slice access, dual-hash verify, version
//! tolerance, corruption detection.

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

use phonon_core::header::Header;
use phonon_core::{ModelInfo, PackWriter, SectionRecord, TensorRecord};
use phonon_mmap::Pack;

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

fn section(name: &str, tier: &str, size: usize) -> SectionRecord {
    SectionRecord {
        name: name.into(),
        tier: tier.into(),
        offset: 0,
        size,
        blake3: "0".repeat(64),
        sha256: "0".repeat(64),
    }
}

fn tensor(section_name: &str, offset: usize, size: usize) -> TensorRecord {
    TensorRecord {
        codec: 259,
        dtype: "BF16".into(),
        shape: vec![size],
        section: section_name.into(),
        offset,
        size,
        alias: None,
    }
}

fn header_2_sections() -> Header {
    let mut tensors = BTreeMap::new();
    tensors.insert("model.embed.weight".to_string(), tensor("dense", 0, 512));
    tensors.insert("mtp.head.weight".to_string(), tensor("ngram", 0, 256));
    Header {
        version: 1,
        pack_id: "0".repeat(32),
        model: ModelInfo {
            arch: "Qwen4MoeForConditionalGeneration".into(),
            name: "test/model".into(),
            license: "Apache-2.0".into(),
        },
        codecs: BTreeMap::new(),
        tensors,
        sections: vec![section("dense", "hot", 1000), section("ngram", "cold", 500)],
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
        "ph-reader-{}-{}-{}.phonon",
        std::process::id(),
        tag,
        n
    ))
}

fn build_pack(path: &std::path::Path) -> (Vec<u8>, Vec<u8>) {
    let d = lcg_bytes(1000, 101);
    let g = lcg_bytes(500, 202);
    let mut w = PackWriter::create(path, header_2_sections()).unwrap();
    w.write_section("dense", &[&d]).unwrap();
    w.write_section("ngram", &[&g]).unwrap();
    w.finish().unwrap();
    (d, g)
}

#[test]
fn roundtrip_writer_reader() {
    let p = tmp_path("roundtrip");
    let (d, g) = build_pack(&p);
    let pack = Pack::open(&p).unwrap();
    assert_eq!(pack.header().model.name, "test/model");
    assert_eq!(pack.sections().len(), 2);
    assert_eq!(pack.section("dense").unwrap(), d.as_slice());
    assert_eq!(pack.section("ngram").unwrap(), g.as_slice());
    let report = pack.verify().unwrap();
    assert_eq!(report.sections, 2);
    assert_eq!(report.tensors, 2);
    assert_eq!(report.experts, 0);
    // tensor access resolves inside its section
    let t = pack.tensor("model.embed.weight").unwrap();
    assert_eq!(t.size, 512);
    fs::remove_file(&p).ok();
}

#[test]
fn corrupt_section_byte_fails_verify() {
    let p = tmp_path("corrupt");
    build_pack(&p);
    let mut bytes = fs::read(&p).unwrap();
    // mid-"dense": find the dense section offset from the header, flip a byte
    let header_len = u32::from_le_bytes(bytes[14..18].try_into().unwrap()) as usize;
    let h: Header = serde_json::from_slice(&bytes[22..22 + header_len]).unwrap();
    let dense = h.sections.iter().find(|s| s.name == "dense").unwrap();
    let pos = dense.offset + 500;
    bytes[pos] ^= 0xFF;
    fs::write(&p, &bytes).unwrap();

    let pack = Pack::open(&p).unwrap();
    let err = pack.verify().unwrap_err();
    match err {
        phonon_core::PhError::HashMismatch { section, which, .. } => {
            assert_eq!(section, "dense");
            assert_eq!(which, "blake3");
        }
        other => panic!("expected HashMismatch, got {other:?}"),
    }
    fs::remove_file(&p).ok();
}

#[test]
fn version_2_rejected() {
    let p = tmp_path("v2");
    build_pack(&p);
    let mut bytes = fs::read(&p).unwrap();
    bytes[10..14].copy_from_slice(&4u32.to_le_bytes());
    fs::write(&p, &bytes).unwrap();
    let err = Pack::open(&p).unwrap_err();
    match err {
        phonon_core::PhError::Version { found } => assert_eq!(found, 4),
        other => panic!("expected Version{{found: 4}}, got {other:?}"),
    }
    fs::remove_file(&p).ok();
}

#[test]
fn version_2_accepted_and_0_rejected() {
    let p = tmp_path("v2_ok");
    build_pack(&p);
    // v1 (N-1 for N=2) opens and verifies cleanly.
    let pack1 = Pack::open(&p).unwrap();
    assert_eq!(pack1.header().version, 1, "N-1 tolerance: format 1 opens");
    pack1.verify().unwrap();

    // Patch to v2 (current format N=2): opens and verifies cleanly.
    let mut bytes = fs::read(&p).unwrap();
    bytes[10..14].copy_from_slice(&2u32.to_le_bytes());
    let header_len = u32::from_le_bytes(bytes[14..18].try_into().unwrap()) as usize;
    let json = &bytes[22..22 + header_len];
    let patched = json
        .windows(11)
        .position(|w| w == br#""version":1"#)
        .expect("version field present");
    bytes[22 + patched + 10] = b'2';
    let mut hdr2: phonon_core::Header =
        serde_json::from_slice(&bytes[22..22 + header_len]).unwrap();
    hdr2.finalize_pack_id().unwrap();
    let json2 = hdr2.canonical_json().unwrap();
    assert_eq!(json2.len(), header_len);
    bytes[22..22 + header_len].copy_from_slice(&json2);
    fs::write(&p, &bytes).unwrap();
    let pack2 = Pack::open(&p).unwrap();
    assert_eq!(pack2.header().version, 2);
    pack2.verify().unwrap();

    // Patch to v0 (N-2): rejected.
    bytes[10..14].copy_from_slice(&0u32.to_le_bytes());
    fs::write(&p, &bytes).unwrap();
    let err = Pack::open(&p).unwrap_err();
    match err {
        phonon_core::PhError::Version { found } => assert_eq!(found, 0),
        other => panic!("expected Version{{found: 0}}, got {other:?}"),
    }
    fs::remove_file(&p).ok();
}

#[test]
fn truncated_pack_errors() {
    let p = tmp_path("truncated");
    build_pack(&p);
    let bytes = fs::read(&p).unwrap();
    let header_len = u32::from_le_bytes(bytes[14..18].try_into().unwrap()) as usize;
    let h: Header = serde_json::from_slice(&bytes[22..22 + header_len]).unwrap();
    let dense = h.sections.iter().find(|s| s.name == "dense").unwrap();
    // cut mid dense section
    let cut = dense.offset + dense.size / 2;
    fs::write(&p, &bytes[..cut]).unwrap();

    let err = Pack::open(&p).unwrap_err();
    assert!(
        matches!(
            err,
            phonon_core::PhError::Bounds { .. } | phonon_core::PhError::Io(_)
        ),
        "truncated pack → Bounds/Io, got {err:?}"
    );
    fs::remove_file(&p).ok();
}

#[test]
fn unknown_section_tolerated_at_open() {
    let p = tmp_path("unknown");
    let mut h = header_2_sections();
    h.tensors
        .insert("ghost.weight".to_string(), tensor("ghost", 0, 16));
    let mut w = PackWriter::create(&p, h).unwrap();
    w.write_section("dense", &[&lcg_bytes(1000, 1)]).unwrap();
    w.write_section("ngram", &[&lcg_bytes(500, 2)]).unwrap();
    w.finish().unwrap();

    let pack = Pack::open(&p).unwrap(); // tolerated at open
    // tensor() resolves the record *and* its section → UnknownSection here.
    let err = pack.tensor("ghost.weight").unwrap_err();
    assert!(
        matches!(err, phonon_core::PhError::UnknownSection(_)),
        "tensor in unknown section → UnknownSection, got {err:?}"
    );
    fs::remove_file(&p).ok();
}

#[test]
fn extension_warning_for_non_phonon_names() {
    use phonon_mmap::extension_warning;
    use std::path::Path;
    assert!(extension_warning(Path::new("models/m.phonon")).is_none());
    let w = extension_warning(Path::new("models/m.pp1")).expect("pp1 warns");
    assert!(w.starts_with("warning: models/m.pp1 does not use the .phonon extension"));
    assert!(extension_warning(Path::new("m.phonon.bak")).is_some());
}

#[test]
fn reader_accepts_v1_v2_v3_and_verifies_expert_profile() {
    use phonon_core::{ExpertProfileCalibration, ExpertProfileHeader};

    // v1, v2, and v3 all open and verify.
    for ver in [1u32, 2, 3] {
        let p = tmp_path(&format!("ver-{ver}"));
        let mut h = header_2_sections();
        h.version = ver;
        if ver == 3 {
            h.expert_profile = Some(
                ExpertProfileHeader::new(
                    2,
                    4,
                    vec![vec![1, 2, 3, 4], vec![5, 6, 7, 8]],
                    ExpertProfileCalibration {
                        tokens: 100,
                        mix: "unit-test".into(),
                        generator: "phonon 2.2.0".into(),
                    },
                )
                .unwrap(),
            );
        }
        let d = lcg_bytes(1000, 101);
        let g = lcg_bytes(500, 202);
        let mut w = PackWriter::create(&p, h).unwrap();
        w.write_section("dense", &[&d]).unwrap();
        w.write_section("ngram", &[&g]).unwrap();
        w.finish().unwrap();

        let pack = Pack::open(&p).unwrap();
        assert_eq!(pack.header().version, ver);
        pack.verify().unwrap();
        let _ = fs::remove_file(&p);
    }

    // Version 4 is rejected.
    let p4 = tmp_path("ver-4");
    let _ = build_pack(&p4);
    let mut bytes = fs::read(&p4).unwrap();
    bytes[10..14].copy_from_slice(&4u32.to_le_bytes());
    fs::write(&p4, &bytes).unwrap();
    assert!(matches!(
        Pack::open(&p4).unwrap_err(),
        phonon_core::PhError::Version { found: 4 }
    ));
    let _ = fs::remove_file(&p4);
}
