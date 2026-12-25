use phonon_core::header::Header;
use phonon_core::{PhError, SectionRecord, TensorRecord};
use std::collections::BTreeMap;

fn rec(section: &str, codec: u16) -> TensorRecord {
    TensorRecord {
        codec,
        dtype: "BF16".into(),
        shape: vec![8, 4],
        section: section.into(),
        offset: 0,
        size: 64,
        alias: None,
    }
}

fn section(name: &str, tier: &str) -> SectionRecord {
    SectionRecord {
        name: name.into(),
        tier: tier.into(),
        offset: 0,
        size: 128,
        blake3: "0".repeat(64),
        sha256: "0".repeat(64),
    }
}

/// Three tensors inserted in non-sorted order (z, a, m) + two sections.
fn sample_header() -> Header {
    let mut tensors = BTreeMap::new();
    tensors.insert("z_last.weight".to_string(), rec("dense", 259));
    tensors.insert("a_first.weight".to_string(), rec("dense", 259));
    tensors.insert("m_middle.weight".to_string(), rec("ngram", 258));
    let mut codecs = BTreeMap::new();
    codecs.insert(259u16, "BF16".to_string());
    codecs.insert(258u16, "FP8_E4M3".to_string());
    Header {
        version: 1,
        pack_id: "0".repeat(32),
        model: phonon_core::ModelInfo {
            arch: "Qwen4MoeForConditionalGeneration".into(),
            name: "nvidia/Qwen4-35B-A3B-NVFP4".into(),
            license: "Apache-2.0".into(),
        },
        codecs,
        tensors,
        sections: vec![section("dense", "hot"), section("ngram", "cold")],
        experts_layout: vec![],
        ngram: None,
        drafter: None,
        expert_profile: None,
    }
}

#[test]
fn canonical_json_sorted_and_stable() {
    let j1 = sample_header().canonical_json().unwrap();
    let j2 = sample_header().canonical_json().unwrap();
    assert_eq!(
        j1, j2,
        "two separately built headers must serialize byte-identically"
    );

    let s = std::str::from_utf8(&j1).unwrap();
    let pos_a = s.find("\"a_first.weight\"").expect("a_first key present");
    let pos_z = s.find("\"z_last.weight\"").expect("z_last key present");
    let pos_m = s.find("\"m_middle.weight\"").expect("m_middle key present");
    assert!(
        pos_a < pos_m && pos_m < pos_z,
        "BTreeMap keys must serialize in sorted order: a({pos_a}) < m({pos_m}) < z({pos_z})"
    );
}

#[test]
fn pack_id_stable_and_sensitive() {
    let mut h = sample_header();
    h.finalize_pack_id().unwrap();
    let id1 = h.pack_id.clone();
    assert_eq!(id1.len(), 32, "pack_id is BLAKE3-128 = 32 hex chars");
    assert!(
        id1.chars().all(|c| c.is_ascii_hexdigit()),
        "pack_id is hex: {id1}"
    );

    // finalize again → same id (idempotent: zero → canonicalize → hash → assign)
    h.finalize_pack_id().unwrap();
    assert_eq!(h.pack_id, id1);

    // sensitivity: one section tier change flips the id
    let mut h2 = sample_header();
    h2.finalize_pack_id().unwrap();
    h2.sections[0].tier = "warm".to_string();
    h2.finalize_pack_id().unwrap();
    assert_ne!(
        h2.pack_id, id1,
        "pack_id must change when header content changes"
    );
}

#[test]
fn sha256_golden() {
    let (_b3, sha) = phonon_core::dual_hash(b"abc");
    // NIST SHA-256("abc") — pins sha2 usage + hex encoding.
    assert_eq!(
        sha,
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
}

#[test]
fn blake3_golden() {
    // Official BLAKE3 reference test vectors — BLAKE3-team/BLAKE3
    // test_vectors/test_vectors.json, fetched 2026-12-20. Default-length
    // output = first 32 bytes of the extended-output `hash` field (per the
    // vectors file's own comment). The len-0 vector is the well-known
    // BLAKE3("") hash, cross-confirming the prefix relationship.
    let (b3, _sha) = phonon_core::dual_hash(b"");
    assert_eq!(
        b3, "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262",
        "BLAKE3 of empty input"
    );
    let (b3b, _sha) = phonon_core::dual_hash(&[0x00, 0x01, 0x02]);
    assert_eq!(
        b3b, "e1be4d7a8ab5560aa4199eea339849ba8e293d55ca0a81006726d184519e647f",
        "BLAKE3 of input_len=3 vector"
    );
    // BLAKE3-128 (pack_id primitive) = first 16 bytes of the same digest.
    assert_eq!(
        phonon_core::blake3_128_hex(b""),
        "af1349b9f5f9a1a6a0404dea36dcc949"
    );
}

// Compile-pin: PhError is exported and constructible from io errors.
#[test]
fn error_roundtrip_construction() {
    let e: PhError = std::io::Error::new(std::io::ErrorKind::NotFound, "x").into();
    assert!(matches!(e, PhError::Io(_)));
    assert!(!e.to_string().is_empty());
}

#[test]
fn expert_profile_header_blake3_and_pack_id() {
    use phonon_core::{ExpertProfileCalibration, ExpertProfileHeader};

    let cal = ExpertProfileCalibration {
        tokens: 1060,
        mix: "diverse calibration corpus".into(),
        generator: "phonon 2.2.0".into(),
    };
    let prof = ExpertProfileHeader::new(2, 4, vec![vec![10, 0, 5, 1], vec![0, 20, 3, 2]], cal)
        .unwrap();
    assert_eq!(prof.total_hits(), 41);
    assert_eq!(prof.blake3.len(), 64);
    assert!(prof.verify().is_ok());

    // Tampering a count must fail verify().
    let mut bad = prof.clone();
    bad.counts[0][0] += 1;
    assert!(matches!(
        bad.verify().unwrap_err(),
        PhError::HashMismatch {
            which: "expert_profile.blake3",
            ..
        }
    ));

    // pack_id must cover expert_profile.
    let mut h1 = sample_header();
    h1.version = 3;
    h1.finalize_pack_id().unwrap();
    let mut h2 = h1.clone();
    h2.expert_profile = Some(prof);
    h2.finalize_pack_id().unwrap();
    assert_ne!(h1.pack_id, h2.pack_id);
}
