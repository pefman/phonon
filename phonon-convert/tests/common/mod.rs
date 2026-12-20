//! Shared test helpers: fixture re-export and — deliberately — an
//! *independent* reference dequant path. The E2M1/E4M3/untile/dequant here
//! are written from scratch (powi/branch style, no shared code with
//! `phonon-codecs`) so a codec bug in the crate cannot validate itself.

use std::path::Path;

// Used by the slice.rs binary (synthetic e2e); full.rs doesn't need it —
// allow so each test binary compiles warning-free.
#[allow(unused_imports)]
pub use phonon_convert::fixture::build_synthetic_model;

/// Reference E2M1 decode — independent of `phonon_codecs::nvfp4::e2m1`.
pub fn ref_e2m1(nibble: u8) -> f32 {
    const MAG: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let m = MAG[(nibble & 7) as usize];
    if nibble & 8 != 0 {
        -m
    } else {
        m
    }
}

/// Reference E4M3FN decode — independent of `phonon_codecs::e4m3`.
pub fn ref_e4m3(b: u8) -> f32 {
    let sign = (b >> 7) & 1;
    let exp = (b >> 3) & 0xF;
    let man = b & 7;
    let val = if exp == 0xF && man == 7 {
        f32::NAN
    } else if exp == 0 {
        (man as f32) * 2.0f32.powi(-9)
    } else {
        (1.0 + man as f32 / 8.0) * 2.0f32.powi(exp as i32 - 7)
    };
    if sign == 1 {
        -val
    } else {
        val
    }
}

/// Reference untile: 128×4 tile grid → row-major `[n, k16]`.
// Used by slice.rs; dead in the full.rs binary — allow keeps each test
// binary warning-free.
#[allow(dead_code)]
pub fn ref_untile(tiled: &[u8], n: usize, k16: usize) -> Vec<u8> {
    let padded_cols = k16.div_ceil(4) * 4;
    let mut out = vec![0u8; n * k16];
    for r in 0..n {
        let tr = r / 128;
        let ir = r % 128;
        for c in 0..k16 {
            let tc = c / 4;
            let ic = c % 4;
            out[r * k16 + c] = tiled[(tr * 128 + ir) * padded_cols + tc * 4 + ic];
        }
    }
    out
}

/// Reference dequant from *source* bytes: packed codes + untiled E4M3 scales
/// + global scale2. Low nibble = even element (the pinned convention).
pub fn ref_dequant(
    codes: &[u8],
    scales_untiled: &[u8],
    n: usize,
    k16: usize,
    scale2: f32,
) -> Vec<f32> {
    let k = k16 * 16;
    let k2 = k / 2;
    assert_eq!(codes.len(), n * k2);
    assert_eq!(scales_untiled.len(), n * k16);
    let mut out = vec![0.0f32; n * k];
    for r in 0..n {
        for c in 0..k {
            let byte = codes[r * k2 + c / 2];
            let nib = if c % 2 == 0 { byte & 0x0F } else { byte >> 4 };
            let gs = ref_e4m3(scales_untiled[r * k16 + c / 16]);
            out[r * k + c] = ref_e2m1(nib) * gs * scale2;
        }
    }
    out
}

/// Nibble-order sanity: every value must equal `ref_e2m1(n) × gs × scale2`
/// for some nibble `n` of its group (catches a swapped nibble order that
/// still round-trips internally). Tolerance covers f32 rounding.
pub fn values_are_e2m1_representable(
    values: &[f32],
    scales_untiled: &[u8],
    n: usize,
    k16: usize,
    scale2: f32,
) {
    let k = k16 * 16;
    for r in 0..n {
        for c in 0..k {
            let gs = ref_e4m3(scales_untiled[r * k16 + c / 16]);
            let base = gs * scale2;
            let v = values[r * k + c];
            let tol = 1e-6 * v.abs().max(1.0);
            let ok = (0..16u8).any(|nb| {
                let cand = ref_e2m1(nb) * base;
                (cand - v).abs() <= tol
            });
            assert!(ok, "element ({r}, {c}) = {v} is not E2M1-representable");
        }
    }
}

/// Write a minimal safetensors dir with `tensors` (name, dtype, shape, data)
/// + index — used by the stray-tensor test.
#[allow(dead_code)]
pub fn write_minimal_dir(dir: &Path, tensors: &[(&str, &str, Vec<usize>, Vec<u8>)]) {
    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    let mut offset = 0usize;
    for (name, dtype, shape, bytes) in tensors {
        header.insert(
            name.to_string(),
            serde_json::json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [offset, offset + bytes.len()],
            }),
        );
        data.extend_from_slice(bytes);
        offset += bytes.len();
    }
    let header_json = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
    let mut shard = Vec::new();
    shard.extend_from_slice(&(header_json.len() as u64).to_le_bytes());
    shard.extend_from_slice(&header_json);
    shard.extend_from_slice(&data);
    std::fs::write(dir.join("model-00001-of-00001.safetensors"), shard).unwrap();

    let weight_map: serde_json::Map<String, serde_json::Value> = tensors
        .iter()
        .map(|(name, _, _, _)| {
            (
                name.to_string(),
                serde_json::Value::String("model-00001-of-00001.safetensors".into()),
            )
        })
        .collect();
    std::fs::write(
        dir.join("model.safetensors.index.json"),
        serde_json::to_vec(&serde_json::json!({ "weight_map": weight_map })).unwrap(),
    )
    .unwrap();
}