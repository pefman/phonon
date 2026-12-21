use std::path::Path;

use phonon_engine::experts::f32_to_e4m3;
use phonon_engine::ple::{
    PleState, compute_ngram_ids, lookup_ngram_embeddings, ple_dilated_conv_seq, ple_gate_cpu,
};

#[test]
fn ngram_lookup_small_table() {
    // ngram_size = 3 -> ctx_len = 2, heads_per_ngram = 1 -> 2 heads (order 2, order 3).
    // 2 shards of 4 rows x 2 dims each.
    let mult = [3i64, 5, 7];
    let sizes = [4i64, 4];
    let offsets = [0i64, 4];
    let eos = 99u32;
    let ctx = [eos, eos];
    let input_ids = [10u32, 20];

    let ids = compute_ngram_ids(&input_ids, &ctx, eos, 1, &mult, &sizes, &offsets);
    // Token 0: tok=10, shift 1 cand=99 (eos), shift 2 cand=99 (eos)
    //   h=0 (order 2): (10*3) ^ (99*5) = 30 ^ 495 = 465, 465 % 4 = 1 -> id = 1
    //   h=1 (order 3): 30 ^ 495 ^ (99*7) = 465 ^ 693 = 356, 356 % 4 = 0 -> id = 4
    // Token 1: tok=20, shift 1 cand=10, shift 2 cand=99 (eos)
    //   h=0 (order 2): (20*3) ^ (10*5) = 60 ^ 50 = 14, 14 % 4 = 2 -> id = 2
    //   h=1 (order 3): 14 ^ (99*7) = 14 ^ 693 = 699, 699 % 4 = 3 -> id = 7
    assert_eq!(ids, vec![1, 4, 2, 7]);

    // Build 2 shards of 4 rows x 2 dims with distinct FP8 values.
    let mut shard0 = vec![0u8; 4 * 2];
    let mut shard1 = vec![0u8; 4 * 2];
    shard0[1 * 2] = f32_to_e4m3(2.0);
    shard0[1 * 2 + 1] = f32_to_e4m3(-1.0);
    shard1[0] = f32_to_e4m3(4.0);
    shard1[1] = f32_to_e4m3(0.5);
    shard0[2 * 2] = f32_to_e4m3(1.5);
    shard0[2 * 2 + 1] = f32_to_e4m3(3.0);
    shard1[3 * 2] = f32_to_e4m3(-2.0);
    shard1[3 * 2 + 1] = f32_to_e4m3(1.0);

    let shards = [shard0, shard1];
    let emb = lookup_ngram_embeddings(&ids, 2, 4, 2, 0.5, |s| &shards[s]);
    assert_eq!(emb, vec![1.0, -0.5, 2.0, 0.25, 0.75, 1.5, -1.0, 0.5]);

    // Smoke ple_gate_cpu + ple_dilated_conv_seq.
    let mut st = PleState::new(8, 4, 3, eos);
    let key = vec![0.5f32; 8];
    let val = vec![1.0f32; 2];
    let hid = vec![0.5f32; 8];
    let nw = vec![0.0f32; 8];
    let (gated, conv_in) = ple_gate_cpu(&key, &val, &hid, &nw, &nw, &nw, 1, 4, 2, 1e-6);
    let cw = vec![0.0f32; 8 * 4];
    let out = ple_dilated_conv_seq(&mut st, &conv_in, &cw, &gated, &hid, 1);
    assert_eq!(out.len(), 8);
    // With zero conv weight, silu(0) = 0 -> out == hid + gated.
    for i in 0..8 {
        assert!((out[i] - (hid[i] + gated[i])).abs() < 1e-5);
    }
}

#[test]
fn ple_shapes_match_manifest() {
    let manifest_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .join("tests/golden/vllm-0.36.0rc1.dev461-qwen4-nvfp4/captures/manifest.jsonl");
    if !manifest_path.is_file() {
        return;
    }
    let text = std::fs::read_to_string(&manifest_path).unwrap();
    let mut seen = std::collections::BTreeMap::new();
    for line in text.lines() {
        if line.trim().is_empty() {
            continue;
        }
        let v: serde_json::Value = serde_json::from_str(line).unwrap();
        let tag = v["tag"].as_str().unwrap();
        if tag.starts_with("ple_") {
            let w = v["shape"]
                .as_array()
                .unwrap()
                .last()
                .unwrap()
                .as_u64()
                .unwrap() as usize;
            *seen.entry(tag.to_string()).or_insert((0usize, w)) =
                (seen.get(tag).map(|x| x.0 + 1).unwrap_or(1), w);
        }
    }
    assert_eq!(seen["ple_ple"], (4, 8192));
    assert_eq!(seen["ple_ple_embedding"], (4, 2048));
    assert_eq!(seen["ple_kv_proj"], (4, 10240));
}

#[test]
fn ngram_ssd_lru_matches_ram_bit_for_bit() {
    use phonon_engine::ple::NgramStore;

    let num_shards = 4usize;
    let shard_rows = 32usize;
    let head_dim = 128usize;
    let weight_scale = 0.375f32;

    // Create deterministic FP8 shards on disk.
    let mut shards = Vec::with_capacity(num_shards);
    let mut file_bytes = Vec::new();
    let mut shard_offsets = Vec::with_capacity(num_shards);
    for s in 0..num_shards {
        shard_offsets.push(file_bytes.len() as u64);
        let mut sh = vec![0u8; shard_rows * head_dim];
        for r in 0..shard_rows {
            for d in 0..head_dim {
                let v = (((s * 31 + r * 17 + d * 13) % 29) as f32 - 14.0) * 0.25;
                sh[r * head_dim + d] = f32_to_e4m3(v);
            }
        }
        file_bytes.extend_from_slice(&sh);
        shards.push(sh);
    }

    let tmp = std::env::temp_dir().join(format!("phonon_ngram_ssd_{}.bin", std::process::id()));
    std::fs::write(&tmp, &file_bytes).expect("write temp ngram file");
    let file = std::fs::File::open(&tmp).expect("open temp ngram file");

    // 16 KiB cache holds 128 rows? Wait: 4 * 32 = 128 rows total, so use 4 KiB (32 rows) to force evictions!
    let store = NgramStore::new_ssd_with_bytes(shard_offsets, shard_rows, head_dim, 4 * 1024, true);

    // 64 lookups across all 128 rows, including repeats (hits) and evictions.
    let mut ids: Vec<u64> = (0..80)
        .map(|i| ((i * 37 + 11) % (num_shards * shard_rows)) as u64)
        .collect();
    // Repeat the most recent 16 IDs (guaranteed in the 32-row LRU cache) to exercise hits.
    let recent: Vec<u64> = ids[64..80].to_vec();
    ids.extend_from_slice(&recent);

    let ram_out =
        lookup_ngram_embeddings(&ids, 16, shard_rows, head_dim, weight_scale, |s| &shards[s]);
    let ssd_out = store
        .lookup_ssd_from_file(&ids, 16, weight_scale, &file)
        .expect("ssd lookup");

    let _ = std::fs::remove_file(&tmp);
    assert_eq!(ram_out.len(), ssd_out.len());
    for (i, (&a, &b)) in ram_out.iter().zip(ssd_out.iter()).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "bit mismatch at index {i}: {a} vs {b}"
        );
    }
    let (hits, misses) = store.cache_stats();
    assert!(misses > 32, "expected evictions/misses > 32, got {misses}");
    assert!(hits > 0, "expected some LRU hits, got {hits}");
}

#[test]
fn ple_gpu_matches_cpu_oracle() {
    if !phonon_kernels::has_cuda() {
        return;
    }
    use phonon_engine::ple::{PleState, PleStateGpu, ple_dilated_conv_seq, ple_gate_cpu};
    let hc = 4usize;
    let h = 2048usize;
    let hdim = hc * h;
    let t = 11usize;
    let eps = 1e-6f32;
    let klen = 4usize;
    let ngram_size = 3usize;

    let key: Vec<f32> = (0..t * hdim)
        .map(|i| ((i * 37 % 100) as f32 - 50.0) * 0.02)
        .collect();
    let val: Vec<f32> = (0..t * h)
        .map(|i| ((i * 19 % 100) as f32 - 50.0) * 0.02)
        .collect();
    let hid: Vec<f32> = (0..t * hdim)
        .map(|i| ((i * 13 % 100) as f32 - 50.0) * 0.02)
        .collect();
    let nk: Vec<f32> = (0..hdim)
        .map(|i| ((i * 7 % 50) as f32 - 25.0) * 0.01)
        .collect();
    let nq: Vec<f32> = (0..hdim)
        .map(|i| ((i * 11 % 50) as f32 - 25.0) * 0.01)
        .collect();
    let nc: Vec<f32> = (0..hdim)
        .map(|i| ((i * 23 % 50) as f32 - 25.0) * 0.01)
        .collect();
    let cw: Vec<f32> = (0..hdim * klen)
        .map(|i| ((i * 29 % 50) as f32 - 25.0) * 0.01)
        .collect();

    let (g_cpu, c_cpu) = ple_gate_cpu(&key, &val, &hid, &nk, &nq, &nc, t, hc, h, eps);
    let mut st_cpu = PleState::new(hdim, klen, ngram_size, 0);
    let out_cpu = ple_dilated_conv_seq(&mut st_cpu, &c_cpu, &cw, &g_cpu, &hid, t);

    let stream = phonon_kernels::create_stream().unwrap();
    let mut st_gpu = PleStateGpu::new(hdim, klen, ngram_size, &nk, &nq, &nc, &cw, &stream).unwrap();
    let k_dev = phonon_kernels::upload_f32(&key).unwrap();
    let v_dev = phonon_kernels::upload_f32(&val).unwrap();
    let h_dev = phonon_kernels::upload_f32(&hid).unwrap();
    let mut g_dev = phonon_kernels::alloc_bytes(t * hdim * 4).unwrap();
    let mut c_dev = phonon_kernels::alloc_bytes(t * hdim * 4).unwrap();
    let mut o_dev = phonon_kernels::alloc_bytes(t * hdim * 4).unwrap();

    phonon_kernels::ple_gate_dev(
        &k_dev,
        &v_dev,
        &h_dev,
        &st_gpu.norm_key_w,
        &st_gpu.norm_query_w,
        &st_gpu.norm_conv_w,
        &mut g_dev,
        &mut c_dev,
        t,
        hc,
        h,
        eps,
        &stream,
    )
    .unwrap();
    phonon_kernels::ple_dilated_conv_dev(
        &mut st_gpu.conv_state,
        &c_dev,
        &st_gpu.conv1d_weight,
        &g_dev,
        &h_dev,
        &mut o_dev,
        t,
        hdim,
        klen,
        st_gpu.dilation,
        st_gpu.conv_state_len,
        &stream,
    )
    .unwrap();
    phonon_kernels::stream_sync(&stream).unwrap();

    let mut out_gpu = vec![0.0f32; t * hdim];
    phonon_kernels::download_f32(&o_dev, &mut out_gpu).unwrap();
    let mut diff_sq = 0.0f64;
    let mut ref_sq = 0.0f64;
    for (a, b) in out_cpu.iter().zip(out_gpu.iter()) {
        let d = (*a - *b) as f64;
        diff_sq += d * d;
        ref_sq += (*a as f64) * (*a as f64);
    }
    let rel = (diff_sq / ref_sq.max(1e-12)).sqrt();
    assert!(rel < 1e-5, "PLE GPU vs CPU rel_l2={rel}");
}
