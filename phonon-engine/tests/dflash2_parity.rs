//! GPU parity tests for the DFlash 2 drafter CUDA kernels against the PyTorch
//! reference trace (scripts/dflash2_ref.py -> models/source/dflash2/parity_fixture.bin).
#![allow(clippy::chunks_exact_to_as_chunks)]

use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::time::Instant;

use phonon_kernels::dflash2::{
    Bf16LinearPlaceholder, DFlash2Params, DFlash2Workspace, DraftKvRing, dflash2_forward_block_dev,
    dflash2_selector_greedy_dev, dflash2_topk_dev,
};
use phonon_kernels::{
    alloc_bytes, alloc_pinned_mapped_bytes, create_stream, download_bytes, download_f32,
    linear_bf16_w_dev_async, stream_sync, upload_bytes, upload_f32,
};

fn read_u32(r: &mut impl Read) -> u32 {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).unwrap();
    u32::from_le_bytes(b)
}

fn read_u64(r: &mut impl Read) -> u64 {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).unwrap();
    u64::from_le_bytes(b)
}

fn read_f32_blob(r: &mut impl Read) -> Vec<f32> {
    let nbytes = read_u64(r) as usize;
    let mut raw = vec![0u8; nbytes];
    r.read_exact(&mut raw).unwrap();
    raw.chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn read_i32_blob(r: &mut impl Read) -> Vec<i32> {
    let nbytes = read_u64(r) as usize;
    let mut raw = vec![0u8; nbytes];
    r.read_exact(&mut raw).unwrap();
    raw.chunks_exact(4)
        .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += (x as f64) * (y as f64);
        na += (x as f64) * (x as f64);
        nb += (y as f64) * (y as f64);
    }
    dot / (na.sqrt() * nb.sqrt())
}

fn rel_l2_err(a: &[f32], b: &[f32]) -> f64 {
    let mut diff_sq = 0.0f64;
    let mut ref_sq = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = (x - y) as f64;
        diff_sq += d * d;
        ref_sq += (y as f64) * (y as f64);
    }
    (diff_sq / ref_sq).sqrt()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

#[test]
fn dflash2_topk_gpu_parity() {
    let m = 7usize;
    let vocab = 248_320usize;
    let top_k = 16usize;

    let mut logits = vec![-10.0f32; m * vocab];
    let mut expected_ids = Vec::with_capacity(m * top_k);
    for row in 0..m {
        for k in 0..top_k {
            let vid = (row * 17_321 + k * 9_127 + 42) % vocab;
            let val = 100.0 - (k as f32) * 1.5;
            logits[row * vocab + vid] = val;
            expected_ids.push(vid as i32);
        }
    }

    let logits_dev = upload_f32(&logits).unwrap();
    let mut ids_dev = alloc_bytes(m * top_k * 4).unwrap();
    let mut vals_dev = alloc_bytes(m * top_k * 4).unwrap();
    let stream = create_stream().unwrap();

    dflash2_topk_dev(
        &logits_dev,
        &mut ids_dev,
        &mut vals_dev,
        m,
        vocab,
        top_k,
        &stream,
    )
    .unwrap();
    stream_sync(&stream).unwrap();

    let mut got_ids_raw = vec![0u8; m * top_k * 4];
    download_bytes(&ids_dev, &mut got_ids_raw).unwrap();
    let got_ids: Vec<i32> = got_ids_raw
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let mut got_vals = vec![0.0f32; m * top_k];
    download_f32(&vals_dev, &mut got_vals).unwrap();

    assert_eq!(got_ids, expected_ids);
    for row in 0..m {
        for k in 0..top_k {
            let exp_v = 100.0 - (k as f32) * 1.5;
            assert!((got_vals[row * top_k + k] - exp_v).abs() < 1e-5);
        }
    }
}

#[test]
fn dflash2_full_forward_and_selector_gpu_parity() {
    let model_dir = Path::new("../models/source/dflash2");
    let st_path = model_dir.join("model.safetensors");
    let fix_path = model_dir.join("parity_fixture.bin");
    if !st_path.exists() || !fix_path.exists() {
        eprintln!(
            "SKIPPED dflash2_full_forward_and_selector_gpu_parity: {} or {} not found",
            st_path.display(),
            fix_path.display()
        );
        return;
    }

    // 1. Parse safetensors and upload weights:
    //    - 36 2D projections -> Bf16LinearPlaceholder (VRAM)
    //    - 43 convs/norms/selector_proj -> bf16_small (VRAM)
    //    - 2 selector codebooks -> MappedPinnedBuf (Pinned Host RAM, 0 MiB VRAM!)
    let mut st_file = File::open(&st_path).unwrap();
    let mut hlen_b = [0u8; 8];
    st_file.read_exact(&mut hlen_b).unwrap();
    let hlen = u64::from_le_bytes(hlen_b) as usize;
    let mut hjson = vec![0u8; hlen];
    st_file.read_exact(&mut hjson).unwrap();
    let mut data = Vec::new();
    st_file.read_to_end(&mut data).unwrap();

    let header: serde_json::Value = serde_json::from_slice(&hjson).unwrap();
    let obj = header.as_object().unwrap();

    let mut proj_map = HashMap::new();
    let mut small_map = HashMap::new();
    let mut pred_cb_opt = None;
    let mut succ_cb_opt = None;

    for (name, v) in obj {
        if name == "__metadata__" {
            continue;
        }
        let offs = v["data_offsets"].as_array().unwrap();
        let s = offs[0].as_u64().unwrap() as usize;
        let e = offs[1].as_u64().unwrap() as usize;
        let raw = &data[s..e];

        if name == "candidate_selector.predecessor_codebook" {
            let mut buf = alloc_pinned_mapped_bytes(raw.len()).unwrap();
            buf.as_mut_slice().copy_from_slice(raw);
            pred_cb_opt = Some(buf);
        } else if name == "candidate_selector.successor_codebook" {
            let mut buf = alloc_pinned_mapped_bytes(raw.len()).unwrap();
            buf.as_mut_slice().copy_from_slice(raw);
            succ_cb_opt = Some(buf);
        } else if name == "fc.weight"
            || name.ends_with(".q_proj.weight")
            || name.ends_with(".k_proj.weight")
            || name.ends_with(".v_proj.weight")
            || name.ends_with(".o_proj.weight")
            || name.ends_with(".gate_proj.weight")
            || name.ends_with(".up_proj.weight")
            || name.ends_with(".down_proj.weight")
        {
            proj_map.insert(name.clone(), upload_bytes(raw).unwrap());
        } else {
            small_map.insert(name.clone(), upload_bytes(raw).unwrap());
        }
    }
    assert_eq!(proj_map.len(), 36);
    assert_eq!(small_map.len(), 43);
    let pred_cb = pred_cb_opt.expect("predecessor_codebook");
    let succ_cb = succ_cb_opt.expect("successor_codebook");
    let proj = Bf16LinearPlaceholder::new(proj_map);

    let params = DFlash2Params::qwen4_35b_a3b();
    let mut kv_ring = DraftKvRing::alloc(
        params.num_layers,
        params.sliding_window,
        params.num_kv_heads,
        params.head_dim,
    )
    .unwrap();
    assert_eq!(kv_ring.vram_bytes(), 10 * 1024 * 1024);

    let mut ws = DFlash2Workspace::alloc(
        16,
        8,
        params.hidden_size,
        params.intermediate_size,
        params.num_q_heads,
        params.num_kv_heads,
        params.head_dim,
        params.conv_kernel_size,
        params.conv_group_size,
    )
    .unwrap();
    let stream = create_stream().unwrap();

    // 2. Load 2-step PyTorch reference fixture and verify every step.
    let mut f = File::open(&fix_path).unwrap();
    let mut magic = [0u8; 4];
    f.read_exact(&mut magic).unwrap();
    assert_eq!(&magic, b"DF2P");
    let ver = read_u32(&mut f);
    assert_eq!(ver, 1);
    let num_steps = read_u32(&mut f) as usize;
    assert_eq!(num_steps, 2);

    let mut final_dev = alloc_bytes(8 * params.hidden_size * 4).unwrap();
    let mut h_proj_dev = alloc_bytes(7 * 256 * 4).unwrap();
    let mut sel_dev = alloc_bytes(7 * 4).unwrap();
    let mut scores_dev = alloc_bytes(7 * 16 * 4).unwrap();

    for step in 0..num_steps {
        let ctx_len = read_u32(&mut f) as usize;
        let start_pos = read_u32(&mut f) as usize;
        let q_len = read_u32(&mut f) as usize;
        let anchor_id = read_u32(&mut f) as i32;

        let target_hidden = read_f32_blob(&mut f);
        let noise_emb = read_f32_blob(&mut f);
        let ref_ctx_feat = read_f32_blob(&mut f);
        let _ref_l0_conv_pre = read_f32_blob(&mut f);
        let _ref_l0_out = read_f32_blob(&mut f);
        let ref_final_hidden = read_f32_blob(&mut f);
        let cand_ids = read_i32_blob(&mut f);
        let unary = read_f32_blob(&mut f);
        let ref_scores = read_f32_blob(&mut f);
        let ref_selected = read_i32_blob(&mut f);

        let th_dev = upload_f32(&target_hidden).unwrap();
        let ne_dev = upload_f32(&noise_emb).unwrap();

        let t0 = Instant::now();
        dflash2_forward_block_dev(
            &params,
            &th_dev,
            &ne_dev,
            ctx_len,
            q_len,
            start_pos,
            &proj,
            &small_map,
            &mut kv_ring,
            &mut ws,
            &mut final_dev,
            &stream,
        )
        .unwrap();

        // Selector: slice final_dev[1..q_len] (7 rows) -> hidden_projection -> greedy path walk
        let m = q_len - 1;
        let mut final_host = vec![0.0f32; q_len * params.hidden_size];
        stream_sync(&stream).unwrap();
        let fwd_ms = t0.elapsed().as_secs_f64() * 1000.0;

        download_f32(&final_dev, &mut final_host).unwrap();
        let mut ctx_feat_host = vec![0.0f32; ws.max_ctx_len * params.hidden_size];
        download_f32(&ws.ctx_feat, &mut ctx_feat_host).unwrap();

        let ctx_cos = cosine_sim(
            &ctx_feat_host[..ctx_len * params.hidden_size],
            &ref_ctx_feat,
        );
        let final_cos = cosine_sim(&final_host, &ref_final_hidden);
        let final_rel_l2 = rel_l2_err(&final_host, &ref_final_hidden);
        let final_max_diff = max_abs_diff(&final_host, &ref_final_hidden);

        // Run selector on GPU reading codebooks from pinned host RAM
        let mask_hidden_dev = upload_f32(&final_host[params.hidden_size..]).unwrap();
        let cand_bytes: Vec<u8> = cand_ids.iter().flat_map(|x| x.to_le_bytes()).collect();
        let cand_dev = upload_bytes(&cand_bytes).unwrap();
        let unary_dev = upload_f32(&unary).unwrap();

        let ts0 = Instant::now();
        linear_bf16_w_dev_async(
            &mask_hidden_dev,
            small_map
                .get("candidate_selector.hidden_projection.weight")
                .unwrap(),
            &mut h_proj_dev,
            m,
            256,
            params.hidden_size,
            &stream,
        )
        .unwrap();
        dflash2_selector_greedy_dev(
            &h_proj_dev,
            &cand_dev,
            &unary_dev,
            &pred_cb,
            &succ_cb,
            &mut sel_dev,
            Some(&mut scores_dev),
            m,
            16,
            256,
            anchor_id,
            &stream,
        )
        .unwrap();
        stream_sync(&stream).unwrap();
        let sel_ms = ts0.elapsed().as_secs_f64() * 1000.0;

        let mut got_scores = vec![0.0f32; m * 16];
        download_f32(&scores_dev, &mut got_scores).unwrap();
        let mut got_sel_raw = vec![0u8; m * 4];
        download_bytes(&sel_dev, &mut got_sel_raw).unwrap();
        let got_sel: Vec<i32> = got_sel_raw
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
            .collect();

        let score_max_diff = max_abs_diff(&got_scores, &ref_scores);
        println!(
            "Step {step} (ctx={ctx_len}, start={start_pos}): ctx_cos={ctx_cos:.6} final_cos={final_cos:.6} rel_l2={final_rel_l2:.5} max_diff={final_max_diff:.5} score_max_diff={score_max_diff:.5} fwd={fwd_ms:.3}ms sel={sel_ms:.3}ms"
        );
        println!("  ref_selected: {ref_selected:?}");
        println!("  got_selected: {got_sel:?}");

        assert!(ctx_cos > 0.99999, "ctx_feat cosine too low: {ctx_cos}");
        assert!(
            final_cos > 0.9999,
            "final_hidden cosine too low: {final_cos}"
        );
        assert!(
            final_rel_l2 < 0.01,
            "final_hidden rel_l2 too large: {final_rel_l2}"
        );
        assert!(
            score_max_diff < 0.1,
            "selector score max_diff too large: {score_max_diff}"
        );
        assert_eq!(
            got_sel, ref_selected,
            "selected draft path mismatch on step {step}"
        );
    }
}
