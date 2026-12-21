//! Unit and parity tests for sm_120a NVFP4 grouped MoE kernels and MoeWorkspace (Tasks 2-6).

use std::path::Path;

use phonon_codecs::{GROUP, tile_scales};
use phonon_engine::{
    dense::silu_and_mul_cpu,
    experts::{
        ActQuant, f32_to_e2m1, f32_to_e4m3, quantize_activation, w4a4_expert_cpu, w4a4_expert_gpu,
    },
    loader::{EngineWeights, PlacementOpts},
    moe::{ExpertProjView, eval_w4a4_expert},
    moe_gpu::{ExpertSlotLayout, MoeWorkspace, build_expert_buckets, build_tile_work},
};
use phonon_kernels::{
    Nvfp4GroupDesc, alloc_bytes, create_stream, download_f32, has_cuda, moe_weighted_reduce_dev,
    nvfp4_grouped_gemm_dev, nvfp4_mma_tile_test_host, nvfp4_quant_grouped_act_dev,
    nvfp4_silu_mul_quant_dev, stream_sync, upload_bytes, upload_f32,
};

fn rel_l2(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = (x - y) as f64;
        num += d * d;
        den += (y as f64) * (y as f64);
    }
    if den == 0.0 {
        num.sqrt() as f32
    } else {
        (num / den).sqrt() as f32
    }
}

fn lcg(state: &mut u64) -> f32 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let bits = ((*state >> 40) as u32) as f32 / ((1u32 << 24) as f32);
    bits * 2.0 - 1.0
}

// ---------- CPU-ONLY TESTS (always safe even when another server is using the GPU) ----------

#[test]
fn bucketing_groups_experts_and_preserves_slots() {
    // 3 tokens, top_k = 2
    let routed = vec![10u32, 3, 3, 10, 7, 3];
    let g = build_expert_buckets(&routed, 3, 2);
    assert_eq!(g.buckets.len(), 3);
    // Sorted by expert_id: 3 (m=3), 7 (m=1), 10 (m=2)
    assert_eq!(
        (
            g.buckets[0].expert_id,
            g.buckets[0].x_offset,
            g.buckets[0].m_e
        ),
        (3, 0, 3)
    );
    assert_eq!(
        (
            g.buckets[1].expert_id,
            g.buckets[1].x_offset,
            g.buckets[1].m_e
        ),
        (7, 3, 1)
    );
    assert_eq!(
        (
            g.buckets[2].expert_id,
            g.buckets[2].x_offset,
            g.buckets[2].m_e
        ),
        (10, 4, 2)
    );
    // Reverse map must point every (tok, slot) back to its own token
    for tok in 0..3 {
        for slot in 0..2 {
            let pair = g.tok_pair_slots[tok * 2 + slot] as usize;
            assert_eq!(g.pair_tok_idx[pair], tok as u32);
        }
    }
}

#[test]
fn tile_work_covers_all_n_and_m_tiles() {
    let routed = vec![0u32; 10]; // 10 tokens all routed to expert 0 (top_k=1) -> m_e = 10 -> 2 m_tiles
    let g = build_expert_buckets(&routed, 10, 1);
    let tiles = build_tile_work(&g.buckets, 512);
    // 512 / 64 = 8 n_tiles, ceil(10 / 8) = 2 m_tiles -> 16 tiles
    assert_eq!(tiles.len(), 16);
    assert_eq!(
        ExpertSlotLayout::for_dims(2048, 512).stride_bytes,
        1_769_472
    );
}

#[test]
fn real_pack_weight_scales_are_non_negative() {
    let pack_path = Path::new("../models/packs/qwen4-35b-a3b-nvfp4.phonon");
    if !pack_path.is_file() {
        return;
    }
    let weights = EngineWeights::open(
        pack_path,
        &PlacementOpts {
            mlock_host: false,
            ..Default::default()
        },
    )
    .expect("open real pack");
    for &layer in &[0usize, 1, 19, 39] {
        for &eid in &[0usize, 7, 128, 255] {
            let erec = weights.expert_record(layer, eid).expect("expert record");
            for proj in [&erec.gate, &erec.up, &erec.down] {
                let (_, scales) = weights.expert_slices(proj).expect("expert slices");
                let neg_count = scales.iter().filter(|&&b| (b & 0x80) != 0).count();
                assert_eq!(
                    neg_count, 0,
                    "layer {layer} expert {eid} has negative E4M3 scale bytes (breaks .ue4m3)"
                );
            }
        }
    }
}

// ---------- GPU PARITY TESTS (require RTX 5080, GPU idle) ----------

#[test]
fn mma_single_tile_matches_cpu_oracle() {
    if !has_cuda() {
        return;
    }
    let mut rng = 0x1234_5678_9abc_def0u64;
    let n = 16usize;
    let m = 8usize;
    let k16 = 4usize;

    let mut w_codes = vec![0u8; n * k16 * 8];
    let mut w_scales = vec![0u8; n * k16];
    for r in 0..n {
        for g in 0..k16 {
            w_scales[r * k16 + g] = f32_to_e4m3(0.25 + (lcg(&mut rng).abs()) * 3.0);
            for b in 0..8 {
                let n0 = f32_to_e2m1(lcg(&mut rng) * 6.0);
                let n1 = f32_to_e2m1(lcg(&mut rng) * 6.0);
                w_codes[r * k16 * 8 + g * 8 + b] = (n0 & 0xF) | ((n1 & 0xF) << 4);
            }
        }
    }

    let mut x_codes = vec![0u8; m * k16 * 8];
    let mut x_scales = vec![0u8; m * k16];
    for r in 0..m {
        for g in 0..k16 {
            x_scales[r * k16 + g] = f32_to_e4m3(0.25 + (lcg(&mut rng).abs()) * 3.0);
            for b in 0..8 {
                let n0 = f32_to_e2m1(lcg(&mut rng) * 6.0);
                let n1 = f32_to_e2m1(lcg(&mut rng) * 6.0);
                x_codes[r * k16 * 8 + g * 8 + b] = (n0 & 0xF) | ((n1 & 0xF) << 4);
            }
        }
    }

    let alpha = 0.375f32;
    let mut gpu_out = vec![0.0f32; m * n];
    nvfp4_mma_tile_test_host(
        &w_codes,
        &w_scales,
        &x_codes,
        &x_scales,
        &mut gpu_out,
        alpha,
    )
    .expect("nvfp4_mma_tile_test_host");

    let w_scales_tiled = tile_scales(&w_scales, n, k16);
    let mut cpu_out = vec![0.0f32; m * n];
    for tok in 0..m {
        let q = ActQuant {
            codes: x_codes[tok * k16 * 8..(tok + 1) * k16 * 8].to_vec(),
            scales: x_scales[tok * k16..(tok + 1) * k16].to_vec(),
            k16,
            input_scale: 1.0,
        };
        let row = w4a4_expert_cpu(&q, &w_codes, &w_scales_tiled, n, k16, alpha);
        cpu_out[tok * n..(tok + 1) * n].copy_from_slice(&row);
    }

    let err = rel_l2(&gpu_out, &cpu_out);
    assert!(err <= 1e-5, "single-tile MMA rel_l2 = {err} > 1e-5");
}

#[test]
fn grouped_gemm_decode_m1_and_prefill_variable_m() {
    if !has_cuda() {
        return;
    }
    let mut rng = 0xfeed_face_cafe_babeu64;
    for &(n, k) in &[(512usize, 2048usize), (2048usize, 512usize)] {
        let k16 = k / GROUP;
        let out_cols = k16.div_ceil(4) * 4;
        let m_per_expert = [1usize, 2, 5, 8, 13];
        let total_pairs: usize = m_per_expert.iter().sum();

        let mut act_codes_all = Vec::with_capacity(total_pairs * k16 * 8);
        let mut act_scales_all = Vec::with_capacity(total_pairs * k16);
        let mut qs = Vec::with_capacity(total_pairs);
        for _ in 0..total_pairs {
            let x: Vec<f32> = (0..k).map(|_| lcg(&mut rng) * 2.0).collect();
            let q = quantize_activation(&x, 0.25);
            act_codes_all.extend_from_slice(&q.codes);
            act_scales_all.extend_from_slice(&q.scales);
            qs.push(q);
        }

        let mut w_code_bufs = Vec::new();
        let mut w_scale_bufs = Vec::new();
        let mut descs = Vec::new();
        let mut buckets = Vec::new();
        let mut cpu_out = vec![0.0f32; total_pairs * n];

        let mut offset = 0usize;
        for (ei, &me) in m_per_expert.iter().enumerate() {
            let mut wc = vec![0u8; n * k16 * 8];
            let mut ws = vec![0u8; n * k16];
            for b in &mut wc {
                *b = (f32_to_e2m1(lcg(&mut rng) * 6.0) & 0xF)
                    | ((f32_to_e2m1(lcg(&mut rng) * 6.0) & 0xF) << 4);
            }
            for s in &mut ws {
                *s = f32_to_e4m3(0.2 + lcg(&mut rng).abs() * 2.0);
            }
            let ws_tiled = tile_scales(&ws, n, k16);
            let scale2 = 0.05 * (ei as f32 + 1.0);
            for p in 0..me {
                let row = w4a4_expert_cpu(&qs[offset + p], &wc, &ws_tiled, n, k16, scale2);
                cpu_out[(offset + p) * n..(offset + p + 1) * n].copy_from_slice(&row);
                if ei == 0 && p == 0 {
                    let v020 = w4a4_expert_gpu(&qs[0], &wc, &ws_tiled, n, k16, scale2).unwrap();
                    assert!(rel_l2(&v020, &row) <= 1e-5);
                }
            }
            let d_wc = upload_bytes(&wc).unwrap();
            let d_ws = upload_bytes(&ws_tiled).unwrap();
            descs.push(Nvfp4GroupDesc {
                w_codes: d_wc.as_ptr() as *const u8,
                w_scales: d_ws.as_ptr() as *const u8,
                x_offset: offset as u32,
                m_e: me as u32,
                alpha: 0.25 * scale2,
                _pad: 0,
            });
            buckets.push(phonon_engine::moe_gpu::ExpertBucket {
                expert_id: ei as u32,
                x_offset: offset as u32,
                m_e: me as u32,
            });
            w_code_bufs.push(d_wc);
            w_scale_bufs.push(d_ws);
            offset += me;
        }

        let tiles = build_tile_work(&buckets, n);
        let d_ac = upload_bytes(&act_codes_all).unwrap();
        let d_as = upload_bytes(&act_scales_all).unwrap();
        let d_descs = upload_bytes(unsafe {
            std::slice::from_raw_parts(
                descs.as_ptr() as *const u8,
                std::mem::size_of_val(descs.as_slice()),
            )
        })
        .unwrap();
        let d_tiles = upload_bytes(unsafe {
            std::slice::from_raw_parts(
                tiles.as_ptr() as *const u8,
                std::mem::size_of_val(tiles.as_slice()),
            )
        })
        .unwrap();
        let mut d_out = alloc_bytes(total_pairs * n * 4).unwrap();
        let stream = create_stream().unwrap();

        nvfp4_grouped_gemm_dev(
            &d_ac,
            &d_as,
            &d_descs,
            &d_tiles,
            tiles.len(),
            &mut d_out,
            n,
            k16,
            out_cols,
            &stream,
        )
        .unwrap();
        stream_sync(&stream).unwrap();

        let mut gpu_out = vec![0.0f32; total_pairs * n];
        download_f32(&d_out, &mut gpu_out).unwrap();
        let err = rel_l2(&gpu_out, &cpu_out);
        assert!(err <= 1e-5, "grouped_gemm ({n}x{k}) rel_l2 = {err} > 1e-5");
        drop(w_code_bufs);
        drop(w_scale_bufs);
    }
}

#[test]
fn gpu_quant_silu_and_reduce_match_cpu() {
    if !has_cuda() {
        return;
    }
    let mut rng = 0xabcd_ef01_2345_6789u64;
    let hidden = 2048usize;
    let inter = 512usize;
    let k16_in = hidden / 16;
    let k16_mid = inter / 16;
    let t = 3usize;
    let top_k = 8usize;
    let num_pairs = t * top_k;

    let x_tok: Vec<f32> = (0..t * hidden).map(|_| lcg(&mut rng) * 3.0).collect();
    let pair_tok_idx: Vec<u32> = (0..num_pairs).map(|p| (p / top_k) as u32).collect();
    let pair_scales: Vec<f32> = (0..num_pairs).map(|p| 0.1 + 0.02 * (p as f32)).collect();

    let d_x = upload_f32(&x_tok).unwrap();
    let d_idx = upload_bytes(unsafe {
        std::slice::from_raw_parts(pair_tok_idx.as_ptr() as *const u8, num_pairs * 4)
    })
    .unwrap();
    let d_sc = upload_f32(&pair_scales).unwrap();
    let mut d_ac = alloc_bytes(num_pairs * k16_in * 8).unwrap();
    let mut d_as = alloc_bytes(num_pairs * k16_in).unwrap();
    let stream = create_stream().unwrap();

    nvfp4_quant_grouped_act_dev(
        &d_x, &d_idx, &d_sc, &mut d_ac, &mut d_as, num_pairs, k16_in, &stream,
    )
    .unwrap();
    stream_sync(&stream).unwrap();

    let mut gpu_ac = vec![0u8; num_pairs * k16_in * 8];
    let mut gpu_as = vec![0u8; num_pairs * k16_in];
    phonon_kernels::download_bytes(&d_ac, &mut gpu_ac).unwrap();
    phonon_kernels::download_bytes(&d_as, &mut gpu_as).unwrap();

    let mut code_matches = 0usize;
    let mut total_codes = 0usize;
    for p in 0..num_pairs {
        let tok = pair_tok_idx[p] as usize;
        let q = quantize_activation(&x_tok[tok * hidden..(tok + 1) * hidden], pair_scales[p]);
        assert_eq!(
            &gpu_as[p * k16_in..(p + 1) * k16_in],
            q.scales.as_slice(),
            "scale mismatch at pair {p}"
        );
        for (&a, &b) in gpu_ac[p * k16_in * 8..(p + 1) * k16_in * 8]
            .iter()
            .zip(q.codes.iter())
        {
            if a == b {
                code_matches += 1;
            }
            total_codes += 1;
        }
    }
    let ratio = code_matches as f64 / total_codes as f64;
    assert!(ratio >= 0.9999, "code byte match ratio {ratio} < 0.9999");

    // Fused silu_mul_quant check
    let gate: Vec<f32> = (0..num_pairs * inter)
        .map(|_| lcg(&mut rng) * 2.0)
        .collect();
    let up: Vec<f32> = (0..num_pairs * inter)
        .map(|_| lcg(&mut rng) * 2.0)
        .collect();
    let d_g = upload_f32(&gate).unwrap();
    let d_u = upload_f32(&up).unwrap();
    let mut d_mc = alloc_bytes(num_pairs * k16_mid * 8).unwrap();
    let mut d_ms = alloc_bytes(num_pairs * k16_mid).unwrap();
    nvfp4_silu_mul_quant_dev(
        &d_g, &d_u, &d_sc, &mut d_mc, &mut d_ms, num_pairs, k16_mid, &stream,
    )
    .unwrap();
    stream_sync(&stream).unwrap();
    let mut gpu_ms = vec![0u8; num_pairs * k16_mid];
    phonon_kernels::download_bytes(&d_ms, &mut gpu_ms).unwrap();
    for p in 0..num_pairs {
        let mid = silu_and_mul_cpu(
            &gate[p * inter..(p + 1) * inter],
            &up[p * inter..(p + 1) * inter],
        );
        let q = quantize_activation(&mid, pair_scales[p]);
        assert_eq!(&gpu_ms[p * k16_mid..(p + 1) * k16_mid], q.scales.as_slice());
    }

    // Deterministic weighted reduce check
    let down_out: Vec<f32> = (0..num_pairs * hidden).map(|_| lcg(&mut rng)).collect();
    let tok_slots: Vec<u32> = (0..num_pairs as u32).collect();
    let tok_w: Vec<f32> = (0..num_pairs).map(|i| 0.05 + 0.01 * (i as f32)).collect();
    let d_down = upload_f32(&down_out).unwrap();
    let d_slots = upload_bytes(unsafe {
        std::slice::from_raw_parts(tok_slots.as_ptr() as *const u8, num_pairs * 4)
    })
    .unwrap();
    let d_tw = upload_f32(&tok_w).unwrap();
    let mut d_mlp = alloc_bytes(t * hidden * 4).unwrap();
    moe_weighted_reduce_dev(
        &d_down, &d_slots, &d_tw, &mut d_mlp, t, top_k, hidden, &stream,
    )
    .unwrap();
    stream_sync(&stream).unwrap();
    let mut gpu_mlp = vec![0.0f32; t * hidden];
    download_f32(&d_mlp, &mut gpu_mlp).unwrap();

    let mut cpu_mlp = vec![0.0f32; t * hidden];
    for tok in 0..t {
        for s in 0..top_k {
            let p = tok_slots[tok * top_k + s] as usize;
            let w = tok_w[tok * top_k + s];
            for h in 0..hidden {
                cpu_mlp[tok * hidden + h] += w * down_out[p * hidden + h];
            }
        }
    }
    assert!(rel_l2(&gpu_mlp, &cpu_mlp) <= 1e-6);
}

#[test]
fn moe_layer_grouped_matches_v020_real_pack() {
    if !has_cuda() {
        return;
    }
    let pack_path = Path::new("../models/packs/qwen4-35b-a3b-nvfp4.phonon");
    if !pack_path.is_file() {
        return;
    }
    let weights = EngineWeights::open(
        pack_path,
        &PlacementOpts {
            mlock_host: false,
            ..Default::default()
        },
    )
    .expect("open real pack");

    let mut ws = MoeWorkspace::new(2048, 512, 8, 64, 8).expect("MoeWorkspace::new");
    let mut rng = 0x5555_aaaa_1111_2222u64;

    for &t in &[1usize, 11usize] {
        let mlp_in: Vec<f32> = (0..t * 2048).map(|_| lcg(&mut rng) * 0.5).collect();
        let mut routed_ids = Vec::with_capacity(t * 8);
        let mut routed_w = Vec::with_capacity(t * 8);
        for tok in 0..t {
            for s in 0..8 {
                routed_ids.push(((tok * 3 + s * 17) % 256) as u32);
                routed_w.push(0.125f32);
            }
        }

        let gpu_out = ws
            .forward_layer(&weights, 0, &mlp_in, &routed_ids, &routed_w, t)
            .expect("forward_layer");

        let mut ref_out = vec![0.0f32; t * 2048];
        for tok in 0..t {
            let x_tok = &mlp_in[tok * 2048..(tok + 1) * 2048];
            for s in 0..8 {
                let eid = routed_ids[tok * 8 + s] as usize;
                let ew = routed_w[tok * 8 + s];
                let erec = weights.expert_record(0, eid).unwrap();
                let (gc, gs) = weights.expert_slices(&erec.gate).unwrap();
                let (uc, us) = weights.expert_slices(&erec.up).unwrap();
                let (dc, ds) = weights.expert_slices(&erec.down).unwrap();
                let e_out = eval_w4a4_expert(
                    x_tok,
                    &ExpertProjView {
                        codes: gc,
                        scales_tiled: gs,
                        scale2: erec.gate.scale2,
                        input_scale: erec.gate.input_scale,
                    },
                    &ExpertProjView {
                        codes: uc,
                        scales_tiled: us,
                        scale2: erec.up.scale2,
                        input_scale: erec.up.input_scale,
                    },
                    &ExpertProjView {
                        codes: dc,
                        scales_tiled: ds,
                        scale2: erec.down.scale2,
                        input_scale: erec.down.input_scale,
                    },
                    2048,
                    512,
                )
                .unwrap();
                for h in 0..2048 {
                    ref_out[tok * 2048 + h] += ew * e_out[h];
                }
            }
        }

        let err = rel_l2(&gpu_out, &ref_out);
        assert!(err <= 1e-4, "moe_layer T={t} rel_l2 = {err} > 1e-4");
    }
}
