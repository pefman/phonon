use phonon_codecs::tile_scales;
use phonon_engine::dense::{gemm_f32_cpu, sigmoid};
use phonon_engine::experts::{quantize_activation, w4a4_expert_cpu};
use phonon_engine::moe::{
    ExpertProjView, add_shared_expert_f32, eval_w4a4_expert, router_logits_cpu, topk_softmax,
};

#[test]
fn router_top8_hand_computed() {
    // 12 logits with an exact tie at indices 2 and 5 (both 3.0).
    let logits = [
        -1.0, 0.5, 3.0, 2.0, 1.5, 3.0, -2.0, 4.0, 0.0, 1.0, 2.5, -0.5,
    ];
    let (ids, weights) = topk_softmax(&logits, 8, true);
    assert_eq!(ids.len(), 8);
    // Descending values: 4.0(7), 3.0(2), 3.0(5), 2.5(10), 2.0(3), 1.5(4), 1.0(9), 0.5(1)
    assert_eq!(ids, vec![7, 2, 5, 10, 3, 4, 9, 1]);
    let wsum: f32 = weights.iter().sum();
    assert!((wsum - 1.0).abs() < 1e-6, "renormalized sum = {wsum}");
    assert!(
        (weights[1] - weights[2]).abs() < 1e-6,
        "tied logits must have equal weights"
    );
    assert!(weights[0] > weights[1]);
}

#[test]
fn moe_blend_matches_oracle() {
    // Tiny MoE: hidden = 16, inter = 16, 2 experts, top_k = 2.
    let hidden = 16usize;
    let inter = 16usize;
    let x: Vec<f32> = (0..hidden).map(|i| ((i as f32) - 7.5) * 0.1).collect();

    let gate_router_w: Vec<f32> = (0..2 * hidden)
        .map(|i| ((i % 5) as f32 - 2.0) * 0.1)
        .collect();
    let rlogits = router_logits_cpu(&x, &gate_router_w, 1, 2, hidden);
    assert_eq!(rlogits.len(), 2);
    let (ids, weights) = topk_softmax(&rlogits, 2, true);

    let codes = vec![0x22u8; inter * (hidden / 2)];
    let scales = tile_scales(&vec![0x38u8; inter * (hidden / 16)], inter, hidden / 16);
    let pv = ExpertProjView {
        codes: &codes,
        scales_tiled: &scales,
        scale2: 0.25,
        input_scale: 0.05,
    };

    let e_out = eval_w4a4_expert(&x, &pv, &pv, &pv, hidden, inter).unwrap();
    // Oracle check:
    let qg = quantize_activation(&x, pv.input_scale);
    let g = w4a4_expert_cpu(&qg, pv.codes, pv.scales_tiled, inter, 1, pv.scale2);
    let mid: Vec<f32> = g.iter().map(|&v| v * sigmoid(v) * v).collect();
    let qd = quantize_activation(&mid, pv.input_scale);
    let oracle_e = w4a4_expert_cpu(&qd, pv.codes, pv.scales_tiled, hidden, 1, pv.scale2);
    for i in 0..hidden {
        assert!((e_out[i] - oracle_e[i]).abs() < 1e-4);
    }

    // Blend 2 identical experts (weights sum to 1.0) + shared expert (zero weights -> adds 0).
    let mut blended = vec![0.0f32; hidden];
    for (&_eid, &w) in ids.iter().zip(weights.iter()) {
        for i in 0..hidden {
            blended[i] += w * e_out[i];
        }
    }
    let zero_w = vec![0.0f32; inter * hidden];
    let zero_sg = vec![0.0f32; hidden];
    add_shared_expert_f32(
        &x,
        &zero_w,
        &zero_w,
        &zero_w,
        &zero_sg,
        1,
        hidden,
        inter,
        &mut blended,
    );
    let _ = gemm_f32_cpu(&x, &zero_sg, 1, 1, hidden);
    for i in 0..hidden {
        assert!((blended[i] - oracle_e[i]).abs() < 1e-4);
    }
}
