#!/usr/bin/env bash
# Offline unit tests for community benchmark schema, validator, table builder, and submit helpers (no GPU required).
set -euo pipefail
cd "$(dirname "$0")/.."

python3 - <<'PY'
import copy, json, sys, tempfile
from pathlib import Path

sys.path.insert(0, str(Path('scripts').resolve()))
import community_validate as cv
import community_table as ct
import community_submit as cs

schema = json.loads(Path('benchmarks/community/schema/v1.json').read_text(encoding='utf-8'))
known = json.loads(Path('benchmarks/community/known-packs.json').read_text(encoding='utf-8'))
tag_sha = cv.git_tag_commit('v2.0.0')
assert tag_sha and len(tag_sha) == 40, f'missing v2.0.0 tag: {tag_sha}'
pack_sha = known['releases']['2.0.0'][0]['file_sha256']

# 1. GPU slug generation
assert cv.gpu_slug('NVIDIA GeForce RTX 5090', 32607) == 'rtx-5090-32gb'
assert cv.gpu_slug('NVIDIA GeForce RTX 5080', 16303) == 'rtx-5080-16gb'
assert cv.gpu_slug('NVIDIA GeForce RTX 5070', 12288) == 'rtx-5070-12gb'
assert cs.gpu_slug('NVIDIA RTX PRO 6000', 98304) == 'rtx-pro-6000-96gb'

# 2. Build valid fixture
def make_wl(runs, warmups, med, ttft=100.0, itl50=9.0, itl99=11.0):
    return {
        'runs': runs, 'warmups': warmups, 'unit': 'tok/s',
        'median': med, 'mean': med, 'stddev': 0.5, 'cv_pct': 0.5,
        'min': med - 0.5, 'max': med + 0.5, 'samples': [med] * runs,
        'ttft_ms_p50': ttft, 'itl_ms_p50': itl50, 'itl_ms_p99': itl99,
    }

valid = {
    'schema': 'phonon-community-bench/1',
    'submission_id': 'a1b2c3d4',
    'date_utc': '2026-12-22',
    'phonon': {'version': '2.0.0', 'git_sha': tag_sha, 'build': 'release'},
    'pack': {'file_sha256': pack_sha, 'format_version': 2, 'name': 'qwen4-35b-a3b-nvfp4-v2'},
    'gpu': {'model': 'NVIDIA GeForce RTX 5080', 'vram_mib': 16303, 'driver': '590.48', 'cuda_runtime': '13.5', 'compute_cap': '12.0', 'pcie_gen': 5, 'pcie_width': 16, 'power_limit_w': 360.0},
    'cpu': {'model': 'Intel Core i7-14700K', 'cores': 20, 'threads': 28},
    'ram': {'total_gib': 64.0, 'type': 'DDR5', 'speed_mt_s': 6000, 'channels': 2, 'channels_source': 'user'},
    'os': {'family': 'linux', 'distro': 'Ubuntu 24.04', 'kernel': '6.8'},
    'profile': 'community-1',
    'flags': {'context': 16384, 'kv_cache': 'nvfp4', 'dflash': 'on', 'dflash_block': 4, 'max_running': 4, 'vram_budget': 'auto'},
    'results': {
        'pp512': make_wl(5, 2, 1650.0, 310.0, None, None),
        'tg128': make_wl(5, 2, 120.0, 120.0, 8.3, 10.1),
        'pp2048': make_wl(5, 1, 3300.0, 620.0, None, None),
        'pp8192': make_wl(3, 1, 3250.0, 2520.0, None, None),
        'tg128@d8192': make_wl(3, 1, 104.0, 2520.0, 9.5, 12.0),
        'chat-1k/256': make_wl(10, 1, 110.0, 390.0, 9.0, 11.5),
        'batch-c1': make_wl(5, 0, 88.0, 410.0, 9.5, 12.0),
        'batch-c2': make_wl(10, 0, 116.0, 650.0, 14.0, 19.0),
        'batch-c4': make_wl(20, 0, 134.0, 1100.0, 26.0, 35.0),
    },
    'system': {'load_to_first_token_s': 8.0, 'peak_vram_mib': 15100, 'vram_experts': 5285, 'total_experts': 10240, 'peak_host_ram_gib': 36.5},
    'correctness': {
        'q2_tasks': {'correct': 26, 'total': 30, 'pass': True},
        'dflash_identity': {'prompts': 3, 'identical': 3, 'pass': True},
        'reference_prefix': {'prompts': 6, 'matched': 6, 'min_prefix_tokens': 32, 'pass': True},
        'overall': 'pass',
    },
    'notes': 'stock clocks',
}

with tempfile.TemporaryDirectory() as td:
    td_p = Path(td)
    sub_dir = td_p / 'rtx-5080-16gb'
    sub_dir.mkdir()
    good_p = sub_dir / '2026-12-22-v2.0.0-a1b2c3d4.json'
    good_p.write_text(json.dumps(valid, indent=2), encoding='utf-8')
    res = cv.validate_submission_file(good_p, schema, known, check_git_tag=True)
    assert not res['errors'], res['errors']
    assert not res['warnings'], res['warnings']
    assert res['correctness_pass'] is True

    # 3. Unknown field rejected (strict allowlist)
    bad_extra = copy.deepcopy(valid)
    bad_extra['hostname'] = 'my-box'
    bad_p = sub_dir / '2026-12-22-v2.0.0-11111111.json'
    bad_p.write_text(json.dumps(bad_extra), encoding='utf-8')
    res_extra = cv.validate_submission_file(bad_p, schema, known, check_git_tag=True)
    assert res_extra['errors'], 'expected unknown field to fail schema'

    # 4. Privacy violation in notes rejected
    bad_priv = copy.deepcopy(valid)
    bad_priv['notes'] = 'run from /home/alice/phonon'
    bad_p.write_text(json.dumps(bad_priv), encoding='utf-8')
    res_priv = cv.validate_submission_file(bad_p, schema, known, check_git_tag=True)
    assert any('privacy violation' in e for e in res_priv['errors']), res_priv['errors']

    # 5. Sanity bound produces warning (needs-review), not hard error
    warn_sub = copy.deepcopy(valid)
    warn_sub['results']['tg128']['cv_pct'] = 12.5
    bad_p.write_text(json.dumps(warn_sub), encoding='utf-8')
    res_warn = cv.validate_submission_file(bad_p, schema, known, check_git_tag=True)
    assert not res_warn['errors'], res_warn['errors']
    assert any('cv_pct' in w for w in res_warn['warnings']), res_warn['warnings']

    # 6. PR file path guard
    assert not cv.validate_pr_file_list(['A\tbenchmarks/community/rtx-5080-16gb/2026-12-22-v2.0.0-a1b2c3d4.json'])
    assert cv.validate_pr_file_list(['M\tREADME.md'])
    assert cv.validate_pr_file_list(['A\tbenchmarks/community/README.md'])

    # 7. Table builder includes pass and excludes fail
    fail_sub = copy.deepcopy(valid)
    fail_sub['submission_id'] = 'deadbeef'
    fail_sub['correctness']['overall'] = 'fail'
    bad_p.unlink()
    (sub_dir / '2026-12-22-v2.0.0-deadbeef.json').write_text(json.dumps(fail_sub), encoding='utf-8')
    subs = ct.collect_submissions(td_p)
    assert len(subs) == 1
    md = ct.render_table(subs)
    assert 'NVIDIA GeForce RTX 5080 (`rtx-5080-16gb`)' in md
    assert '| 1 | 120.0 |' in md

    # 8. Configuration-aware reference check validation
    # 8a. Offloaded submission CANNOT skip reference_prefix because v2.0.0 has an 'offloaded' reference
    bad_skip = copy.deepcopy(valid)
    bad_skip['correctness']['reference_prefix'] = {
        'prompts': 6, 'matched': 0, 'min_prefix_tokens': 32,
        'config': 'offloaded', 'reference_config': None,
        'status': 'no_reference_for_config', 'pass': None,
    }
    p_skip = sub_dir / '2026-12-22-v2.0.0-22222222.json'
    p_skip.write_text(json.dumps(bad_skip), encoding='utf-8')
    res_skip = cv.validate_submission_file(p_skip, schema, known, check_git_tag=True)
    assert any('cannot be skipped' in e for e in res_skip['errors']), res_skip['errors']

    # 8b. All-VRAM submission (10240/10240) with no 'all-vram' reference in v2.0.0 passes when Q2 & DFlash pass
    sub_5090_dir = td_p / 'rtx-5090-32gb'
    sub_5090_dir.mkdir()
    all_vram = copy.deepcopy(valid)
    all_vram['gpu']['model'] = 'NVIDIA GeForce RTX 5090'
    all_vram['gpu']['vram_mib'] = 32607
    all_vram['system']['peak_vram_mib'] = 24318
    all_vram['system']['vram_experts'] = 10240
    all_vram['system']['total_experts'] = 10240
    all_vram['correctness']['reference_prefix'] = {
        'prompts': 6, 'matched': 2, 'min_prefix_tokens': 32,
        'config': 'all-vram', 'reference_config': 'offloaded',
        'status': 'config_mismatch', 'pass': None,
    }
    all_vram['correctness']['overall'] = 'pass'
    p_5090 = sub_5090_dir / '2026-12-22-v2.0.0-528553fe.json'
    p_5090.write_text(json.dumps(all_vram), encoding='utf-8')
    res_5090 = cv.validate_submission_file(p_5090, schema, known, check_git_tag=True)
    assert not res_5090['errors'], res_5090['errors']
    assert res_5090['correctness_pass'] is True

    # 8c. All-VRAM submission STILL fails overall if Q2 fails (cannot weaken into always-pass)
    bad_q2 = copy.deepcopy(all_vram)
    bad_q2['correctness']['q2_tasks'] = {'correct': 20, 'total': 30, 'pass': False}
    bad_q2['correctness']['overall'] = 'pass'
    p_5090.write_text(json.dumps(bad_q2), encoding='utf-8')
    res_q2 = cv.validate_submission_file(p_5090, schema, known, check_git_tag=True)
    assert any('overall' in e for e in res_q2['errors']), res_q2['errors']

    # 8d. Config mismatch between system.vram_experts and reference_prefix.config is rejected
    bad_cfg = copy.deepcopy(all_vram)
    bad_cfg['correctness']['reference_prefix']['config'] = 'offloaded'
    p_5090.write_text(json.dumps(bad_cfg), encoding='utf-8')
    res_cfg = cv.validate_submission_file(p_5090, schema, known, check_git_tag=True)
    assert any('derived expert residency' in e for e in res_cfg['errors']), res_cfg['errors']

    # 8e. capture_reference_outputs merges configurations without clobbering existing ones
    class FakeBench:
        GOLDEN_PROMPTS = [('prompt 0', 'p0', 64), ('prompt 1', 'p1', 64), ('prompt 2', 'p2', 64)]
        @staticmethod
        def stream_chat_request(port, prompt, max_tokens=128, seed=42):
            return {'text': f'out:{prompt}', 'chunks': ['tok'] * 32}

    ref_dir = td_p / 'ref'
    cs.capture_reference_outputs(FakeBench, 0, None, '9.9.9', 42, config_name='offloaded', ref_dir=ref_dir)
    cs.capture_reference_outputs(FakeBench, 0, None, '9.9.9', 42, config_name='all-vram', ref_dir=ref_dir)
    _, cfgs = cs.load_reference_configurations(ref_dir / 'v9.9.9.json')
    assert set(cfgs.keys()) == {'offloaded', 'all-vram'}, cfgs.keys()
    r_match = cs.run_reference_prefix_check(FakeBench, 0, None, '9.9.9', 42, config_name='all-vram', ref_dir=ref_dir)
    assert r_match['pass'] is True and r_match['status'] == 'pass' and r_match['config'] == 'all-vram'
    r_miss = cs.run_reference_prefix_check(FakeBench, 0, None, '9.9.8', 42, config_name='all-vram', ref_dir=ref_dir)
    assert r_miss['pass'] is None and r_miss['status'] == 'no_reference_for_config'

print('community benchmark offline tests: all passed')
PY