#!/usr/bin/env python3
"""Community benchmark submission runner (`scripts/bench.py --submit`)."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import platform
import re
import secrets
import socket
import statistics
import subprocess
import sys

import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hwinfo  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
COMMUNITY_DIR = REPO_ROOT / 'benchmarks' / 'community'
KNOWN_PACKS_PATH = COMMUNITY_DIR / 'known-packs.json'
TASKS_PATH = REPO_ROOT / 'tests' / 'quality' / 'tasks.json'

REFERENCE_EXTRA_PROMPTS: list[tuple[str, str]] = [
    ('bench_tg', 'Summarize the key architectural differences between a recurrent state-space layer and sliding-window attention in one concise technical paragraph.'),
    ('bench_json', 'Return ONLY valid JSON with key "cities" containing 3 objects, each with keys "name", "country", "population_m": Tokyo, Paris, Cairo.'),
    ('bench_rust', 'Write a Rust function `pub fn binary_search(xs: &[i32], target: i32) -> Option<usize>` without using the standard library binary_search method.'),
]


def gpu_slug(model: str, vram_mib: int) -> str:
    cleaned = re.sub(r'(?i)^nvidia\s+(?:geforce\s+)?', '', model.strip())
    slug = re.sub(r'[^a-z0-9]+', '-', cleaned.lower()).strip('-')
    vram_gb = max(1, round(vram_mib / 1024.0))
    return f'{slug}-{vram_gb}gb'


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def detect_ram_channels() -> tuple[int | None, str]:
    """Detect populated RAM channel count without sudo, else (None, 'unknown')."""
    # 1. Try /sys/firmware/dmi/entries/17-* if readable without root
    dmi_dir = Path('/sys/firmware/dmi/entries')
    if dmi_dir.is_dir():
        try:
            populated = 0
            readable = False
            for entry in sorted(dmi_dir.glob('17-*')):
                raw_p = entry / 'raw'
                if raw_p.is_file() and os.access(raw_p, os.R_OK):
                    readable = True
                    raw = raw_p.read_bytes()
                    if len(raw) >= 14:
                        size_field = int.from_bytes(raw[12:14], 'little')
                        if size_field not in (0, 0xFFFF):
                            populated += 1
            if readable and populated > 0:
                return (min(populated, 8), 'dmi')
        except Exception:
            pass
    # 2. Try dmidecode -t 17 only if already permitted (no sudo)
    try:
        out = subprocess.check_output(['dmidecode', '-t', '17'], text=True, stderr=subprocess.DEVNULL, timeout=5)
        locators: set[str] = set()
        cur_size = False
        cur_loc = ''
        for line in out.splitlines():
            s = line.strip()
            if s.startswith('Memory Device'):
                if cur_size and cur_loc:
                    locators.add(cur_loc)
                cur_size = False
                cur_loc = ''
            elif s.startswith('Size:') and 'No Module' not in s and 'Unknown' not in s:
                cur_size = True
            elif s.startswith('Bank Locator:') or s.startswith('Locator:'):
                m = re.search(r'(?i)channel\s*([A-H0-9])', s)
                if m:
                    cur_loc = m.group(1).upper()
        if cur_size and cur_loc:
            locators.add(cur_loc)
        if locators:
            return (len(locators), 'dmi')
    except Exception:
        pass
    return (None, 'unknown')


def collect_community_hardware(ram_channels_override: int | None = None) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Collect allowlisted (gpu, cpu, ram, os) metadata with zero private identifiers."""
    gpu: dict[str, Any] = {
        'model': 'unknown',
        'vram_mib': 0,
        'driver': None,
        'cuda_runtime': None,
        'compute_cap': None,
        'pcie_gen': None,
        'pcie_width': None,
        'power_limit_w': None,
    }
    try:
        out = subprocess.check_output(
            [
                'nvidia-smi',
                '--query-gpu=name,memory.total,driver_version,compute_cap,pcie.link.gen.max,pcie.link.width.max,power.limit',
                '--format=csv,noheader,nounits',
            ],
            text=True,
            timeout=5,
        ).strip().splitlines()[0]
        parts = [x.strip() for x in out.split(',')]
        if len(parts) >= 7:
            gpu['model'] = parts[0]
            gpu['vram_mib'] = int(float(parts[1]))
            gpu['driver'] = parts[2] or None
            gpu['compute_cap'] = parts[3] or None
            gpu['pcie_gen'] = int(parts[4]) if parts[4].isdigit() else None
            gpu['pcie_width'] = int(parts[5]) if parts[5].isdigit() else None
            try:
                gpu['power_limit_w'] = round(float(parts[6]), 1)
            except ValueError:
                gpu['power_limit_w'] = None
    except Exception:
        pass
    try:
        out = subprocess.check_output(['nvcc', '--version'], text=True, timeout=5)
        m = re.search(r'release\s+([\d.]+)', out)
        if m:
            gpu['cuda_runtime'] = m.group(1)
    except Exception:
        pass
    if gpu['cuda_runtime'] is None:
        try:
            out = subprocess.check_output(['nvidia-smi'], text=True, timeout=5)
            m = re.search(r'CUDA Version:\s*([\d.]+)', out)
            if m:
                gpu['cuda_runtime'] = m.group(1)
        except Exception:
            pass

    cpu: dict[str, Any] = {'model': None, 'cores': None, 'threads': os.cpu_count()}
    try:
        cpuinfo = Path('/proc/cpuinfo').read_text(encoding='utf-8')
        m = re.search(r'^model name\s*:\s*(.+)$', cpuinfo, re.M)
        if m:
            cpu['model'] = m.group(1).strip()
        core_pairs: set[tuple[str, str]] = set()
        phys_id = ''
        core_id = ''
        for line in cpuinfo.splitlines():
            if line.startswith('physical id'):
                phys_id = line.split(':', 1)[1].strip()
            elif line.startswith('core id'):
                core_id = line.split(':', 1)[1].strip()
            elif not line.strip():
                if core_id:
                    core_pairs.add((phys_id, core_id))
                phys_id = ''
                core_id = ''
        if core_pairs:
            cpu['cores'] = len(core_pairs)
    except Exception:
        pass

    ram_gib: float | None = None
    try:
        for line in Path('/proc/meminfo').read_text(encoding='utf-8').splitlines():
            if line.startswith('MemTotal:'):
                ram_gib = round(int(line.split()[1]) / (1024.0 * 1024.0), 1)
                break
    except Exception:
        pass
    if ram_channels_override is not None:
        channels, ch_src = ram_channels_override, 'user'
    else:
        channels, ch_src = detect_ram_channels()
    ram: dict[str, Any] = {
        'total_gib': ram_gib,
        'type': None,
        'speed_mt_s': None,
        'channels': channels,
        'channels_source': ch_src,
    }

    distro: str | None = None
    try:
        os_rel = Path('/etc/os-release').read_text(encoding='utf-8')
        m = re.search(r'^PRETTY_NAME="?([^"]+)"?$', os_rel, re.M)
        if m:
            distro = m.group(1).strip()
    except Exception:
        pass
    kern_m = re.match(r'^(\d+\.\d+)', platform.release())
    os_info: dict[str, Any] = {
        'family': platform.system().lower() or 'linux',
        'distro': distro,
        'kernel': kern_m.group(1) if kern_m else None,
    }
    return gpu, cpu, ram, os_info


def check_gpu_idle() -> tuple[list[str], list[str]]:
    """Return (blocking_apps, advisory_apps). Small browser gpu-process (<512 MiB) warns; anything else blocks."""
    blocking: list[str] = []
    advisory: list[str] = []
    try:
        out = subprocess.check_output(
            ['nvidia-smi', '--query-compute-apps=pid,process_name,used_memory', '--format=csv,noheader'],
            text=True,
            timeout=5,
        ).strip()
        for raw in out.splitlines():
            line = raw.strip()
            if not line:
                continue
            m = re.search(r'(\d+)\s*MiB', line)
            mib = int(m.group(1)) if m else 9999
            if '--type=gpu-process' in line and mib < 512:
                advisory.append(f'browser gpu-process ({mib} MiB)')
            else:
                blocking.append(line)
    except Exception:
        pass
    return blocking, advisory


def check_git_release_state(release_tag: str | None, dry_run: bool) -> tuple[str, str]:
    """Verify clean checkout & release tag; return (version, git_sha)."""
    porcelain = subprocess.check_output(['git', '-C', str(REPO_ROOT), 'status', '--porcelain'], text=True).strip()
    head_sha = subprocess.check_output(['git', '-C', str(REPO_ROOT), 'rev-parse', 'HEAD'], text=True).strip()
    if release_tag:
        if not re.match(r'^v[0-9]+\.[0-9]+\.[0-9]+$', release_tag):
            raise RuntimeError(f'--release-tag must look like vX.Y.Z (got {release_tag!r})')
        tag_sha = subprocess.check_output(['git', '-C', str(REPO_ROOT), 'rev-parse', f'{release_tag}^{{commit}}'], text=True).strip()
        if not dry_run:
            if porcelain:
                raise RuntimeError('git working tree is not clean; commit or stash changes before --submit')
            rust_diff = subprocess.check_output(
                ['git', '-C', str(REPO_ROOT), 'diff', '--name-only', f'{tag_sha}..HEAD', '--', 'Cargo.toml', 'Cargo.lock', 'phonon-*/'],
                text=True,
            ).strip()
            if rust_diff:
                raise RuntimeError(f'Rust engine differs from {release_tag}; check out the release tag to submit:\n{rust_diff}')
        return release_tag.lstrip('v'), tag_sha

    exact_tag = ''
    try:
        exact_tag = subprocess.check_output(
            ['git', '-C', str(REPO_ROOT), 'describe', '--tags', '--exact-match', 'HEAD'],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except subprocess.CalledProcessError:
        exact_tag = ''

    if dry_run:
        ver = exact_tag.lstrip('v') if re.match(r'^v[0-9]+\.[0-9]+\.[0-9]+$', exact_tag) else '2.0.0'
        return ver, head_sha

    if porcelain:
        raise RuntimeError('git working tree is not clean (`git status --porcelain` non-empty). Use --dry-run to preview.')
    if not re.match(r'^v[0-9]+\.[0-9]+\.[0-9]+$', exact_tag):
        raise RuntimeError('HEAD is not on a release tag (`vX.Y.Z`). Check out a release tag (e.g. `git checkout v2.0.0`) or use --dry-run.')
    return exact_tag.lstrip('v'), head_sha


def lookup_known_pack(version: str, pack_path: Path, dry_run: bool) -> dict[str, Any]:
    known = json.loads(KNOWN_PACKS_PATH.read_text(encoding='utf-8'))
    allowed = known.get('releases', {}).get(version, [])
    if dry_run and not pack_path.exists():
        if allowed:
            return dict(allowed[0])
        return {'name': pack_path.stem, 'format_version': 2, 'file_sha256': '0' * 64}
    sha = sha256_file(pack_path)
    for entry in allowed:
        if entry.get('file_sha256') == sha:
            return dict(entry)
    if dry_run:
        return {'name': pack_path.stem, 'format_version': 2, 'file_sha256': sha}
    raise RuntimeError(f'pack SHA-256 {sha} is not in benchmarks/community/known-packs.json for release {version}')


def _normalize_exact(s: str) -> str:
    return s.strip().strip('`"\'* .').strip().lower()


def _check_exact(output: str, expected: str) -> bool:
    exp = _normalize_exact(expected)
    if _normalize_exact(output) == exp:
        return True
    lines = [l.strip() for l in output.splitlines() if l.strip()]
    if lines and (_normalize_exact(lines[0]) == exp or _normalize_exact(lines[-1]) == exp):
        return True
    return False


def _check_python_assert(output: str, asserts: list[str]) -> bool:
    fence = '```'
    if fence in output:
        after = output.split(fence, 1)[1]
        body = after.split('\n', 1)[1] if '\n' in after else after
        code = body.split(fence, 1)[0].strip()
    else:
        code = output.strip()
    script = code + '\n\n' + '\n'.join(asserts) + '\n'
    try:
        r = subprocess.run(['python3', '-c', script], capture_output=True, timeout=10)
        return r.returncode == 0
    except Exception:
        return False


def run_q2_tasks(bench_mod: Any, port: int, seed: int) -> dict[str, Any]:
    data = json.loads(TASKS_PATH.read_text(encoding='utf-8'))
    tasks = data['tasks']
    correct = 0
    for task in tasks:
        res = bench_mod.stream_chat_request(port, task['prompt'], max_tokens=int(task['max_tokens']), seed=seed)
        text = res.get('text', '')
        if task['check'] == 'exact':
            ok = _check_exact(text, task['expected'])
        elif task['check'] == 'python_assert':
            ok = _check_python_assert(text, task['asserts'])
        else:
            ok = False
        if ok:
            correct += 1
    total = len(tasks)
    return {'correct': correct, 'total': total, 'pass': correct >= 24}


def build_reference_prompts(bench_mod: Any) -> list[tuple[str, str]]:
    prompts: list[tuple[str, str]] = []
    for name, text, _ in bench_mod.GOLDEN_PROMPTS:
        prompts.append((name, text))
    prompts.extend(REFERENCE_EXTRA_PROMPTS)
    return prompts


def _stop_server(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


def expert_residency_config(vram_experts: int | None, total_experts: int | None) -> str:
    """Classify run into 'all-vram' (no host offload) vs 'offloaded' (partial host RAM)."""
    if vram_experts is not None and total_experts is not None and total_experts > 0 and vram_experts >= total_experts:
        return 'all-vram'
    return 'offloaded'


def load_reference_configurations(ref_path: Path) -> tuple[int, dict[str, dict[str, Any]]]:
    """Load per-configuration reference outputs (supports schema v2 and legacy v1)."""
    ref = json.loads(ref_path.read_text(encoding='utf-8'))
    min_prefix = int(ref.get('min_prefix_tokens', 32))
    if ref.get('schema') == 'phonon-community-reference/2' and isinstance(ref.get('configurations'), dict):
        return min_prefix, dict(ref['configurations'])
    # Legacy v1 format stored a single flat prompt list captured on an offloaded 16 GB card.
    return min_prefix, {
        'offloaded': {
            'expert_residency': 'offloaded',
            'kv_cache': 'nvfp4',
            'dflash': 'on',
            'context': 16384,
            'prompts': ref.get('prompts', []),
        }
    }


def capture_reference_outputs(
    bench_mod: Any,
    port: int,
    local_tok: Any,
    version: str,
    seed: int,
    config_name: str = 'offloaded',
    ref_dir: Path | None = None,
) -> Path:
    prompts = build_reference_prompts(bench_mod)
    entries: list[dict[str, Any]] = []
    for name, text in prompts:
        res = bench_mod.stream_chat_request(port, text, max_tokens=128, seed=seed)
        out_text = res.get('text', '')
        chunks = res.get('chunks', [])
        entries.append({'name': name, 'prompt': text, 'chunks_128': chunks[:128], 'prefix_32': chunks[:32], 'text_prefix': out_text[:200]})
    out_path = (ref_dir or (COMMUNITY_DIR / 'reference')) / f'v{version}.json'
    out_path.parent.mkdir(parents=True, exist_ok=True)
    configs: dict[str, dict[str, Any]] = {}
    if out_path.exists():
        _, configs = load_reference_configurations(out_path)
    configs[config_name] = {
        'expert_residency': config_name,
        'kv_cache': 'nvfp4',
        'dflash': 'on',
        'context': 16384,
        'prompts': entries,
    }
    payload = {
        'schema': 'phonon-community-reference/2',
        'version': version,
        'seed': seed,
        'min_prefix_tokens': 32,
        'configurations': configs,
    }
    out_path.write_text(json.dumps(payload, indent=2) + '\n', encoding='utf-8')
    return out_path


def run_reference_prefix_check(
    bench_mod: Any,
    port: int,
    local_tok: Any,
    version: str,
    seed: int,
    config_name: str = 'offloaded',
    ref_dir: Path | None = None,
) -> dict[str, Any]:
    ref_path = (ref_dir or (COMMUNITY_DIR / 'reference')) / f'v{version}.json'
    default_n = len(build_reference_prompts(bench_mod))
    if not ref_path.exists():
        return {
            'prompts': default_n,
            'matched': 0,
            'min_prefix_tokens': 32,
            'config': config_name,
            'reference_config': None,
            'status': 'no_reference_for_config',
            'pass': None,
        }
    min_prefix, configs = load_reference_configurations(ref_path)
    if config_name not in configs:
        return {
            'prompts': default_n,
            'matched': 0,
            'min_prefix_tokens': min_prefix,
            'config': config_name,
            'reference_config': None,
            'status': 'no_reference_for_config',
            'pass': None,
        }
    matched = 0
    prompts = configs[config_name]['prompts']
    for item in prompts:
        res = bench_mod.stream_chat_request(port, item['prompt'], max_tokens=128, seed=seed)
        chunks = res.get('chunks', [])
        ref_pref = item['prefix_32'][:min_prefix]
        n_cmp = min(min_prefix, len(ref_pref))
        if len(chunks) >= n_cmp and chunks[:n_cmp] == ref_pref[:n_cmp]:
            matched += 1
    total = len(prompts)
    passed = matched >= max(1, total - 1)
    return {
        'prompts': total,
        'matched': matched,
        'min_prefix_tokens': min_prefix,
        'config': config_name,
        'reference_config': config_name,
        'status': 'pass' if passed else 'fail',
        'pass': passed,
    }


def _summarize_community_workload(
    runs: int,
    warmups: int,
    samples: list[float],
    ttft_p50: float | None,
    itl_p50: float | None,
    itl_p99: float | None,
) -> dict[str, Any]:
    mean = statistics.mean(samples)
    sd = statistics.stdev(samples) if len(samples) > 1 else 0.0
    cv = (sd / mean * 100.0) if mean > 0 else 0.0
    return {
        'runs': runs,
        'warmups': warmups,
        'unit': 'tok/s',
        'median': round(statistics.median(samples), 3),
        'mean': round(mean, 3),
        'stddev': round(sd, 3),
        'cv_pct': round(cv, 2),
        'min': round(min(samples), 3),
        'max': round(max(samples), 3),
        'samples': [round(x, 3) for x in samples],
        'ttft_ms_p50': round(ttft_p50, 3) if ttft_p50 is not None else None,
        'itl_ms_p50': round(itl_p50, 3) if itl_p50 is not None else None,
        'itl_ms_p99': round(itl_p99, 3) if itl_p99 is not None else None,
    }


def _parse_experts(residency: str) -> tuple[int | None, int | None]:
    m = re.search(r'VRAM\s+(\d+)/(\d+)', residency)
    if m:
        return int(m.group(1)), int(m.group(2))
    return None, None


def warn_if_notes_private(notes: str) -> list[str]:
    warns: list[str] = []
    if len(notes) > 200:
        warns.append('notes exceed 200 characters and will be rejected by schema')
    if '/' in notes or '@' in notes:
        warns.append('notes contain `/` or `@` (possible path or email)')
    for tok in (socket.gethostname(), os.environ.get('USER', '')):
        if tok and len(tok) >= 3 and tok.lower() in notes.lower():
            warns.append('notes appear to contain local hostname or username')
    return warns


def run_community_submit(bench_mod: Any, args: Any) -> int:
    notes = (args.notes or '').strip()
    if len(notes) > 200:
        print('error: --notes must be at most 200 characters', file=sys.stderr)
        return 2
    for w in warn_if_notes_private(notes):
        print(f'[submit] WARNING: {w}', file=sys.stderr)

    version, git_sha = check_git_release_state(args.release_tag, dry_run=args.dry_run)
    model_path = Path(args.model).resolve()
    tok_path = Path(args.tokenizer).resolve() if args.tokenizer else None
    pack_info = lookup_known_pack(version, model_path, dry_run=args.dry_run)
    gpu, cpu, ram, os_info = collect_community_hardware(args.ram_channels)
    slug = gpu_slug(gpu['model'], gpu['vram_mib'] or 16384)
    date_utc = dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%d')
    sub_id = secrets.token_hex(4)

    if args.dry_run:
        sample_wl = _summarize_community_workload(5, 2, [100.0]*5, 100.0, 10.0, 12.0)
        preview = {
            'schema': 'phonon-community-bench/1',
            'submission_id': sub_id,
            'date_utc': date_utc,
            'phonon': {'version': version, 'git_sha': git_sha, 'build': 'release'},
            'pack': pack_info,
            'gpu': gpu,
            'cpu': cpu,
            'ram': ram,
            'os': os_info,
            'profile': 'community-1',
            'flags': {'context': 16384, 'kv_cache': 'nvfp4', 'dflash': 'on', 'dflash_block': 4, 'max_running': 4, 'vram_budget': 'auto'},
            'results': {k: sample_wl for k in ('pp512','tg128','pp2048','pp8192','tg128@d8192','chat-1k/256','batch-c1','batch-c2','batch-c4')},
            'system': {'load_to_first_token_s': 0.0, 'peak_vram_mib': 0, 'vram_experts': None, 'total_experts': 10240, 'peak_host_ram_gib': 0.0},
            'correctness': {'q2_tasks': {'correct': 26, 'total': 30, 'pass': True}, 'dflash_identity': {'prompts': 3, 'identical': 3, 'pass': True}, 'reference_prefix': {'prompts': 6, 'matched': 6, 'min_prefix_tokens': 32, 'config': 'offloaded', 'reference_config': 'offloaded', 'status': 'pass', 'pass': True}, 'overall': 'pass'},
            'notes': notes,
        }
        print(json.dumps(preview, indent=2))
        print(f'[submit:dry-run] would write benchmarks/community/{slug}/{date_utc}-v{version}-{sub_id}.json')
        return 0

    blocking, advisory = check_gpu_idle()
    for a in advisory:
        print(f'[submit] WARNING: desktop process holds GPU memory: {a} (close browsers for best results)', file=sys.stderr)
    if blocking:
        print('[submit] ERROR: GPU is not idle (other compute apps running):', file=sys.stderr)
        for b in blocking:
            print(f'  {b}', file=sys.stderr)
        return 1

    bin_path = Path(args.bin).resolve()
    style, server_bin, _ = bench_mod.detect_cli_style(bin_path, None)
    local_tok = bench_mod.LocalTokenizer(tok_path or model_path.parent)
    seed = 42
    vram_hwm = [bench_mod.query_vram_used_mib()]
    proc_ram_hwm = 0.0

    print('[submit] collecting extended hardware info...', flush=True)
    hw_details = hwinfo.collect_details(model_path, bandwidth=False)
    telemetry = hwinfo.GpuTelemetry(interval_s=1.0).start()

    # --- Phase 1: N=1 server (standard workloads + Q2 + reference prefix + DFlash-on golden) ---
    port1 = bench_mod.find_free_port()
    cmd1 = bench_mod.build_server_cmd(style, server_bin, model_path, tok_path, port1, 16384, 'nvfp4', None, 1, None)
    print(f'[submit] Phase 1 (N=1, context=16384): {" ".join(cmd1)}', flush=True)
    proc1, lines1, t_launch1 = bench_mod.start_server(cmd1, port1, {}, run_label=f'community-n1-{sub_id}')
    results: dict[str, Any] = {}
    golden_on_texts: list[str] = []
    try:
        cold = bench_mod.stream_chat_request(port1, bench_mod.TG_INSTRUCTION, max_tokens=32, seed=seed)
        load_to_first_s = round(((time.perf_counter() - t_launch1) * 1000.0 - (cold['e2e_ms'] - cold['ttft_ms'])) / 1000.0, 3)
        vram_hwm[0] = max(vram_hwm[0], bench_mod.query_vram_used_mib())
        proc_ram_hwm = max(proc_ram_hwm, bench_mod.query_proc_rss_hwm_gib(proc1.pid))

        parsed_init = bench_mod.parse_server_stderr(list(lines1))
        init_vram_exp, init_tot_exp = _parse_experts(parsed_init.get('expert_residency', ''))
        residency_cfg = expert_residency_config(init_vram_exp, init_tot_exp)

        if args.capture_reference:
            ref_p = capture_reference_outputs(bench_mod, port1, local_tok, version, seed, config_name=residency_cfg)
            print(f'[submit] captured reference outputs (config={residency_cfg}) -> {ref_p}', flush=True)
            return 0

        p512, _ = bench_mod.calibrate_exact_prompt(port1, 512, seed + 1, "Summarize the key point.", local_tok)
        p1024, _ = bench_mod.calibrate_exact_prompt(port1, 1024, seed + 2, bench_mod.TG_INSTRUCTION, local_tok)
        p2048, _ = bench_mod.calibrate_exact_prompt(port1, 2048, seed + 3, "Summarize the key systems trade-off.", local_tok)
        p8192_pp, _ = bench_mod.calibrate_exact_prompt(port1, 8192, seed + 4, "State the main conclusion.", local_tok)
        p8192_tg, _ = bench_mod.calibrate_exact_prompt(port1, 8192, seed + 5, bench_mod.TG_INSTRUCTION, local_tok)

        wl_specs = [
            ('pp512', p512, 1, 2, 5, True),
            ('tg128', bench_mod.TG_INSTRUCTION, 128, 2, 5, False),
            ('pp2048', p2048, 1, 1, 5, True),
            ('pp8192', p8192_pp, 1, 1, 3, True),
            ('tg128@d8192', p8192_tg, 128, 1, 3, False),
            ('chat-1k/256', p1024, 256, 1, 10, False),
        ]
        for name, prompt, max_tok, warmups, runs, is_pp in wl_specs:
            print(f'[submit] running {name} (warmup={warmups}, runs={runs})...', flush=True)
            for _ in range(warmups):
                bench_mod.stream_chat_request(port1, prompt, max_tokens=max_tok, seed=seed)
                vram_hwm[0] = max(vram_hwm[0], bench_mod.query_vram_used_mib())
            samples: list[float] = []
            ttfts: list[float] = []
            itls: list[float] = []
            for _ in range(runs):
                r = bench_mod.stream_chat_request(port1, prompt, max_tokens=max_tok, seed=seed)
                vram_hwm[0] = max(vram_hwm[0], bench_mod.query_vram_used_mib())
                samples.append(r['prefill_tok_s'] if is_pp else r['decode_tok_s'])
                ttfts.append(r['ttft_ms'])
                itls.extend(r['itls_ms'])
            results[name] = _summarize_community_workload(
                runs, warmups, samples,
                bench_mod.percentile(ttfts, 50) if ttfts else None,
                bench_mod.percentile(itls, 50) if itls else None,
                bench_mod.percentile(itls, 99) if itls else None,
            )
            print(f'[submit]   {name}: median={results[name]["median"]:.2f} tok/s (cv={results[name]["cv_pct"]:.1f}%)', flush=True)

        print('[submit] running correctness check 1/3: Q2 tasks (30)...', flush=True)
        q2_res = run_q2_tasks(bench_mod, port1, seed)
        print(f'[submit]   Q2: {q2_res["correct"]}/{q2_res["total"]} (pass={q2_res["pass"]})', flush=True)

        print(f'[submit] running correctness check 2/3: reference prefix (config={residency_cfg}, 6 prompts x 128 tok)...', flush=True)
        ref_res = run_reference_prefix_check(bench_mod, port1, local_tok, version, seed, config_name=residency_cfg)
        if ref_res['status'] == 'no_reference_for_config':
            print(f'[submit]   reference prefix: skipped (no {residency_cfg} reference for v{version}; Q2 and DFlash identity still gate overall)', flush=True)
        else:
            print(f'[submit]   reference prefix: {ref_res["matched"]}/{ref_res["prompts"]} (config={residency_cfg}, pass={ref_res["pass"]})', flush=True)

        print('[submit] running correctness check 3/3 (part A): DFlash-on golden (3 prompts x 64 tok)...', flush=True)
        for _, gtext, gmax in bench_mod.GOLDEN_PROMPTS:
            r = bench_mod.stream_chat_request(port1, gtext, max_tokens=gmax, seed=seed)
            golden_on_texts.append(r.get('text', ''))
        proc_ram_hwm = max(proc_ram_hwm, bench_mod.query_proc_rss_hwm_gib(proc1.pid))
    finally:
        _stop_server(proc1)

    parsed1 = bench_mod.parse_server_stderr(lines1)
    vram_experts, total_experts = _parse_experts(parsed1.get('expert_residency', ''))

    # --- Phase 2: DFlash-off server (golden identity check) ---
    port2 = bench_mod.find_free_port()
    cmd2 = bench_mod.build_server_cmd(style, server_bin, model_path, tok_path, port2, 16384, 'nvfp4', 'off', 1, None)
    print(f'[submit] Phase 2 (DFlash-off identity check): {" ".join(cmd2)}', flush=True)
    proc2, _, _ = bench_mod.start_server(cmd2, port2, {}, run_label=f'community-df-off-{sub_id}')
    golden_off_texts: list[str] = []
    try:
        for _, gtext, gmax in bench_mod.GOLDEN_PROMPTS:
            r = bench_mod.stream_chat_request(port2, gtext, max_tokens=gmax, seed=seed)
            golden_off_texts.append(r.get('text', ''))
    finally:
        _stop_server(proc2)

    identical = sum(1 for a, b in zip(golden_on_texts, golden_off_texts) if a == b)
    df_id_res = {'prompts': len(golden_on_texts), 'identical': identical, 'pass': identical == len(golden_on_texts)}
    print(f'[submit]   DFlash identity: {identical}/{len(golden_on_texts)} (pass={df_id_res["pass"]})', flush=True)

    # --- Phase 3: N=4 batching server (c=1, 2, 4) ---
    port3 = bench_mod.find_free_port()
    cmd3 = bench_mod.build_server_cmd(style, server_bin, model_path, tok_path, port3, 36864, 'nvfp4', None, 4, None)
    print(f'[submit] Phase 3 (N=4 batching, context=36864): {" ".join(cmd3)}', flush=True)
    proc3, _, _ = bench_mod.start_server(cmd3, port3, {}, run_label=f'community-n4-{sub_id}')
    try:
        bench_mod.stream_chat_request(port3, bench_mod.TG_INSTRUCTION, max_tokens=32, seed=seed)
        p1024_b, _ = bench_mod.calibrate_exact_prompt(port3, 1024, seed + 2, bench_mod.TG_INSTRUCTION, local_tok)
        for c_level, n_reqs in ((1, 5), (2, 10), (4, 20)):
            print(f'[submit] running batch-c{c_level} ({n_reqs} requests)...', flush=True)
            cr = bench_mod.run_concurrency_workload(port3, p1024_b, 256, c_level, n_reqs, seed, vram_hwm)
            agg = cr['agg_output_tok_s']
            # Store aggregate throughput as median/mean with per-user CV
            results[f'batch-c{c_level}'] = {
                'runs': n_reqs,
                'warmups': 0,
                'unit': 'tok/s',
                'median': round(agg, 3),
                'mean': round(agg, 3),
                'stddev': 0.0,
                'cv_pct': round(cr['per_user_decode_tok_s']['cv_pct'], 2),
                'min': round(agg, 3),
                'max': round(agg, 3),
                'samples': [round(agg, 3)],
                'ttft_ms_p50': round(cr['ttft_ms']['p50'], 3),
                'itl_ms_p50': round(cr['itl_ms']['p50'], 3),
                'itl_ms_p99': round(cr['itl_ms']['p99'], 3),
            }
            print(f'[submit]   batch-c{c_level}: agg={agg:.2f} tok/s', flush=True)
        proc_ram_hwm = max(proc_ram_hwm, bench_mod.query_proc_rss_hwm_gib(proc3.pid))
    finally:
        _stop_server(proc3)

    telemetry.stop()
    if not getattr(args, 'no_hw_bandwidth', False):
        print('[submit] running short RAM and pinned PCIe bandwidth tests...', flush=True)
        bw = hwinfo.run_bandwidth_tests()
        hw_details['bandwidth'] = bw['bandwidth']
        hw_details['system'] = hwinfo.system_details(model_path, bw['cuda_versions'])
    tel = telemetry.summary()
    hw_details['gpu_telemetry'] = tel
    hw_details['gpu']['pcie_link_in_use'] = (
        tel['pcie_link_under_load']
        if tel['pcie_link_under_load'] != hwinfo.UNKNOWN
        else hw_details.get('bandwidth', {}).get('pcie_link_during_transfer', hwinfo.UNKNOWN)
    )

    overall_pass = bool(q2_res['pass']) and bool(df_id_res['pass']) and (ref_res['pass'] is not False)
    payload = {
        'schema': 'phonon-community-bench/1',
        'submission_id': sub_id,
        'date_utc': date_utc,
        'phonon': {'version': version, 'git_sha': git_sha, 'build': 'release'},
        'pack': pack_info,
        'gpu': gpu,
        'cpu': cpu,
        'ram': ram,
        'os': os_info,
        'profile': 'community-1',
        'flags': {
            'context': 16384,
            'kv_cache': 'nvfp4',
            'dflash': 'on',
            'dflash_block': 4,
            'max_running': 4,
            'vram_budget': 'auto',
        },
        'results': results,
        'system': {
            'load_to_first_token_s': load_to_first_s,
            'peak_vram_mib': int(vram_hwm[0]),
            'vram_experts': vram_experts,
            'total_experts': total_experts or 10240,
            'peak_host_ram_gib': round(proc_ram_hwm, 2),
        },
        'correctness': {
            'q2_tasks': q2_res,
            'dflash_identity': df_id_res,
            'reference_prefix': ref_res,
            'overall': 'pass' if overall_pass else 'fail',
        },
        'notes': notes,
        'hardware_details': hw_details,
    }

    rendered = json.dumps(payload, indent=2) + '\n'
    print('\n=== Community Benchmark Submission JSON ===\n')
    print(rendered)

    out_rel = Path('benchmarks') / 'community' / slug / f'{date_utc}-v{version}-{sub_id}.json'
    out_abs = REPO_ROOT / out_rel
    if not args.yes:
        ans = input(f'Write {out_rel}? [y/N] ').strip().lower()
        if ans not in ('y', 'yes'):
            print('[submit] aborted by user; nothing written.')
            return 0
    out_abs.parent.mkdir(parents=True, exist_ok=True)
    out_abs.write_text(rendered, encoding='utf-8')
    print(f'[submit] wrote {out_rel}')
    print('\nNext steps to submit your benchmark:')
    print(f'  git checkout -b bench/{slug}-{date_utc}')
    print(f'  git add {out_rel}')
    print(f'  git commit -m "bench: add {gpu["model"]} ({slug}) v{version} community submission"')
    print('  git push -u origin HEAD  # then open a PR on GitHub')
    return 0
