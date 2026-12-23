#!/usr/bin/env python3
"""Validate Phonon community benchmark submissions (phonon-community-bench/1)."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
SCHEMA_PATH = REPO_ROOT / 'benchmarks' / 'community' / 'schema' / 'v1.json'
KNOWN_PACKS_PATH = REPO_ROOT / 'benchmarks' / 'community' / 'known-packs.json'

PROFILE_EXPECTED_RUNS: dict[str, dict[str, int]] = {
    'community-1': {
        'pp512': 5,
        'tg128': 5,
        'pp2048': 5,
        'pp8192': 3,
        'tg128@d8192': 3,
        'chat-1k/256': 10,
        'batch-c1': 5,
        'batch-c2': 10,
        'batch-c4': 20,
    }
}

DECODE_WORKLOADS = {'tg128', 'tg128@d8192', 'chat-1k/256', 'batch-c1', 'batch-c2', 'batch-c4'}
PREFILL_WORKLOADS = {'pp512', 'pp2048', 'pp8192'}

PRIVACY_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ('Unix home path', re.compile(r'/(?:home|Users)/[A-Za-z0-9._-]+')),
    ('Windows path', re.compile(r'[A-Za-z]:\\')),
    ('email address', re.compile(r'[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}')),
    ('IPv4 address', re.compile(r'\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b')),
]


def gpu_slug(model: str, vram_mib: int) -> str:
    cleaned = re.sub(r'(?i)^nvidia\s+(?:geforce\s+)?', '', model.strip())
    slug = re.sub(r'[^a-z0-9]+', '-', cleaned.lower()).strip('-')
    vram_gb = max(1, round(vram_mib / 1024.0))
    return f'{slug}-{vram_gb}gb'


def _walk_strings(obj: Any, path: str = '') -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    if isinstance(obj, str):
        out.append((path, obj))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            out.extend(_walk_strings(v, f'{path}.{k}' if path else k))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out.extend(_walk_strings(v, f'{path}[{i}]'))
    return out


def _validate_schema_fallback(data: Any, schema: dict[str, Any], root_schema: dict[str, Any], path: str = '$') -> list[str]:
    errors: list[str] = []
    if '$ref' in schema:
        ref = schema['$ref']
        assert ref.startswith('#/$defs/')
        target = root_schema['$defs'][ref.split('/')[-1]]
        return _validate_schema_fallback(data, target, root_schema, path)
    if 'const' in schema and data != schema['const']:
        return [f'{path}: expected {schema["const"]!r}, got {data!r}']
    if 'enum' in schema and data not in schema['enum']:
        return [f'{path}: expected one of {schema["enum"]}, got {data!r}']
    if 'type' in schema:
        allowed = schema['type'] if isinstance(schema['type'], list) else [schema['type']]
        ok_type = False
        for t in allowed:
            if t == 'null' and data is None: ok_type = True
            elif t == 'boolean' and isinstance(data, bool): ok_type = True
            elif t == 'integer' and isinstance(data, int) and not isinstance(data, bool): ok_type = True
            elif t == 'number' and isinstance(data, (int, float)) and not isinstance(data, bool): ok_type = True
            elif t == 'string' and isinstance(data, str): ok_type = True
            elif t == 'object' and isinstance(data, dict): ok_type = True
            elif t == 'array' and isinstance(data, list): ok_type = True
        if not ok_type:
            return [f'{path}: expected type {allowed}, got {type(data).__name__}']
    if isinstance(data, str):
        if 'minLength' in schema and len(data) < schema['minLength']:
            errors.append(f'{path}: string shorter than {schema["minLength"]}')
        if 'maxLength' in schema and len(data) > schema['maxLength']:
            errors.append(f'{path}: string longer than {schema["maxLength"]}')
        if 'pattern' in schema and not re.match(schema['pattern'], data):
            errors.append(f'{path}: {data!r} does not match pattern {schema["pattern"]}')
    elif isinstance(data, (int, float)) and not isinstance(data, bool):
        if 'minimum' in schema and data < schema['minimum']:
            errors.append(f'{path}: {data} < minimum {schema["minimum"]}')
        if 'maximum' in schema and data > schema['maximum']:
            errors.append(f'{path}: {data} > maximum {schema["maximum"]}')
    elif isinstance(data, list):
        if 'minItems' in schema and len(data) < schema['minItems']:
            errors.append(f'{path}: list shorter than {schema["minItems"]}')
        item_schema = schema.get('items')
        if item_schema:
            for i, item in enumerate(data):
                errors.extend(_validate_schema_fallback(item, item_schema, root_schema, f'{path}[{i}]'))
    elif isinstance(data, dict):
        req = schema.get('required', [])
        for k in req:
            if k not in data:
                errors.append(f'{path}: missing required key {k!r}')
        props = schema.get('properties', {})
        if schema.get('additionalProperties') is False:
            for k in data:
                if k not in props:
                    errors.append(f'{path}: unexpected field {k!r}')
        for k, v in data.items():
            if k in props:
                errors.extend(_validate_schema_fallback(v, props[k], root_schema, f'{path}.{k}'))
    return errors


def validate_schema(data: Any, schema: dict[str, Any]) -> list[str]:
    try:
        import jsonschema  # type: ignore
        validator = jsonschema.Draft202012Validator(schema)
        return [f'{list(e.path)}: {e.message}' for e in validator.iter_errors(data)]
    except ImportError:
        return _validate_schema_fallback(data, schema, schema)


def expert_residency_config(vram_experts: int | None, total_experts: int | None) -> str:
    """Classify run into 'all-vram' (no host offload) vs 'offloaded' (partial host RAM)."""
    if vram_experts is not None and total_experts is not None and total_experts > 0 and vram_experts >= total_experts:
        return 'all-vram'
    return 'offloaded'


def load_available_reference_configs(version: str, repo_root: Path = REPO_ROOT) -> set[str]:
    """Return the set of expert-residency configs present in benchmarks/community/reference/v<version>.json."""
    ref_path = repo_root / 'benchmarks' / 'community' / 'reference' / f'v{version}.json'
    if not ref_path.exists():
        return set()
    try:
        ref = json.loads(ref_path.read_text(encoding='utf-8'))
    except Exception:
        return set()
    if ref.get('schema') == 'phonon-community-reference/2' and isinstance(ref.get('configurations'), dict):
        return set(ref['configurations'].keys())
    if isinstance(ref.get('prompts'), list) and ref['prompts']:
        return {'offloaded'}
    return set()


def git_tag_commit(tag: str, repo_root: Path = REPO_ROOT) -> str | None:
    try:
        out = subprocess.check_output(
            ['git', '-C', str(repo_root), 'rev-parse', f'{tag}^{{commit}}'],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return out if re.match(r'^[0-9a-f]{40}$', out) else None
    except Exception:
        return None


def validate_submission_file(
    path: Path,
    schema: dict[str, Any],
    known_packs: dict[str, Any],
    check_git_tag: bool = True,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
    except Exception as exc:
        return {'file': str(path), 'errors': [f'invalid JSON: {exc}'], 'warnings': [], 'correctness_pass': False, 'data': None}

    # 1. Schema validation (strict allowlist)
    errors.extend(validate_schema(data, schema))
    if errors:
        return {'file': str(path), 'errors': errors, 'warnings': warnings, 'correctness_pass': False, 'data': data}

    # 2. Privacy scan
    for field_path, text in _walk_strings(data):
        for label, pat in PRIVACY_PATTERNS:
            if pat.search(text):
                errors.append(f'privacy violation ({label}) in {field_path}: {text!r}')

    # 3. Consistency checks
    expected_slug = gpu_slug(data['gpu']['model'], data['gpu']['vram_mib'])
    parent_slug = path.parent.name
    if parent_slug != expected_slug:
        errors.append(f'GPU slug mismatch: directory {parent_slug!r} != expected {expected_slug!r}')

    version = data['phonon']['version']
    tag = f'v{version}'
    if check_git_tag:
        tag_sha = git_tag_commit(tag, repo_root=repo_root)
        if tag_sha is None:
            errors.append(f'git tag {tag!r} does not exist in repository')
        elif tag_sha != data['phonon']['git_sha']:
            errors.append(f'phonon.git_sha {data["phonon"]["git_sha"]} != tag {tag} commit {tag_sha}')

    releases = known_packs.get('releases', {})
    allowed_packs = releases.get(version, [])
    pack_sha = data['pack']['file_sha256']
    if not any(p.get('file_sha256') == pack_sha for p in allowed_packs):
        errors.append(f'pack.file_sha256 {pack_sha} is not in known-packs.json for release {version}')

    profile = data['profile']
    if profile not in PROFILE_EXPECTED_RUNS:
        errors.append(f'unknown profile {profile!r}')

    # 4. Sanity bounds (warnings -> needs-review, not hard reject)
    today = dt.datetime.now(dt.timezone.utc).date()
    try:
        sub_date = dt.date.fromisoformat(data['date_utc'])
        if sub_date > today:
            warnings.append(f'date_utc {data["date_utc"]} is in the future (today UTC: {today})')
    except ValueError:
        errors.append(f'invalid date_utc: {data["date_utc"]}')

    res = data['results']
    expected_runs = PROFILE_EXPECTED_RUNS.get(profile, {})
    for wl, r in res.items():
        med = r['median']
        if wl in DECODE_WORKLOADS and not (5.0 <= med <= 1000.0):
            warnings.append(f'{wl}: decode median {med:.2f} tok/s outside [5, 1000]')
        if wl in PREFILL_WORKLOADS and not (50.0 <= med <= 100000.0):
            warnings.append(f'{wl}: prefill median {med:.2f} tok/s outside [50, 100000]')
        if r['cv_pct'] > 10.0:
            warnings.append(f'{wl}: cv_pct {r["cv_pct"]:.2f}% > 10%')
        exp_n = expected_runs.get(wl)
        if exp_n is not None and r['runs'] != exp_n:
            warnings.append(f'{wl}: runs={r["runs"]} != expected {exp_n}')

    tg128 = res['tg128']['median']
    tg8k = res['tg128@d8192']['median']
    if tg128 > 0 and tg8k > 1.1 * tg128:
        warnings.append(f'tg128@d8192 ({tg8k:.2f}) > 1.1x tg128 ({tg128:.2f})')

    sys_s = data['system']
    if sys_s['peak_vram_mib'] > data['gpu']['vram_mib']:
        warnings.append(f'peak_vram_mib ({sys_s["peak_vram_mib"]}) > gpu.vram_mib ({data["gpu"]["vram_mib"]})')
    if sys_s['vram_experts'] is not None and sys_s['total_experts'] is not None:
        if sys_s['vram_experts'] > sys_s['total_experts']:
            warnings.append(f'vram_experts ({sys_s["vram_experts"]}) > total_experts ({sys_s["total_experts"]})')

    corr = data['correctness']
    q2 = corr['q2_tasks']
    df = corr['dflash_identity']
    ref_pref = corr['reference_prefix']

    # 5. Correctness internal consistency & configuration-aware reference check
    if q2['pass'] != (q2['correct'] >= 24):
        errors.append(f"q2_tasks.pass ({q2['pass']}) inconsistent with correct={q2['correct']}/{q2['total']} (threshold >= 24)")
    if df['pass'] != (df['identical'] == df['prompts']):
        errors.append(f"dflash_identity.pass ({df['pass']}) inconsistent with identical={df['identical']}/{df['prompts']}")

    sub_cfg = expert_residency_config(sys_s['vram_experts'], sys_s['total_experts'])
    if 'config' in ref_pref and ref_pref['config'] != sub_cfg:
        errors.append(f"reference_prefix.config ({ref_pref['config']!r}) != derived expert residency ({sub_cfg!r})")

    avail_refs = load_available_reference_configs(version, repo_root=repo_root)
    ref_pass = ref_pref['pass']
    ref_status = ref_pref.get('status')
    if sub_cfg in avail_refs:
        if ref_pass is None or ref_status in ('no_reference_for_config', 'config_mismatch'):
            errors.append(
                f"reference_prefix cannot be skipped/mismatched: reference exists for config {sub_cfg!r} in v{version}"
            )
            expected_overall = 'fail'
        else:
            expected_ref_pass = ref_pref['matched'] >= max(1, ref_pref['prompts'] - 1)
            if ref_pass != expected_ref_pass:
                errors.append(
                    f"reference_prefix.pass ({ref_pass}) inconsistent with matched={ref_pref['matched']}/{ref_pref['prompts']}"
                )
            if ref_status is not None and ref_status != ('pass' if ref_pass else 'fail'):
                errors.append(f"reference_prefix.status ({ref_status!r}) inconsistent with pass={ref_pass}")
            expected_overall = 'pass' if (q2['pass'] and df['pass'] and ref_pass is True) else 'fail'
    else:
        if ref_pass is None:
            if ref_status not in ('no_reference_for_config', 'config_mismatch'):
                errors.append(
                    f"reference_prefix.pass is null but status is {ref_status!r} "
                    "(expected 'no_reference_for_config' or 'config_mismatch')"
                )
            expected_overall = 'pass' if (q2['pass'] and df['pass']) else 'fail'
        else:
            expected_overall = 'pass' if (q2['pass'] and df['pass'] and ref_pass is True) else 'fail'

    if corr['overall'] != expected_overall:
        errors.append(f"correctness.overall ({corr['overall']!r}) != expected ({expected_overall!r})")

    corr_pass = (corr['overall'] == 'pass') and not errors
    return {
        'file': str(path),
        'errors': errors,
        'warnings': warnings,
        'correctness_pass': corr_pass,
        'data': data,
    }


def validate_pr_file_list(changed_lines: list[str]) -> list[str]:
    """Verify PR only adds files under benchmarks/community/<slug>/<name>.json."""
    errs: list[str] = []
    pat = re.compile(r'^benchmarks/community/[a-z0-9-]+/[0-9]{4}-[0-9]{2}-[0-9]{2}-v[0-9]+\.[0-9]+\.[0-9]+-[0-9a-f]{8}\.json$')
    for raw in changed_lines:
        raw = raw.strip()
        if not raw:
            continue
        parts = raw.split('\t')
        status, rel_path = parts[0], parts[-1]
        if status != 'A':
            errs.append(f'PR must only add submission files (got {status} {rel_path})')
            continue
        if not pat.match(rel_path):
            errs.append(f'unexpected file path in community benchmark PR: {rel_path}')
    return errs


def _format_prefix_summary(rp: dict[str, Any]) -> str:
    status = rp.get('status')
    cfg = rp.get('config')
    ref_cfg = rp.get('reference_config')
    if status == 'config_mismatch':
        return f'prefix n/a (no {cfg} ref; {rp["matched"]}/{rp["prompts"]} vs {ref_cfg})'
    if status == 'no_reference_for_config':
        return f'prefix n/a (no {cfg} ref)'
    if cfg:
        return f'prefix {rp["matched"]}/{rp["prompts"]} ({cfg})'
    return f'prefix {rp["matched"]}/{rp["prompts"]}'


def format_summary_md(results: list[dict[str, Any]]) -> str:
    lines = ['### Community Benchmark Validation Summary', '']
    for item in results:
        d = item.get('data')
        errs = item['errors']
        warns = item['warnings']
        status = 'FAIL' if errs else ('NEEDS REVIEW' if warns else ('PASS' if item['correctness_pass'] else 'CORRECTNESS FAIL'))
        lines.append(f'#### `{item["file"]}` — **{status}**')
        if d and not errs:
            r = d['results']
            c = d['correctness']
            lines.append('')
            lines.append('| GPU | Release | tg128 | tg128@d8192 | chat-1k/256 | pp2048 | c=4 agg | Correctness |')
            lines.append('|---|---|---:|---:|---:|---:|---:|---|')
            lines.append(
                f'| {d["gpu"]["model"]} ({round(d["gpu"]["vram_mib"]/1024)} GB) | v{d["phonon"]["version"]} '
                f'| {r["tg128"]["median"]:.1f} | {r["tg128@d8192"]["median"]:.1f} | {r["chat-1k/256"]["median"]:.1f} '
                f'| {r["pp2048"]["median"]:.0f} | {r["batch-c4"]["median"]:.1f} '
                f'| {c["overall"]} (Q2 {c["q2_tasks"]["correct"]}/{c["q2_tasks"]["total"]}, '
                f'DFlash {c["dflash_identity"]["identical"]}/{c["dflash_identity"]["prompts"]}, '
                f'{_format_prefix_summary(c["reference_prefix"])}) |'
            )
        if errs:
            lines.append('')
            lines.append('**Errors:**')
            for e in errs:
                lines.append(f'- {e}')
        if warns:
            lines.append('')
            lines.append('**Sanity warnings (`needs-review`):**')
            for w in warns:
                lines.append(f'- {w}')
        lines.append('')
    return '\n'.join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description='Validate community benchmark submission JSON files.')
    p.add_argument('files', nargs='+', type=Path, help='Submission JSON file(s) to validate')
    p.add_argument('--schema', type=Path, default=SCHEMA_PATH)
    p.add_argument('--known-packs', type=Path, default=KNOWN_PACKS_PATH)
    p.add_argument('--no-git-tag-check', action='store_true', help='Skip git tag SHA verification (offline fixtures)')
    p.add_argument('--pr-diff-status', type=Path, help='File containing `git diff --name-status` lines for PR path check')
    p.add_argument('--summary-md', type=Path, help='Write Markdown validation summary to this path')
    p.add_argument('--github-output', type=Path, help='Write labels/status outputs for GitHub Actions')
    args = p.parse_args(argv)

    schema = json.loads(args.schema.read_text(encoding='utf-8'))
    known_packs = json.loads(args.known_packs.read_text(encoding='utf-8'))

    pr_errors: list[str] = []
    if args.pr_diff_status:
        pr_errors = validate_pr_file_list(args.pr_diff_status.read_text(encoding='utf-8').splitlines())

    results = [
        validate_submission_file(f, schema, known_packs, check_git_tag=not args.no_git_tag_check)
        for f in args.files
    ]

    has_errors = bool(pr_errors) or any(r['errors'] for r in results)
    needs_review = any(r['warnings'] for r in results)
    correctness_fail = any(not r['correctness_pass'] for r in results if not r['errors'])

    md = format_summary_md(results)
    if pr_errors:
        md = '### PR File Path Errors\n\n' + '\n'.join(f'- {e}' for e in pr_errors) + '\n\n' + md
    print(md)
    if args.summary_md:
        args.summary_md.write_text(md, encoding='utf-8')
    if args.github_output:
        with args.github_output.open('a', encoding='utf-8') as out:
            out.write(f'needs_review={str(needs_review).lower()}\n')
            out.write(f'correctness_fail={str(correctness_fail).lower()}\n')
    return 1 if has_errors else 0


if __name__ == '__main__':
    raise SystemExit(main())
