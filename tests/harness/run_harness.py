#!/usr/bin/env python3
"""Phonon v0.5.1 end-to-end harness test runner (API + pi + opencode)."""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

PORT = int(os.environ.get("PHONON_HARNESS_PORT", "18082"))
BASE_URL = f"http://127.0.0.1:{PORT}"
MODEL_ID = "qwen4-35b-a3b-nvfp4"
CONTEXT = int(os.environ.get("PHONON_HARNESS_CONTEXT", "131072"))
REPO_ROOT = Path(os.environ["PHONON_REPO_ROOT"]).resolve()
MODEL_PATH = Path(os.environ.get("PHONON_MODEL", REPO_ROOT / "models/packs/qwen4-35b-a3b-nvfp4.phonon"))
TOKENIZER_DIR = Path(os.environ.get("PHONON_TOKENIZER", REPO_ROOT / "models/source/nvfp4-official/tokenizer-compat"))
# PHONON_BIN is the single phonon program (started as "phonon serve").
# PHONON_SERVER_BIN (old phonon-server path) is still honoured until v2.0.0.
if os.environ.get("PHONON_SERVER_BIN") and not os.environ.get("PHONON_BIN"):
    SERVER_BIN = Path(os.environ["PHONON_SERVER_BIN"])
    SERVER_ARGS: list[str] = []
else:
    SERVER_BIN = Path(os.environ.get("PHONON_BIN", REPO_ROOT / "bin/phonon"))
    SERVER_ARGS = ["serve"]
TASK_TIMEOUT = int(os.environ.get("PHONON_HARNESS_TIMEOUT", "300"))
FULL_PROMPT = ("--full-prompt" in sys.argv) or (os.environ.get("PHONON_HARNESS_FULL_PROMPT", "0") == "1")
PI_MINIMAL_PROMPT = "You are a concise coding assistant. Use the provided tools (read, edit, bash) to inspect files, edit files, and run commands in the current working directory. Be direct and accurate."


def http_json(path: str, payload: dict | None = None, timeout: int = 120) -> dict:
    url = f"{BASE_URL}{path}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def http_sse(path: str, payload: dict, timeout: int = 120) -> tuple[str, str, dict]:
    url = f"{BASE_URL}{path}"
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    reasoning_parts: list[str] = []
    content_parts: list[str] = []
    usage: dict = {}
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            body = line[6:]
            if body == "[DONE]":
                break
            chunk = json.loads(body)
            if chunk.get("usage"):
                usage = chunk["usage"]
            for ch in chunk.get("choices", []):
                delta = ch.get("delta", {})
                if delta.get("reasoning_content"):
                    reasoning_parts.append(delta["reasoning_content"])
                if delta.get("content"):
                    content_parts.append(delta["content"])
    return "".join(reasoning_parts), "".join(content_parts), usage


def make_server_log_path(run_label: str) -> Path:
    log_dir = Path(os.environ.get('PHONON_SERVER_LOG_DIR', str(REPO_ROOT / 'logs' / 'server')))
    log_dir.mkdir(parents=True, exist_ok=True)
    safe = ''.join(c if (c.isalnum() or c in '._-') else '-' for c in run_label).strip('-') or 'harness'
    ts = time.strftime('%Y-%m-%d_%H%M%S')
    return log_dir / f'{ts}-{safe}.log'


def start_server(thinking: str, log_file: Path | None = None) -> subprocess.Popen:
    import threading
    if log_file is None:
        log_file = make_server_log_path(f'harness-thinking-{thinking}')
    try:
        display_log = str(log_file.resolve().relative_to(REPO_ROOT.resolve()))
    except ValueError:
        display_log = str(log_file)
    manifest = os.environ.get('PHONON_SERVER_LOG_MANIFEST')
    if manifest:
        try:
            with open(manifest, 'a', encoding='utf-8') as mf:
                mf.write(display_log + '\n')
        except OSError:
            pass
    print(f'[harness] server log: {display_log}', flush=True)
    cmd = [
        str(SERVER_BIN),
        *SERVER_ARGS,
        "--model", str(MODEL_PATH),
        "--tokenizer", str(TOKENIZER_DIR),
        "--port", str(PORT),
        "--context", str(CONTEXT),
        "--thinking", thinking,
    ]
    lf = open(log_file, 'a', encoding='utf-8', buffering=1)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)

    def _drain() -> None:
        assert proc.stdout is not None
        try:
            for line in proc.stdout:
                ts = time.strftime('%H:%M:%S')
                lf.write(f'[{ts}] {line.rstrip()}\n')
                lf.flush()
        finally:
            lf.close()

    threading.Thread(target=_drain, daemon=True).start()
    deadline = time.time() + 90
    while time.time() < deadline:
        if proc.poll() is not None:
            lf.close()
            raise RuntimeError(f"phonon-server exited early (rc={proc.returncode}), see {log_file}")
        try:
            health = http_json("/health", timeout=2)
            if health.get("status") == "ok" and health.get("thinking") == thinking:
                return proc
        except Exception:
            pass
        time.sleep(0.5)
    proc.terminate()
    raise RuntimeError(f"phonon-server did not become healthy on port {PORT} within 90s")


def stop_server(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


def make_sandbox(base: Path, name: str) -> Path:
    d = base / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "notes.txt").write_text(
        "Project codename: AURORA-7492\nOwner: Phonon Test\nStatus: ready\n",
        encoding="utf-8",
    )
    (d / "config.txt").write_text(
        "mode=debug\nretries=3\nport=8080\n",
        encoding="utf-8",
    )
    (d / "data.csv").write_text(
        "id,value\n1,alpha\n2,beta\n3,gamma\n4,delta\n",
        encoding="utf-8",
    )
    return d


def parse_pi_json(stdout: str) -> tuple[str, int, int]:
    """Extract final assistant text and token usage from pi --mode json JSONL output."""
    text_parts: list[str] = []
    prompt_tok = 0
    comp_tok = 0
    for line in stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if ev.get("type") == "message_end":
            msg = ev.get("message", {})
            if msg.get("role") == "assistant":
                usage = msg.get("usage", {})
                prompt_tok += int(usage.get("input", 0) or usage.get("promptTokens", 0) or 0)
                comp_tok += int(usage.get("output", 0) or usage.get("completionTokens", 0) or 0)
                for block in msg.get("content", []):
                    if isinstance(block, dict) and block.get("type") == "text":
                        text_parts.append(block.get("text", ""))
        elif ev.get("type") == "turn_end":
            msg = ev.get("message", {})
            if msg.get("role") == "assistant" and not text_parts:
                for block in msg.get("content", []):
                    if isinstance(block, dict) and block.get("type") == "text":
                        text_parts.append(block.get("text", ""))
    return "\n".join(text_parts), prompt_tok, comp_tok


def parse_opencode_json(stdout: str) -> tuple[str, int, int, str | None]:
    """Extract assistant text, token usage, and session_id from opencode run --format json."""
    text_parts: list[str] = []
    prompt_tok = 0
    comp_tok = 0
    session_id: str | None = None
    for line in stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not session_id:
            session_id = ev.get("sessionID") or ev.get("session_id")
        ev_type = ev.get("type", "")
        part = ev.get("part", {}) if isinstance(ev.get("part"), dict) else {}
        if ev_type == "text" and part.get("text"):
            text_parts.append(part["text"])
        elif ev_type == "step_finish":
            tokens = part.get("tokens", {})
            if isinstance(tokens, dict):
                prompt_tok += int(tokens.get("input", 0) or 0)
                comp_tok += int(tokens.get("output", 0) or 0) + int(tokens.get("reasoning", 0) or 0)
    return "\n".join(text_parts), prompt_tok, comp_tok, session_id


def run_pi_task(
    pi_agent_dir: Path,
    sandbox: Path,
    thinking_mode: str,
    prompt: str,
    session_file: Path | None = None,
) -> tuple[int, str, int, int, float]:
    thinking_arg = "high" if thinking_mode == "on" else "off"
    cmd = [
        "pi",
        "--agent-dir", str(pi_agent_dir),
        "--provider", "phonon",
        "--model", MODEL_ID,
        "--thinking", thinking_arg,
        "--no-extensions",
        "--no-mcp",
        "--no-skills",
        "--no-prompt-templates",
        "--no-themes",
        "--no-context-files",
        "--offline",
        "--print",
        "--mode", "json",
    ]
    if not FULL_PROMPT:
        cmd.extend(["--system-prompt", PI_MINIMAL_PROMPT, "--tools", "read,bash,edit"])
    if session_file is not None:
        cmd.extend(["--session", str(session_file)])
    else:
        cmd.append("--no-session")
    cmd.extend(["--", prompt])

    t0 = time.monotonic()
    try:
        p = subprocess.run(
            cmd,
            cwd=str(sandbox),
            capture_output=True,
            text=True,
            timeout=TASK_TIMEOUT,
        )
        dt = time.monotonic() - t0
        text, pt, ct = parse_pi_json(p.stdout)
        if not text and p.stdout.strip():
            text = p.stdout.strip()[-400:]
        if not text and p.stderr.strip():
            text = "STDERR: " + p.stderr.strip()[-300:]
        return p.returncode, text, pt, ct, dt
    except subprocess.TimeoutExpired as e:
        dt = time.monotonic() - t0
        out = (e.stdout or b"").decode("utf-8", errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
        text, pt, ct = parse_pi_json(out)
        return 124, f"TIMEOUT({TASK_TIMEOUT}s) {text[:120]}", pt, ct, dt


def run_opencode_task(
    oc_env: dict[str, str],
    sandbox: Path,
    thinking_mode: str,
    prompt: str,
    session_id: str | None = None,
) -> tuple[int, str, int, int, float, str | None]:
    cmd = [
        "opencode",
        "run",
        "--standalone",
        "--auto",
        "--archived",
        "--format", "json",
        "--model", f"phonon/{MODEL_ID}",
    ]
    if not FULL_PROMPT:
        cmd.extend(["--agent", "minimal"])
    if thinking_mode == "on":
        cmd.append("--thinking")
    if session_id:
        cmd.extend(["--session", session_id])
    cmd.append(prompt)

    t0 = time.monotonic()
    try:
        p = subprocess.run(
            cmd,
            cwd=str(sandbox),
            env=oc_env,
            capture_output=True,
            text=True,
            timeout=TASK_TIMEOUT,
        )
        dt = time.monotonic() - t0
        text, pt, ct, sid = parse_opencode_json(p.stdout)
        if not text and p.stdout.strip():
            text = p.stdout.strip()[-400:]
        if not text and p.stderr.strip():
            text = "STDERR: " + p.stderr.strip()[-300:]
        return p.returncode, text, pt, ct, dt, sid or session_id
    except subprocess.TimeoutExpired as e:
        dt = time.monotonic() - t0
        out = (e.stdout or b"").decode("utf-8", errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
        text, pt, ct, sid = parse_opencode_json(out)
        return 124, f"TIMEOUT({TASK_TIMEOUT}s) {text[:120]}", pt, ct, dt, sid or session_id


def record(results: list[dict], entry: dict) -> None:
    results.append(entry)
    status = "PASS" if entry["ok"] else "FAIL"
    tps = (entry["comp_tok"] / entry["wall_s"]) if (entry["wall_s"] > 0 and entry["comp_tok"] > 0) else 0.0
    print(
        f"  [{status}] {entry['harness']:<8} think={entry['thinking']:<3} {entry['task']:<30} "
        f"wall={entry['wall_s']:6.2f}s prompt={entry['prompt_tok']:5d} comp={entry['comp_tok']:4d} "
        f"tok/s={tps:5.2f} | {entry['detail']}",
        flush=True,
    )


def run_api_checks(thinking_mode: str, results: list[dict]) -> None:
    # 1. Server default thinking mode check
    t0 = time.monotonic()
    resp = http_json(
        "/v1/chat/completions",
        {
            "model": MODEL_ID,
            "messages": [{"role": "user", "content": "What is 6 * 7? Reply with just the number."}],
            "max_tokens": 256,
            "temperature": 0.0,
        },
    )
    dt = time.monotonic() - t0
    msg = resp["choices"][0]["message"]
    content = (msg.get("content") or "").strip()
    reasoning = (msg.get("reasoning_content") or "").strip()
    usage = resp.get("usage", {})
    pt = int(usage.get("prompt_tokens", 0))
    ct = int(usage.get("completion_tokens", 0))
    if thinking_mode == "on":
        ok = ("42" in content) and (len(reasoning) > 0) and ("</think>" not in content)
        detail = f"content={content!r} reasoning_len={len(reasoning)}"
    else:
        ok = ("42" in content) and (len(reasoning) == 0) and ("</think>" not in content)
        detail = f"content={content!r} reasoning_len={len(reasoning)}"
    record(results, {
        "harness": "api",
        "thinking": thinking_mode,
        "task": f"default-{thinking_mode}",
        "ok": ok,
        "wall_s": dt,
        "prompt_tok": pt,
        "comp_tok": ct,
        "detail": detail,
    })

    # 2. Per-request chat_template_kwargs override (flip the server default)
    want_think = thinking_mode == "off"
    t0 = time.monotonic()
    r_sse, c_sse, u_sse = http_sse(
        "/v1/chat/completions",
        {
            "model": MODEL_ID,
            "messages": [{"role": "user", "content": "What is the capital of France? Answer in one short sentence."}],
            "max_tokens": 256,
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": want_think},
        },
    )
    dt = time.monotonic() - t0
    pt = int(u_sse.get("prompt_tokens", 0))
    ct = int(u_sse.get("completion_tokens", 0))
    if want_think:
        ok = ("Paris" in c_sse) and (len(r_sse.strip()) > 0) and ("</think>" not in c_sse)
    else:
        ok = ("Paris" in c_sse) and (len(r_sse.strip()) == 0) and ("</think>" not in c_sse)
    record(results, {
        "harness": "api-sse",
        "thinking": "on" if want_think else "off",
        "task": f"override-enable_thinking={str(want_think).lower()}",
        "ok": ok,
        "wall_s": dt,
        "prompt_tok": pt,
        "comp_tok": ct,
        "detail": f"content={c_sse.strip()[:60]!r} reasoning_len={len(r_sse.strip())}",
    })


def run_harness_suite_for_mode(thinking_mode: str, work_root: Path, results: list[dict]) -> None:
    pi_agent_dir = work_root / f"pi-agent-{thinking_mode}"
    pi_agent_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(REPO_ROOT / "tests/harness/pi-config/models.json", pi_agent_dir / "models.json")

    oc_root = work_root / f"oc-{thinking_mode}"
    oc_cfg = oc_root / "opencode.json"
    oc_root.mkdir(parents=True, exist_ok=True)
    shutil.copy2(REPO_ROOT / "tests/harness/opencode-config/opencode.json", oc_cfg)
    oc_env = dict(os.environ)
    oc_env["OPENCODE_CONFIG"] = str(oc_cfg)
    oc_env["XDG_CONFIG_HOME"] = str(oc_root / "cfg")
    oc_env["XDG_DATA_HOME"] = str(oc_root / "data")
    oc_env["XDG_CACHE_HOME"] = str(oc_root / "cache")
    oc_env["XDG_STATE_HOME"] = str(oc_root / "state")

    # ---- pi tasks ----
    if shutil.which("pi"):
        # Task 1: read file
        sb = make_sandbox(work_root, f"pi-{thinking_mode}-read")
        rc, text, pt, ct, dt = run_pi_task(
            pi_agent_dir, sb, thinking_mode,
            "Read notes.txt in the current directory and tell me the exact project codename.",
        )
        record(results, {
            "harness": "pi", "thinking": thinking_mode, "task": "read-file",
            "ok": rc == 0 and "AURORA-7492" in text,
            "wall_s": dt, "prompt_tok": pt, "comp_tok": ct,
            "detail": f"rc={rc} out={text.strip()[:70]!r}",
        })

        # Task 2: edit file
        sb = make_sandbox(work_root, f"pi-{thinking_mode}-edit")
        rc, text, pt, ct, dt = run_pi_task(
            pi_agent_dir, sb, thinking_mode,
            "Edit config.txt in the current directory to change mode=debug to mode=release and retries=3 to retries=5. Keep port=8080 unchanged.",
        )
        cfg_body = (sb / "config.txt").read_text(encoding="utf-8")
        ok = rc == 0 and "mode=release" in cfg_body and "retries=5" in cfg_body and "port=8080" in cfg_body
        record(results, {
            "harness": "pi", "thinking": thinking_mode, "task": "edit-file",
            "ok": ok,
            "wall_s": dt, "prompt_tok": pt, "comp_tok": ct,
            "detail": f"rc={rc} file={cfg_body.strip()!r}",
        })

        # Task 3: shell command
        sb = make_sandbox(work_root, f"pi-{thinking_mode}-shell")
        rc, text, pt, ct, dt = run_pi_task(
            pi_agent_dir, sb, thinking_mode,
            "Use bash to run 'wc -l data.csv' in the current directory and report the exact line count.",
        )
        record(results, {
            "harness": "pi", "thinking": thinking_mode, "task": "shell-cmd",
            "ok": rc == 0 and "5" in text,
            "wall_s": dt, "prompt_tok": pt, "comp_tok": ct,
            "detail": f"rc={rc} out={text.strip()[:70]!r}",
        })

        # Task 4: multi-turn follow-up
        sb = make_sandbox(work_root, f"pi-{thinking_mode}-multi")
        sess = work_root / f"pi-{thinking_mode}-multi.jsonl"
        rc1, text1, pt1, ct1, dt1 = run_pi_task(
            pi_agent_dir, sb, thinking_mode,
            "Read notes.txt and remember the project codename. Reply with OK.",
            session_file=sess,
        )
        rc2, text2, pt2, ct2, dt2 = run_pi_task(
            pi_agent_dir, sb, thinking_mode,
            "What was the project codename from the file you just read? Reply with just the codename.",
            session_file=sess,
        )
        record(results, {
            "harness": "pi", "thinking": thinking_mode, "task": "multi-turn",
            "ok": rc1 == 0 and rc2 == 0 and "AURORA-7492" in text2,
            "wall_s": dt1 + dt2, "prompt_tok": pt1 + pt2, "comp_tok": ct1 + ct2,
            "detail": f"rc={rc1}/{rc2} out2={text2.strip()[:70]!r}",
        })

    # ---- opencode tasks ----
    if shutil.which("opencode"):
        # Task 1: read file
        sb = make_sandbox(work_root, f"oc-{thinking_mode}-read")
        rc, text, pt, ct, dt, _ = run_opencode_task(
            oc_env, sb, thinking_mode,
            "Read notes.txt in the current directory and tell me the exact project codename.",
        )
        record(results, {
            "harness": "opencode", "thinking": thinking_mode, "task": "read-file",
            "ok": rc == 0 and "AURORA-7492" in text,
            "wall_s": dt, "prompt_tok": pt, "comp_tok": ct,
            "detail": f"rc={rc} out={text.strip()[:70]!r}",
        })

        # Task 2: edit file
        sb = make_sandbox(work_root, f"oc-{thinking_mode}-edit")
        rc, text, pt, ct, dt, _ = run_opencode_task(
            oc_env, sb, thinking_mode,
            "Edit config.txt in the current directory to change mode=debug to mode=release and retries=3 to retries=5. Keep port=8080 unchanged.",
        )
        cfg_body = (sb / "config.txt").read_text(encoding="utf-8")
        ok = rc == 0 and "mode=release" in cfg_body and "retries=5" in cfg_body and "port=8080" in cfg_body
        record(results, {
            "harness": "opencode", "thinking": thinking_mode, "task": "edit-file",
            "ok": ok,
            "wall_s": dt, "prompt_tok": pt, "comp_tok": ct,
            "detail": f"rc={rc} file={cfg_body.strip()!r}",
        })

        # Task 3: shell command
        sb = make_sandbox(work_root, f"oc-{thinking_mode}-shell")
        rc, text, pt, ct, dt, _ = run_opencode_task(
            oc_env, sb, thinking_mode,
            "Run 'wc -l data.csv' in the current directory using the shell tool and report the exact line count.",
        )
        record(results, {
            "harness": "opencode", "thinking": thinking_mode, "task": "shell-cmd",
            "ok": rc == 0 and "5" in text,
            "wall_s": dt, "prompt_tok": pt, "comp_tok": ct,
            "detail": f"rc={rc} out={text.strip()[:70]!r}",
        })

        # Task 4: multi-turn follow-up
        sb = make_sandbox(work_root, f"oc-{thinking_mode}-multi")
        rc1, text1, pt1, ct1, dt1, sid = run_opencode_task(
            oc_env, sb, thinking_mode,
            "Read notes.txt and remember the project codename. Reply with OK.",
        )
        rc2, text2, pt2, ct2, dt2, _ = run_opencode_task(
            oc_env, sb, thinking_mode,
            "What was the project codename from the file you just read? Reply with just the codename.",
            session_id=sid,
        )
        record(results, {
            "harness": "opencode", "thinking": thinking_mode, "task": "multi-turn",
            "ok": rc1 == 0 and rc2 == 0 and "AURORA-7492" in text2,
            "wall_s": dt1 + dt2, "prompt_tok": pt1 + pt2, "comp_tok": ct1 + ct2,
            "detail": f"rc={rc1}/{rc2} sid={sid} out2={text2.strip()[:70]!r}",
        })


def main() -> int:
    if not SERVER_BIN.is_file():
        print(f"ERROR: server binary not found: {SERVER_BIN} (run cargo install --path phonon-cli --root .)", file=sys.stderr)
        return 2
    if not MODEL_PATH.is_file():
        print(f"ERROR: model pack not found: {MODEL_PATH}", file=sys.stderr)
        return 2

    modes = os.environ.get("PHONON_HARNESS_MODES", "on,off").split(",")
    results: list[dict] = []

    with tempfile.TemporaryDirectory(prefix="phonon-harness-") as tmp:
        work_root = Path(tmp)
        for mode in [m.strip() for m in modes if m.strip()]:
            srv_log = work_root / f"server-{mode}.log"
            prompt_label = "full-stock" if FULL_PROMPT else "minimal"
            print(f"=== Starting phonon serve (port={PORT}, context={CONTEXT}, thinking={mode}, prompt={prompt_label}) ===", flush=True)
            proc = start_server(mode, srv_log)
            try:
                run_api_checks(mode, results)
                run_harness_suite_for_mode(mode, work_root, results)
            finally:
                stop_server(proc)
                print(f"=== Stopped phonon serve (thinking={mode}) ===", flush=True)
                for line in srv_log.read_text(errors="replace").splitlines():
                    if "phonon-server: req=" in line or "error" in line.lower():
                        print(f"  [server] {line}", flush=True)

    print("\n=== Phonon Harness Test Summary ===")
    header = f"{'Harness':<10} {'Think':<6} {'Task':<30} {'Status':<6} {'Wall(s)':>8} {'Prompt':>8} {'Comp':>8} {'tok/s':>8}  Detail"
    print(header)
    print("-" * len(header))
    passed = 0
    for r in results:
        status = "PASS" if r["ok"] else "FAIL"
        if r["ok"]:
            passed += 1
        tps = (r["comp_tok"] / r["wall_s"]) if (r["wall_s"] > 0 and r["comp_tok"] > 0) else 0.0
        print(
            f"{r['harness']:<10} {r['thinking']:<6} {r['task']:<30} {status:<6} "
            f"{r['wall_s']:8.2f} {r['prompt_tok']:8d} {r['comp_tok']:8d} {tps:8.2f}  {r['detail']}"
        )
    print(f"\nTotal: {passed}/{len(results)} passed")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
