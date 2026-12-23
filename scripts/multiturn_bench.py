#!/usr/bin/env python3
"""Multi-turn agent TTFT benchmark (coding-agent style: long system prompt + 12 tools).

Launches a Phonon server, then runs several short conversations that share one large
system prompt and tool list (about 28.5K prompt tokens), adding a short user turn each
time. Reports time-to-first-token per turn so prompt-prefix reuse is visible.

Example:
  scripts/multiturn_bench.py --bin bin/phonon --model <pack> --tokenizer <dir> \
      --label prefix-cache-on --out /tmp/mt
"""
from __future__ import annotations

import argparse
import http.client
import json
import os
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench  # noqa: E402

TOOLS = [
    ("read", "Read a file from the local filesystem. Returns numbered lines. Use offset and limit for large files.", {"filePath": "string", "offset": "integer", "limit": "integer"}),
    ("write", "Write a file to the local filesystem, overwriting any existing file at that path.", {"filePath": "string", "content": "string"}),
    ("edit", "Perform an exact string replacement in a file. Fails when oldString is not unique unless replaceAll is set.", {"filePath": "string", "oldString": "string", "newString": "string", "replaceAll": "boolean"}),
    ("bash", "Execute a shell command in a persistent session with an optional timeout in milliseconds.", {"command": "string", "timeout": "integer", "description": "string"}),
    ("glob", "Fast file pattern matching that returns matching paths sorted by modification time.", {"pattern": "string", "path": "string"}),
    ("grep", "Search file contents with a regular expression and return matching files and lines.", {"pattern": "string", "path": "string", "include": "string"}),
    ("list", "List files and directories in a given path, with optional ignore globs.", {"path": "string", "ignore": "array"}),
    ("webfetch", "Fetch a URL and return its content as markdown, text or html.", {"url": "string", "format": "string", "timeout": "integer"}),
    ("todowrite", "Create and update a structured task list for the current session.", {"todos": "array"}),
    ("todoread", "Read the current task list for the session.", {}),
    ("task", "Launch a sub-agent to handle a complex multi-step task autonomously.", {"description": "string", "prompt": "string", "subagent_type": "string"}),
    ("patch", "Apply a unified diff patch to one or more files in the workspace.", {"patchText": "string"}),
]

USER_TURNS = [
    "Look at src/main.rs and tell me briefly what the program does.",
    "Add a --verbose flag that prints each step. Keep it short.",
    "Now run the tests and summarize any failures in one line.",
    "Great, commit the change with a short message.",
]


def tool_specs() -> list[dict]:
    out = []
    for name, desc, params in TOOLS:
        props = {k: {"type": v, "description": f"The {k} argument for {name}."} for k, v in params.items()}
        out.append({
            "type": "function",
            "function": {
                "name": name,
                "description": desc + " " + " ".join(
                    f"Guideline {i}: prefer {name} over ad-hoc alternatives when the task matches case {i}." for i in range(12)
                ),
                "parameters": {"type": "object", "properties": props, "required": list(params)[:1]},
            },
        })
    return out


def system_prompt(target_words: int) -> str:
    head = (
        "You are an interactive coding agent running in a terminal. Use the available tools to help the user with "
        "software engineering tasks. Be concise, follow the repository conventions, and verify your changes.\n\n"
    )
    return head + bench.make_seeded_text(target_words, 7, suffix="")


def stream_ttft(port: int, payload: dict) -> tuple[float, str, int]:
    body = json.dumps(payload)
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
    t0 = time.perf_counter()
    conn.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
    resp = conn.getresponse()
    if resp.status != 200:
        raise RuntimeError(f"HTTP {resp.status}: {resp.read()[:300]!r}")
    ttft = None
    content = []
    n_chunks = 0
    for raw in resp:
        line = raw.decode("utf-8", "replace").strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            break
        try:
            obj = json.loads(data)
        except json.JSONDecodeError:
            continue
        for ch in obj.get("choices", []):
            d = ch.get("delta") or {}
            if d.get("content") or d.get("reasoning_content") or d.get("tool_calls"):
                if ttft is None:
                    ttft = (time.perf_counter() - t0) * 1000.0
                n_chunks += 1
                if d.get("content"):
                    content.append(d["content"])
    conn.close()
    return (ttft if ttft is not None else float("nan")), "".join(content), n_chunks


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bin", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--tokenizer", default=None)
    p.add_argument("--label", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--context", type=int, default=131072)
    p.add_argument("--system-words", type=int, default=18350)
    p.add_argument("--conversations", type=int, default=3)
    p.add_argument("--turns", type=int, default=3)
    p.add_argument("--max-tokens", type=int, default=32)
    p.add_argument("--serve-arg", action="append", default=[])
    a = p.parse_args()

    port = bench.find_free_port()
    cmd = [a.bin, "serve", "--model", a.model, "--host", "127.0.0.1", "--port", str(port), "--context", str(a.context)]
    if a.tokenizer:
        cmd += ["--tokenizer", a.tokenizer]
    cmd += a.serve_arg
    proc, lines, _ = bench.start_server(cmd, port, {}, run_label=a.label)
    results = []
    try:
        sysmsg = system_prompt(a.system_words)
        tools = tool_specs()
        for conv in range(a.conversations):
            msgs = [{"role": "system", "content": sysmsg}]
            for turn in range(a.turns):
                msgs.append({"role": "user", "content": f"[session {conv}] " + USER_TURNS[turn % len(USER_TURNS)]})
                payload = {"model": "phonon", "messages": msgs, "tools": tools, "stream": True,
                           "max_tokens": a.max_tokens, "temperature": 0}
                ttft, content, _ = stream_ttft(port, payload)
                time.sleep(0.3)
                log = [l for l in lines if "phonon-server: req=" in l]
                last = log[-1] if log else ""
                fields = dict(kv.split("=", 1) for kv in last.split() if "=" in kv)
                rec = {"conversation": conv, "turn": turn + 1, "ttft_ms": round(ttft, 1),
                       "prompt_tok": int(fields.get("prompt_tok", 0)), "cached_tok": int(fields.get("cached_tok", 0) or 0)}
                print(json.dumps(rec), flush=True)
                results.append(rec)
                msgs.append({"role": "assistant", "content": content or "OK."})
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except Exception:
            proc.kill()

    first = [r["ttft_ms"] for r in results if r["conversation"] == 0 and r["turn"] == 1]
    later = [r["ttft_ms"] for r in results if r["turn"] > 1]
    new_sessions = [r["ttft_ms"] for r in results if r["conversation"] > 0 and r["turn"] == 1]
    summary = {
        "label": a.label,
        "cold_turn1_ttft_ms": first[0] if first else None,
        "followup_turn_ttft_ms_median": round(statistics.median(later), 1) if later else None,
        "new_session_turn1_ttft_ms_median": round(statistics.median(new_sessions), 1) if new_sessions else None,
        "prompt_tok_turn1": results[0]["prompt_tok"] if results else None,
        "turns": results,
    }
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{a.label}.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "turns"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
