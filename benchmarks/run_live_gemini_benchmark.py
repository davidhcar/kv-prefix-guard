#!/usr/bin/env python3
"""
Live Multi-Turn Prefix KV-Cache, TTFT & Functional Code-Edit Benchmark against Google Gemini API.

Measures real provider-reported `promptTokenCount`, `cachedContentTokenCount`,
wall-clock streaming Time-To-First-Token (TTFT in ms), and downstream multi-turn
TypeScript code-refinement contract validity across 4 context-management pipelines:
  1. Uncompressed Append-Only
  2. Naive Dynamic System/Tools (per-turn timestamp + unsorted JSON tool keys)
  3. Mid-Prefix Drop (LLMLingua-Style Shannon self-information salience pruner)
  4. kv-prefix-guard (Canonical [Tools]->[System] + Two-Zone + Commit-Time Distillation)

Supports both explicit Gemini CachedContent pinning (deterministic Zone-1 cache hits)
and implicit prefix caching fallback, over N=3 repeated trials per pipeline.
Reads GEMINI_API_KEY or GOOGLE_AI_STUDIO_API_KEY from environment or .env.local.
"""

from __future__ import annotations

import json
import os
import random
import statistics
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
ENV_PATH = BENCH_DIR.parent / ".env.local"
OUT_PATH = BENCH_DIR.parent / "results" / "live_gemini_results.json"

sys.path.insert(0, str(BENCH_DIR))
import kv_prefix_guard as kpg  # type: ignore  # Strict requirement: native Rust/PyO3 wheel
from run_benchmarks import (  # type: ignore
    entropy_salience_prune,
    generate_html_app_turn,
    generate_mermaid_or_code_turn,
)


def load_gemini_key() -> str:
    for env_var in ("GEMINI_API_KEY", "GOOGLE_AI_STUDIO_API_KEY"):
        val = os.environ.get(env_var, "").strip()
        if val:
            return val
    if ENV_PATH.exists():
        for line in ENV_PATH.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith("GOOGLE_AI_STUDIO_API_KEY="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise RuntimeError("Set GEMINI_API_KEY or GOOGLE_AI_STUDIO_API_KEY before running.")


def build_static_system_and_tools(canonical: bool = True, turn_idx: int = 0) -> str:
    """
    Constructs a realistic ~4,300-token agent system instruction + JSON tool-schema
    specification (comfortably above Gemini's 1,024/2,048-token caching thresholds).
    """
    tools = [
        {
            "name": f"mcp_tool_{i:02d}_query",
            "description": (
                f"Deterministic enterprise telemetry and repository inspection tool #{i:02d}. "
                "Accepts structured filter predicates, pagination cursors, schema projection lists, "
                "trace correlation IDs, and strict timeout bounds for reproducible multi-turn workflows."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "target_module": {"type": "string", "description": "Module path or service identifier"},
                    "metric_window": {"type": "string", "enum": ["5m", "1h", "24h", "7d"]},
                    "include_ast": {"type": "boolean", "description": "Return exported AST symbols"},
                    "max_rows": {"type": "integer", "minimum": 1, "maximum": 500},
                    "sort_order": {"type": "string", "enum": ["asc", "desc"]},
                    "trace_parent": {"type": "string", "description": "W3C traceparent correlation header"},
                },
                "required": ["target_module", "metric_window"],
            },
        }
        for i in range(1, 23)
    ]

    if not canonical:
        tools = list(reversed(tools)) if turn_idx % 2 == 1 else tools
        tool_json = json.dumps(tools, sort_keys=(turn_idx % 2 == 0))
        ts_header = f"[LIVE TEMPORAL CONTEXT: Timestamp: 2026-12-08T12:{30 + turn_idx:02d}:{10 + turn_idx * 7:02d}Z]"
    else:
        tool_json = kpg.py_canonicalize_tools_json(json.dumps(tools))
        ts_header = "[LIVE TEMPORAL CONTEXT: Date: 2026-12-08]"

    return (
        "You are an expert distributed systems engineer assisting with multi-turn HTML5, Mermaid, and TypeScript "
        "artifact refinements. Respond concisely in 1-2 sentences unless asked for a TypeScript function, "
        "preserving exact DOM #id selectors, state variable names, exported interfaces, and method signatures.\n"
        f"{ts_header}\n"
        "### REGISTERED TOOL SCHEMAS (CANONICAL WIRE CONTRACT)\n"
        f"{tool_json}\n"
    )


def create_explicit_cache(api_key: str, model: str, system_text: str, ttl: str = "300s") -> str | None:
    """Attempts to pin the immutable Zone-1 system+tools prefix via Gemini Explicit Context Caching."""
    url = f"https://generativelanguage.googleapis.com/v1beta/cachedContents?key={api_key}"
    body = {
        "model": f"models/{model}",
        "systemInstruction": {"parts": [{"text": system_text}]},
        "ttl": ttl,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            obj = json.loads(resp.read().decode("utf-8"))
            return obj.get("name")
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")[:200]
        print(f"    [Explicit cache unavailable ({e.code}): {err_body}] -> falling back to implicit cache", flush=True)
        return None


def delete_explicit_cache(api_key: str, cache_name: str | None) -> None:
    if not cache_name:
        return
    url = f"https://generativelanguage.googleapis.com/v1beta/{cache_name}?key={api_key}"
    req = urllib.request.Request(url, method="DELETE")
    try:
        with urllib.request.urlopen(req, timeout=15):
            pass
    except Exception:
        pass


def call_gemini_stream(
    api_key: str,
    model: str,
    system_text: str,
    contents: list[dict],
    cached_content_name: str | None = None,
    max_output_tokens: int = 96,
) -> dict:
    """Calls Gemini streamGenerateContent?alt=sse and measures real wall-clock TTFT + usageMetadata."""
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}"
        f":streamGenerateContent?alt=sse&key={api_key}"
    )
    body: dict = {
        "contents": contents,
        "generationConfig": {
            "maxOutputTokens": max_output_tokens,
            "temperature": 0.0,
        },
    }
    if cached_content_name:
        body["cachedContent"] = cached_content_name
    else:
        body["systemInstruction"] = {"parts": [{"text": system_text}]}

    payload = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    for attempt in range(5):
        t0 = time.perf_counter()
        ttft_ms = None
        output_chunks = []
        usage = {}
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line.startswith("data:"):
                        continue
                    chunk_str = line[5:].strip()
                    if not chunk_str or chunk_str == "[DONE]":
                        continue
                    obj = json.loads(chunk_str)
                    if ttft_ms is None:
                        ttft_ms = (time.perf_counter() - t0) * 1000.0
                    cands = obj.get("candidates", [])
                    if cands:
                        parts = cands[0].get("content", {}).get("parts", [])
                        for p in parts:
                            if not p.get("thought") and "text" in p:
                                output_chunks.append(p["text"])
                    if "usageMetadata" in obj:
                        usage = obj["usageMetadata"]
            break
        except urllib.error.HTTPError as e:
            if e.code in (429, 503) and attempt < 4:
                wait_s = 12 * (attempt + 1)
                print(f"    [{e.code} transient] waiting {wait_s}s before retry {attempt + 1}/4...", flush=True)
                time.sleep(wait_s)
                continue
            raise

    total_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "ttft_ms": round(ttft_ms or total_ms, 2),
        "total_ms": round(total_ms, 2),
        "prompt_tokens": int(usage.get("promptTokenCount", 0)),
        "cached_tokens": int(usage.get("cachedContentTokenCount", 0)),
        "output_tokens": int(usage.get("candidatesTokenCount", 0)),
        "response_text": "".join(output_chunks).strip(),
    }


def verify_functional_code_edit(response_text: str, required_symbols: list[str]) -> tuple[bool, int]:
    """Checks that Turn-6 generated TypeScript code preserves all cross-turn contracts & balanced braces."""
    low = response_text.lower()
    matched = sum(1 for s in required_symbols if s.lower() in low)
    has_fn = ("function " in low or "=>" in low) and ("{" in response_text and "}" in response_text)
    balanced = response_text.count("{") == response_text.count("}") and response_text.count("{") > 0
    return (matched == len(required_symbols) and has_fn and balanced), matched


def run_pipeline_trial(
    api_key: str,
    model: str,
    pipeline: str,
    trial_idx: int,
    run_salt: str,
    use_explicit_cache: bool,
) -> dict:
    """Runs one 6-turn multi-turn session against live Gemini API for one pipeline."""
    salt_header = f"\n[SESSION_NAMESPACE: {pipeline}_trial{trial_idx}_{run_salt}]\n"
    rng = random.Random(20261208 + trial_idx)

    a1, _ = generate_html_app_turn(1, rng)
    a2, _ = generate_mermaid_or_code_turn(2, rng)
    a3, _ = generate_mermaid_or_code_turn(3, rng)
    a4, _ = generate_html_app_turn(4, rng)
    a5, _ = generate_mermaid_or_code_turn(5, rng)

    required_t6_contracts = ["action-btn-1", "handleActionStep1", "simulationState1", "ShardConfig3"]

    t6_prompt = (
        "Write a concise TypeScript function `wireDiagnosticHook(cfg: ShardConfig3)` that looks up "
        "the Turn-1 button (`action-btn-1`), attaches a click listener invoking the Turn-1 handler "
        "from history, and reads the Turn-1 simulation state variable from history. Return only the function."
    )

    artifacts = [
        ("Build an interactive latency monitor app.", a1),
        ("Add a service topology Mermaid diagram.", a2),
        ("Implement the TypeScript scheduler module.", a3),
        ("Add a second HTML5 telemetry dashboard.", a4),
        ("Extend the Mermaid diagram for failover.", a5),
        (t6_prompt, ""),
    ]

    # Pin Zone-1 via Gemini Explicit Context Caching for all pipelines with an immutable system header
    # (100% fair: Uncompressed, LLMLingua-Style, and kv-prefix-guard all share identical Zone-1 pinning;
    # only Naive Dynamic cannot pin Zone-1 because its system/tool header mutates on every turn.)
    explicit_cache_name = None
    if use_explicit_cache and pipeline in ("uncompressed_append_only", "llmlingua_midprefix", "kv_prefix_guard"):
        static_sys = build_static_system_and_tools(canonical=True, turn_idx=1) + salt_header
        explicit_cache_name = create_explicit_cache(api_key, model, static_sys)

    history: list[dict] = []
    turns_log: list[dict] = []

    try:
        for idx, (user_prompt, asst_artifact) in enumerate(artifacts, start=1):
            canonical = pipeline != "naive_dynamic"
            sys_text = build_static_system_and_tools(canonical=canonical, turn_idx=idx) + salt_header

            if pipeline == "llmlingua_midprefix":
                outbound = []
                for msg in history:
                    if msg["role"] == "model":
                        pruned = entropy_salience_prune(msg["parts"][0]["text"], idx, target_ratio=0.45)
                        outbound.append({"role": "model", "parts": [{"text": pruned}]})
                    else:
                        outbound.append(msg)
                outbound.append({"role": "user", "parts": [{"text": user_prompt}]})
            else:
                outbound = list(history) + [{"role": "user", "parts": [{"text": user_prompt}]}]

            res = call_gemini_stream(
                api_key,
                model,
                sys_text,
                outbound,
                cached_content_name=explicit_cache_name,
                max_output_tokens=160 if idx == 6 else 64,
            )

            edit_ok = None
            matched_syms = None
            if idx == 6:
                edit_ok, matched_syms = verify_functional_code_edit(res["response_text"], required_t6_contracts)

            res["turn"] = idx
            res["edit_ok"] = edit_ok
            res["matched_contracts"] = matched_syms
            res["explicit_cache_used"] = explicit_cache_name is not None
            turns_log.append(res)
            print(
                f"  [{pipeline} t={trial_idx}] Turn {idx}: prompt={res['prompt_tokens']} "
                f"cached={res['cached_tokens']} ttft={res['ttft_ms']}ms"
                + (f" edit_ok={edit_ok} ({matched_syms}/{len(required_t6_contracts)})" if edit_ok is not None else ""),
                flush=True,
            )

            if asst_artifact:
                committed_asst = (
                    kpg.py_distill_turn_for_commit(asst_artifact)
                    if pipeline == "kv_prefix_guard"
                    else asst_artifact
                )
                history.append({"role": "user", "parts": [{"text": user_prompt}]})
                history.append({"role": "model", "parts": [{"text": committed_asst}]})

            time.sleep(2.0)
    finally:
        delete_explicit_cache(api_key, explicit_cache_name)

    eligible = turns_log[1:]
    tot_prompt = sum(t["prompt_tokens"] for t in eligible)
    tot_cached = sum(t["cached_tokens"] for t in eligible)
    hit_rate_pct = (100.0 * tot_cached / tot_prompt) if tot_prompt > 0 else 0.0
    billed_025 = sum((t["prompt_tokens"] - t["cached_tokens"]) + 0.25 * t["cached_tokens"] for t in eligible)
    billed_010 = sum((t["prompt_tokens"] - t["cached_tokens"]) + 0.10 * t["cached_tokens"] for t in eligible)
    ttfts = [t["ttft_ms"] for t in eligible]

    return {
        "trial": trial_idx,
        "explicit_cache_used": explicit_cache_name is not None,
        "turns": turns_log,
        "summary_turns_2_to_6": {
            "total_prompt_tokens": tot_prompt,
            "total_cached_tokens": tot_cached,
            "live_cache_hit_rate_pct": round(hit_rate_pct, 1),
            "median_ttft_ms": round(statistics.median(ttfts), 1),
            "mean_ttft_ms": round(statistics.mean(ttfts), 1),
            "billed_units_alpha_025": round(billed_025, 1),
            "billed_units_alpha_010": round(billed_010, 1),
            "turn6_edit_ok": turns_log[-1]["edit_ok"],
            "turn6_contracts_matched": turns_log[-1]["matched_contracts"],
        },
    }


def main() -> None:
    api_key = load_gemini_key()
    model = sys.argv[1] if len(sys.argv) > 1 else "gemini-2.5-flash"
    n_trials = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    use_explicit = (sys.argv[3].lower() != "implicit") if len(sys.argv) > 3 else True
    run_salt = str(int(time.time()))

    print(
        f"Running live Gemini validation: model={model}, trials={n_trials}, "
        f"explicit_cache={use_explicit}, native_kpg=True",
        flush=True,
    )

    pipelines = [
        "uncompressed_append_only",
        "naive_dynamic",
        "llmlingua_midprefix",
        "kv_prefix_guard",
    ]

    raw_trials: dict[str, list[dict]] = {p: [] for p in pipelines}
    for trial in range(1, n_trials + 1):
        for p in pipelines:
            print(f"\n=== Trial {trial}/{n_trials} | Pipeline: {p} ===", flush=True)
            raw_trials[p].append(run_pipeline_trial(api_key, model, p, trial, run_salt, use_explicit))

    # Aggregate across trials
    agg: dict[str, dict] = {}
    for p in pipelines:
        summaries = [tr["summary_turns_2_to_6"] for tr in raw_trials[p]]
        all_ttfts = [t["ttft_ms"] for tr in raw_trials[p] for t in tr["turns"][1:]]
        tot_prompt = sum(s["total_prompt_tokens"] for s in summaries)
        tot_cached = sum(s["total_cached_tokens"] for s in summaries)
        b025 = sum(s["billed_units_alpha_025"] for s in summaries)
        b010 = sum(s["billed_units_alpha_010"] for s in summaries)
        edit_pass = sum(1 for s in summaries if s["turn6_edit_ok"])
        contracts_matched = sum(int(s["turn6_contracts_matched"] or 0) for s in summaries)
        agg[p] = {
            "trials": raw_trials[p],
            "aggregate": {
                "mean_prompt_tokens": round(tot_prompt / n_trials, 1),
                "mean_cached_tokens": round(tot_cached / n_trials, 1),
                "live_cache_hit_rate_pct": round(100.0 * tot_cached / max(1, tot_prompt), 1),
                "median_ttft_ms": round(statistics.median(all_ttfts), 1),
                "mean_ttft_ms": round(statistics.mean(all_ttfts), 1),
                "std_ttft_ms": round(statistics.stdev(all_ttfts), 1) if len(all_ttfts) > 1 else 0.0,
                "mean_billed_alpha_025": round(b025 / n_trials, 1),
                "mean_billed_alpha_010": round(b010 / n_trials, 1),
                "turn6_edit_pass_rate": f"{edit_pass}/{n_trials}",
                "turn6_contract_recall_pct": round(100.0 * contracts_matched / (4 * n_trials), 1),
            },
        }

    base_025 = agg["uncompressed_append_only"]["aggregate"]["mean_billed_alpha_025"]
    base_010 = agg["uncompressed_append_only"]["aggregate"]["mean_billed_alpha_010"]
    for p in pipelines:
        a = agg[p]["aggregate"]
        a["relative_billed_cost_pct_alpha_025"] = round(100.0 * a["mean_billed_alpha_025"] / base_025, 1)
        a["relative_billed_cost_pct_alpha_010"] = round(100.0 * a["mean_billed_alpha_010"] / base_010, 1)

    payload = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "provider": "Google Gemini API (v1beta streamGenerateContent?alt=sse)",
        "model": model,
        "native_kpg": True,
        "n_trials": n_trials,
        "turns_per_session": 6,
        "pipelines": agg,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("\n=== AGGREGATE SUMMARY ===")
    for p in pipelines:
        print(p, json.dumps(agg[p]["aggregate"]))


if __name__ == "__main__":
    main()
