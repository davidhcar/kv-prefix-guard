#!/usr/bin/env python3
"""
Multi-Dimensional Sensitivity & Leave-One-Out Component Ablation Sweep for Paper 2 (kv-prefix-guard).

Runs against the exact compiled Rust/PyO3 `kv_prefix_guard` engine across:
  1. Block size sweep B in {16, 64, 128} tokens (64B, 256B, 512B blocks: vLLM / SGLang / OpenAI)
  2. Cached-read discount sweep alpha in {0.10, 0.25, 0.50} (Anthropic / Gemini / OpenAI tiers)
  3. Session horizon sweep T in {4, 8, 12, 16} turns
  4. Leave-one-out component ablation (Full kv-prefix-guard vs. w/o Canonical Tools,
     w/o Day-Anchored UTC, w/o Two-Zone Split, w/o Commit-Time Distillation)
"""

from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
OUT_PATH = BENCH_DIR.parent / "results" / "sensitivity_ablation_results.json"

sys.path.insert(0, str(BENCH_DIR))
import kv_prefix_guard as kpg  # type: ignore
from run_benchmarks import (  # type: ignore
    entropy_salience_prune,
    generate_html_app_turn,
    generate_long_horizon_turn,
    generate_mermaid_or_code_turn,
)

SYSTEM_BASE = (
    "You are a deterministic multimodal systems engineering assistant. "
    "Preserve all exported DOM selectors, state stores, function signatures, and diagram node IDs across turns."
)
TOOLS_RAW = json.dumps(
    [
        {
            "name": f"tool_{i:02d}",
            "type": "object",
            "properties": {"query": {"type": "string"}, "limit": {"type": "integer"}},
        }
        for i in range(1, 9)
    ]
)


def block_hashes(text: str, block_bytes: int) -> list[int]:
    raw = text.encode("utf-8")
    n = max(1, (len(raw) + block_bytes - 1) // block_bytes)
    out = []
    prev = b""
    for i in range(n):
        blk = raw[i * block_bytes : (i + 1) * block_bytes]
        h = hashlib.blake2b(prev + blk, digest_size=8).digest()
        out.append(int.from_bytes(h, "little"))
        prev = h
    return out


def hit_blocks(prev_text: str, curr_text: str, block_bytes: int) -> tuple[int, int]:
    a = block_hashes(prev_text, block_bytes)
    b = block_hashes(curr_text, block_bytes)
    hits = 0
    for x, y in zip(a, b):
        if x == y:
            hits += 1
        else:
            break
    return hits, len(a)


def run_config(
    n_trajectories: int = 120,
    horizon: int = 12,
    block_tokens: int = 64,
    alpha: float = 0.10,
    beta: float = 1.00,
    canonical_tools: bool = True,
    day_anchor: bool = True,
    two_zone: bool = True,
    commit_distill: bool = True,
    mode: str = "kv_prefix_guard",
) -> dict:
    block_bytes = block_tokens * 4
    rng = random.Random(4200 + horizon + block_tokens)
    tools_parsed = json.loads(TOOLS_RAW)
    canon_tools = kpg.py_canonicalize_tools_json(TOOLS_RAW)
    day_sys = SYSTEM_BASE + "\n[LIVE TEMPORAL CONTEXT: Date: 2026-11-16]"

    tot_hit = 0
    tot_elig = 0
    tot_tokens = 0
    tot_uncomp_tokens = 0
    tot_billed = 0.0

    for traj in range(n_trajectories):
        prev_prefix = ""
        history_parts: list[str] = []
        for t in range(1, horizon + 1):
            if traj % 3 == 0:
                art, _ = generate_html_app_turn(t, rng)
            elif traj % 3 == 1:
                art, _ = generate_mermaid_or_code_turn(t, rng)
            else:
                art, _ = generate_long_horizon_turn(t, rng)

            user_msg = f"Turn {t}: update layout and preserve contracts."
            mcp_ctx = f"[MCP_TOOL_TELEMETRY turn={t} p99={10 + t}ms]"

            # Tools header
            if canonical_tools and mode != "naive_dynamic":
                t_hdr = canon_tools
            else:
                mutated = list(reversed(tools_parsed)) if t % 2 == 1 else tools_parsed
                t_hdr = json.dumps(mutated, sort_keys=(t % 2 == 0))

            # System header
            if day_anchor and mode != "naive_dynamic":
                s_hdr = day_sys
            else:
                s_hdr = SYSTEM_BASE + f"\n[LIVE TIMESTAMP: 2026-11-16T21:{t:02d}:02Z]"

            if not two_zone:
                s_hdr = s_hdr + "\n" + mcp_ctx

            # History prefix
            if mode == "llmlingua":
                h_str = "\n".join(entropy_salience_prune(p, t, 0.45) for p in history_parts)
            else:
                h_str = "\n".join(history_parts)

            prefix = f"{t_hdr}\n{s_hdr}\n{h_str}"
            tail = f"{user_msg}\n{mcp_ctx}" if two_zone else user_msg

            p_toks = max(1, len(prefix) // 4)
            t_toks = max(1, len(tail) // 4)
            tot_tokens += p_toks + t_toks
            tot_uncomp_tokens += max(1, len(art) // 4)

            if t >= 2:
                h_b, e_b = hit_blocks(prev_prefix, prefix, block_bytes)
                tot_hit += h_b
                tot_elig += e_b
                hit_frac = h_b / e_b if e_b else 0.0
                cached_toks = int(p_toks * hit_frac)
                new_prefix_toks = p_toks - cached_toks
                tot_billed += beta * new_prefix_toks + alpha * cached_toks + t_toks
            else:
                tot_billed += beta * p_toks + t_toks

            prev_prefix = prefix
            committed = kpg.py_distill_turn_for_commit(art) if (commit_distill and mode == "kv_prefix_guard") else art
            history_parts.append(f"U:{user_msg}\nA:{committed}")

    return {
        "hit_rate_pct": round(100.0 * tot_hit / tot_elig, 1) if tot_elig else 0.0,
        "total_tokens": tot_tokens,
        "billed_cost": round(tot_billed, 1),
    }


def main() -> None:
    # 1. Block size sweep B in {16, 64, 128}
    block_sweep = {}
    for B in (16, 64, 128):
        uncomp = run_config(block_tokens=B, commit_distill=False, mode="uncompressed")
        ours = run_config(block_tokens=B, mode="kv_prefix_guard")
        llm = run_config(block_tokens=B, commit_distill=False, mode="llmlingua")
        block_sweep[str(B)] = {
            "uncompressed_hit_pct": uncomp["hit_rate_pct"],
            "ours_hit_pct": ours["hit_rate_pct"],
            "ours_rel_cost_pct": round(100.0 * ours["billed_cost"] / uncomp["billed_cost"], 1),
            "llmlingua_rel_cost_pct": round(100.0 * llm["billed_cost"] / uncomp["billed_cost"], 1),
        }

    # 2. Discount alpha sweep in {0.10, 0.25, 0.50}
    alpha_sweep = {}
    for alpha in (0.10, 0.25, 0.50):
        uncomp = run_config(alpha=alpha, commit_distill=False, mode="uncompressed")
        ours = run_config(alpha=alpha, mode="kv_prefix_guard")
        llm = run_config(alpha=alpha, commit_distill=False, mode="llmlingua")
        alpha_sweep[f"{alpha:.2f}"] = {
            "ours_rel_cost_pct": round(100.0 * ours["billed_cost"] / uncomp["billed_cost"], 1),
            "speedup_vs_uncomp": round(uncomp["billed_cost"] / ours["billed_cost"], 2),
            "llmlingua_rel_cost_pct": round(100.0 * llm["billed_cost"] / uncomp["billed_cost"], 1),
            "speedup_vs_llmlingua": round(llm["billed_cost"] / ours["billed_cost"], 2),
        }

    # 3. Horizon T sweep in {4, 8, 12, 16}
    horizon_sweep = {}
    for T in (4, 8, 12, 16):
        uncomp = run_config(horizon=T, commit_distill=False, mode="uncompressed")
        ours = run_config(horizon=T, mode="kv_prefix_guard")
        horizon_sweep[str(T)] = {
            "ours_hit_pct": ours["hit_rate_pct"],
            "ours_rel_cost_pct": round(100.0 * ours["billed_cost"] / uncomp["billed_cost"], 1),
            "speedup_vs_uncomp": round(uncomp["billed_cost"] / ours["billed_cost"], 2),
        }

    # 3b. Cache-write premium beta sweep in {1.00, 1.25} (at B=64, alpha=0.10, T=12)
    beta_sweep = {}
    for beta in (1.00, 1.25):
        uncomp = run_config(beta=beta, commit_distill=False, mode="uncompressed")
        ours = run_config(beta=beta, mode="kv_prefix_guard")
        llm = run_config(beta=beta, commit_distill=False, mode="llmlingua")
        beta_sweep[f"{beta:.2f}"] = {
            "ours_rel_cost_pct": round(100.0 * ours["billed_cost"] / uncomp["billed_cost"], 1),
            "speedup_vs_uncomp": round(uncomp["billed_cost"] / ours["billed_cost"], 2),
            "llmlingua_rel_cost_pct": round(100.0 * llm["billed_cost"] / uncomp["billed_cost"], 1),
            "speedup_vs_llmlingua": round(llm["billed_cost"] / ours["billed_cost"], 2),
        }

    # 4. Leave-one-out component ablation (at B=64, alpha=0.10, T=12)
    base_uncomp = run_config(commit_distill=False, mode="uncompressed")
    ablation_configs = {
        "full_kv_prefix_guard": run_config(canonical_tools=True, day_anchor=True, two_zone=True, commit_distill=True),
        "wo_canonical_tools": run_config(canonical_tools=False, day_anchor=True, two_zone=True, commit_distill=True),
        "wo_day_anchor_utc": run_config(canonical_tools=True, day_anchor=False, two_zone=True, commit_distill=True),
        "wo_two_zone_split": run_config(canonical_tools=True, day_anchor=True, two_zone=False, commit_distill=True),
        "wo_commit_distillation": run_config(canonical_tools=True, day_anchor=True, two_zone=True, commit_distill=False),
    }
    ablation = {}
    for name, res in ablation_configs.items():
        ablation[name] = {
            "hit_rate_pct": res["hit_rate_pct"],
            "rel_cost_pct": round(100.0 * res["billed_cost"] / base_uncomp["billed_cost"], 1),
            "token_reduction_vs_uncomp_pct": round(100.0 * (1.0 - res["total_tokens"] / base_uncomp["total_tokens"]), 1),
        }

    out = {
        "block_sweep": block_sweep,
        "alpha_sweep": alpha_sweep,
        "beta_sweep": beta_sweep,
        "horizon_sweep": horizon_sweep,
        "component_ablation": ablation,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
