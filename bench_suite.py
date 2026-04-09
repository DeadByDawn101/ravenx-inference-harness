#!/usr/bin/env python3
"""
RavenX Benchmark Suite
========================
Runs a full comparison: Full Attention vs TriAttention across all
RavenX models, outputs a markdown table.

Usage:
  python bench_suite.py
  python bench_suite.py --models gemma-4-E4B-mlx-4bit --budgets 1024 2048 4096
  python bench_suite.py --output results.md

Author: RavenX AI — April 2026
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path


RAVENX_MODELS = [
    "deadbydawn101/gemma-4-E4B-mlx-4bit",
    "deadbydawn101/gemma-4-E4B-Agentic-Opus-Reasoning-GeminiCLI-mlx-4bit",
    "deadbydawn101/gemma-4-E2B-Heretic-Uncensored-mlx-4bit",
    "deadbydawn101/gemma-4-21b-REAP-Tool-Calling-mlx-4bit",
]

BENCH_PROMPT = (
    "Solve step by step: find all critical points of f(x) = x^3 - 3x^2 + 2x "
    "and classify each. Then compute the definite integral from 0 to 3."
)


def run_one(model: str, triattention: bool, kv_budget: int) -> dict:
    cmd = [
        sys.executable, "run.py",
        "--model", model,
        "--bench",
        "--max-tokens", "512",
        "--no-stream",
    ]
    if triattention:
        cmd += ["--triattention", "--kv-budget", str(kv_budget)]

    t0 = time.perf_counter()
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    elapsed = time.perf_counter() - t0

    # Parse throughput from output
    tps = 0.0
    mem_mb = 0.0
    for line in (result.stdout + result.stderr).splitlines():
        if "Throughput:" in line:
            try:
                tps = float(line.split("Throughput:")[1].strip().split()[0])
            except Exception:
                pass
        if "Peak Memory:" in line:
            try:
                mem_mb = float(line.split("Peak Memory:")[1].strip().split()[0])
            except Exception:
                pass

    return {
        "model": model.split("/")[-1],
        "method": f"TriAttention({kv_budget})" if triattention else "Full",
        "tps": tps,
        "mem_mb": mem_mb,
        "ok": result.returncode == 0,
        "wall_s": elapsed,
    }


def render_markdown(results: list[dict]) -> str:
    lines = [
        "# RavenX Inference Benchmark Results",
        "",
        f"Generated: {time.strftime('%Y-%m-%d %H:%M PDT')}",
        "",
        "| Model | Method | tok/s | Memory (MB) |",
        "|-------|--------|------:|------------:|",
    ]
    for r in results:
        status = "✅" if r["ok"] else "❌"
        lines.append(f"| {r['model'][:40]} | {r['method']} | {r['tps']:.1f} | {r['mem_mb']:.0f} |")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="*", default=RAVENX_MODELS)
    p.add_argument("--budgets", nargs="*", type=int, default=[2048])
    p.add_argument("--output", default=None)
    p.add_argument("--skip-full", action="store_true")
    args = p.parse_args()

    results = []
    for model in args.models:
        if not args.skip_full:
            print(f"[bench] {model} — Full Attention ...", flush=True)
            results.append(run_one(model, triattention=False, kv_budget=0))
        for budget in args.budgets:
            print(f"[bench] {model} — TriAttention budget={budget} ...", flush=True)
            results.append(run_one(model, triattention=True, kv_budget=budget))

    md = render_markdown(results)
    print(md)
    if args.output:
        Path(args.output).write_text(md)
        print(f"\n[bench] results written to {args.output}")


if __name__ == "__main__":
    main()
