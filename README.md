# RavenX Inference Harness

> One-command inference for RavenX mlx-lm models with TriAttention KV compression stacking.

Built on the day our MLX port was merged into TriAttention (MIT + NVIDIA) — PR #1 authored by @DeadByDawn101.

---

## What's in here

| File | Purpose |
|---|---|
| `run.py` | CLI inference runner with TriAttention + TurboQuant stacking |
| `serve.py` | OpenAI-compatible local inference server (works with OpenClaw) |
| `bench_suite.py` | Full benchmark matrix across all RavenX models |

---

## Quick Start

```bash
# Install deps
pip install mlx-lm

# Optional: TriAttention compression
pip install git+https://github.com/WeianMao/triattention.git

# Run inference
python run.py --model deadbydawn101/gemma-4-E4B-mlx-4bit \
  --prompt "Solve AIME 2025 Problem 1 step by step"

# With TriAttention (10.7x KV memory reduction)
python run.py --model deadbydawn101/gemma-4-E4B-mlx-4bit \
  --prompt "Solve AIME 2025 Problem 1 step by step" \
  --triattention --kv-budget 2048

# Benchmark
python run.py --model deadbydawn101/gemma-4-E4B-mlx-4bit --bench --triattention
```

---

## Local Server (OpenClaw Compatible)

```bash
# Start server
python serve.py --model deadbydawn101/gemma-4-E4B-mlx-4bit --triattention

# Test it
curl http://localhost:8765/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"ravenx","messages":[{"role":"user","content":"Hello"}]}'

# Point OpenClaw at it:
# Custom Provider → http://localhost:8765/v1
```

---

## RavenX Models

| Model | Downloads | Focus |
|---|---|---|
| [gemma-4-E4B-mlx-4bit](https://huggingface.co/deadbydawn101/gemma-4-E4B-mlx-4bit) | 2k+ | Base |
| [gemma-4-E4B-Agentic-Opus-Reasoning-GeminiCLI-mlx-4bit](https://huggingface.co/deadbydawn101/gemma-4-E4B-Agentic-Opus-Reasoning-GeminiCLI-mlx-4bit) | 2k+ | Agentic reasoning |
| [gemma-4-E2B-Heretic-Uncensored-mlx-4bit](https://huggingface.co/deadbydawn101/gemma-4-E2B-Heretic-Uncensored-mlx-4bit) | 1.9k+ | Uncensored |
| [gemma-4-21b-REAP-Tool-Calling-mlx-4bit](https://huggingface.co/deadbydawn101/gemma-4-21b-REAP-Tool-Calling-mlx-4bit) | 489+ | Tool calling |

---

## TriAttention + TurboQuant Stacking

Stack both compression methods for maximum efficiency:

```python
from mlx_lm import load
from triattention.mlx import apply_triattention_mlx

# Load TurboQuant 4-bit model (auto TurboQuant via -mlx-4bit weights)
model, tokenizer = load("deadbydawn101/gemma-4-E4B-mlx-4bit")

# Stack TriAttention KV eviction on top
apply_triattention_mlx(model, kv_budget=2048)

# Result: ~50x combined compression vs full fp16 baseline
```

---

## Credits

- TriAttention: MIT + NVIDIA (Weian Mao, Xi Lin, Wei Huang et al.)
- MLX port: [@DeadByDawn101](https://github.com/DeadByDawn101) (RavenX AI) — PR #1
- TurboQuant: RavenX AI

---

*Built by RavenX AI 🖤*
