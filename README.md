# mini-inference-engine

An LLM inference engine built from scratch in PyTorch, to understand and measure what makes model serving fast: KV cache management, paged memory, continuous batching, and the overhead around every decode step.

**Status:** Day 1 baseline done.

## Goals

- [ ] Own Qwen3 forward pass with a KV cache, verified token for token against Hugging Face
- [ ] Paged KV cache (block manager) and a continuous batching scheduler
- [ ] Benchmark harness comparing against Hugging Face `generate()` and vLLM
- [ ] Cut per-step overhead (CUDA graphs) and add prefix caching
- [ ] Simple OpenAI-compatible HTTP API
- [ ] Experiment: KV cache tiering between GPU and CPU memory for small GPUs

## Setup

- **Model:** Qwen/Qwen3-0.6B (28 layers, 16 query heads, 8 KV heads, head_dim 128)
- **GPU runs:** Google Colab, Tesla T4 (15 GB, fp16)
- **Local development:** CPU only, for the scheduler and memory-management logic and their unit tests

## Day 1: Hugging Face baseline

Hugging Face `generate()`, greedy decoding, 128 prompt tokens + 128 generated tokens, two full-length warmup runs, median of 3 runs.

| Batch size | ms per decode step | Generated tokens/sec | Peak GPU memory |
|---:|---:|---:|---:|
| 1 | 46.4 | 21.5 | 1.23 GB |
| 4 | 47.4 | 84.5 | 1.34 GB |
| 16 | 50.4 | 317.7 | 1.72 GB |
| 32 | 49.3 | 649.0 | 2.25 GB |

**What this shows:**

- Time per step stays almost flat from batch 1 to 32. Reading the 1.19 GB of weights once per step should take about 4 ms on a T4 (~320 GB/s), but each step takes ~46 to 50 ms. Decoding here is limited by CPU and kernel-launch overhead, not by the GPU.
- The KV cache costs 112 KiB per token (28 layers x 2 x 8 heads x 128 x 2 bytes). That predicts 0.94 GB at batch 32 x 256 tokens; measured usage above the weights was 1.06 GB.

Raw numbers and the greedy reference tokens used for correctness tests: [`benchmarks/hf_baseline.json`](benchmarks/hf_baseline.json). Notebook: [`notebooks/day1_baseline.ipynb`](notebooks/day1_baseline.ipynb).

## Repository layout

```
benchmarks/   measured results (JSON)
notebooks/    Colab notebooks for GPU runs
notes/        reading notes and design notes
```
