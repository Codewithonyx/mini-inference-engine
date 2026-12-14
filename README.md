# mini-inference-engine

An LLM serving engine built from scratch in PyTorch: a hand-written Qwen3 forward pass, a paged KV cache, a continuous-batching scheduler with preemption, and an OpenAI-compatible HTTP API, plus a benchmark against Hugging Face `generate()` on a Tesla T4.

The goal was to understand, and measure, what makes model serving fast.

## What's inside

| Component | File | What it does |
|---|---|---|
| Model | `engine/model.py` | Qwen3 (RMSNorm, RoPE, grouped-query attention with per-head q/k norm, SwiGLU MLP, tied embeddings). Tested layer by layer against Hugging Face (max difference under 1e-4 in float32). |
| Paged KV cache | `engine/block_manager.py`, `engine/paged.py` | GPU memory for keys/values is split into fixed 16-token blocks. Each request owns a block table; nothing is reserved ahead of time and freed blocks are always reusable. |
| Scheduler | `engine/scheduler.py` | Continuous batching: requests join and leave the running batch at every step. Prefill has priority; when blocks run out, the newest request is preempted and later recomputed. |
| Engine | `engine/engine.py` | Sizes the KV pool from free GPU memory, builds paged attention metadata each step, samples (greedy or temperature). |
| API | `engine/server.py` | `POST /v1/completions` (OpenAI format). A single background thread owns the engine, so concurrent HTTP requests are batched together. |

## Correctness

Every request must get exactly the tokens it would get running alone, whatever the engine does internally (paging, batching with other requests, preemption and recomputation). The tests check that, plus each building block against Hugging Face:

```bash
pytest -m "not real" -v     # tiny random Qwen3, runs on CPU in seconds (and on GPU if present)
pytest -m real -v           # real Qwen3-0.6B on CPU (~1.5 GB download, ~5 GB RAM)
```

## Results

> GPU numbers come from `notebooks/engine_gpu_run.ipynb` on a Colab T4 and are saved in `benchmarks/engine_vs_hf.json`. *(Pending: run the notebook and fill this in.)*

### Day 1: why a serving engine is needed

Hugging Face `generate()`, Qwen3-0.6B, Tesla T4, fp16, 128 prompt + 128 generated tokens, median of 3 runs:

| Batch size | ms per decode step | Generated tokens/sec | Peak GPU memory |
|---:|---:|---:|---:|
| 1 | 46.4 | 21.5 | 1.23 GB |
| 4 | 47.4 | 84.5 | 1.34 GB |
| 16 | 50.4 | 317.7 | 1.72 GB |
| 32 | 49.3 | 649.0 | 2.25 GB |

- Time per step stays almost flat from batch 1 to 32. Reading the 1.19 GB of weights once per step should take about 4 ms on a T4 (~320 GB/s), but each step takes ~46 to 50 ms: decoding is limited by CPU and kernel-launch overhead, not by the GPU. Batching more requests per step is nearly free throughput.
- The KV cache costs 112 KiB per token (28 layers x 2 x 8 KV heads x 128 x 2 bytes). That predicts 0.94 GB at batch 32 x 256 tokens; measured usage above the weights was 1.06 GB.

## Design notes and limitations

- **Attention over pages uses a gather.** Each decode step copies every sequence's blocks into a padded tensor, then calls PyTorch's `scaled_dot_product_attention` with a mask. Correct and simple, but it reads the KV cache twice. vLLM and SGLang use a custom kernel that reads blocks in place.
- **Prefills run one request at a time** (prompts have different lengths). Packing them into one call would cut overhead.
- **No CUDA graphs yet**, so per-step CPU overhead remains.

## Next steps

- [ ] Triton paged-attention decode kernel (remove the gather)
- [ ] CUDA graphs for the decode step
- [ ] Prefix caching (share blocks between requests with the same prompt prefix)
- [ ] KV cache offload to CPU memory for small GPUs

## Repository layout

```
engine/       model, paged KV cache, scheduler, engine, HTTP server
tests/        correctness tests against Hugging Face
scripts/      GPU checks and the benchmark (run on Colab)
benchmarks/   measured results (JSON + chart)
notebooks/    Colab notebooks (Day 1 baseline, full GPU run)
notes/        reading notes
```

## Running it

```bash
pip install -r requirements.txt
python -m engine.server --model Qwen/Qwen3-0.6B --port 8000      # needs a GPU
curl localhost:8000/v1/completions -H "Content-Type: application/json" \
     -d '{"prompt": "The capital of France is", "max_tokens": 20}'
```
