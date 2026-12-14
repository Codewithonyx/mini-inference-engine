# Walkthrough: how this engine works

Read this top to bottom with the code open next to it. Budget about 3 hours. By the end you should be able to explain every file without notes and answer the questions in the last section out loud.

Suggested order: sections 1 and 2 (the big picture), then each file in the order listed, running its tests as you go.

---

## 1. The big picture

An LLM generates text one token at a time. Each new token needs attention over every token before it, so the model keeps the **keys and values** (K, V) of past tokens in a **KV cache** instead of recomputing them.

Serving many users at once raises three problems, and each one maps to a file:

| Problem | Solution | File |
|---|---|---|
| The GPU is mostly idle when you generate for one user (Day 1: 46 ms per step at batch 1 against a ~4 ms memory floor) | Run many requests in the same forward pass | `scheduler.py`, `engine.py` |
| Requests have different lengths, so a fixed batch wastes work waiting for its longest member | **Continuous batching**: requests join and leave the batch at every step | `scheduler.py` |
| Reserving a max-length KV buffer per request wastes most of the memory | **Paged KV cache**: fixed-size blocks handed out on demand | `block_manager.py`, `paged.py` |

## 2. Life of one request

1. `engine.add_request(prompt_ids, params)` wraps it in a `Sequence` and puts it in the scheduler's **waiting** queue.
2. Next `engine.step()`: the scheduler sees waiting work and free blocks, so it **admits** it. The block manager gives it `ceil(len(prompt) / 16)` blocks; their ids form its **block table**.
3. **Prefill**: the whole prompt goes through the model in one call. In every layer, attention writes each token's K and V into the pool at that token's **slot** (block id x 16 + offset). The last position's logits give the first new token.
4. **Decode** (every later step): the request feeds its newest token together with every other running request. Attention writes the new K, V into its slot, gathers the request's whole history from its blocks, and attends over it.
5. When the newest token crosses into a new block, the scheduler appends a block first. If none are free, the newest running request is **preempted**: its blocks are freed and it goes back to the front of the waiting queue. Later it is re-prefilled from prompt plus everything it already generated, so its output is unchanged.
6. When it reaches `max_tokens` (or EOS), its blocks return to the free list and `generate()` returns its tokens.

---

## 3. File by file

### `engine/config.py`, `engine/weights.py` (plumbing)
- Reads Qwen3's hyperparameters from the Hugging Face config.
- Our module names match Hugging Face's, so loading weights is just stripping the `model.` prefix. `assign=True` makes our parameters point at the same tensors, so there is one copy in memory.
- `lm_head.weight` is skipped: Qwen3-0.6B **ties** the output layer to the input embedding.

### `engine/model.py` (the transformer)
Read it top to bottom:
- **RMSNorm**: `x / sqrt(mean(x^2) + eps) * weight`. Done in float32 because squaring float16 values can overflow.
- **RoPE**: positions are encoded by rotating pairs of dimensions by angle `position * inv_freq[i]`. After rotation, `q . k` depends on the *distance* between the two tokens. Qwen pairs dimension i with i + D/2 ("half split"), hence `rotate_half`.
- **Attention**: q gets 16 heads, k and v only 8 (**grouped-query attention**: pairs of query heads share one KV head, which halves the KV cache). Qwen3 also RMS-normalises each q and k head before RoPE. `enable_gqa=True` lets PyTorch handle the 16-vs-8 sharing.
- **Causal mask**: during prefill, token t may only see tokens up to t. During decode the one new token may see everything, so no mask.
- **The key design idea**: attention does not know how K and V are stored. It calls `kv_cache.attend(layer, q, k, v)`. `KVCache` (simple, contiguous) and `PagedAttentionContext` (paged) both implement it, so one model serves both paths.
- `last_only=True`: prefill only needs the last position's logits. Full logits for a 500-token prompt would be 500 x 151,936 values.

Tests: `pytest tests/test_model.py -v`. `test_each_layer_matches` compares every layer's output against Hugging Face's.

### `engine/generate.py` (the simplest loop)
Prefill once, then one token at a time with a contiguous `KVCache`. It is the **reference**: the paged engine must produce exactly these tokens.

### `engine/sequence.py`
A request: prompt, generated tokens, status (waiting / running / finished), block table, sampling settings.

### `engine/block_manager.py` (paged memory, the OS analogy)
- A free list of block ids, like an OS handing out memory pages.
- `slot(seq, position)` = `block_table[position // 16] * 16 + position % 16`. This is address translation, like a page table.
- Waste is at most one partly filled block per request. All blocks are the same size, so there is no external fragmentation.

### `engine/paged.py` (storage and paged attention)
- `PagedKVPool`: per layer, one preallocated `[num_blocks * 16, 8 heads, 128]` tensor for K and one for V. Allocated once at startup and never resized.
- `PagedAttentionContext.attend`:
  - prefill: write K, V to the request's slots, causal attention within the prompt.
  - decode: write the new token's K, V, then **gather** each request's slots into a padded `[B, max_len]` tensor, mask the padding, attend.
- Limitation to know: the gather copies the history every step. Production engines use a kernel that reads blocks in place (a natural next step: a Triton kernel).

### `engine/scheduler.py` (continuous batching)
- Each step is either a **prefill** batch (admit waiting requests while the sequence cap, the token budget and free blocks allow) or a **decode** batch (every running request generates one token).
- Prefill has priority so new requests start quickly.
- The **watermark** keeps about 1% of blocks free when admitting, so running requests can grow without immediately preempting each other.
- **Preemption by recompute**: evict the newest request, free its blocks, put it at the front of the queue. Recomputing costs a prefill, but it needs no CPU memory (the alternative, swapping, copies blocks to CPU RAM).

### `engine/engine.py` (putting it together)
- Sizes the pool from free GPU memory: `free - safety margin - activation reserve`, divided by bytes per block (16 tokens x 112 KiB = 1.75 MiB).
- `step()`: schedule, build the attention metadata (slots to write, slots to read, mask), one forward pass, sample, retire finished requests.
- Decode positions differ per request, which is why the model accepts `[B, T]` positions.

### `engine/server.py` (the API)
- FastAPI endpoint `POST /v1/completions` in OpenAI's response format.
- One background thread owns the engine. The scheduler's queues and block lists are not safe to change from many threads at once, and one batched step serves every user anyway. HTTP handlers put requests in a queue and wait on a future, so concurrent users end up in the same batch automatically.

### `scripts/benchmark.py` (the experiment)
- Same model, same GPU, same requests for both systems. Prompts are random token ids because content does not change speed.
- Hugging Face uses static batches of 32: each batch is padded to its longest prompt and runs until its longest output finishes.
- Two workloads: **mixed** lengths (realistic, where continuous batching should win) and **uniform** lengths (static batching's best case). Report both, honestly.

---

## 4. Numbers to know cold

- Qwen3-0.6B: 28 layers, 16 query heads, 8 KV heads, head_dim 128, hidden 1024, vocab 151,936, about 0.6B parameters, 1.19 GB in fp16.
- KV cache per token: 2 x 28 x 8 x 128 x 2 bytes = **112 KiB**. One 16-token block = 1.75 MiB.
- T4: 16 GB memory (15 GB usable), ~320 GB/s bandwidth, no bf16, no FlashAttention-2.
- Day 1: Hugging Face takes ~46 to 50 ms per decode step at any batch size from 1 to 32; the memory-bandwidth floor is ~4 ms.
- Your benchmark results: fill these in from `benchmarks/engine_vs_hf.json`.

---

## 5. Questions to answer out loud

Try each one before reading the hint.

1. **Why is decoding memory-bandwidth bound, and why does batching help?**
   *Hint: every step reads all weights once, whatever the batch size.*
2. **What exactly is stored in the KV cache, and why don't queries need caching?**
   *Hint: a past token's q is never used again.*
3. **Walk through the three kinds of memory waste with contiguous allocation, and how paging fixes each.**
   *Hint: reservation, internal fragmentation, external fragmentation.*
4. **What is a block table? How do you find the K vector of token 37 in layer 5?**
   *Hint: block_table[37 // 16], offset 37 % 16, then pool.k[5][slot].*
5. **Why does prefill need a causal mask but decode doesn't?**
6. **What is grouped-query attention and what does it save?**
   *Hint: 8 KV heads instead of 16 halves the KV cache.*
7. **Continuous vs static batching: where does static batching waste work? When would it be just as good?**
   *Hint: padding, waiting for the longest member; uniform lengths.*
8. **What happens when the KV cache is full? Recompute vs swap: trade-offs?**
9. **Why must a preempted request produce the same tokens after recomputation? How did you test that?**
   *Hint: `test_preemption_recompute_gives_same_tokens` forces preemption with a tiny pool.*
10. **How do you know the model is correct?**
    *Hint: per-layer comparison with Hugging Face, the KV cache test, greedy equality, and the 64 reference tokens on the real model.*
11. **Why might the real model's output differ from Hugging Face's after many tokens in float16, and why is that not a bug?**
12. **What is the biggest remaining inefficiency, and how would you fix it?**
    *Hint: the gather in paged decode (Triton kernel), CPU overhead per step (CUDA graphs), one-at-a-time prefill.*
13. **Why does the server use one engine thread instead of handling each HTTP request in its own thread?**
14. **How did you size the KV pool? What happens if you set gpu_memory_utilization too high?**
