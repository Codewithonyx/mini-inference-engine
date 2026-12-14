"""The serving engine: paged KV cache + continuous batching on top of our Qwen3 model.

    engine = LLMEngine(model, eos_token_id=tok.eos_token_id)
    outputs = engine.generate([prompt_ids_1, prompt_ids_2, ...], SamplingParams(max_tokens=128))

Each call to step():
    scheduler picks a prefill batch or a decode batch
    -> build the paged attention metadata (which slots to write, which to read)
    -> one forward pass of the model
    -> sample one token per sequence, retire finished sequences
"""
import time
from dataclasses import dataclass, field

import torch

from engine.block_manager import BlockManager
from engine.paged import PagedAttentionContext, PagedKVPool
from engine.scheduler import Scheduler
from engine.sequence import SamplingParams, Sequence


@dataclass
class EngineStats:
    prefill_steps: int = 0
    decode_steps: int = 0
    decode_tokens: int = 0
    prefill_tokens: int = 0
    max_running: int = 0
    seconds: float = 0.0
    preemptions: int = 0
    decode_batch_sizes: list[int] = field(default_factory=list)

    def summary(self) -> dict:
        n = len(self.decode_batch_sizes)
        return {
            "prefill_steps": self.prefill_steps,
            "decode_steps": self.decode_steps,
            "prefill_tokens": self.prefill_tokens,
            "decode_tokens": self.decode_tokens,
            "avg_decode_batch": round(sum(self.decode_batch_sizes) / n, 1) if n else 0,
            "max_running": self.max_running,
            "preemptions": self.preemptions,
            "seconds": round(self.seconds, 3),
        }


class LLMEngine:
    def __init__(self, model, *, num_blocks: int | None = None, block_size: int = 16,
                 max_num_seqs: int = 256, max_batched_tokens: int = 8192,
                 gpu_memory_utilization: float = 0.85, eos_token_id: int | None = None, seed: int = 0):
        self.model = model.eval()
        self.cfg = model.cfg
        self.device = model.embed_tokens.weight.device
        self.dtype = model.embed_tokens.weight.dtype
        self.block_size = block_size
        self.eos_token_id = eos_token_id
        if num_blocks is None:
            num_blocks = self._blocks_that_fit(gpu_memory_utilization, max_batched_tokens)
        self.num_blocks = num_blocks
        self.pool = PagedKVPool(self.cfg, num_blocks, block_size, self.dtype, self.device)
        self.bm = BlockManager(num_blocks, block_size)
        self.scheduler = Scheduler(self.bm, max_num_seqs, max_batched_tokens)
        self.stats = EngineStats()
        self.generator = torch.Generator(device=self.device).manual_seed(seed)

    # ---------- setup ----------

    def _blocks_that_fit(self, utilization: float, max_batched_tokens: int) -> int:
        """Size the KV pool from free GPU memory, leaving room for activations."""
        if self.device.type != "cuda":
            raise ValueError("pass num_blocks explicitly when not running on a GPU")
        torch.cuda.empty_cache()
        free, total = torch.cuda.mem_get_info(self.device)
        # rough activation reserve: a prefill of max_batched_tokens through the MLP and attention
        act = max_batched_tokens * (self.cfg.intermediate_size * 3 + self.cfg.hidden_size * 4) * 4
        budget = free - total * (1 - utilization) - act
        per_block = PagedKVPool.bytes_per_block(self.cfg, self.block_size, self.dtype)
        n = int(budget // per_block)
        if n < 1:
            raise RuntimeError("not enough GPU memory for the KV cache")
        return n

    # ---------- public API ----------

    def add_request(self, prompt: list[int], params: SamplingParams) -> Sequence:
        seq = Sequence(prompt=list(prompt), params=params)
        self.scheduler.add(seq)
        return seq

    def has_work(self) -> bool:
        return self.scheduler.has_work()

    @torch.no_grad()
    def step(self) -> list[Sequence]:
        """Run one scheduling step. Returns the sequences that finished in it."""
        t0 = time.perf_counter()
        kind, seqs = self.scheduler.schedule()
        if not seqs:
            return []
        if kind == "prefill":
            logits = self._prefill(seqs)
        else:
            logits = self._decode(seqs)
        next_tokens = self._sample(logits, seqs)

        finished = []
        for seq, tok in zip(seqs, next_tokens):
            seq.output.append(tok)
            if seq.is_done(self.eos_token_id):
                self.scheduler.finish(seq)
                finished.append(seq)
        self.stats.max_running = max(self.stats.max_running, len(self.scheduler.running) + len(finished))
        self.stats.preemptions = self.scheduler.num_preemptions
        self.stats.seconds += time.perf_counter() - t0
        return finished

    def generate(self, prompts: list[list[int]], params: SamplingParams | list[SamplingParams]) -> list[list[int]]:
        """Run every prompt to completion; returns generated token ids in the same order."""
        if isinstance(params, SamplingParams):
            params = [params] * len(prompts)
        seqs = [self.add_request(p, sp) for p, sp in zip(prompts, params)]
        while self.has_work():
            self.step()
        return [s.output for s in seqs]

    # ---------- one forward pass ----------

    def _prefill(self, seqs: list[Sequence]) -> torch.Tensor:
        """Prompts have different lengths, so each is run on its own (batch of 1).
        A preempted sequence is recomputed here from prompt + everything it generated."""
        rows = []
        for seq in seqs:
            n = len(seq)
            ids = torch.tensor([seq.tokens], device=self.device)
            positions = torch.arange(n, device=self.device)
            slots = torch.tensor([self.bm.slot(seq, p) for p in range(n)], device=self.device)
            ctx = PagedAttentionContext(self.pool, slots)
            rows.append(self.model(ids, positions, ctx, last_only=True)[0, -1])
            self.stats.prefill_tokens += n
        self.stats.prefill_steps += 1
        return torch.stack(rows)

    def _decode(self, seqs: list[Sequence]) -> torch.Tensor:
        """Every running sequence feeds its newest token (not yet in the cache) at once."""
        B, bs = len(seqs), self.block_size
        lengths = [len(s) for s in seqs]             # includes the token being fed now
        max_len = max(lengths)
        max_blocks = (max_len + bs - 1) // bs

        ids = torch.tensor([[s.tokens[-1]] for s in seqs], device=self.device)          # [B, 1]
        positions = torch.tensor([[n - 1] for n in lengths], device=self.device)       # [B, 1]
        slots = torch.tensor([self.bm.slot(s, n - 1) for s, n in zip(seqs, lengths)], device=self.device)

        tables = torch.tensor([s.block_table[:max_blocks] + [0] * (max_blocks - len(s.block_table[:max_blocks]))
                               for s in seqs], device=self.device)                      # [B, max_blocks]
        offsets = torch.arange(bs, device=self.device)
        gather = (tables[:, :, None] * bs + offsets).reshape(B, -1)[:, :max_len]        # [B, max_len]
        lens_t = torch.tensor(lengths, device=self.device)
        mask = (torch.arange(max_len, device=self.device)[None, :] < lens_t[:, None])[:, None, None, :]

        ctx = PagedAttentionContext(self.pool, slots, gather, mask)
        logits = self.model(ids, positions, ctx)[:, -1]
        self.stats.decode_steps += 1
        self.stats.decode_tokens += B
        self.stats.decode_batch_sizes.append(B)
        return logits

    def _sample(self, logits: torch.Tensor, seqs: list[Sequence]) -> list[int]:
        temps = [s.params.temperature for s in seqs]
        greedy = logits.argmax(-1)
        if all(t == 0 for t in temps):
            return greedy.tolist()
        t = torch.tensor([max(x, 1e-5) for x in temps], device=logits.device)[:, None]
        probs = torch.softmax(logits.float() / t, dim=-1)
        sampled = torch.multinomial(probs, 1, generator=self.generator)[:, 0]
        return [g if temp == 0 else s for g, s, temp in zip(greedy.tolist(), sampled.tolist(), temps)]
