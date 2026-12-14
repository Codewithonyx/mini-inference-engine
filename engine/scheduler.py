"""Continuous batching scheduler.

Every engine step it decides what the GPU works on next:

1. Prefill, if new requests are waiting and there is room: admit as many as fit under
   the sequence cap, the token budget and the free KV blocks. Prefill has priority so
   new requests start quickly.
2. Otherwise decode: every running sequence generates one token. A sequence whose
   newest token crosses into a new block gets one first. If no block is free, the
   most recently admitted sequence is preempted: its blocks are freed and it goes back
   to the front of the waiting queue. When readmitted it is recomputed from its prompt
   plus the tokens it already generated (recompute preemption).

Sequences join and leave the running batch at every step. Static batching (Hugging
Face generate) instead holds a whole batch until its longest member finishes.
"""
from collections import deque

from engine.block_manager import BlockManager, blocks_needed
from engine.sequence import Sequence, Status


class Scheduler:
    def __init__(self, block_manager: BlockManager, max_num_seqs: int, max_batched_tokens: int):
        self.bm = block_manager
        self.max_num_seqs = max_num_seqs
        self.max_batched_tokens = max_batched_tokens
        # keep a few blocks free when admitting new work, so running sequences can grow
        self.watermark = max(1, block_manager.num_blocks // 100)
        self.waiting: deque[Sequence] = deque()
        self.running: list[Sequence] = []
        self.num_preemptions = 0

    def add(self, seq: Sequence) -> None:
        longest = len(seq.prompt) + seq.params.max_tokens
        if blocks_needed(longest, self.bm.block_size) > self.bm.num_blocks:
            raise ValueError(f"request needs up to {longest} tokens, more than the whole KV cache holds")
        self.waiting.append(seq)

    def has_work(self) -> bool:
        return bool(self.waiting or self.running)

    def schedule(self) -> tuple[str, list[Sequence]]:
        # 1. prefill
        batch, tokens = [], 0
        while self.waiting and len(self.running) + len(batch) < self.max_num_seqs:
            seq = self.waiting[0]
            if batch and tokens + len(seq) > self.max_batched_tokens:
                break
            need = blocks_needed(len(seq), self.bm.block_size)
            # an empty engine may use every block; otherwise keep the watermark free
            reserve = self.watermark if (self.running or batch) else 0
            if need + reserve > self.bm.num_free:
                break
            self.bm.allocate(seq)
            self.waiting.popleft()
            seq.status = Status.RUNNING
            batch.append(seq)
            tokens += len(seq)
        if batch:
            self.running.extend(batch)
            return "prefill", batch

        # 2. decode
        scheduled = []
        queue = deque(self.running)
        while queue:
            seq = queue.popleft()
            while self.bm.needs_new_block(seq) and self.bm.num_free == 0:
                if queue:
                    self._preempt(queue.pop())        # newest other sequence gives way
                else:
                    self._preempt(seq)                # nobody left to evict
                    seq = None
                    break
            if seq is None:
                break
            if self.bm.needs_new_block(seq):
                self.bm.append_block(seq)
            scheduled.append(seq)
        self.running = scheduled
        return "decode", list(scheduled)   # a copy: finish() removes from self.running

    def finish(self, seq: Sequence) -> None:
        self.bm.free(seq)
        seq.status = Status.FINISHED
        self.running.remove(seq)

    def _preempt(self, seq: Sequence) -> None:
        self.bm.free(seq)
        seq.status = Status.WAITING
        seq.num_preemptions += 1
        self.num_preemptions += 1
        self.waiting.appendleft(seq)
