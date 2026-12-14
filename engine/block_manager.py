"""Hands out fixed-size KV cache blocks, like an operating system hands out memory pages.

GPU memory for the KV cache is cut into `num_blocks` blocks of `block_size` tokens each.
A sequence owns a list of block ids (its block table). The token at position p lives in
block block_table[p // block_size], at offset p % block_size.

Why this beats one big tensor per request:
  - nothing is reserved ahead of time: a sequence takes a new block only when it fills one
  - waste is at most one partly filled block per sequence
  - all blocks are the same size, so freed memory can always be reused (no fragmentation)
"""
from collections import deque

from engine.sequence import Sequence


def blocks_needed(num_tokens: int, block_size: int) -> int:
    return (num_tokens + block_size - 1) // block_size


class BlockManager:
    def __init__(self, num_blocks: int, block_size: int):
        if num_blocks < 1:
            raise ValueError("need at least one KV block")
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.free_blocks: deque[int] = deque(range(num_blocks))

    @property
    def num_free(self) -> int:
        return len(self.free_blocks)

    def can_allocate(self, seq: Sequence) -> bool:
        """Enough free blocks to hold every token the sequence has so far?"""
        return blocks_needed(len(seq), self.block_size) <= self.num_free

    def allocate(self, seq: Sequence) -> None:
        assert not seq.block_table, "sequence already has blocks"
        n = blocks_needed(len(seq), self.block_size)
        if n > self.num_free:
            raise RuntimeError("out of KV blocks")
        seq.block_table = [self.free_blocks.popleft() for _ in range(n)]

    def needs_new_block(self, seq: Sequence) -> bool:
        """Does the sequence's newest token fall outside the blocks it owns?"""
        return len(seq.block_table) * self.block_size < len(seq)

    def append_block(self, seq: Sequence) -> None:
        if not self.free_blocks:
            raise RuntimeError("out of KV blocks")
        seq.block_table.append(self.free_blocks.popleft())

    def free(self, seq: Sequence) -> None:
        self.free_blocks.extend(seq.block_table)
        seq.block_table = []

    def slot(self, seq: Sequence, position: int) -> int:
        """Flat index of `position` in the KV pool (block id * block_size + offset)."""
        return seq.block_table[position // self.block_size] * self.block_size + position % self.block_size
