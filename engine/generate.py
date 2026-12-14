"""Simplest possible generation loop: one batch, contiguous KV cache, greedy decoding.

This is the reference the paged engine (engine/engine.py) is tested against.
"""
import torch

from engine.model import KVCache


@torch.no_grad()
def greedy_generate(model, input_ids: torch.Tensor, max_new_tokens: int) -> torch.Tensor:
    """input_ids: [B, T] prompt (same length for every row, no padding).
    Returns the generated tokens only: [B, max_new_tokens]."""
    B, T = input_ids.shape
    device = input_ids.device
    cache = KVCache(model.cfg.num_layers)

    # Prefill: the whole prompt at once, positions 0..T-1.
    logits = model(input_ids, torch.arange(T, device=device), cache, last_only=True)
    next_token = logits[:, -1].argmax(-1)
    out = [next_token]

    # Decode: feed each new token back in at the next position.
    for i in range(max_new_tokens - 1):
        position = torch.tensor([T + i], device=device)
        logits = model(next_token[:, None], position, cache)
        next_token = logits[:, -1].argmax(-1)
        out.append(next_token)
    return torch.stack(out, dim=1)
