"""Paged KV cache storage and the attention that reads from it.

PagedKVPool: for every layer, one big preallocated tensor of shape [num_slots, KV, D],
where num_slots = num_blocks * block_size. Slot = block_id * block_size + offset.
Nothing is ever allocated or copied per request: requests just own block ids.

PagedAttentionContext: built by the engine once per forward pass. It tells attention
where this call's new keys/values go (slot_mapping) and, for decode, which slots each
sequence's history lives in (gather_index + mask). The model calls ctx.attend(...) in
every layer, exactly like it calls KVCache.attend in the simple path.

Attention over pages is done by gathering each sequence's slots into a padded
[B, max_len, KV, D] tensor and running PyTorch's scaled_dot_product_attention with a mask.
That is correct and simple. Real engines (vLLM, SGLang) use a custom kernel that reads the
blocks directly without the gather copy; writing one in Triton is a listed next step.
"""
import torch
import torch.nn.functional as F

from engine.config import ModelConfig


class PagedKVPool:
    def __init__(self, cfg: ModelConfig, num_blocks: int, block_size: int, dtype, device):
        self.num_blocks, self.block_size = num_blocks, block_size
        num_slots = num_blocks * block_size
        shape = (num_slots, cfg.num_kv_heads, cfg.head_dim)
        self.k = [torch.zeros(shape, dtype=dtype, device=device) for _ in range(cfg.num_layers)]
        self.v = [torch.zeros(shape, dtype=dtype, device=device) for _ in range(cfg.num_layers)]

    @staticmethod
    def bytes_per_block(cfg: ModelConfig, block_size: int, dtype) -> int:
        bytes_per_value = torch.finfo(dtype).bits // 8
        return 2 * cfg.num_layers * block_size * cfg.num_kv_heads * cfg.head_dim * bytes_per_value


class PagedAttentionContext:
    """Metadata for one forward pass over the paged pool.

    Prefill (one sequence, T new tokens, nothing cached yet):
        slot_mapping [T]          where each new token's k/v is written
    Decode (B sequences, one new token each):
        slot_mapping [B]          where each new token's k/v is written
        gather_index [B, L]       slots of each sequence's full history (padded)
        mask         [B, 1, 1, L] True where the slot is real (not padding)
    """

    def __init__(self, pool: PagedKVPool, slot_mapping, gather_index=None, mask=None):
        self.pool = pool
        self.slot_mapping = slot_mapping
        self.gather_index = gather_index
        self.mask = mask

    @property
    def is_prefill(self) -> bool:
        return self.gather_index is None

    def attend(self, layer_idx: int, q, k, v) -> torch.Tensor:
        k_pool, v_pool = self.pool.k[layer_idx], self.pool.v[layer_idx]
        if self.is_prefill:
            # q, k, v: [1, heads, T, D]. Store k, v, then attend within the prompt (causal).
            k_pool[self.slot_mapping] = k[0].transpose(0, 1)
            v_pool[self.slot_mapping] = v[0].transpose(0, 1)
            return F.scaled_dot_product_attention(q, k, v, is_causal=q.shape[2] > 1, enable_gqa=True)

        # Decode: q, k, v: [B, heads, 1, D]. Store the new token's k, v first, so the
        # gathered history already includes it.
        k_pool[self.slot_mapping] = k[:, :, 0]
        v_pool[self.slot_mapping] = v[:, :, 0]
        keys = k_pool[self.gather_index].transpose(1, 2)     # [B, KV, L, D]
        values = v_pool[self.gather_index].transpose(1, 2)
        return F.scaled_dot_product_attention(q, keys, values, attn_mask=self.mask, enable_gqa=True)
