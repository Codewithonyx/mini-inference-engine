"""Qwen3 forward pass, written from scratch in plain PyTorch.

Module and parameter names (embed_tokens, layers.N.self_attn.q_proj, ...) match Hugging Face's
on purpose, so engine/weights.py can load a checkpoint by name.

Shapes used below:
    B = batch, T = tokens in this call, C = hidden_size
    H = num_heads (16 for Qwen3-0.6B), KV = num_kv_heads (8), D = head_dim (128)

The model does not know how keys and values are stored. Attention hands q, k, v to a
"cache" object that implements `attend(layer_idx, q, k, v)`:
    - None            -> plain causal attention, nothing stored (used by tests)
    - KVCache         -> one growing tensor per layer (simple, used by greedy_generate)
    - engine.paged.PagedAttentionContext -> fixed-size blocks shared by many requests
That one interface is what lets the same model run in the simple and the paged engine.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from engine.config import ModelConfig


class RMSNorm(nn.Module):
    """y = weight * x / sqrt(mean(x^2 over the last dim) + eps)

    The math runs in float32 and is cast back before multiplying by weight. In float16 the
    sum of squares can overflow, and this matches what Hugging Face does bit for bit.
    """

    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x.to(dtype)


class RotaryEmbedding(nn.Module):
    """Rotary position embedding (RoPE) angles.

    Each pair of dimensions (i, i + D/2) is rotated by angle  position * inv_freq[i],
    with inv_freq[i] = 1 / theta^(2i / D). Low i rotate fast, high i rotate slowly, so
    the dot product q.k ends up depending on the distance between the two positions.
    """

    def __init__(self, head_dim: int, theta: float):
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, positions: torch.Tensor, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        """positions: [T] (same for the whole batch) or [B, T] (one row per sequence).
        Returns cos, sin with shape [..., D] matching positions' shape."""
        angles = positions.float()[..., None] * self.inv_freq      # [..., D/2]
        emb = torch.cat([angles, angles], dim=-1)                   # Qwen's "half split" layout
        return emb.cos().to(dtype), emb.sin().to(dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat([-x[..., half:], x[..., :half]], dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: [B, heads, T, D]; cos/sin: [T, D] or [B, T, D]."""
    if cos.dim() == 3:                    # per-sequence positions: add the heads dimension
        cos, sin = cos[:, None], sin[:, None]
    return x * cos + rotate_half(x) * sin


class KVCache:
    """Naive contiguous KV cache: one growing tensor per layer.

    k[layer], v[layer] have shape [B, KV, tokens_so_far, D]. Simple and correct, but every
    request needs its own big tensor, and torch.cat copies the whole cache on every step.
    engine/paged.py fixes both problems.
    """

    def __init__(self, num_layers: int):
        self.k = [None] * num_layers
        self.v = [None] * num_layers

    def update(self, layer_idx: int, k: torch.Tensor, v: torch.Tensor):
        if self.k[layer_idx] is None:
            self.k[layer_idx], self.v[layer_idx] = k, v
        else:
            self.k[layer_idx] = torch.cat([self.k[layer_idx], k], dim=2)
            self.v[layer_idx] = torch.cat([self.v[layer_idx], v], dim=2)
        return self.k[layer_idx], self.v[layer_idx]

    def seq_len(self) -> int:
        return 0 if self.k[0] is None else self.k[0].shape[2]

    def attend(self, layer_idx: int, q, k, v) -> torch.Tensor:
        is_prefill = self.k[layer_idx] is None
        T = q.shape[2]
        if not is_prefill and T != 1:
            raise ValueError("KVCache supports a prefill followed by one token at a time")
        k, v = self.update(layer_idx, k, v)
        # Prefill: token t may only see tokens <= t (causal). Decode: the single new token
        # may see everything before it, so no mask is needed.
        return F.scaled_dot_product_attention(q, k, v, is_causal=is_prefill and T > 1, enable_gqa=True)


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig, layer_idx: int):
        super().__init__()
        self.cfg = cfg
        self.layer_idx = layer_idx
        H, KV, D, C = cfg.num_heads, cfg.num_kv_heads, cfg.head_dim, cfg.hidden_size
        self.q_proj = nn.Linear(C, H * D, bias=False)
        self.k_proj = nn.Linear(C, KV * D, bias=False)
        self.v_proj = nn.Linear(C, KV * D, bias=False)
        self.o_proj = nn.Linear(H * D, C, bias=False)
        self.q_norm = RMSNorm(D, cfg.rms_norm_eps)  # Qwen3-specific: RMSNorm on each head
        self.k_norm = RMSNorm(D, cfg.rms_norm_eps)

    def forward(self, x, cos, sin, kv_cache) -> torch.Tensor:
        B, T, _ = x.shape
        D = self.cfg.head_dim
        # project, split into heads, normalise each head (q and k only), move heads before T
        q = self.q_norm(self.q_proj(x).view(B, T, -1, D)).transpose(1, 2)   # [B, H, T, D]
        k = self.k_norm(self.k_proj(x).view(B, T, -1, D)).transpose(1, 2)   # [B, KV, T, D]
        v = self.v_proj(x).view(B, T, -1, D).transpose(1, 2)                # [B, KV, T, D]
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if kv_cache is None:
            o = F.scaled_dot_product_attention(q, k, v, is_causal=T > 1, enable_gqa=True)
        else:
            o = kv_cache.attend(self.layer_idx, q, k, v)
        return self.o_proj(o.transpose(1, 2).reshape(B, T, -1))


class MLP(nn.Module):
    """SwiGLU feed-forward: down_proj( silu(gate_proj(x)) * up_proj(x) )"""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DecoderLayer(nn.Module):
    """Pre-norm residual block."""

    def __init__(self, cfg: ModelConfig, layer_idx: int):
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.self_attn = Attention(cfg, layer_idx)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mlp = MLP(cfg)

    def forward(self, x, cos, sin, kv_cache):
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, kv_cache)
        return x + self.mlp(self.post_attention_layernorm(x))


class Qwen3Model(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList([DecoderLayer(cfg, i) for i in range(cfg.num_layers)])
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.rotary = RotaryEmbedding(cfg.head_dim, cfg.rope_theta)

    def forward(self, input_ids, positions, kv_cache=None, return_hidden=False, last_only=False):
        """input_ids: [B, T]; positions: [T] or [B, T] -> logits [B, T, vocab]

        last_only=True returns logits for the last position only ([B, 1, vocab]). During
        prefill only the last token's logits are needed, and the full [T, 151936] logits of a
        long prompt would waste hundreds of MB.

        Qwen3-0.6B ties the output layer to the input embedding, so
        logits = hidden @ embed_tokens.weight.T
        """
        x = self.embed_tokens(input_ids)
        cos, sin = self.rotary(positions, x.dtype)
        hidden = []
        for layer in self.layers:
            x = layer(x, cos, sin, kv_cache)
            if return_hidden:
                hidden.append(x)
        if last_only:
            x = x[:, -1:]
        logits = self.norm(x) @ self.embed_tokens.weight.T
        return (logits, hidden) if return_hidden else logits
