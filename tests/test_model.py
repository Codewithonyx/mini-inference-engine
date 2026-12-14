"""Correctness tests: our Qwen3 vs Hugging Face's.

Fast tests use a tiny, randomly initialised Qwen3 (seconds, no download):
    pytest -m "not real" -v

The `real` test loads the actual Qwen3-0.6B on CPU (needs the ~1.5 GB download and ~5 GB free RAM):
    pytest -m real -v

Run them in order. Each test checks one more piece, so the first failure tells you where the bug is.
"""
import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from engine.config import ModelConfig
from engine.weights import load_hf_weights
from engine.model import Qwen3Model, RMSNorm, RotaryEmbedding, apply_rope, KVCache
from engine.generate import greedy_generate

ATOL = 1e-4  # float32 on CPU: we should match Hugging Face almost exactly


def tiny_hf_config():
    return Qwen3Config(
        vocab_size=1000, hidden_size=64, intermediate_size=128, num_hidden_layers=3,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        rms_norm_eps=1e-6, tie_word_embeddings=True,
        rope_parameters={"rope_type": "default", "rope_theta": 1_000_000.0},
    )


@pytest.fixture(scope="module")
def models():
    torch.manual_seed(0)
    hf = Qwen3ForCausalLM(tiny_hf_config()).eval()
    ours = Qwen3Model(ModelConfig.from_hf(hf.config)).eval()
    load_hf_weights(ours, hf.state_dict())
    return hf, ours


def max_diff(a, b):
    return (a.float() - b.float()).abs().max().item()


# ---------- 1. building blocks ----------

def test_rmsnorm():
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm
    torch.manual_seed(1)
    ref = Qwen3RMSNorm(64, eps=1e-6)
    ref.weight.data = torch.randn(64)
    ours = RMSNorm(64, eps=1e-6)
    ours.weight.data = ref.weight.data.clone()
    x = torch.randn(2, 5, 64)
    assert max_diff(ours(x), ref(x)) < 1e-5


def test_rope(models):
    from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb
    hf, ours = models
    head_dim = ours.cfg.head_dim
    positions = torch.arange(7)
    q = torch.randn(2, 4, 7, head_dim)   # [batch, heads, seq, head_dim]
    k = torch.randn(2, 2, 7, head_dim)
    cos_ref, sin_ref = hf.model.rotary_emb(q, positions[None, :])
    q_ref, k_ref = apply_rotary_pos_emb(q, k, cos_ref, sin_ref)

    cos, sin = RotaryEmbedding(head_dim, ours.cfg.rope_theta)(positions, q.dtype)
    assert cos.shape == (7, head_dim), f"cos should be [seq, head_dim], got {tuple(cos.shape)}"
    assert max_diff(apply_rope(q, cos, sin), q_ref) < 1e-5
    assert max_diff(apply_rope(k, cos, sin), k_ref) < 1e-5


# ---------- 2. full forward pass (prefill, no cache) ----------

def test_each_layer_matches(models):
    hf, ours = models
    ids = torch.randint(0, 1000, (2, 9))
    with torch.no_grad():
        ref = hf(ids, output_hidden_states=True).hidden_states  # [embeddings, layer0, layer1, ..., final normed]
        _, hidden = ours(ids, torch.arange(9), kv_cache=None, return_hidden=True)
    n = len(hidden)
    assert n == ours.cfg.num_layers
    for i in range(n - 1):
        d = max_diff(hidden[i], ref[i + 1])
        assert d < ATOL, f"layer {i} output differs by {d:.2e}: the bug is in a decoder layer"
    d = max_diff(ours.norm(hidden[-1]), ref[-1])
    assert d < ATOL, f"last layer / final norm differs by {d:.2e}"


def test_logits_match(models):
    hf, ours = models
    ids = torch.randint(0, 1000, (2, 9))
    with torch.no_grad():
        d = max_diff(ours(ids, torch.arange(9)), hf(ids).logits)
    assert d < ATOL, f"logits differ by {d:.2e}"


# ---------- 3. KV cache ----------

def test_kv_cache_decode_matches_full_prefill(models):
    """Feeding tokens one at a time through the cache must give the same logits as one big prefill."""
    _, ours = models
    ids = torch.randint(0, 1000, (2, 9))
    with torch.no_grad():
        full = ours(ids, torch.arange(9))                     # [2, 9, vocab]
        cache = KVCache(ours.cfg.num_layers)
        first = ours(ids[:, :5], torch.arange(5), cache)       # prefill 5 tokens
        assert max_diff(first, full[:, :5]) < ATOL
        for t in range(5, 9):                                  # then decode 1 token at a time
            step = ours(ids[:, t:t + 1], torch.tensor([t]), cache)
            d = max_diff(step[:, 0], full[:, t])
            assert d < ATOL, f"decode step at position {t} differs by {d:.2e}"
    assert cache.seq_len() == 9


# ---------- 4. greedy generation ----------

def test_greedy_matches_hf(models):
    hf, ours = models
    ids = torch.randint(0, 1000, (2, 6))
    with torch.no_grad():
        ref = hf.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=20,
                          min_new_tokens=20, do_sample=False)[:, 6:]
    got = greedy_generate(ours, ids, max_new_tokens=20)
    assert got.tolist() == ref.tolist()


# ---------- 5. the real model ----------

@pytest.mark.real
def test_real_qwen3_greedy_matches_hf():
    from transformers import AutoTokenizer
    name = "Qwen/Qwen3-0.6B"
    tok = AutoTokenizer.from_pretrained(name)
    hf = Qwen3ForCausalLM.from_pretrained(name, dtype=torch.float32).eval()
    ids = tok("Explain what a KV cache is in one paragraph.", return_tensors="pt").input_ids
    with torch.no_grad():
        ref = hf.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=20,
                          do_sample=False)[:, ids.shape[1]:]
    ours = Qwen3Model(ModelConfig.from_hf(hf.config)).eval()
    load_hf_weights(ours, hf.state_dict())   # shares HF's tensors (assign=True), no second copy kept
    got = greedy_generate(ours, ids, max_new_tokens=ref.shape[1])
    assert got.tolist() == ref.tolist(), f"\nours: {tok.decode(got[0])}\nhf:   {tok.decode(ref[0])}"
