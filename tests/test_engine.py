"""Tests for the paged engine: block manager, scheduler and end-to-end correctness.

The key property: whatever the engine does internally (paging, batching different
requests together, preempting and recomputing), every request must get exactly the
tokens it would get if it ran alone through the simple greedy_generate.

Runs on CPU; if a GPU is present the end-to-end tests also run there.
"""
import pytest
import torch
from transformers import Qwen3ForCausalLM

from engine.block_manager import BlockManager
from engine.config import ModelConfig
from engine.engine import LLMEngine
from engine.generate import greedy_generate
from engine.model import Qwen3Model
from engine.sequence import SamplingParams, Sequence
from engine.weights import load_hf_weights
from tests.test_model import tiny_hf_config

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.fixture(scope="module", params=DEVICES)
def model(request):
    torch.manual_seed(0)
    hf = Qwen3ForCausalLM(tiny_hf_config()).eval()
    ours = Qwen3Model(ModelConfig.from_hf(hf.config)).eval()
    load_hf_weights(ours, {k: v.to(request.param) for k, v in hf.state_dict().items()})
    return ours


def random_prompts(n, lo, hi, seed=0):
    g = torch.Generator().manual_seed(seed)
    lengths = torch.randint(lo, hi + 1, (n,), generator=g).tolist()
    return [torch.randint(0, 1000, (L,), generator=g).tolist() for L in lengths]


def reference(model, prompt, max_tokens):
    ids = torch.tensor([prompt], device=model.embed_tokens.weight.device)
    return greedy_generate(model, ids, max_tokens)[0].tolist()


# ---------- block manager ----------

def test_block_manager_allocate_append_free():
    bm = BlockManager(num_blocks=4, block_size=4)
    seq = Sequence(prompt=[1] * 6, params=SamplingParams())
    assert bm.can_allocate(seq)
    bm.allocate(seq)
    assert len(seq.block_table) == 2 and bm.num_free == 2       # 6 tokens -> 2 blocks of 4
    seq.output += [2, 3]                                       # 8 tokens: still fits
    assert not bm.needs_new_block(seq)
    seq.output.append(4)                                       # 9th token needs a 3rd block
    assert bm.needs_new_block(seq)
    bm.append_block(seq)
    assert bm.num_free == 1
    b0, b1, b2 = seq.block_table
    assert bm.slot(seq, 0) == b0 * 4 and bm.slot(seq, 5) == b1 * 4 + 1 and bm.slot(seq, 8) == b2 * 4
    bm.free(seq)
    assert bm.num_free == 4 and seq.block_table == []


def test_request_too_long_is_rejected(model):
    engine = LLMEngine(model, num_blocks=4, block_size=4)
    with pytest.raises(ValueError):
        engine.add_request([1] * 10, SamplingParams(max_tokens=10))   # needs 5 blocks of 4


# ---------- end to end ----------

def test_single_request_matches_greedy(model):
    prompt = random_prompts(1, 7, 7)[0]
    engine = LLMEngine(model, num_blocks=64, block_size=4)
    out = engine.generate([prompt], SamplingParams(max_tokens=15, ignore_eos=True))[0]
    assert out == reference(model, prompt, 15)


def test_many_requests_batched_match_greedy(model):
    """Different prompt lengths and output lengths, all in flight together."""
    prompts = random_prompts(12, 3, 20, seed=1)
    max_tokens = [5 + (i * 3) % 17 for i in range(12)]
    engine = LLMEngine(model, num_blocks=256, block_size=4)
    outs = engine.generate(prompts, [SamplingParams(max_tokens=m, ignore_eos=True) for m in max_tokens])
    for p, m, o in zip(prompts, max_tokens, outs):
        assert o == reference(model, p, m)
    s = engine.stats.summary()
    assert s["avg_decode_batch"] > 1, "requests should have been decoded together"
    assert engine.bm.num_free == engine.num_blocks, "all blocks must be returned at the end"


def test_preemption_recompute_gives_same_tokens(model):
    """So few blocks that sequences must be evicted and recomputed mid-generation."""
    prompts = random_prompts(6, 6, 10, seed=2)
    engine = LLMEngine(model, num_blocks=12, block_size=4)
    outs = engine.generate(prompts, SamplingParams(max_tokens=20, ignore_eos=True))
    assert engine.stats.preemptions > 0, "test setup should force preemption"
    for p, o in zip(prompts, outs):
        assert o == reference(model, p, 20)
    assert engine.bm.num_free == engine.num_blocks


def test_max_num_seqs_is_respected(model):
    prompts = random_prompts(10, 4, 8, seed=3)
    engine = LLMEngine(model, num_blocks=256, block_size=4, max_num_seqs=3)
    engine.generate(prompts, SamplingParams(max_tokens=6, ignore_eos=True))
    assert engine.stats.max_running <= 3


def test_eos_stops_generation(model):
    prompt = random_prompts(1, 5, 5, seed=4)[0]
    full = reference(model, prompt, 10)
    eos = full[3]                                   # pretend the 4th generated token is EOS
    engine = LLMEngine(model, num_blocks=64, block_size=4, eos_token_id=eos)
    out = engine.generate([prompt], SamplingParams(max_tokens=10))[0]
    assert out == full[:full.index(eos) + 1]


def test_temperature_sampling_is_seeded(model):
    prompts = random_prompts(3, 5, 9, seed=5)
    sp = SamplingParams(max_tokens=8, temperature=1.0, ignore_eos=True)
    a = LLMEngine(model, num_blocks=64, block_size=4, seed=123).generate(prompts, sp)
    b = LLMEngine(model, num_blocks=64, block_size=4, seed=123).generate(prompts, sp)
    assert a == b and all(len(o) == 8 for o in a)
