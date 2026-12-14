"""Run on Colab (GPU): does our engine reproduce the Day 1 reference tokens?

    !git clone https://github.com/Codewithonyx/mini-inference-engine
    %cd mini-inference-engine
    !python scripts/check_reference.py

Same GPU type, same dtype (float16), same prompt, greedy decoding, 64 tokens.
"""
import json, pathlib, sys
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from engine.config import ModelConfig
from engine.weights import load_hf_weights
from engine.model import Qwen3Model
from engine.generate import greedy_generate

ref = json.loads((ROOT / "benchmarks" / "hf_baseline.json").read_text())
expected = ref["reference_greedy_tokens"]
gpu = torch.cuda.get_device_name(0)
print(f"GPU: {gpu} (reference was made on {ref['gpu']})")

name = ref["model"]
tok = AutoTokenizer.from_pretrained(name)
hf = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16).cuda().eval()
ours = Qwen3Model(ModelConfig.from_hf(hf.config)).eval()
load_hf_weights(ours, hf.state_dict())

ids = tok(ref["reference_prompt"], return_tensors="pt").input_ids.cuda()
got = greedy_generate(ours, ids, max_new_tokens=len(expected))[0].tolist()

match = 0
for a, b in zip(got, expected):
    if a != b:
        break
    match += 1
print(f"Matching tokens: {match} / {len(expected)}")
print("ours:     ", tok.decode(got))
if match < len(expected):
    print("reference:", tok.decode(expected))
    print(f"First difference at token {match}: ours {got[match]} vs reference {expected[match]}")
    print("If CPU tests pass and the texts agree for a long stretch, this is likely float16 rounding, not a bug.")

# ---- the paged engine on the real model ----
# Same prompt through the paged, continuously batched engine, alongside other requests.
from engine.engine import LLMEngine
from engine.sequence import SamplingParams

engine = LLMEngine(ours, eos_token_id=tok.eos_token_id)
others = ["The capital of France is", "def quicksort(arr):", "Three facts about the moon:"]
prompts = [ids[0].tolist()] + [tok(p).input_ids for p in others]
outs = engine.generate(prompts, SamplingParams(max_tokens=len(expected), ignore_eos=True))

def matching_prefix(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n

print(f"\nPaged engine ({engine.num_blocks} KV blocks), reference prompt batched with {len(others)} others:")
print(f"  matches the Day 1 reference for {matching_prefix(outs[0], expected)} / {len(expected)} tokens")
for p, o in zip(prompts[1:], outs[1:]):
    alone = greedy_generate(ours, torch.tensor([p], device="cuda"), len(expected))[0].tolist()
    print(f"  {tok.decode(p)!r}: batched vs alone agree for {matching_prefix(o, alone)} / {len(expected)} tokens")
print(f"  engine stats: {engine.stats.summary()}")
