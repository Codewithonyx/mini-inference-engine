"""Benchmark: our engine vs Hugging Face generate() on the same GPU, same model, same requests.

Run on Colab (GPU):
    python scripts/benchmark.py

Two workloads:
  mixed    200 requests, prompt 64-512 tokens, output 64-256 tokens (random per request).
           Realistic traffic. Static batching wastes work here: a batch runs until its
           longest member is done, and short prompts are padded to the longest one.
  uniform  128 requests, all 128 prompt + 128 output tokens. Static batching's best case:
           no padding, everyone finishes together.

Hugging Face runs requests in arrival order in static batches of 32 (its best batch in the
Day 1 measurements that fit comfortably). Every request generates exactly its own output
length (EOS ignored), and only those tokens count toward throughput for both systems.
Prompts are random token ids, as in Day 1: content does not change speed.
"""
import argparse
import json
import pathlib
import random
import sys
import time

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from engine.config import ModelConfig
from engine.engine import EngineStats, LLMEngine
from engine.model import Qwen3Model
from engine.sequence import SamplingParams
from engine.weights import load_hf_weights

WORKLOADS = {
    "mixed": dict(n=200, prompt=(64, 512), output=(64, 256)),
    "uniform": dict(n=128, prompt=(128, 128), output=(128, 128)),
}


def make_workload(n, prompt, output, vocab, seed):
    rng = random.Random(seed)
    reqs = []
    for _ in range(n):
        p = rng.randint(*prompt)
        reqs.append(([rng.randint(100, vocab - 100) for _ in range(p)], rng.randint(*output)))
    return reqs


@torch.no_grad()
def run_hf(hf, reqs, batch_size, pad_id):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for i in range(0, len(reqs), batch_size):
        batch = reqs[i:i + batch_size]
        longest = max(len(p) for p, _ in batch)
        ids = torch.full((len(batch), longest), pad_id)
        mask = torch.zeros((len(batch), longest), dtype=torch.long)
        for j, (p, _) in enumerate(batch):            # left padding
            ids[j, longest - len(p):] = torch.tensor(p)
            mask[j, longest - len(p):] = 1
        n_new = max(o for _, o in batch)              # the batch runs until its longest request is done
        hf.generate(input_ids=ids.cuda(), attention_mask=mask.cuda(), max_new_tokens=n_new,
                    min_new_tokens=n_new, do_sample=False, pad_token_id=pad_id)
    torch.cuda.synchronize()
    return time.perf_counter() - t0


def run_engine(engine, reqs):
    engine.stats = EngineStats()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    outs = engine.generate([p for p, _ in reqs], [SamplingParams(max_tokens=o, ignore_eos=True) for _, o in reqs])
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    assert all(len(out) == o for out, (_, o) in zip(outs, reqs))
    return dt


def summarize(name, seconds, reqs):
    out_tokens = sum(o for _, o in reqs)
    return {"system": name, "seconds": round(seconds, 2),
            "output_tokens_per_sec": round(out_tokens / seconds, 1),
            "requests_per_sec": round(len(reqs) / seconds, 2)}


def plot(results, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(results["workloads"].keys())
    hf_vals = [results["workloads"][w]["hf"]["output_tokens_per_sec"] for w in names]
    ours_vals = [results["workloads"][w]["engine"]["output_tokens_per_sec"] for w in names]
    ink, muted, grid = "#1f1f1f", "#6b6b6b", "#e6e6e6"
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=150)
    x = range(len(names))
    w = 0.36
    for offs, vals, color, label in [(-w / 2 - 0.01, hf_vals, "#257de0", "Hugging Face generate (static batches of 32)"),
                                     (w / 2 + 0.01, ours_vals, "#f47230", "mini-inference-engine (paged + continuous)")]:
        bars = ax.bar([i + offs for i in x], vals, width=w, color=color, label=label)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:,.0f}", ha="center", va="bottom",
                    fontsize=9, color=ink)
    ax.set_xticks(list(x), [f"{n}\n({WORKLOADS[n]['n']} requests)" for n in names], color=ink)
    ax.set_ylabel("Generated tokens / second", color=muted)
    ax.set_title(f"Throughput on {results['gpu']}, {results['model']} (fp16)", color=ink, fontsize=11, loc="left")
    ax.yaxis.grid(True, color=grid, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(grid)
    ax.tick_params(colors=muted, length=0)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", labelcolor=ink)
    ax.set_ylim(0, max(hf_vals + ours_vals) * 1.25)
    fig.tight_layout()
    fig.savefig(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--hf-batch", type=int, default=32)
    ap.add_argument("--workloads", default="mixed,uniform")
    ap.add_argument("--out", default=str(ROOT / "benchmarks" / "engine_vs_hf.json"))
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    hf = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float16).cuda().eval()
    model = Qwen3Model(ModelConfig.from_hf(hf.config)).eval()
    load_hf_weights(model, hf.state_dict())          # shares HF's weights: one copy on the GPU

    results = {"gpu": torch.cuda.get_device_name(0), "model": args.model, "dtype": "float16",
               "hf_batch_size": args.hf_batch, "torch": torch.__version__, "workloads": {}}

    names = args.workloads.split(",")
    workloads = {n: make_workload(WORKLOADS[n]["n"], WORKLOADS[n]["prompt"], WORKLOADS[n]["output"],
                                  hf.config.vocab_size, seed=0) for n in names}
    warm = make_workload(8, (64, 128), (32, 32), hf.config.vocab_size, seed=99)

    # Hugging Face first, before our engine reserves most of the GPU memory for its KV pool.
    run_hf(hf, warm, 8, pad_id)                       # warmup: GPU clocks, kernels, allocator
    hf_times = {}
    for name in names:
        spec = WORKLOADS[name]
        print(f"HF      {name}: {spec['n']} requests, prompt {spec['prompt']}, output {spec['output']} ...")
        hf_times[name] = run_hf(hf, workloads[name], args.hf_batch, pad_id)
        print("        ", summarize("hf", hf_times[name], workloads[name]))

    torch.cuda.empty_cache()
    engine = LLMEngine(model, eos_token_id=tok.eos_token_id)
    print(f"KV cache: {engine.num_blocks} blocks x {engine.block_size} tokens "
          f"= {engine.num_blocks * engine.block_size:,} tokens")
    results["kv_cache_tokens"] = engine.num_blocks * engine.block_size
    run_engine(engine, warm)                          # warmup
    for name in names:
        print(f"engine  {name} ...")
        t_ours = run_engine(engine, workloads[name])
        hf_res = summarize("hf", hf_times[name], workloads[name])
        ours_res = summarize("engine", t_ours, workloads[name])
        ours_res["engine_stats"] = engine.stats.summary()
        print("        ", ours_res)
        speedup = round(hf_times[name] / t_ours, 2)
        print(f"         speedup vs HF: {speedup}x")
        results["workloads"][name] = {"spec": WORKLOADS[name], "hf": hf_res, "engine": ours_res, "speedup": speedup}

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    plot(results, out.with_suffix(".png"))
    print(f"\nSaved {out} and {out.with_suffix('.png')}")


if __name__ == "__main__":
    main()
