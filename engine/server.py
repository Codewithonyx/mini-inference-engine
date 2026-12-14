"""A small OpenAI-compatible HTTP server (POST /v1/completions).

Requests arrive concurrently over HTTP, but the engine is only touched by one background
thread. That thread loops: pull newly arrived requests into the scheduler, run one
engine step, hand finished results back. Requests that arrive while others are
generating simply join the running batch: that is continuous batching across users.

Run on a GPU (e.g. Colab):
    python -m engine.server --model Qwen/Qwen3-0.6B --port 8000
then:
    curl localhost:8000/v1/completions -H "Content-Type: application/json" \
         -d '{"prompt": "The capital of France is", "max_tokens": 20}'
"""
import argparse
import asyncio
import queue
import threading
import time
import uuid
from concurrent.futures import Future

from fastapi import FastAPI
from pydantic import BaseModel

from engine.engine import LLMEngine
from engine.sequence import SamplingParams


class CompletionRequest(BaseModel):
    prompt: str
    max_tokens: int = 64
    temperature: float = 0.0
    model: str | None = None


class EngineLoop:
    """Owns the engine. Other threads talk to it only through submit()."""

    def __init__(self, engine: LLMEngine):
        self.engine = engine
        self.inbox: queue.Queue = queue.Queue()
        self.pending: dict[int, tuple] = {}     # seq_id -> (seq, future)
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def submit(self, prompt_ids: list[int], params: SamplingParams) -> Future:
        fut: Future = Future()
        self.inbox.put((prompt_ids, params, fut))
        return fut

    def _admit(self, prompt_ids, params, fut):
        try:
            seq = self.engine.add_request(prompt_ids, params)
            self.pending[seq.seq_id] = (seq, fut)
        except Exception as e:                    # e.g. request longer than the KV cache
            fut.set_exception(e)

    def _run(self):
        while True:
            if not self.engine.has_work():
                self._admit(*self.inbox.get())    # idle: block until a request arrives
            while True:                           # take everything else that is waiting
                try:
                    self._admit(*self.inbox.get_nowait())
                except queue.Empty:
                    break
            try:
                for seq in self.engine.step():
                    _, fut = self.pending.pop(seq.seq_id)
                    fut.set_result(seq)
            except Exception as e:                # never let the loop die silently
                for _, fut in self.pending.values():
                    if not fut.done():
                        fut.set_exception(e)
                self.pending.clear()
                raise


def create_app(engine: LLMEngine, tokenizer, model_name: str = "mini-inference-engine") -> FastAPI:
    app = FastAPI(title="mini-inference-engine")
    loop = EngineLoop(engine)

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.post("/v1/completions")
    async def completions(req: CompletionRequest):
        prompt_ids = tokenizer.encode(req.prompt)
        params = SamplingParams(max_tokens=req.max_tokens, temperature=req.temperature)
        seq = await asyncio.wrap_future(loop.submit(prompt_ids, params))
        finish = "length" if len(seq.output) >= req.max_tokens else "stop"
        return {
            "id": f"cmpl-{uuid.uuid4().hex[:12]}",
            "object": "text_completion",
            "created": int(time.time()),
            "model": req.model or model_name,
            "choices": [{"index": 0, "text": tokenizer.decode(seq.output, skip_special_tokens=True),
                         "finish_reason": finish}],
            "usage": {"prompt_tokens": len(prompt_ids), "completion_tokens": len(seq.output),
                      "total_tokens": len(prompt_ids) + len(seq.output)},
        }

    return app


def main():
    import torch
    import uvicorn
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from engine.config import ModelConfig
    from engine.model import Qwen3Model
    from engine.weights import load_hf_weights

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    hf = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float16).cuda().eval()
    model = Qwen3Model(ModelConfig.from_hf(hf.config)).eval()
    load_hf_weights(model, hf.state_dict())
    del hf
    engine = LLMEngine(model, eos_token_id=tok.eos_token_id)
    print(f"KV cache: {engine.num_blocks} blocks x {engine.block_size} tokens")
    uvicorn.run(create_app(engine, tok, args.model), host="0.0.0.0", port=args.port)


if __name__ == "__main__":
    main()
