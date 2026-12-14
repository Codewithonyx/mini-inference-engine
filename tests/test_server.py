"""The HTTP server: OpenAI-style response, and concurrent requests get correct, separate answers."""
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient
from transformers import Qwen3ForCausalLM

from engine.config import ModelConfig
from engine.engine import LLMEngine
from engine.generate import greedy_generate
from engine.model import Qwen3Model
from engine.server import create_app
from engine.weights import load_hf_weights
from tests.test_model import tiny_hf_config


class CharTokenizer:
    """Stand-in tokenizer for the tiny model: one token per character."""
    def encode(self, text):
        return [ord(c) % 1000 for c in text]

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(str(i) for i in ids)


@pytest.fixture(scope="module")
def setup():
    torch.manual_seed(0)
    hf = Qwen3ForCausalLM(tiny_hf_config()).eval()
    model = Qwen3Model(ModelConfig.from_hf(hf.config)).eval()
    load_hf_weights(model, hf.state_dict())
    engine = LLMEngine(model, num_blocks=128, block_size=4)
    client = TestClient(create_app(engine, CharTokenizer(), "tiny"))
    return model, client


def expected_text(model, prompt, n):
    ids = torch.tensor([CharTokenizer().encode(prompt)])
    return CharTokenizer().decode(greedy_generate(model, ids, n)[0].tolist())


def test_completion_shape(setup):
    model, client = setup
    r = client.post("/v1/completions", json={"prompt": "hello world", "max_tokens": 5})
    assert r.status_code == 200
    body = r.json()
    assert body["object"] == "text_completion"
    assert body["choices"][0]["finish_reason"] == "length"
    assert body["usage"] == {"prompt_tokens": 11, "completion_tokens": 5, "total_tokens": 16}
    assert body["choices"][0]["text"] == expected_text(model, "hello world", 5)


def test_concurrent_requests(setup):
    model, client = setup
    prompts = [f"request number {i} " * (1 + i % 3) for i in range(8)]
    with ThreadPoolExecutor(8) as pool:
        responses = list(pool.map(
            lambda p: client.post("/v1/completions", json={"prompt": p, "max_tokens": 6}), prompts))
    for p, r in zip(prompts, responses):
        assert r.status_code == 200
        assert r.json()["choices"][0]["text"] == expected_text(model, p, 6)
