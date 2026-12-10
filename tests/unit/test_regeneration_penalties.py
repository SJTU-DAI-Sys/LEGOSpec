"""Keep independent penalty values through SDK JSON serialization and native requests."""
import json
from types import SimpleNamespace

import httpx
import pytest
from openai import OpenAI

from scripts.data import regenerate_train_data as regeneration


@pytest.fixture(params=[(0.0, 1.0), (0.37, 1.19)], ids=["requested", "distinct"])
def generation_args(request):
    presence, repetition = request.param
    return regeneration.parse_args([
        "--model", "Qwen4", "--input-file-path", "unused.jsonl",
        "--server-address", "http://test", "--enable-thinking",
        "--reasoning-effort", "high", "--keep-special-tokens",
        "--presence-penalty", str(presence), "--repetition-penalty", str(repetition),
        "--temperature", "1", "--top-p", "0.95", "--top-k", "20", "--min-p", "0",
        "--max-tokens", "8192",
    ])


def test_chat_penalties_survive_sdk_wire_json(generation_args):
    from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest

    requests = []

    def respond(request):
        assert request.url.path == "/v1/chat/completions"
        requests.append(json.loads(request.content))
        return httpx.Response(200, json={
            "id": "fixture", "object": "chat.completion", "created": 0,
            "model": "Qwen4", "choices": [{
                "index": 0, "message": {"role": "assistant", "content": "answer"},
                "finish_reason": "stop",
            }],
        })

    with OpenAI(
        base_url="http://test/v1", api_key="unused",
        http_client=httpx.Client(transport=httpx.MockTransport(respond)),
    ) as client:
        client.chat.completions.create(**regeneration.query_kwargs(
            generation_args, [{"role": "user", "content": "question"}],
        ))
    wire = requests[0]
    assert wire["presence_penalty"] == generation_args.presence_penalty
    assert wire["repetition_penalty"] == generation_args.repetition_penalty
    assert wire["min_p"] == 0
    assert "extra_body" not in wire
    sampling = ChatCompletionRequest(**wire).to_sampling_params(
        stop=[], model_generation_config={"repetition_penalty": 2.0},
    )
    assert sampling["presence_penalty"] == generation_args.presence_penalty
    assert sampling["repetition_penalty"] == generation_args.repetition_penalty


def test_native_penalties_reach_both_generation_calls(generation_args, monkeypatch):
    from sglang.srt.sampling.sampling_params import SamplingParams

    requests = []
    tokenizer = SimpleNamespace(
        apply_chat_template=lambda *args, **kwargs: [1],
        convert_tokens_to_ids=lambda token: {"</think>": 2, "<|im_end|>": 3}[token],
        eos_token_id=3,
        encode=lambda *args, **kwargs: [4],
        decode=lambda *args, **kwargs: "text",
    )
    monkeypatch.setattr(regeneration, "budget_tokenizer", lambda path: tokenizer)
    generation_args.max_thinking_tokens = 8

    def respond(request):
        assert request.url.path == "/generate"
        requests.append(json.loads(request.content))
        return httpx.Response(200, json={"output_ids": [5]})

    with httpx.Client(base_url="http://test", transport=httpx.MockTransport(respond)) as client:
        regeneration.generate_budgeted(
            generation_args, client, [{"role": "user", "content": "question"}], [], 42,
        )
    assert len(requests) == 2
    for wire in requests:
        sampling = wire["sampling_params"]
        assert sampling["presence_penalty"] == generation_args.presence_penalty
        assert sampling["repetition_penalty"] == generation_args.repetition_penalty
        assert sampling["min_p"] == 0
        native = SamplingParams(**sampling)
        assert native.presence_penalty == generation_args.presence_penalty
        assert native.repetition_penalty == generation_args.repetition_penalty
