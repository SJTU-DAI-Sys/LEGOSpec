"""HF inference and paired benchmark correctness; no external datasets."""

import json
from types import SimpleNamespace

import pytest
import torch
from test_component_boundaries import tiny_model
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

from legospec.inference.generate import generate, target_generate
from legospec.inference.hf import TargetFeatures, load_hf
from scripts.eval import benchmark


@pytest.fixture
def models():
    torch.manual_seed(42)
    target = Qwen3ForCausalLM(
        Qwen3Config(
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=4,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            vocab_size=31,
            eos_token_id=None,
            pad_token_id=0,
            max_position_embeddings=512,
            _attn_implementation="sdpa",
        )
    ).eval()
    draft = tiny_model("rnn")
    draft.mask_token_id = 0
    return target, draft


class TextTokenizer:
    eos_token_id = None

    def apply_chat_template(self, messages, **kwargs):
        assert kwargs["enable_thinking"] is False
        return json.dumps(messages)

    def __call__(self, text, **kwargs):
        return SimpleNamespace(input_ids=torch.tensor([[1, 2, 3, 4 + len(text) % 10]]))

    def decode(self, tokens, **kwargs):
        return " ".join(map(str, tokens))


@pytest.mark.parametrize("temperature", [0.0, 1.0])
def test_ar_sampling_budget_timing_and_eos(models, temperature):
    target, _ = models
    prompt = torch.tensor([[1, 2, 3]])
    first = target_generate(target, prompt, temperature=temperature, max_new_tokens=7)
    assert first == target_generate(
        target, prompt, temperature=temperature, max_new_tokens=7
    )
    assert len(first["generated_ids"]) == 7
    timed = target_generate(
        target,
        prompt,
        temperature=temperature,
        max_new_tokens=7,
        measure_time=True,
    )
    assert timed["generated_ids"] == first["generated_ids"]
    assert timed["decode_generated_tokens"] == 6
    assert timed["total_seconds"] == pytest.approx(
        timed["prefill_seconds"] + timed["decode_seconds"]
    )
    stopped = target_generate(
        target,
        prompt,
        temperature=temperature,
        max_new_tokens=7,
        eos_ids=[first["generated_ids"][0]],
        measure_time=True,
    )
    assert len(stopped["generated_ids"]) == 1
    assert stopped["decode_generated_tokens"] == 0
    assert target_generate(target, prompt, max_new_tokens=0)["generated_ids"] == []
    if temperature == 0:
        expected = target.generate(
            prompt, do_sample=False, max_new_tokens=7, pad_token_id=0
        )
        assert first["generated_ids"] == expected[0, 3:].tolist()


def test_capture_is_raw_last_layer_and_hooks_are_removed(models):
    target, _ = models
    prompt = torch.tensor([[1, 2, 3]])
    raw = {}
    handle = target.model.norm.register_forward_pre_hook(
        lambda module, args: raw.update(hidden=args[0].detach().clone())
    )
    from transformers import DynamicCache

    capture = TargetFeatures(target, [1, 3])
    try:
        _, features = capture.forward(prompt, DynamicCache())
        torch.testing.assert_close(features[..., -16:], raw["hidden"])
    finally:
        capture.close()
        handle.remove()
    assert all(not layer._forward_hooks for layer in target.model.layers)


def test_local_records_formats_aliases_and_selection(tmp_path):
    rows = [
        {"id": "a", "prompt": "First", "domain": "math"},
        {"id": "b", "turns": ["First turn", "Second turn"]},
        {"id": "c", "messages": [{"role": "user", "content": "Third"}]},
        {"id": "d", "context": "Long document", "question": "What happened?"},
    ]
    data = tmp_path / "pretty.jsonl"
    data.write_text(json.dumps(rows, indent=2))
    paths = tmp_path / "paths.json"
    paths.write_text(json.dumps({"local": data.name}))
    records, info = benchmark.load_records("local", dataset_path_file=paths)
    assert len(records) == 4
    assert records[1]["turns"] == ["First turn", "Second turn"]
    assert records[3]["turns"] == ["Long document\n\nQuestion: What happened?"]
    assert info["selected_ids"] == ["a", "b", "c", "d"]
    assert benchmark.load_records(
        data, max_samples=2, seed=42
    ) == benchmark.load_records(data, max_samples=2, seed=42)
    data.write_text("\n".join(json.dumps(row) for row in rows))
    assert len(benchmark.load_records(data)[0]) == 4
    data.write_text(json.dumps([rows[0], rows[0]]))
    with pytest.raises(ValueError, match="Duplicate"):
        benchmark.load_records(data)


def test_summary_uses_token_weighted_rates_and_uncensored_cycles():
    def stats(tokens, seconds, cycles=()):
        return {
            "generated_tokens_total": tokens,
            "decode_generated_tokens": tokens - 1,
            "prefill_seconds": seconds / 4,
            "decode_seconds": seconds * 3 / 4,
            "total_seconds": seconds,
            "cycles": list(cycles),
        }

    complete = {
        "censored": False,
        "accepted_draft_tokens": 2,
        "proposed_draft_tokens": 3,
        "tau": 3,
    }
    censored = {
        "censored": True,
        "accepted_draft_tokens": 0,
        "proposed_draft_tokens": 3,
        "tau": 1,
    }
    rows = [
        {"ar": stats(100, 10), "speculative": stats(50, 2, [complete, censored])},
        {"ar": stats(20, 2), "speculative": stats(30, 2)},
    ]
    report = benchmark.summarize(rows)
    assert report["ar"]["tokens_per_second"] == 10
    assert report["speculative"]["tokens_per_second"] == 20
    assert report["token_weighted_speedup"] == 2
    assert report["mean_accept_length"] == 3
    assert report["accept_length_distribution"] == {"3": 1}
    assert report["acceptance_rate"] == pytest.approx(2 / 3)
    assert report["censored_cycles"] == 1
    report = benchmark.summarize([{"ar": stats(1, 1), "speculative": stats(1, 1)}])
    assert report["decode_token_weighted_speedup"] is None
    assert report["mean_accept_length"] is None
    assert report["accept_length_distribution"] == {}


@pytest.mark.parametrize("temperature", [0.0, 1.0])
def test_benchmark_pairs_inputs_and_writes_results(
    models, tmp_path, monkeypatch, temperature
):
    target, draft = models
    seen = {"ar": [], "speculative": []}

    def ar(target, ids, **kwargs):
        seen["ar"].append(ids.clone())
        return target_generate(target, ids, **kwargs)

    def spec(target, draft, ids, **kwargs):
        seen["speculative"].append(ids.clone())
        return generate(target, draft, ids, **kwargs)

    monkeypatch.setattr(benchmark, "target_generate", ar)
    monkeypatch.setattr(benchmark, "generate", spec)
    records = [{"id": "sample", "turns": ["Hello", "And then?"], "category": "chat"}]
    output = tmp_path / "summary.json"
    report = benchmark.evaluate(
        target,
        draft,
        TextTokenizer(),
        records,
        output=output,
        warmup=0,
        temperature=temperature,
        max_new_tokens=5,
        top_p=0.8,
    )
    for left, right in zip(seen["ar"], seen["speculative"], strict=True):
        torch.testing.assert_close(left, right)
    assert set(report) == {
        "temperature",
        "top_p",
        "max_new_tokens",
        "thinking",
        "mean_accept_length",
        "accept_length_distribution",
        "responses",
    }
    assert report["temperature"] == temperature
    assert report["top_p"] == 0.8
    assert report["max_new_tokens"] == 5
    assert report["thinking"] is False
    assert len(report["responses"]) == 2
    assert [item["turn"] for item in report["responses"]] == [0, 1]
    assert all(item["ar"] and item["speculative"] for item in report["responses"])
    rows = [
        json.loads(line)
        for line in output.with_suffix(".jsonl").read_text().splitlines()
    ]
    assert len(rows) == 2 and rows[1]["turn"] == 1
    assert json.loads(output.read_text()) == report
    assert not any(layer._forward_hooks for layer in target.model.layers)


def test_hf_loading_from_saved_checkpoint(models, tmp_path):
    target, draft = models
    target.save_pretrained(tmp_path / "target")
    draft.config.composable_config["mask_token_id"] = 0
    draft.save_pretrained(tmp_path / "draft")
    vocab = {"[UNK]": 0, **{f"t{i}": i for i in range(1, 31)}}
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel(vocab, unk_token="[UNK]")),
        unk_token="[UNK]",
        chat_template="{% for message in messages %}{{ message['content'] }} {% endfor %}",
    )
    tokenizer.save_pretrained(tmp_path / "target")
    loaded_target, loaded_draft, loaded_tokenizer = load_hf(
        tmp_path / "target",
        tmp_path / "draft",
        device="cpu",
        dtype="float32",
    )
    prompt = torch.tensor([[1, 2, 3]])
    expected = generate(target, draft, prompt, max_new_tokens=5)
    actual = generate(loaded_target, loaded_draft, prompt, max_new_tokens=5)
    assert actual == expected
    assert loaded_tokenizer.unk_token_id == 0
