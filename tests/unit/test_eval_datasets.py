"""Built-in source routing, prompt conversion, and offline cache reuse."""

import json
from pathlib import Path

import datasets
import pytest

from scripts.eval.datasets import (
    BUILTIN_DATASETS,
    LENGTH_FILTERED,
    builtin_record,
    load_records,
    select_by_token_length,
)


class FakeTokenizer:
    """One token per character so length bands are easy to assert."""

    def encode(self, text, add_special_tokens=False):
        return list(text)


def source_row(name, index=0):
    secret = "REFERENCE_ANSWER_MUST_NOT_APPEAR"
    if name == "gsm8k":
        return {"question": f"Compute {index}+1", "answer": secret}
    if name == "math500":
        return {
            "problem": f"Solve {index}+1",
            "unique_id": f"math/{index}",
            "solution": secret,
        }
    if name == "humaneval":
        return {
            "prompt": f"def f{index}():",
            "task_id": f"HumanEval/{index}",
            "canonical_solution": secret,
            "test": secret,
        }
    if name == "mbpp":
        return {
            "prompt": f"Write function {index}",
            "task_id": index,
            "code": secret,
            "test_list": [secret],
        }
    if name == "livecodebench":
        return {
            "question_content": f"Problem {index}",
            "starter_code": "class Solution: pass",
            "platform": "test",
            "question_id": str(index),
            "public_test_cases": secret,
            "private_test_cases": secret,
        }
    if name == "mt-bench":
        return {
            "prompt": [f"Question {index}", "Revise your response"],
            "prompt_id": index,
            "category": "writing",
            "reference": [secret],
        }
    if name == "longbench_v2":
        return {
            "_id": f"lb-{index}",
            "domain": "Single-Document QA" if index % 2 == 0 else "Code Repository",
            "sub_domain": "test",
            "difficulty": "hard",
            "length": "long",
            "question": f"What happens in document {index}?",
            "choice_A": "A",
            "choice_B": "B",
            "choice_C": "C",
            "choice_D": "D",
            "answer": "A",
            "context": f"DOCUMENT {index} " + ("x" * 40),
        }
    if name == "swe_bench_oracle":
        return {
            "instance_id": f"repo__issue-{index}",
            "text": f"Issue {index}\n" + ("y" * 40),
            "repo": "org/repo",
            "problem_statement": secret,
            "patch": secret,
        }
    return {
        "instruction": f"Explain {index}",
        "input": "Context",
        "output": secret,
        "text": secret,
    }


@pytest.mark.parametrize("name", BUILTIN_DATASETS)
def test_builtin_prompt_contract_and_reference_exclusion(name):
    source = source_row(name)
    record = builtin_record(name, source, 0)
    assert record["id"].startswith(name + ":")
    assert "REFERENCE_ANSWER_MUST_NOT_APPEAR" not in json.dumps(record)
    if name in {"gsm8k", "math500"}:
        assert record["turns"][0].endswith(
            "\nPlease reason step by step, and put your final answer within \\boxed{}."
        )
    elif name == "humaneval":
        assert record["turns"] == [
            (
                "Write a solution to the following problem and make sure that it passes the tests:\n"
                "```python\ndef f0():\n```"
            )
        ]
    elif name == "mbpp":
        assert record["turns"] == [source["prompt"]]
    elif name == "mt-bench":
        assert record["turns"] == source["prompt"]
        assert record["category"] == "writing"
    elif name == "alpaca":
        assert record["turns"] == ["Explain 0\n\nInput:\nContext"]
        assert builtin_record(name, dict(source, input=""), 0)["turns"] == ["Explain 0"]
    elif name == "longbench_v2":
        assert record["category"] == "Single-Document QA"
        assert record["turns"] == [
            "DOCUMENT 0 " + ("x" * 40) + "\n\nWhat happens in document 0?"
        ]
        assert "choice_A" not in json.dumps(record)
        assert "REFERENCE_ANSWER_MUST_NOT_APPEAR" not in json.dumps(record)
    elif name == "swe_bench_oracle":
        assert record["turns"] == ["Issue 0\n" + ("y" * 40)]
        assert record["id"] == "swe_bench_oracle:repo__issue-0"
    else:
        assert "### Question:\nProblem 0" in record["turns"][0]
        assert "```python\nclass Solution: pass\n```" in record["turns"][0]
        empty = builtin_record(name, dict(source, starter_code=""), 0)
        assert "# YOUR CODE HERE" in empty["turns"][0]
        assert empty["id"] == record["id"]


@pytest.mark.parametrize(
    "name",
    [
        name
        for name in BUILTIN_DATASETS
        if name not in LENGTH_FILTERED and name != "livecodebench"
    ],
)
def test_hf_source_split_defaults_selection_and_multi(name, tmp_path, monkeypatch):
    calls = []
    source = datasets.Dataset.from_list([source_row(name, i) for i in range(180)])

    def load(path, **kwargs):
        calls.append((path, kwargs))
        return source

    monkeypatch.setattr(datasets, "load_dataset", load)
    records, info = load_records(name, cache_dir=tmp_path)
    repo, config, split, default = BUILTIN_DATASETS[name]
    assert calls == [
        (
            repo,
            {"name": config, "split": split, "cache_dir": str(tmp_path / "datasets")},
        )
    ]
    assert len(records) == default
    assert info["repo_id"] == repo
    assert info["source_rows"] == 180
    assert info["turn_mode"] == "multi"
    assert info["selected_ids"] == [row["id"] for row in records]
    assert info["fingerprint"] == source._fingerprint
    few, _ = load_records(name, max_samples=5, seed=11)
    repeated, _ = load_records(name, max_samples=5, seed=11)
    assert few == repeated and len(few) == 5
    if name == "mt-bench":
        assert all(len(row["turns"]) == 2 for row in records)


def test_livecodebench_download_files_and_arrow_cache_reuse(tmp_path, monkeypatch):
    import huggingface_hub

    source = tmp_path / "source"
    source.mkdir()
    for index, suffix in enumerate(("", "2", "3", "4", "5", "6")):
        (source / f"test{suffix}.jsonl").write_text(
            json.dumps(source_row("livecodebench", index)) + "\n"
        )
    calls = []

    def download(**kwargs):
        calls.append(kwargs)
        return str(source / kwargs["filename"])

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    cache = tmp_path / "cache"
    first, metadata = load_records("livecodebench", cache_dir=cache)
    arrow_files = list((cache / "datasets").rglob("*.arrow"))
    assert arrow_files
    mtimes = {str(path): path.stat().st_mtime_ns for path in arrow_files}
    second, second_metadata = load_records("livecodebench", cache_dir=cache)
    assert first == second and metadata == second_metadata
    assert mtimes == {str(path): path.stat().st_mtime_ns for path in arrow_files}
    assert len(first) == 6
    assert metadata["data_files"] == [
        f"test{suffix}.jsonl" for suffix in ("", "2", "3", "4", "5", "6")
    ]
    assert all(call["repo_type"] == "dataset" for call in calls)
    assert all(call["cache_dir"] == str(cache / "hub") for call in calls)
    assert {call["filename"] for call in calls} == set(metadata["data_files"])


def test_length_filter_requires_tokenizer_and_caps_domains(tmp_path, monkeypatch):
    rows = [source_row("longbench_v2", i) for i in range(6)]
    # Stretch contexts into the fake 32k–100k band (chars == tokens).
    for index, row in enumerate(rows):
        row["context"] = ("a" if index < 4 else "b") * (33_000 + index)
        row["domain"] = "DomainA" if index < 3 else "DomainB"
        row["_id"] = f"id-{index}"

    def load(path, **kwargs):
        return datasets.Dataset.from_list(rows)

    monkeypatch.setattr(datasets, "load_dataset", load)
    with pytest.raises(ValueError, match="tokenizer"):
        load_records("longbench_v2")
    selected, info = load_records(
        "longbench_v2", tokenizer=FakeTokenizer(), seed=0, cache_dir=tmp_path
    )
    assert info["length_filter"]["by_category"] is True
    assert info["length_filter"]["limit"] == 50
    assert {row["category"] for row in selected} == {"DomainA", "DomainB"}
    assert all(33_000 <= len(row["turns"][0]) <= 100_000 for row in selected)
    # Per-domain pool of three stays under the 50 cap.
    assert len(selected) == 6
    capped = select_by_token_length(
        [builtin_record("longbench_v2", row, i) for i, row in enumerate(rows)],
        FakeTokenizer(),
        min_tokens=33_000,
        max_tokens=100_000,
        limit=2,
        seed=0,
        by_category=True,
    )
    assert len(capped) == 4
    assert all(
        sum(1 for row in capped if row["category"] == domain) == 2
        for domain in ("DomainA", "DomainB")
    )


def test_swe_bench_length_filter_global_cap(tmp_path, monkeypatch):
    rows = []
    for index in range(5):
        row = source_row("swe_bench_oracle", index)
        row["text"] = ("z" * (40_000 + index)) if index < 4 else "short"
        rows.append(row)

    monkeypatch.setattr(
        datasets, "load_dataset", lambda *args, **kwargs: datasets.Dataset.from_list(rows)
    )
    selected, info = load_records(
        "swe_bench_oracle",
        tokenizer=FakeTokenizer(),
        seed=1,
        max_samples=2,
        cache_dir=tmp_path,
    )
    assert info["length_filter"]["eligible_rows"] == 4
    assert len(selected) == 2
    assert all(len(row["turns"][0]) >= 40_000 for row in selected)


def test_local_mapping_overrides_builtin_and_does_not_download(tmp_path, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Local inputs must not call Hugging Face")

    monkeypatch.setattr(datasets, "load_dataset", unexpected)
    source = tmp_path / "questions.jsonl"
    source.write_text(json.dumps({"id": "local", "prompt": "Already prepared"}) + "\n")
    mapping = tmp_path / "paths.json"
    mapping.write_text(json.dumps({"gsm8k": source.name}))
    records, metadata = load_records("gsm8k", dataset_path_file=mapping)
    assert records == [
        {"id": "local", "category": "all", "turns": ["Already prepared"]}
    ]
    assert metadata["path"] == str(source)
    mapping.write_text(json.dumps({"gsm8k": "missing.jsonl"}))
    with pytest.raises(FileNotFoundError):
        load_records("gsm8k", dataset_path_file=mapping)
    with pytest.raises(ValueError, match="Unknown dataset"):
        load_records("unknown")
    with pytest.raises(ValueError, match="Unknown dataset"):
        load_records(Path("gsm8k"))
    with pytest.raises(ValueError, match="positive"):
        load_records("gsm8k", max_samples=0)
