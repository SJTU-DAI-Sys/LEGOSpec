"""Local requests and built-in HF benchmark datasets."""

import hashlib
import json
import random
from pathlib import Path

# name -> (HF repository, configuration, split, default number of records)
BUILTIN_DATASETS = {
    "gsm8k": ("openai/gsm8k", "main", "test", 128),
    "math500": ("HuggingFaceH4/MATH-500", None, "test", 128),
    "humaneval": ("openai/openai_humaneval", "openai_humaneval", "test", 164),
    "mbpp": ("google-research-datasets/mbpp", "sanitized", "test", 128),
    "livecodebench": ("livecodebench/code_generation_lite", None, "test", 128),
    "mt-bench": ("HuggingFaceH4/mt_bench_prompts", None, "train", 80),
    "alpaca": ("tatsu-lab/alpaca", None, "train", 128),
    "longbench_v2": ("zai-org/LongBench-v2", None, "train", None),
    "swe_bench_oracle": ("princeton-nlp/SWE-bench_oracle", None, "test", 50),
}

# Token-length selection for long-context built-ins (target tokenizer counts).
LENGTH_FILTERED = {
    "longbench_v2": dict(
        min_tokens=32 * 1024, max_tokens=100 * 1024, limit=50, by_category=True
    ),
    "swe_bench_oracle": dict(
        min_tokens=32 * 1024, max_tokens=100 * 1024, limit=50, by_category=False
    ),
}


def token_length(tokenizer, text):
    return len(tokenizer.encode(text, add_special_tokens=False))


def select_by_token_length(
    rows, tokenizer, *, min_tokens, max_tokens, limit, seed, by_category
):
    """Keep rows whose first user turn falls in [min_tokens, max_tokens]."""
    eligible = []
    for row in rows:
        text = row["turns"][0]
        length = token_length(tokenizer, text)
        if min_tokens <= length <= max_tokens:
            eligible.append(row)
    rng = random.Random(seed)
    if not by_category:
        if limit is not None and len(eligible) > limit:
            eligible = rng.sample(eligible, limit)
        return eligible
    selected = []
    groups = {}
    for row in eligible:
        groups.setdefault(row["category"], []).append(row)
    for category in sorted(groups):
        pool = groups[category]
        if limit is not None and len(pool) > limit:
            pool = rng.sample(pool, limit)
        selected.extend(pool)
    return selected


def builtin_record(name, row, index):
    """Convert source fields to benchmark requests; never include reference answers."""
    category = {
        "gsm8k": "math",
        "math500": "math",
        "humaneval": "code",
        "mbpp": "code",
        "livecodebench": "code",
        "mt-bench": "chat",
        "alpaca": "instruction",
        "longbench_v2": "longbench",
        "swe_bench_oracle": "code",
    }[name]
    record_id = index
    if name in {"gsm8k", "math500"}:
        field = "question" if name == "gsm8k" else "problem"
        turns = [
            row[field]
            + "\nPlease reason step by step, and put your final answer within \\boxed{}."
        ]
        if name == "math500":
            record_id = row["unique_id"]
    elif name == "humaneval":
        turns = [
            "Write a solution to the following problem and make sure that it passes the tests:\n"
            "```python\n" + row["prompt"] + "\n```"
        ]
        record_id = row["task_id"]
    elif name == "mbpp":
        turns = [row["prompt"]]
        record_id = row["task_id"]
    elif name == "livecodebench":
        if row["starter_code"]:
            format_message = "### Format: Use the following code structure:"
            code = f"```python\n{row['starter_code']}\n```"
        else:
            format_message = "### Format: Write your code in the following format:"
            code = "```python\n# YOUR CODE HERE\n```"
        turns = [
            (
                "You are an expert Python programmer. You will be given a question "
                "(problem specification) and will generate a correct Python program that "
                "matches the specification and passes all tests. You will NOT return "
                "anything except for the program\n\n"
                f"### Question:\n{row['question_content']}\n\n"
                f"{format_message}\n{code}\n\n"
                "### Answer: (use the provided format with backticks)"
            )
        ]
        record_id = f"{row['platform']}:{row['question_id']}"
    elif name == "mt-bench":
        turns = list(row["prompt"])
        record_id, category = row["prompt_id"], row["category"]
    elif name == "longbench_v2":
        # Open-ended: keep context and question only; drop A/B/C/D choices.
        turns = [f"{row['context'].rstrip()}\n\n{row['question'].strip()}"]
        record_id, category = row["_id"], row["domain"]
    elif name == "swe_bench_oracle":
        # Oracle `text` already includes the issue and retrieved files.
        turns = [row["text"]]
        record_id = row["instance_id"]
    else:  # alpaca
        turns = [
            f"{row['instruction']}\n\nInput:\n{row['input']}"
            if row["input"]
            else row["instruction"]
        ]
    return {"id": f"{name}:{record_id}", "category": category, "turns": turns}


def load_builtin(name, cache_dir=None):
    """Use HF's normal on-disk caches; download missing source data on demand."""
    from datasets import load_dataset

    repo, config, split, default_samples = BUILTIN_DATASETS[name]
    datasets_cache = (
        str(Path(cache_dir) / "datasets") if cache_dir is not None else None
    )
    filenames = None
    if name == "livecodebench":
        from huggingface_hub import hf_hub_download

        filenames = [f"test{suffix}.jsonl" for suffix in ("", "2", "3", "4", "5", "6")]
        hub_cache = str(Path(cache_dir) / "hub") if cache_dir is not None else None
        files = [
            hf_hub_download(
                repo_id=repo,
                repo_type="dataset",
                filename=filename,
                cache_dir=hub_cache,
            )
            for filename in filenames
        ]
        # Read JSON directly; no remote dataset script or executable test data.
        data = load_dataset(
            "json",
            data_files={split: files},
            split=split,
            cache_dir=datasets_cache,
        )
    else:
        data = load_dataset(repo, name=config, split=split, cache_dir=datasets_cache)
    rows = [builtin_record(name, row, index) for index, row in enumerate(data)]
    source = {
        "name": name,
        "repo_id": repo,
        "config": config,
        "split": split,
        "source_rows": len(data),
        "fingerprint": data._fingerprint,
        "turn_mode": "multi",
    }
    if filenames is not None:
        source["data_files"] = filenames
    return rows, source, default_samples


def load_records(
    dataset,
    *,
    dataset_path_file=None,
    max_samples=None,
    seed=42,
    cache_dir=None,
    tokenizer=None,
):
    """Resolve local file, mapped alias, then built-in name; normalize and sample."""
    if max_samples is not None and max_samples < 1:
        raise ValueError("max_samples must be positive")
    path = Path(dataset)
    if not path.is_file() and dataset_path_file is not None:
        mapping_path = Path(dataset_path_file)
        mapping = json.loads(mapping_path.read_text())
        if str(dataset) in mapping:
            path = Path(mapping[str(dataset)])
            if not path.is_absolute():
                path = mapping_path.parent / path
            if not path.is_file():
                raise FileNotFoundError(path)
    if path.is_file():
        serialized = path.read_text(encoding="utf-8-sig")
        rows = (
            json.loads(serialized)
            if serialized.lstrip().startswith("[")
            else [json.loads(line) for line in serialized.splitlines() if line.strip()]
        )
        source = {
            "path": str(path.resolve()),
            "sha256": hashlib.sha256(serialized.encode()).hexdigest(),
        }
    elif str(dataset) in BUILTIN_DATASETS and not isinstance(dataset, Path):
        name = str(dataset)
        rows, source, default_samples = load_builtin(name, cache_dir)
        if name in LENGTH_FILTERED:
            if tokenizer is None:
                raise ValueError(
                    f"Dataset {name!r} requires a target tokenizer for length filtering"
                )
            settings = LENGTH_FILTERED[name]
            before = len(rows)
            rows = select_by_token_length(rows, tokenizer, seed=seed, **settings)
            source["length_filter"] = {
                **settings,
                "source_rows": before,
                "eligible_rows": len(rows),
            }
        if max_samples is None and default_samples is not None:
            max_samples = default_samples
        source["sha256"] = hashlib.sha256(
            json.dumps(rows, ensure_ascii=False, sort_keys=True).encode()
        ).hexdigest()
    else:
        raise ValueError(
            f"Unknown dataset {str(dataset)!r}. Use a local file, --dataset-path-file, "
            f"or a built-in name: {', '.join(BUILTIN_DATASETS)}"
        )

    records, ids = [], set()
    for index, row in enumerate(rows):
        modes = [
            name for name in ("prompt", "turns", "messages", "context") if name in row
        ]
        if len(modes) != 1:
            raise ValueError(f"Record {index} needs exactly one input format")
        mode = modes[0]
        if mode == "messages":
            messages = row["messages"]
            if (
                not messages
                or messages[-1]["role"] not in {"user", "tool"}
                or any(
                    m["role"] not in {"system", "user", "assistant", "tool"}
                    or not (isinstance(m.get("content"), str) or (m["role"] == "assistant" and m.get("tool_calls")))
                    for m in messages
                )
            ):
                raise ValueError("messages must be text/tool messages ending in a user or tool turn")
            record = {"messages": messages}
            if "tools" in row:
                record["tools"] = row["tools"]
        else:
            turns = (
                row["turns"]
                if mode == "turns"
                else [row["prompt"]]
                if mode == "prompt"
                else [f"{row['context']}\n\nQuestion: {row['question']}"]
            )
            if (
                not isinstance(turns, list)
                or not turns
                or any(not isinstance(turn, str) or not turn.strip() for turn in turns)
            ):
                raise ValueError("turns must be a nonempty list of nonempty strings")
            record = {"turns": turns}
        if "image" in row:
            from legospec.data.dataset import image_paths

            record["image"] = image_paths(row["image"])
        record["id"] = str(row.get("id", row.get("question_id", index)))
        record["category"] = str(row.get("category", row.get("domain", "all")))
        if record["id"] in ids:
            raise ValueError(f"Duplicate request ID: {record['id']}")
        ids.add(record["id"])
        records.append(record)
    if not records:
        raise ValueError("The benchmark dataset is empty")
    if max_samples is not None and max_samples < len(records):
        records = random.Random(seed).sample(records, max_samples)
    source["selected_ids"] = [record["id"] for record in records]
    return records, source
