"""Convert ModelScope EST_VQA annotations to LLaVA-style dialogue manifests."""

from __future__ import annotations

import argparse
import json
from itertools import islice
from pathlib import Path

from scripts.data.convert_dataset import ConversionError, iter_json


SOURCE = "wair/windata-vision-synthetics-zh-300k"
ROLES = {"human": "user", "gpt": "assistant"}


def extract(row):
    names = row["image"]
    if not 1 <= len(names) <= 4 or any(
        Path(name).name != name or Path(name).suffix != ".jpg" for name in names
    ):
        raise ConversionError("expected one to four JPEG filenames")
    messages = []
    for index, message in enumerate(row["conversations"]):
        role, content = message["from"], message["value"]
        if role != ("human" if index % 2 == 0 else "gpt") or not content.strip():
            raise ConversionError(f"invalid conversation message {index}")
        if content.count("<image>") != (len(names) if index == 0 else 0):
            raise ConversionError("first-user image markers must match the ordered image list")
        messages.append({"role": ROLES[role], "content": content})
    if not messages or len(messages) % 2:
        raise ConversionError("expected complete user/assistant pairs")
    return {"messages": messages, "source": SOURCE, "category": None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--id-offset", type=int, default=0)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.id_offset < 0 or (args.limit is not None and args.limit <= 0):
        parser.error("expected a nonnegative ID offset and a positive limit")

    records = []
    image_root = args.image_root.resolve()
    for index, row in enumerate(islice(iter_json(args.input, None), args.limit)):
        try:
            normalized = extract(row)
        except (KeyError, TypeError, ConversionError) as exc:
            raise ConversionError(f"{args.input} row {index}: {exc}") from exc
        names = row["image"]
        paths = [str(image_root / name) for name in names]
        ids = [Path(name).stem for name in names]
        records.append({
            "id": args.id_offset + index,
            "source": normalized["source"],
            "category": normalized["category"],
            "image_id": ids[0] if len(ids) == 1 else ids,
            "image": paths[0] if len(paths) == 1 else paths,
            "conversations": normalized["messages"],
        })
    with args.output.open("x", encoding="utf-8") as output:
        for record in records:
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(json.dumps({
        "output": str(args.output), "turn_mode": "multi", "processed": len(records),
        "written": len(records), "skipped": 0,
        "pairs": sum(len(row["conversations"]) // 2 for row in records),
    }))


if __name__ == "__main__":
    main()
