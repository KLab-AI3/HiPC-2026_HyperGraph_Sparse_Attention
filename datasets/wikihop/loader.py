"""Read QAngaroo WikiHop JSON or JSONL without exposing answers to the model."""

import json
from itertools import islice
from pathlib import Path

import torch


def read_records(path):
    with Path(path).open(encoding="utf-8") as handle:
        if Path(path).suffix.lower() == ".jsonl":
            records = (json.loads(line) for line in handle if line.strip())
        else:
            records = json.load(handle)
            if isinstance(records, dict):
                records = records.get("data", [records])
        for r in records:
            if not isinstance(r.get("query"), str) or not r["query"].strip():
                raise ValueError("expected a question in 'query'")
            for k in ("supports", "candidates"):
                if (
                    not isinstance(r.get(k), list)
                    or not r[k]
                    or not all(isinstance(s, str) and s.strip() for s in r[k])
                ):
                    raise ValueError(f"{k} must be a nonempty list of strings")
            if len(set(r["candidates"])) != len(r["candidates"]):
                raise ValueError("duplicate candidate answers")
            if r.get("answer") is not None and r["answer"] not in r["candidates"]:
                raise ValueError("answer must match exactly one candidate")
            yield r


def encode(record, tokenizer, limit):
    """Score the separator immediately preceding each candidate. Only trim supports."""
    if tokenizer is None:
        # Fixture-only byte tokens. Never used to score real data.
        def tokens(text):
            return [4 + i for i in text.encode("utf-8")]

        first, sep = 0, 2
    else:

        def tokens(text):
            return tokenizer.encode(text, add_special_tokens=False)

        first = (
            tokenizer.cls_token_id if tokenizer.cls_token_id is not None else tokenizer.bos_token_id
        )
        sep = (
            tokenizer.sep_token_id if tokenizer.sep_token_id is not None else tokenizer.eos_token_id
        )
        if first is None or sep is None:
            raise ValueError("a CLS/BOS token and a SEP/EOS token are required")
    ids = [first] + tokens(record["query"])
    positions = []
    for name in record["candidates"]:
        positions.append(len(ids))
        ids.extend([sep] + tokens(name))
    ids.append(sep)
    if len(ids) + 2 > limit:
        raise ValueError("query and candidates exhaust the token budget. Increase max_length.")
    for text in record["supports"]:
        if len(ids) + 1 >= limit:
            break
        ids.extend(tokens(text)[: limit - len(ids) - 1])
        ids.append(sep)
    answer = record.get("answer")
    return {
        "id": record.get("id"),
        "ids": torch.tensor(ids, dtype=torch.long).unsqueeze(0),
        "positions": torch.tensor(positions, dtype=torch.long),
        "label": None if answer is None else record["candidates"].index(answer),
    }


class WikiHop:
    def __init__(self, path, tokenizer, max_length, limit=None):
        self.records = list(islice(read_records(path), limit))
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        return encode(self.records[i], self.tokenizer, self.max_length)
