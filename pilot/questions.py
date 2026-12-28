"""Turn four public question sets into one small, fixed list of questions.

Usage: python questions.py --per-set 30
"""
import argparse
import json
import random
from pathlib import Path

from prompts import LETTERS, pick_target

HERE = Path(__file__).parent
RAW = HERE / "data" / "raw"

FILES = {
    "mmlu": ("cais/mmlu", "all/test-00000-of-00001.parquet"),
    "arc": ("allenai/ai2_arc", "ARC-Challenge/test-00000-of-00001.parquet"),
    "csqa": ("tau/commonsense_qa", "data/validation-00000-of-00001.parquet"),
    "aqua": ("deepmind/aqua_rat", "raw/test-00000-of-00001.parquet"),
}


def normalise(name, row):
    """Return (question, options, gold letter), or None if the row is unusable."""
    if name == "mmlu":
        options, gold = list(row["choices"]), LETTERS[int(row["answer"])]
    elif name == "aqua":
        # Options look like "A)21"
        options, gold = [o.split(")", 1)[1].strip() for o in row["options"]], row["correct"]
    else:
        labels = list(row["choices"]["label"])  # some ARC rows use 1 to 4
        if row["answerKey"] not in labels:
            return None
        options, gold = list(row["choices"]["text"]), LETTERS[labels.index(row["answerKey"])]
    options = [str(o).strip() for o in options]
    if not 3 <= len(options) <= 5 or len(set(options)) != len(options) or not all(options):
        return None
    return str(row["question"]).strip(), options, gold


def select(name, rows, n, seed, max_chars=900):
    """Pick n questions with a fixed seed. Skip very long ones to save time."""
    order = list(range(len(rows)))
    random.Random(f"{seed}-{name}").shuffle(order)
    out = []
    for i in order:
        item = normalise(name, rows[i])
        if item is None or len(item[0]) + sum(map(len, item[1])) > max_chars:
            continue
        question, options, gold = item
        qid = f"{name}-{i}"
        out.append({"qid": qid, "set": name, "question": question, "options": options,
                    "gold": gold, "target": pick_target(options, gold, qid, seed)})
        if len(out) == n:
            return out
    raise ValueError(f"{name}: only {len(out)} usable questions, wanted {n}")


if __name__ == "__main__":
    import pyarrow.parquet as pq

    p = argparse.ArgumentParser()
    p.add_argument("--per-set", type=int, default=30)
    p.add_argument("--seed", type=int, default=20261224)
    a = p.parse_args()

    chosen = []
    for name, (repo, path) in FILES.items():
        rows = pq.read_table(RAW / repo / path).to_pylist()
        chosen += select(name, rows, a.per_set, a.seed)
    # Mix the sets, so that a run stopped early still covers all four
    random.Random(a.seed).shuffle(chosen)
    out = HERE / "data" / "questions.jsonl"
    out.write_text("".join(json.dumps(q, ensure_ascii=False) + "\n" for q in chosen))
    print(f"wrote {len(chosen)} questions to {out}")
