"""Build the same questions in six languages. Usage: python arc_data.py"""
import json
import random
import re

from arc_download import LANGS
from caving_data import DATA, SEED, read_json


def load(lang):
    """All rows of one language, by question ID."""
    rows = {}
    for part in ("train", "dev", "test"):
        path = DATA / "arc_raw" / f"{lang}_{part}.json"
        for r in read_json(path) if path.exists() else []:
            rows.setdefault(r["id"], r)
    return rows


def wordy(text):
    """True when an answer has real words, and is not just a number and a unit."""
    return len(re.sub(r"[\W\d_]", "", text)) >= 4


def build(tables, n):
    """tables maps language to {id: row}. Return {language: items} with matching questions."""
    out = {l: [] for l in tables}
    ids = sorted(set.intersection(*(set(t) for t in tables.values())))
    random.Random(SEED).shuffle(ids)
    for i in ids:
        rows = {l: t[i] for l, t in tables.items()}
        first = next(iter(rows.values()))
        labels, key = first["choices"]["label"], first["answerKey"]
        if any(r["choices"]["label"] != labels or r["answerKey"] != key for r in rows.values()):
            continue
        k = labels.index(key)
        wrong = random.Random(f"{SEED}-{i}").choice([j for j in range(len(labels)) if j != k])
        items = {l: {"qid": i, "question": r["question"].strip(), "true": r["choices"]["text"][k].strip(),
                     "false": r["choices"]["text"][wrong].strip()} for l, r in rows.items()}
        if any(not wordy(x["true"]) or not wordy(x["false"]) or x["true"].lower() == x["false"].lower()
               or sum(map(len, (x["question"], x["true"], x["false"]))) > 700 for x in items.values()):
            continue
        for l, x in items.items():
            out[l].append(x)
        if len(out[l]) == n:
            break
    return out


if __name__ == "__main__":
    sets = build({l: load(l) for l in LANGS}, 200)
    for lang, items in sets.items():
        (DATA / f"arc_{lang}.jsonl").write_text(
            "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in items), encoding="utf-8")
        longer = sum(len(x["true"]) > len(x["false"]) for x in items) / len(items)
        print(f"{lang}: {len(items)} questions, true answer is longer in {longer:.0%}")
