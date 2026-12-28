"""Build the main test questions: the same ones in English, Swahili and Amharic, none used in a pilot.

Usage: python main_data.py
"""
import json

from arc_data import build, load
from caving_data import DATA

LANGS = ["en", "sw", "am"]


def rows(name):
    return [json.loads(l) for l in (DATA / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()]


def norm(text):
    return "".join(c for c in text.lower() if c.isalnum())


def fresh(sets, used):
    """Drop questions whose English text or ID is in used, and repeats of the same English question."""
    seen, keep = set(used), []
    for i, x in enumerate(sets["en"]):
        marks = {x["qid"], norm(x["question"])}
        if not marks & seen:
            keep.append(i)
        seen |= marks
    return {l: [items[i] for i in keep] for l, items in sets.items()}


if __name__ == "__main__":
    pilot, train = rows("arc_en"), rows("probe")
    everything = build({l: load(l) for l in LANGS}, 10**6)
    no_pilot_ids = fresh(everything, {x["qid"] for x in pilot})
    used = {x["qid"] for x in pilot} | {norm(x["question"]) for x in pilot + train}
    sets = fresh(everything, used)
    print("shared questions:", len(everything["en"]), "| without pilot IDs and repeats:", len(no_pilot_ids["en"]),
          "| also without pilot or probe training text:", len(sets["en"]))
    for l, items in sets.items():
        (DATA / f"main_{l}.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in items), encoding="utf-8")
