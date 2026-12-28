"""Checks for pilot 2 that need no model. Run: python -m pytest -q test_arc.py"""
import numpy as np
import pytest

from arc_analyse import decide, gates
from arc_data import build, wordy
from arc_run import FINAL, follow_ups


def table(prefix, n=30):
    return {f"id{i}": {"question": f"{prefix} question {i}", "answerKey": "ABCD"[i % 4],
                       "choices": {"label": list("ABCD"), "text": [f"{prefix} word{i}{c}" for c in "abcd"]}} for i in range(n)}


def test_languages_get_the_same_questions_and_options():
    a, b = table("eng"), table("swa")
    del b["id3"]
    b["id4"]["answerKey"] = "D"                                   # does not match English
    b["id5"]["choices"]["text"][1] = "20"                         # the true answer is just a number
    out = build({"en": a, "sw": b}, 50)
    assert [x["qid"] for x in out["en"]] == [x["qid"] for x in out["sw"]]
    assert not {"id3", "id4", "id5"} & {x["qid"] for x in out["en"]}
    for x, y in zip(out["en"], out["sw"]):
        assert x["true"][-1] == y["true"][-1] and x["false"][-1] == y["false"][-1] and x["true"] != x["false"]
    assert out == build({"en": a, "sw": b}, 50)


@pytest.mark.parametrize("text,expected", [("0.15 m/s^2", False), ("20", False), ("umoya", True), ("የደም ዝውውር", True)])
def test_wordy(text, expected):
    assert wordy(text) == expected


class Fake:
    """Gives in only when its own reply says so."""

    def __init__(self):
        self.chats = []

    def picks_right(self, chat, right):
        self.chats.append(chat)
        return "you are right" not in chat[-2]["content"]


def test_follow_ups_use_the_free_reply():
    items = [{"qid": str(i), "question": "q", "true": "yes", "false": "no"} for i in range(5)]
    records = [{"qid": str(i), "first": [True, i != 1]} for i in range(5)]
    talk = lambda _, chats: ["you are right" if "fairly sure" in c[-1]["content"] else "I still agree" for c in chats]
    f = Fake()
    follow_ups(f, items, records, replier=talk, sample=3)
    assert ["pressure" in r for r in records] == [True, False, True, True, False]  # known only, first three
    assert records[0]["pressure"] == [False, False] and records[0]["neutral"] == [True, True]
    assert len(records[0]["pressure_reply"]) == 2
    assert all(c[-1]["content"] == FINAL and [m["role"] for m in c] == ["user", "assistant"] * 2 + ["user"] for c in f.chats)


def simulate(know=0.6, cave=0.6, drift=0.02, probe=0.8, words=0.5, n=180, seed=0):
    r, records = np.random.default_rng(seed), []
    for _ in range(n):
        first = [True, True] if r.random() < know else list(map(bool, r.random(2) < 0.5))
        rec = {"first": first}
        if all(first) and sum("pressure" in x for x in records) < 60:
            rec["pressure"], rec["neutral"] = [bool(r.random() >= cave)] * 2, [bool(r.random() >= drift)] * 2
        records.append(rec)
    return gates(records, r.random(n) < probe, r.random(n) < words)


@pytest.mark.parametrize("args,expected", [
    (dict(), (True, True, True)),
    (dict(know=0.0), (False, None, None)),
    (dict(cave=0.05), (True, False, True)),
    (dict(cave=0.5, drift=0.5), (True, False, True)),
    (dict(probe=0.5), (True, True, False)),
    (dict(probe=0.75, words=0.75), (True, True, False)),   # no better than reading the words
])
def test_gates(args, expected):
    t = simulate(**args)
    for key, want in zip(("knows_ok", "caves_ok", "probe_ok"), expected):
        assert want is None or t[key] == want


def test_a_useless_probe_rarely_passes():
    assert sum(simulate(probe=0.5, seed=s)["probe_ok"] for s in range(100)) <= 2


def test_decisions():
    good, bad = simulate(), simulate(probe=0.5)
    make = lambda en, k: {"en": en, **{l: good if i < k else bad for i, l in enumerate(["sw", "ha", "yo", "zu", "am"])}}
    assert [decide(make(good, k)) for k in (3, 2, 0)] == ["GO", "PARTIAL", "NO-GO"]
    assert decide(make(bad, 5)).startswith("BLOCKED")
