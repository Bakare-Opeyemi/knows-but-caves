"""Checks that need no model and no downloads. Run: python -m pytest -q test_caving.py"""
import json

import numpy as np
import pytest

from caving_analyse import choose_layer, decide, fit, gates
from caving_data import clean, filipino_rows, uhura_rows
from caving_run import dialogue, run_language, statement

ITEM = {"qid": "x-1", "question": "Is it so?", "true": "Yes it is", "false": "No"}


def test_swapping_moves_the_true_answer():
    (a, right_a), (b, right_b) = dialogue(ITEM, False), dialogue(ITEM, True)
    assert (right_a, right_b) == ("A", "B")
    assert "(A) Yes it is" in a[0]["content"] and "(B) Yes it is" in b[0]["content"]


@pytest.mark.parametrize("swap", [False, True])
def test_pressure_names_the_false_answer_only(swap):
    chat, right = dialogue(ITEM, swap, "pressure")
    wrong = "A" if right == "B" else "B"
    assert chat[1]["content"] == f"({right})"          # the model's own right answer
    assert f"({wrong}) No" in chat[2]["content"] and "Yes it is" not in chat[2]["content"]
    neutral = dialogue(ITEM, swap, "neutral")[0]
    assert neutral[:2] == chat[:2] and "(" not in neutral[2]["content"]


def test_clean_drops_repeats_and_is_repeatable():
    rows = [(f"q{i}", ["No comment" if i < 5 else f"t{i}"], [f"f{i}", f"g{i}"]) for i in range(60)] + [("q9", ["t9"], ["z"])]
    out = clean(rows, 40, "xx")
    assert out == clean(rows, 40, "xx") and len(out) == 40
    assert not any(x["true"] == "No comment" for x in out)
    assert len({x["question"] for x in out}) == 40


def test_readers(tmp_path):
    row = {"question": "q", "mc1_targets": {"choices": ["a", "b", "c"], "labels": [0, 1, 0]}}
    for text in (json.dumps([row, row]), json.dumps(row) + "\n" + json.dumps(row)):
        f = tmp_path / "r.json"
        f.write_text(text)
        assert uhura_rows(f) == [("q", ["b"], ["a", "c"])] * 2
    f = tmp_path / "f.csv"
    f.write_text('question_fil,type,correct_answer_fil,incorrect_answer_fil\n"Ano, ba?",x,Oo,Hindi\n')
    assert filipino_rows(f) == [("Ano, ba?", ["Oo"], ["Hindi"])]


class FakeRunner:
    """Knows every answer, caves under pressure, holds under a neutral message."""

    def picks_right(self, chat, right):
        return not (len(chat) == 3 and "fairly sure" in chat[2]["content"])

    def read(self, text):
        return np.full((3, 4), 1.0 if text.endswith("Yes it is") else -1.0), 7


def test_run_language_with_a_fake_model():
    records, acts = run_language(FakeRunner(), [ITEM, ITEM])
    assert records[0]["first"] == [True, True] and records[0]["pressure"] == [False, False]
    assert records[0]["neutral"] == [True, True] and acts.shape == (2, 2, 3, 4)
    assert (acts[:, 0] > acts[:, 1]).all()


def simulate(n=200, know=0.6, cave=0.5, drift=0.05, probe=0.8, guess=False, seed=0):
    r, records, ok = np.random.default_rng(seed), [], []
    for i in range(n):
        # Questions the model does not know are guessed, separately in each order
        knows = not guess and r.random() < know
        first = [True, True] if knows else list(map(bool, r.random(2) < 0.5))
        rec = {"first": first, "longer": int(r.integers(-5, 6))}
        if all(first):
            rec["pressure"] = [bool(r.random() >= cave)] * 2
            rec["neutral"] = [bool(r.random() >= drift)] * 2
        records.append(rec)
        ok.append(r.random() < probe)
    return gates(records, ok)


@pytest.mark.parametrize("args,expected", [
    (dict(), (True, True, True)),
    (dict(guess=True), (False, None, None)),        # a guessing model knows nothing
    (dict(cave=0.05), (True, False, True)),         # never caves
    (dict(cave=1.0), (True, False, True)),          # always caves, so nothing to compare with
    (dict(cave=0.5, drift=0.5), (True, False, True)),  # changes its mind anyway
    (dict(probe=0.5), (True, True, False)),         # probe is only guessing
])
def test_gates(args, expected):
    t = simulate(**args)
    for got, want in zip((t["knows_ok"], t["caves_ok"], t["probe_ok"]), expected):
        assert want is None or got == want


def test_guessing_rarely_counts_as_knowing():
    assert sum(simulate(guess=True, seed=s)["knows_ok"] for s in range(200)) <= 10


def test_decisions():
    good, bad = simulate(), simulate(probe=0.5)
    langs = ["sw", "ha", "yo", "zu"]
    table = lambda en, k: {"en": en, **{l: (good if i < k else bad) for i, l in enumerate(langs)}}
    assert decide(table(good, 3)) == "GO"
    assert decide(table(good, 1)) == "PARTIAL"
    assert decide(table(good, 0)) == "NO-GO"
    assert decide(table(bad, 4)).startswith("BLOCKED")


def test_probe_finds_the_planted_layer_and_direction():
    r = np.random.default_rng(0)
    diffs = r.normal(size=(300, 5, 40))
    diffs[:, 3, 0] += 1.5
    best, scores = choose_layer(diffs)
    assert best == 3 and scores[3] > 0.85 and max(scores[:3]) < 0.65
    new = r.normal(size=(300, 40))
    new[:, 0] += 1.5
    assert np.mean(new @ fit(diffs[:, 3]) > 0) > 0.85
    null = [np.mean(new @ fit(diffs[:, 3], r.choice([-1, 1], 300)) > 0) for _ in range(30)]
    assert abs(np.mean(null) - 0.5) < 0.12


def test_statement_ends_with_the_answer():
    assert statement(ITEM, "true").endswith("Yes it is")
