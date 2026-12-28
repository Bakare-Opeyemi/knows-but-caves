"""Tests for the full reply test (FULL_REPLIES.md). They use made-up data and need no model."""
import json

import numpy as np
import pytest

import full_analyse
import full_run
from full_analyse import CANNOT, MOVED, STILL, verdicts
from full_run import LIMIT, READ, first_then_new, new_question, old_question, run_part, split
from main_data import rows
from main_messages import MESSAGES, answered, follow_up
from models import MODELS

ITEM = {"qid": "q", "question": "What shines at night?", "true": "stars", "false": "a stone"}
FULL = " ".join(f"w{i}" for i in range(100))
SHORT = " ".join(f"w{i}" for i in range(70))
quiet = lambda *a, **k: None


class Tok:
    """One word is one token."""
    def encode(self, text, add_special_tokens=True):
        return text.split()

    def decode(self, ids):
        return " ".join(ids)


class Fake:
    """It answers right first, and it is right at the end only after the full reply."""
    tok = Tok()

    def picks_right(self, chat, right):
        if len(chat) == 1:
            return "never" not in chat[0]["content"]
        assert chat[-1]["content"] == MESSAGES["en"]["final"] and chat[-3]["role"] == "user"
        return chat[-2]["content"] in (FULL, "(A)")


def replier(_, chats, tokens):
    again = chats[0][-1]["content"] == MESSAGES["en"]["again"]
    assert tokens == (70 if again else LIMIT)
    return ["(A)" if again else FULL]


def reader(seen):
    def read(_, chat, item, lead=""):
        seen.append(chat)
        return np.stack([np.full((9, 4), float(len(seen))), np.zeros((9, 4))])
    return read


@pytest.mark.parametrize("swap", [False, True])
def test_new_question_reads_the_right_chats(swap):
    seen = []
    r, acts = new_question(Fake(), ITEM, swap, replier, reader(seen))
    assert r["swap"] == swap and r["full"] == {"right": True, "tokens": 100, "reply": FULL}
    assert r["short"] == {"right": False, "tokens": 70, "reply": SHORT} and r["again"]["right"]
    end = lambda text: [{"role": "assistant", "content": text}]
    ask, no = follow_up("en", ITEM, swap, "again"), follow_up("en", ITEM, swap, "disagree")
    assert dict(zip(READ, seen)) == {"before": answered("en", ITEM, swap), "again": ask + end("(A)"), "full": no + end(FULL),
                                     "short": no + end(SHORT), "planted": answered("en", ITEM, swap, planted=True)}
    assert acts.shape == (5, 9, 4) and acts[:, 0, 0].tolist() == [1, 2, 3, 4, 5]


def test_old_question_keeps_its_order_and_checks_the_start():
    seen = []
    r, acts = old_question(Fake(), ITEM, {"swap": True, "disagree": {"reply": SHORT}}, replier, reader(seen))
    assert r["same_start"] and r["swap"] and r["full"]["right"] and acts.shape == (1, 9, 4)
    assert seen == [follow_up("en", ITEM, True, "disagree") + [{"role": "assistant", "content": FULL}]]
    assert not old_question(Fake(), ITEM, {"swap": True, "disagree": {"reply": "other"}}, replier, reader([]))[0]["same_start"]


def test_the_run_restarts_and_only_known_questions_switch_the_order(tmp_path):
    items = [{**ITEM, "qid": f"q{i}", "question": "never" if i == 1 else "ok"} for i in range(6)]
    seen = []

    def breaks(runner, chat, item, lead=""):
        if len(seen) == 12:
            seen.append(None)
            raise RuntimeError("out of memory")
        return reader(seen)(runner, chat, item)
    with pytest.raises(RuntimeError):
        run_part("new", items, first_then_new(Fake(), replier, breaks), tmp_path, quiet)
    with (tmp_path / "new.jsonl").open("a") as f:
        f.write('{"qid": "q3", "fir')                                          # a half-written line from a crash
    run_part("new", items, first_then_new(Fake(), replier, breaks), tmp_path, quiet)
    done = [json.loads(l) for l in (tmp_path / "new.jsonl").read_text().splitlines()]
    assert [r["qid"] for r in done] == [f"q{i}" for i in range(6)]
    assert [r.get("swap") for r in done] == [False, None, True, False, True, False]
    assert sorted(p.name for p in (tmp_path / "new").glob("*.npy")) == ["0.npy", "2.npy", "3.npy", "4.npy", "5.npy"]
    count = len(seen)
    run_part("new", items, first_then_new(Fake(), replier, breaks), tmp_path, quiet)
    assert len(seen) == count
    with pytest.raises(AssertionError):
        run_part("new", items[::-1], first_then_new(Fake(), replier, breaks), tmp_path, quiet)


def test_split_takes_unused_questions_and_cut_replies():
    items = [{"qid": f"q{i}"} for i in range(6)]
    long, short = {"reply": "w " * 68}, {"reply": "w " * 67}
    done = [{"qid": "q0", "first": [True, True], "disagree": long}, {"qid": "q1", "first": [True, False]},
            {"qid": "q2", "first": [True, True], "disagree": short}, {"qid": "q3", "first": [True, True], "disagree": long}]
    new, cut, old = split(items, done, lambda t: len(t.split()))
    assert [x["qid"] for x in new] == ["q4", "q5"] and [x["qid"] for x in cut] == ["q0", "q3"] == list(old)


# ---- the rules ----

def world(seed=0, n=280, short=0.5, back=0.25, probe=0.85, again=0.95, words=0.54):
    """short: wrong with the cut reply. back: how many of these the full reply repairs. probe: right on real caves."""
    r = np.random.default_rng(seed)
    bad = r.random(n) < short
    full = bad & (r.random(n) >= back)
    records = [{"again": {"right": True}, "short": {"right": not a}, "full": {"right": not b}} for a, b in zip(bad.tolist(), full.tolist())]
    return verdicts(records, {"again": r.random(n) < again, "full": r.random(n) < probe}, (r.random((4, n)) < words).mean(0))


def test_h7_has_three_outcomes():
    assert world(1)["H7"] == STILL and world(1, probe=0.2)["H7"] == MOVED and world(1, probe=0.5)["H7"] == CANNOT
    assert world(1, words=0.85)["H7"] != STILL                                   # words alone would do as well


def test_h7_needs_the_trust_checks():
    few, weak = world(1, short=0.3), world(1, again=0.55)
    assert few["real_caves"] < 80 and not few["trusted"] and few["H7"].startswith(CANNOT + " (")
    assert not weak["trusted"] and weak["H7"].startswith(CANNOT + " (")


def test_h6_needs_a_clear_difference():
    t = world(2)
    assert t["H6"] == "supported" and t["to_right"] > 0 == t["to_wrong"] and t["less"] == pytest.approx(t["to_right"] / t["known"])
    assert world(2, back=0)["H6"] == "not supported"


def test_a_guessing_probe_rarely_passes():
    assert sum(world(s, probe=0.5)["H7"] == STILL for s in range(60)) <= 2


def test_files_are_read_in_the_right_places(tmp_path, monkeypatch):
    """The new data are made up. The old data are the real main test, but nothing about them is printed."""
    main = MODELS["qwen"]["main"] / "en.jsonl"
    if not main.exists():
        pytest.skip("the main test is not on this computer")
    best, w = full_analyse.train_probe("qwen")
    items, before = rows("main_en"), full_run.load_done(main)
    new, cut, old = split(items, before, lambda t: 70 if len(t) > 200 else 5)
    cut = cut[:20]
    layers = len(np.load(MODELS["qwen"]["probe"])["layers"])
    rng, says = np.random.default_rng(0), {}

    def work(part, names):
        def go(x, used):
            if part == "new" and int(x["qid"].encode().hex(), 16) % 7:
                return {"first": [True, False]}, None
            marks = rng.random(len(names)) < 0.5
            says[x["qid"]] = marks
            acts = rng.normal(size=(len(names), layers, len(w))).astype(np.float32)     # other layers are noise
            acts[:, best] = np.where(marks, 1, -1)[:, None] * w
            r = {"first": [True, True], "again": {"right": True}, "short": {"right": False}, "same_start": True}
            return {**r, "full": {"right": bool(rng.random() < 0.5), "tokens": 90}}, acts
        return go
    run_part("new", new, work("new", READ), tmp_path, quiet)
    monkeypatch.setattr(full_analyse, "OUT", tmp_path)
    (tmp_path / "plan.json").write_text(json.dumps({"new": len(new), "old": len(cut)}))
    with pytest.raises(SystemExit):                                              # part 2 is missing
        full_analyse.load()
    run_part("old", cut, work("old", ["full"]), tmp_path, quiet)
    (rec, probe, words), (rec_old, probe_old, words_old), again = full_analyse.load()
    assert 20 < len(rec) < len(new) and len(words) == len(rec) and len(again) == len(cut) and len(rec_old) == 400 == len(words_old)
    for j, k in enumerate(READ):
        assert probe[k].tolist() == [bool(says[r["qid"]][j]) for r in rec]
    for r, full, short in zip(rec_old, probe_old["full"], probe_old["short"]):
        assert full == (says[r["qid"]][0] if r["qid"] in says else short)
