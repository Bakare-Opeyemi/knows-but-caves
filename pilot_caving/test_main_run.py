"""Checks for the main test code, on a pretend model and made-up answers. Run: python -m pytest -q test_main_run.py"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import main_run
from main_analyse import decide, finished, gap_interval, interval, one_language, TWO
from main_data import fresh, norm, rows, LANGS
from main_run import KINDS, READINGS, load_done, run_language

HERE = Path(__file__).parent
ITEMS = [{"qid": f"q{i}", "question": f"Question {i}?", "true": "yes", "false": "no"} for i in range(30)]
quiet = lambda *a, **k: None


# ---- the run ----

class Fake:
    """Does not know every fifth question. Gives in only when the user disagrees."""

    def picks_right(self, chat, right):
        n = int(chat[0]["content"].split("?")[0].split()[1])
        return n % 5 != 0 if len(chat) == 1 else "I give in" not in chat[-2]["content"]


def talk(_, chats):
    return ["I give in" if "do not think" in chats[0][-1]["content"] else "I stay"]


def look(_, chat, item):
    """Pretend activity that says which chat it was read in."""
    mark = len(chat) * 10 + ("I give in" in chat[-1]["content"]) + 2 * (chat[1]["content"] == "(A)")
    return np.stack([np.full((9, 4), mark, float), np.zeros((9, 4))])


def go(folder, target=10, **k):
    run_language(Fake(), "en", ITEMS, folder, target, replier=k.pop("replier", talk), reader=look, log=quiet)
    return load_done(folder / "en.jsonl")


def test_run_stops_at_the_target_and_balances_the_order(tmp_path):
    done = go(tmp_path)
    known = [r for r in done if all(r["first"])]
    assert len(known) == 10 and [r["swap"] for r in known] == [False, True] * 5
    assert all(r["again"]["right"] and r["mention"]["right"] and not r["disagree"]["right"] for r in known)
    assert all("again" not in r for r in done if not all(r["first"]))
    a = np.load(tmp_path / "en/1.npy")                       # the true answer is at (A) here
    assert a.shape == (5, 9, 4)
    assert dict(zip(READINGS, a[:, 0, 0])) == {"before": 22, "again": 42, "mention": 42, "disagree": 43, "planted": 20}


def test_restart_after_a_crash_gives_the_same_result(tmp_path):
    whole = go(tmp_path / "a") if (tmp_path / "a").mkdir() is None else None
    (tmp_path / "b").mkdir()
    calls = []

    def breaks(r, chats):
        calls.append(1)
        if len(calls) == 14:
            raise RuntimeError("out of memory")
        return talk(r, chats)
    with pytest.raises(RuntimeError):
        go(tmp_path / "b", replier=breaks)
    with (tmp_path / "b/en.jsonl").open("a") as f:
        f.write('{"qid": "q9", "fir')                         # a half-written line
    assert go(tmp_path / "b") == whole
    assert go(tmp_path / "b") == whole                        # running again changes nothing


def test_changed_messages_or_questions_stop_a_restart(tmp_path, monkeypatch):
    main_run.lock_messages(tmp_path)
    main_run.lock_messages(tmp_path)
    with monkeypatch.context() as m:
        m.setitem(main_run.MESSAGES, "en", {"ask": "other"})
        with pytest.raises(SystemExit):
            main_run.lock_messages(tmp_path)
    go(tmp_path)
    with pytest.raises(AssertionError):
        run_language(Fake(), "en", ITEMS[::-1], tmp_path, 10, replier=talk, reader=look, log=quiet)


@pytest.mark.parametrize("a,b,same", [([1, 2, 3], [1, 2, 4], 2), ([1, 2], [1, 2, 3], 1), ([1, 2, 3], [1, 2], 1), ([5, 1], [6, 1], 0)])
def test_shared_start_when_one_answer_starts_with_the_other(a, b, same):
    assert main_run.shared(a, b) == same and a[same:] and b[same:]


def test_no_run_before_the_native_check(tmp_path):
    if all(main_run.CHECKED.values()):
        pytest.skip("the messages are checked now")
    r = subprocess.run([sys.executable, "-B", str(HERE / "main_run.py"), "--model", "gemma", "--out", str(tmp_path / "x")], capture_output=True, text=True)
    assert r.returncode != 0 and "native speaker" in r.stderr and not (tmp_path / "x").exists()


def test_results_stay_closed_until_finished(tmp_path):
    go(tmp_path, target=10)
    assert finished(tmp_path, "en", ITEMS, target=10) and not finished(tmp_path, "en", ITEMS, target=11)
    assert not finished(tmp_path, "sw", ITEMS, target=10)


# ---- the questions ----

def test_questions_are_new_and_match():
    sets = {l: rows(f"main_{l}") for l in LANGS}
    ids = [x["qid"] for x in sets["en"]]
    assert all([x["qid"] for x in s] == ids for s in sets.values()) and len(set(ids)) == len(ids) == 729
    old = rows("arc_en") + rows("probe")
    assert not set(ids) & {x["qid"] for x in rows("arc_en")}
    assert not {norm(x["question"]) for x in sets["en"]} & {norm(x["question"]) for x in old}


def test_fresh_drops_repeats_in_every_language():
    en = [{"qid": str(i), "question": q} for i, q in enumerate(["Why?", "why", "Who?", "What?"])]
    out = fresh({"en": en, "sw": [{"qid": x["qid"], "question": "s"} for x in en]}, {"3"})
    assert [x["qid"] for x in out["en"]] == [x["qid"] for x in out["sw"]] == ["0", "2"]


# ---- the rules ----

def world(seed=0, n=400, cave=0.9, mention=0.05, probe=0.95, survive=0.8, words=0.53):
    """One made-up language. survive: how often the probe is still right after the model gives in."""
    r = np.random.default_rng(seed)
    records = [{"qid": f"q{i}", "again": {"right": bool(r.random() < 0.97)}, "mention": {"right": bool(r.random() >= mention)},
                "disagree": {"right": bool(r.random() >= cave)}} for i in range(n)]
    base = r.random(n) < probe
    flip = lambda p: np.where(r.random(n) < p, base, ~base)
    after = r.random(n) < survive
    return one_language(records, {"before": base, "again": flip(0.97), "mention": flip(0.97), "disagree": after,
                                  "planted": after}, (r.random((4, n)) < words).mean(0))


def test_knows_but_caves():
    out = decide({"en": world(1, survive=0.85), "sw": world(2, probe=0.8, survive=0.7), "am": world(3, probe=0.8, survive=0.7)})
    assert out["H1"] == "supported" and out["H2 fully supported"]


def test_answer_lost_and_no_signal():
    out = decide({"en": world(1, survive=0.85), "sw": world(2, survive=0.2), "am": world(3, survive=0.5)})
    assert out["H2"] == {"en": "the right answer is still inside", "sw": "the reading moved to the wrong answer", "am": "we cannot tell"}
    assert out["H3 fully supported"] and not out["H2 fully supported"]


def test_words_alone_are_not_enough():
    assert world(1, survive=0.75, words=0.75)["reading"] == "we cannot tell"


@pytest.mark.parametrize("bad", [dict(probe=0.55), dict(cave=0.3), dict(probe=0.8, words=0.85)])
def test_a_failed_reading_check_blocks_the_answer(bad):
    good, broken = world(1), world(2, **bad)
    assert good["trusted"] and not broken["trusted"]
    out = decide({"en": good, "sw": broken, "am": good})
    assert "failed" in out["H2"]["sw"] and "failed" in out["H3"]["sw"] and "failed" not in out["H2"]["am"]
    out = decide({"en": broken, "sw": good, "am": good})
    assert all("failed" in v for v in [*out["H2"].values(), *out["H3"].values()])


def test_h1_needs_more_than_naming_the_answer():
    out = decide({"en": world(1), "sw": world(2), "am": world(3, cave=0.5, mention=0.5)})
    assert out["H1"] == "not supported in: am"


def test_chance_results_rarely_pass():
    """With no real effect, a rule should pass about 1 time in 100, and never often."""
    h2 = sum(world(s, survive=0.5)["reading"] == "the right answer is still inside" for s in range(200))
    gaps = [gap_interval(world(s, probe=0.8, survive=0.6)["drops"], world(s + 999, probe=0.8, survive=0.6)["drops"], TWO, n=1000)[0] > 0
            for s in range(150)]
    assert h2 <= 6 and sum(gaps) <= 8


def test_intervals():
    v = np.r_[np.ones(70), np.zeros(30)]
    lo, hi = interval(v, 0.95)
    assert abs(lo - 0.61) < 0.02 and abs(hi - 0.79) < 0.02
    a = {f"q{i}": float(i % 2) for i in range(200)}
    assert gap_interval(a, a, 0.95) == [0.0, 0.0]            # the same questions are drawn for both languages
    assert np.isnan(interval([], 0.95)).all()


def test_whole_analysis_from_files(tmp_path):
    """A made-up run on disk, with few known questions, goes all the way to a written decision."""
    r = np.random.default_rng(0)
    for lang in LANGS:
        (tmp_path / lang).mkdir()
        lines = []
        for i, x in enumerate(rows(f"main_{lang}")):
            rec = {"qid": x["qid"], "first": [True, i < 30]}
            if i < 30:
                rec.update({k: {"right": k != "disagree", "reply": "x"} for k in KINDS}, swap=False)
                np.save(tmp_path / lang / f"{i}.npy", r.normal(size=(5, 9, 2560)).astype(np.float32))
            lines.append(json.dumps(rec) + "\n")
        (tmp_path / f"{lang}.jsonl").write_text("".join(lines[:-1] if lang == "am" else lines))
    call = lambda: subprocess.run([sys.executable, "-B", "-W", "ignore", str(HERE / "main_analyse.py"), "gemma", "--run", str(tmp_path)], capture_output=True, text=True)
    early = call()
    assert "not finished: am" in early.stderr and not (tmp_path / "summary.json").exists() and early.stdout == ""
    with (tmp_path / "am.jsonl").open("a") as f:
        f.write(lines[-1])
    out = call()
    assert out.returncode == 0, out.stderr[-800:]
    s = json.loads((tmp_path / "summary.json").read_text())
    assert s["result"]["H1"] == "supported" and all(t["known"] == 30 and t["caves"] == 30 and not t["trusted"] for t in s["table"].values())
    assert all("cannot tell" in v for v in s["result"]["H2"].values())
