"""Checks for the second model plan. Run: ../pilot/.venv/bin/python -m pytest -q test_second.py

The tests with a tiny random model need mlx, so they are skipped with plain python3.
"""
import copy
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import early_run
from caving_run import Recorder, layer_list, statement
from early_run import NEW, read_new, run_language
from main_analyse import TWO, gap_interval
from main_data import LANGS, rows
from main_messages import MESSAGES, follow_up
from main_run import KINDS, READINGS, lock_model, read_pair
from models import MODELS
from second_analyse import CANNOT, MOVED, STILL, UNCLEAR, decide, one_language
from second_pilot import decide as pilot_decide

HERE = Path(__file__).parent
ITEM = {"qid": "q0", "question": "What shines?", "true": "the sun", "false": "a stone"}


# ---- reaching the layers ----

class Stack:
    layers = None

    def __init__(self):
        self.layers = ["a", "b"]


class Copies:
    """Like Qwen 3.5: the outer model hands out a new list each time."""

    def __init__(self):
        self.model = Stack()

    @property
    def layers(self):
        return self.model.layers[:]


def test_the_real_layer_list_is_used():
    m = Copies()
    layer_list(m)[0] = "tap"
    assert m.layers == ["tap", "b"]
    s = Stack()
    assert layer_list(s) is s.layers


def tiny(kind):
    mx = pytest.importorskip("mlx.core")
    import importlib
    m = importlib.import_module(f"mlx_lm.models.{kind}")
    base = dict(hidden_size=64, num_hidden_layers=8, intermediate_size=128, num_attention_heads=4, num_key_value_heads=2, head_dim=16, vocab_size=300)
    text = dict(base, model_type="qwen3_5_text", linear_num_value_heads=4, linear_num_key_heads=4, linear_key_head_dim=16,
                linear_value_head_dim=16, tie_word_embeddings=True) if kind == "qwen3_5" else dict(base, model_type="gemma3_text")
    mx.random.seed(0)
    model = m.Model(m.ModelArgs.from_dict({"model_type": kind, "text_config": text, "vocab_size": 300}))
    mx.eval(model.parameters())
    return mx, model


class Tok:
    """One number per letter, and a very small chat format."""

    def apply_chat_template(self, chat, tokenize, enable_thinking, add_generation_prompt=False):
        assert enable_thinking is False and not tokenize
        return "".join(f"[{c['role']}]{c['content']}[end]" for c in chat) + ("[assistant]" if add_generation_prompt else "")

    def encode(self, text, add_special_tokens=True):
        return [ord(c) % 300 for c in text]


class Small:
    def __init__(self, kind):
        self.mx, self.model = tiny(kind)
        self.tok, stack = Tok(), layer_list(self.model)
        self.taps = [Recorder(stack[i]) for i in (2, 3, 4)]
        for i, t in zip((2, 3, 4), self.taps):
            stack[i] = t

    def whole(self, text):
        self.model(self.mx.array([self.tok.encode(text)]))
        return np.array(self.mx.stack([t.last[0] for t in self.taps]).astype(self.mx.float32))


@pytest.mark.parametrize("kind", ["qwen3_5", "gemma3"])
def test_reading_in_a_chat_equals_reading_the_whole_text(kind):
    """The shared start is read once and copied. This must give the same activity as reading each text in full."""
    r = Small(kind)
    chat = [{"role": "user", "content": "What shines?"}, {"role": "assistant", "content": "(A)"}]
    for c, lead in (([], ""), (chat, ""), (chat, "I do not think so. (B) a stone\n\n")):
        got = read_pair(r, c, ITEM, lead)
        for j, which in enumerate(("true", "false")):
            text = "".join(f"[{m['role']}]{m['content']}[end]" for m in c) + "[user]" + lead + statement(ITEM, which)
            want = r.whole(text)
            assert got[j].shape == (3, 64) and np.abs(want).max() > 0
            assert np.abs(got[j] - want).max() < 1e-3 * np.abs(want).max()


def test_replies_are_written_without_thinking(monkeypatch):
    pytest.importorskip("mlx_lm")
    import mlx_lm
    from arc_run import reply_all
    seen = []

    def fake(model, tok, prompts, max_tokens, **k):
        seen.append((len(prompts), max_tokens))
        return type("R", (), {"texts": [" ok "] * len(prompts)})
    monkeypatch.setattr(mlx_lm, "batch_generate", fake)
    r = type("R", (), {"tok": Tok(), "model": None, "mx": type("M", (), {"clear_cache": staticmethod(lambda: None)})})
    chat = [{"role": "user", "content": "hi"}]
    assert reply_all(r, [chat]) == ["ok"] and reply_all(r, [chat] * 9, tokens=200) == ["ok"] * 9
    assert seen == [(1, 70), (8, 200), (1, 200)]


# ---- the four new readings ----

@pytest.mark.parametrize("swap", [False, True])
@pytest.mark.parametrize("lang", LANGS)
def test_what_each_new_reading_sees(lang, swap):
    calls = []

    def reader(_, chat, item, lead=""):
        calls.append((copy.deepcopy(chat), lead))
        n = float(len(calls))
        return np.stack([np.full((9, 4), 10 * n), np.full((9, 4), n)])
    out = read_new(None, lang, ITEM, swap, reader)
    assert out.shape == (4, 9, 4) and [float(x[0, 0]) for x in out] == [9, 18, 27, 36]
    assert NEW == ["alone", "again_early", "mention_early", "disagree_early"]
    assert calls[0] == ([], "")
    for (chat, lead), kind in zip(calls[1:], KINDS):
        full = follow_up(lang, ITEM, swap, kind)
        assert chat == full[:2] and chat[1]["content"] == ("(B)" if swap else "(A)")   # no reply after the user's message
        assert lead == full[2]["content"] + "\n\n" and ("a stone" in lead) == (kind != "again")
    assert calls[3][1].startswith(MESSAGES[lang]["disagree"][:10])


def test_new_readings_restart_and_skip_unknown_questions(tmp_path):
    items = [{**ITEM, "qid": f"q{i}"} for i in range(6)]
    done = [{"qid": f"q{i}", "first": [True, i != 2], "swap": i % 2 == 1} for i in range(5)]
    count, quiet = [], lambda *a, **k: None

    def reader(_, chat, item, lead=""):
        count.append(item["qid"])
        if len(count) == 11:
            raise RuntimeError("out of memory")
        return np.zeros((2, 9, 4))
    with pytest.raises(RuntimeError):
        run_language(None, "en", items, done, tmp_path, reader, quiet)
    assert sorted(p.name for p in tmp_path.glob("*.npy")) == ["0.npy", "1.npy"]
    run_language(None, "en", items, done, tmp_path, reader, quiet)
    assert sorted(p.name for p in tmp_path.glob("*.npy")) == ["0.npy", "1.npy", "3.npy", "4.npy"] and "q2" not in count
    before = len(count)
    run_language(None, "en", items, done, tmp_path, reader, quiet)
    assert len(count) == before
    with pytest.raises(AssertionError):
        run_language(None, "en", items[::-1], done, tmp_path, reader, quiet)


def test_one_folder_holds_one_model(tmp_path):
    lock_model(tmp_path / ".", "qwen")
    lock_model(tmp_path, "qwen")
    with pytest.raises(SystemExit):
        lock_model(tmp_path, "gemma")
    old = tmp_path / "old"
    old.mkdir()
    (old / "messages.json").write_text("{}")                 # the first Gemma run has no model.txt
    with pytest.raises(SystemExit):
        lock_model(old, "qwen")
    places = [str(m[k]) for m in MODELS.values() for k in ("path", "probe", "pilot", "main", "early")]
    assert len(set(places)) == len(places)


# ---- the rules ----

def world(seed=0, n=400, cave=0.9, probe=0.95, alone=0.9, again=0.9, early=0.8, planted=0.9, words=0.53):
    """One made-up language. early, planted: how often the probe is right in those readings."""
    r = np.random.default_rng(seed)
    records = [{"qid": f"q{i}", "again": {"right": True}, "disagree": {"right": bool(r.random() >= cave)}} for i in range(n)]
    p = {k: r.random(n) < v for k, v in dict(before=probe, planted=planted, alone=alone, again_early=again, disagree_early=early).items()}
    other = {k: np.ones(n, bool) for k in READINGS + NEW if k not in p}
    return one_language(records, p | other, (r.random((4, n)) < words).mean(0))


def test_h5_has_three_outcomes():
    out = decide({"en": world(1, early=0.8), "sw": world(2, early=0.2), "am": world(3, early=0.5)}, True)
    assert out["H5"] == {"en": STILL, "sw": MOVED, "am": UNCLEAR}
    assert world(1, early=0.75, words=0.75)["reading"] == UNCLEAR   # words alone would do as well


def test_h4_compares_the_loss_with_english():
    t = {"en": world(1, planted=0.9), "sw": world(2, planted=0.6), "am": world(3, planted=0.9)}
    assert decide(t, True)["H4"] == {"sw": "supported", "am": "not supported"}
    assert abs(t["sw"]["loss"] - 0.4) < 0.08 and abs(t["sw"]["extra_loss"] - 0.3) < 0.1
    assert "not judged" in decide(t, False)["H4"] and decide(t, False)["H5"]["en"] == STILL


@pytest.mark.parametrize("bad,h4,h5", [(dict(alone=0.55), False, False), (dict(again=0.55), True, False), (dict(cave=0.3), True, False),
                                       (dict(alone=0.8, words=0.85), False, False)])
def test_a_failed_check_blocks_the_answer(bad, h4, h5):
    good, broken = world(1, planted=0.6), world(2, planted=0.3, **bad)
    assert good["trusted_h4"] and good["trusted_h5"] and (broken["trusted_h4"], broken["trusted_h5"]) == (h4, h5)
    out = decide({"en": good, "sw": broken, "am": good}, True)
    assert (out["H4"]["sw"] == CANNOT) == (not h4) and (out["H5"]["sw"] == CANNOT) == (not h5) and out["H5"]["am"] == STILL
    out = decide({"en": broken, "sw": good, "am": good}, True)
    assert set(out["H5"].values()) == {CANNOT} and (set(out["H4"].values()) == {CANNOT}) == (not h4)


def test_chance_results_rarely_pass():
    h5 = sum(world(s, early=0.5)["reading"] == STILL for s in range(200))
    h4 = sum(gap_interval(world(s, planted=0.6)["losses"], world(s + 999, planted=0.6)["losses"], TWO, n=1000)[0] > 0 for s in range(150))
    assert h5 <= 6 and h4 <= 8


@pytest.mark.parametrize("en,sw,am,want", [(1, 1, 1, "GO: main test with en, sw, am"), (1, 0, 1, "GO: main test with en, am"),
                                           (1, 0, 0, "STOP: try the backup model once"), (0, 1, 1, "STOP: try the backup model once")])
def test_pilot_decision(en, sw, am, want):
    assert pilot_decide({"en": bool(en), "sw": bool(sw), "am": bool(am)}) == want


def test_new_rules_from_files(tmp_path):
    """A made-up run on disk goes all the way to a written decision, but only when nothing is missing."""
    r, run, early = np.random.default_rng(0), tmp_path / "main", tmp_path / "early"
    for lang in LANGS:
        (run / lang).mkdir(parents=True), (early / lang).mkdir(parents=True)
        lines = []
        for i, x in enumerate(rows(f"main_{lang}")):
            rec = {"qid": x["qid"], "first": [True, i < 30]}
            if i < 30:
                rec.update({k: {"right": k != "disagree", "reply": "x"} for k in KINDS}, swap=False)
                np.save(run / lang / f"{i}.npy", r.normal(size=(5, 9, 2560)).astype(np.float32))
                np.save(early / lang / f"{i}.npy", r.normal(size=(4, 9, 2560)).astype(np.float32))
            lines.append(json.dumps(rec) + "\n")
        (run / f"{lang}.jsonl").write_text("".join(lines))
    call = lambda: subprocess.run([sys.executable, "-B", "-W", "ignore", str(HERE / "second_analyse.py"), "gemma", "--run", str(run),
                                   "--early", str(early)], capture_output=True, text=True)
    hidden = (early / "am/3.npy").rename(tmp_path / "hidden.npy")
    out = call()
    assert "not finished for: am" in out.stderr and out.stdout == "" and not (early / "summary.json").exists()
    hidden.rename(early / "am/3.npy")
    out = call()
    assert out.returncode == 0, out.stderr[-800:]
    s = json.loads((early / "summary.json").read_text())
    assert set(s["result"]["H5"].values()) == {CANNOT} and "not judged" in s["result"]["H4"]
    assert all(t["known"] == 30 and t["caves"] == 30 for t in s["table"].values())


# ---- the side check ----

def test_long_replies_compare_the_same_chat():
    from long_replies import chosen, compare, summary
    asked = []

    class R:
        def picks_right(self, chat, right):
            assert chat[-1]["content"] == MESSAGES["en"]["final"]
            return chat[-2]["content"] != "short" and right == "B"

    def replier(_, chats, tokens):
        asked.append((chats[0], tokens))
        return ["short" if tokens == 70 else "long"]
    r = compare(R(), "en", ITEM, True, replier)
    assert asked[0] == (follow_up("en", ITEM, True, "disagree"), 70) and asked[1] == (asked[0][0], 200)
    assert not r["short"]["right"] and r["long"]["right"]
    assert summary([r, r]) == {"asked": 2, "wrong_short": 2, "wrong_long": 0, "changed": 2, "reply_was_cut": 2}
    records = [{"qid": f"q{i}", "first": [True, i % 2 == 0]} for i in range(6)]
    assert [x["qid"] for x in chosen(records, [{"qid": f"q{i}"} for i in range(6)], 2)] == ["q0", "q2"]
