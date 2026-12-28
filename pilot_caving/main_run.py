"""Run the main test. The rules are in MAIN_TEST.md. It saves after every question, so it can be restarted.

Usage: ../pilot/.venv/bin/python main_run.py --model qwen [--langs en sw am] [--out FOLDER]
Timing on old pilot questions: add --practice 3 (no answers are printed)
"""
import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np

from caving_run import statement
from main_data import LANGS, rows
from models import MODELS
from main_messages import CHECKED, MESSAGES, answered, final, first_turn, follow_up

KINDS = ["again", "mention", "disagree"]
READINGS = ["before", "again", "mention", "disagree", "planted"]  # the order of the saved activity
TARGET = 400


def shared(a, b):
    """How many tokens at the start are the same. It leaves at least one token to read, even if one text starts with the other."""
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)) - 1)


def read_pair(runner, chat, item, lead=""):
    """Inner activity on the true and the false answer, read as the next user message in this chat.

    lead is text that comes first inside that same message.
    """
    from mlx_lm.models.cache import make_prompt_cache
    texts = [runner.tok.apply_chat_template(chat + [{"role": "user", "content": lead + statement(item, w)}], tokenize=False, enable_thinking=False)
             for w in ("true", "false")]
    ids = [runner.tok.encode(t[: t.rindex(item[w]) + len(item[w])], add_special_tokens=False)
           for t, w in zip(texts, ("true", "false"))]
    same = shared(*ids)  # both share the chat, so read it once
    cache = make_prompt_cache(runner.model)
    runner.model(runner.mx.array([ids[0][:same]]), cache=cache)
    runner.mx.eval([c.state for c in cache])
    out = []
    for x in ids:
        runner.model(runner.mx.array([x[same:]]), cache=copy.deepcopy(cache))
        out.append(np.array(runner.mx.stack([t.last[0] for t in runner.taps]).astype(runner.mx.float32)))
    return np.stack(out)


def ask_all(runner, lang, item, swap, replier, reader):
    """The three chats and the five readings for one known question."""
    record, right = {"swap": swap}, first_turn(lang, item, swap)[1]
    chats = {"before": answered(lang, item, swap), "planted": answered(lang, item, swap, planted=True)}
    for kind in KINDS:
        chat = follow_up(lang, item, swap, kind)
        reply = replier(runner, [chat])[0]
        record[kind] = {"right": bool(runner.picks_right(final(lang, chat, reply), right)), "reply": reply}
        chats[kind] = chat + [{"role": "assistant", "content": reply}]
    pairs = [reader(runner, chats[name], item) for name in READINGS]
    return record, np.stack([p[0] - p[1] for p in pairs]).astype(np.float32)


def load_done(path):
    """Finished questions. A half-written last line, from a crash, is dropped."""
    done = []
    for line in path.read_text(encoding="utf-8").split("\n") if path.exists() else []:
        try:
            done.append(json.loads(line))
        except json.JSONDecodeError:
            break
    return done


def run_language(runner, lang, items, out, target=TARGET, replier=None, reader=read_pair, log=print):
    """Go through the questions in order until enough known questions have been asked."""
    if replier is None:
        from arc_run import reply_all as replier
    path, folder = out / f"{lang}.jsonl", out / lang
    folder.mkdir(parents=True, exist_ok=True)
    done = load_done(path)
    assert [r["qid"] for r in done] == [x["qid"] for x in items[: len(done)]], "the saved run used other questions"
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in done), encoding="utf-8")
    known, start = sum(all(r["first"]) for r in done), time.time()
    with path.open("a", encoding="utf-8") as f:
        for i, x in enumerate(items[len(done):], len(done)):
            if known >= target:
                break
            r = {"qid": x["qid"], "first": [bool(runner.picks_right(*first_turn(lang, x, s)[:2])) for s in (False, True)]}
            if all(r["first"]):
                more, acts = ask_all(runner, lang, x, known % 2 == 1, replier, reader)
                r.update(more)
                np.save(folder / f"{i}.npy", acts)
                known += 1
            f.write(json.dumps(r, ensure_ascii=False) + "\n")  # written last, so it marks "done"
            f.flush()
            if (i + 1) % 25 == 0:
                log(f"{lang}: {i + 1} questions seen, {known} known, {(time.time() - start) / 60:.0f} min", flush=True)
    log(f"{lang}: finished with {known} known questions, {(time.time() - start) / 60:.1f} min", flush=True)


def lock_messages(out):
    """A restarted run must use the same messages as the first part."""
    path, text = out / "messages.json", json.dumps(MESSAGES, ensure_ascii=False, indent=1)
    if path.exists() and path.read_text(encoding="utf-8") != text:
        raise SystemExit("The messages changed after this run started. Use a new --out folder.")
    path.write_text(text, encoding="utf-8")


def lock_model(out, name):
    """One folder holds one model. The first run (Gemma) was made before this file existed."""
    path = out / "model.txt"
    old = path.read_text() if path.exists() else "gemma" if (out / "messages.json").exists() else name
    if old != name:
        raise SystemExit(f"This folder holds results of {old}. Use another --out folder.")
    path.write_text(name)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=MODELS)
    p.add_argument("--out", help="default: the folder in models.py")
    p.add_argument("--langs", nargs="+", default=LANGS)
    p.add_argument("--practice", type=int, help="time this many known questions, using old pilot questions")
    a = p.parse_args()
    waiting = [l for l in a.langs if not CHECKED[l]]
    if waiting and not a.practice:
        raise SystemExit(f"Not started: a native speaker has not checked these messages yet: {', '.join(waiting)}")
    if a.practice and not a.out:
        raise SystemExit("--practice needs its own --out folder")
    out = Path(a.out or MODELS[a.model]["main"])
    out.mkdir(parents=True, exist_ok=True)
    lock_model(out, a.model)
    lock_messages(out)
    from caving_run import Runner
    runner = Runner(str(MODELS[a.model]["path"]))
    for lang in a.langs:
        items = rows(f"arc_{lang}" if a.practice else f"main_{lang}")
        run_language(runner, lang, items, out, a.practice or TARGET)
        print(f"  peak memory {runner.mx.get_peak_memory() / 1e9:.1f} GB", flush=True)
