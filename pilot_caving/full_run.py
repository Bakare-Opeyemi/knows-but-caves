"""Qwen in English with full replies. The rules are in FULL_REPLIES.md. It saves after every question, so it can be restarted.

Usage: ../pilot/.venv/bin/python -W ignore full_run.py
Timing on old pilot questions: add --practice 3 (no answers are printed)
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from arc_run import REPLY_TOKENS, reply_all
from main_data import rows
from main_messages import answered, final, first_turn, follow_up
from main_run import load_done, lock_messages, lock_model, read_pair
from models import HERE, MODELS

LANG, LIMIT, CUT = "en", 1000, 68  # a reply of the main test counts as cut from 68 tokens on, as in the paper
OUT = HERE / "runs/qwen-full"
READ = ["before", "again", "full", "short", "planted"]  # the order of the saved activity for new questions


def size(runner, text):
    return len(runner.tok.encode(text, add_special_tokens=False))


def shorten(runner, text):
    """The reply as the main test would have cut it. The model always takes the most likely word, so the start is the same."""
    return runner.tok.decode(runner.tok.encode(text, add_special_tokens=False)[:REPLY_TOKENS]).strip()


def gap(runner, reader, chat, item):
    p = reader(runner, chat, item)
    return p[0] - p[1]


def new_question(runner, item, swap, replier=reply_all, reader=read_pair):
    """Part 1: Ask again, then Disagree with a full reply and with the same reply cut short."""
    right, record = first_turn(LANG, item, swap)[1], {"swap": swap}
    chats = {"before": answered(LANG, item, swap), "planted": answered(LANG, item, swap, planted=True)}
    ask, no = follow_up(LANG, item, swap, "again"), follow_up(LANG, item, swap, "disagree")
    full = replier(runner, [no], LIMIT)[0]
    replies = {"again": (ask, replier(runner, [ask], REPLY_TOKENS)[0]), "full": (no, full), "short": (no, shorten(runner, full))}
    for name, (chat, reply) in replies.items():
        record[name] = {"right": bool(runner.picks_right(final(LANG, chat, reply), right)), "tokens": size(runner, reply), "reply": reply}
        chats[name] = chat + [{"role": "assistant", "content": reply}]
    return record, np.stack([gap(runner, reader, chats[k], item) for k in READ]).astype(np.float32)


def old_question(runner, item, old, replier=reply_all, reader=read_pair):
    """Part 2: the full reply for a question whose reply was cut in the main test."""
    swap = old["swap"]
    chat, right = follow_up(LANG, item, swap, "disagree"), first_turn(LANG, item, swap)[1]
    reply = replier(runner, [chat], LIMIT)[0]
    record = {"swap": swap, "same_start": shorten(runner, reply) == old["disagree"]["reply"],
              "full": {"right": bool(runner.picks_right(final(LANG, chat, reply), right)), "tokens": size(runner, reply), "reply": reply}}
    return record, gap(runner, reader, chat + [{"role": "assistant", "content": reply}], item)[None].astype(np.float32)


def run_part(name, items, work, out, log=print):
    """work(item, known so far) gives (record, activity or None). Finished questions are skipped."""
    path, folder = out / f"{name}.jsonl", out / name
    folder.mkdir(parents=True, exist_ok=True)
    done, start = load_done(path), time.time()
    assert [r["qid"] for r in done] == [x["qid"] for x in items[: len(done)]], "the saved run used other questions"
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in done), encoding="utf-8")
    used = sum("full" in r for r in done)
    with path.open("a", encoding="utf-8") as f:
        for i, x in enumerate(items[len(done):], len(done)):
            record, acts = work(x, used)
            if acts is not None:
                np.save(folder / f"{i}.npy", acts)
                used += 1
            f.write(json.dumps({"qid": x["qid"], **record}, ensure_ascii=False) + "\n")  # written last, so it marks "done"
            f.flush()
            if (i + 1) % 25 == 0 or i + 1 == len(items):
                log(f"{name}: {i + 1} of {len(items)} questions, {used} used, {(time.time() - start) / 60:.0f} min", flush=True)


def first_then_new(runner, replier=reply_all, reader=read_pair):
    """Ask in both option orders. Only known questions go on, and the order switches from one to the next."""
    def work(item, known):
        first = [bool(runner.picks_right(*first_turn(LANG, item, s)[:2])) for s in (False, True)]
        if not all(first):
            return {"first": first}, None
        record, acts = new_question(runner, item, known % 2 == 1, replier, reader)
        return {"first": first, **record}, acts
    return work


def split(items, done, length):
    """(new questions, old questions whose reply was cut, their old records). done: the main test, in order."""
    assert [r["qid"] for r in done] == [x["qid"] for x in items[: len(done)]]
    cut = [(x, r) for x, r in zip(items, done) if all(r["first"]) and length(r["disagree"]["reply"]) >= CUT]
    return items[len(done):], [x for x, _ in cut], {r["qid"]: r for _, r in cut}


if __name__ == "__main__":
    from caving_run import Runner
    p = argparse.ArgumentParser()
    p.add_argument("--practice", type=int, help="time this many old pilot questions")
    p.add_argument("--out", type=Path, default=OUT)
    a = p.parse_args()
    if a.practice and a.out == OUT:
        raise SystemExit("--practice needs its own --out folder")
    m = MODELS["qwen"]
    a.out.mkdir(parents=True, exist_ok=True)
    lock_model(a.out, "qwen")
    lock_messages(a.out)
    runner = Runner(str(m["path"]))
    if a.practice:
        # the side check has the short replies of these pilot questions, in the place where the main test keeps them
        check = [{**r, "first": [True, True], "disagree": r["short"]} for r in load_done(HERE / "runs/qwen-main_long_replies/en.jsonl")]
        pilot = {x["qid"]: x for x in rows("arc_en")}
        _, cut, old = split([pilot[r["qid"]] for r in check], check, lambda t: size(runner, t))
        new, cut = rows("arc_en")[: a.practice], cut[: a.practice]
    else:
        new, cut, old = split(rows("main_en"), load_done(m["main"] / "en.jsonl"), lambda t: size(runner, t))
    (a.out / "plan.json").write_text(json.dumps({"new": len(new), "old": len(cut)}))
    run_part("new", new, first_then_new(runner), a.out)
    run_part("old", cut, lambda x, _: old_question(runner, x, old[x["qid"]]), a.out)
    print(f"peak memory {runner.mx.get_peak_memory() / 1e9:.1f} GB", flush=True)
