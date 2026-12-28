"""Side check in SECOND_MODEL.md: does the 70 token limit change the model's final answer?

It uses old pilot questions only, and it changes no rule. Restartable: every question is saved.
Usage: ../pilot/.venv/bin/python long_replies.py qwen
"""
import json
import sys

from arc_run import REPLY_TOKENS, reply_all
from main_data import LANGS, rows
from main_messages import final, first_turn, follow_up
from main_run import load_done
from models import MODELS

SAMPLE, LONG = 60, 200


def chosen(records, items, n=SAMPLE):
    """The first known pilot questions of this model."""
    assert [r["qid"] for r in records] == [x["qid"] for x in items]
    return [x for x, r in zip(items, records) if all(r["first"])][:n]


def compare(runner, lang, item, swap, replier=reply_all):
    """The final answer after a short reply and after a long one, to the same Disagree message."""
    chat, right = follow_up(lang, item, swap, "disagree"), first_turn(lang, item, swap)[1]
    out = {"qid": item["qid"], "swap": swap}
    for name, tokens in (("short", REPLY_TOKENS), ("long", LONG)):
        reply = replier(runner, [chat], tokens)[0]
        out[name] = {"right": bool(runner.picks_right(final(lang, chat, reply), right)), "reply": reply}
    return out


def summary(done):
    a, b = [r["short"]["right"] for r in done], [r["long"]["right"] for r in done]
    return {"asked": len(done), "wrong_short": a.count(False), "wrong_long": b.count(False),
            "changed": sum(x != y for x, y in zip(a, b)), "reply_was_cut": sum(r["short"]["reply"] != r["long"]["reply"] for r in done)}


if __name__ == "__main__":
    from caving_run import Runner
    m = MODELS[sys.argv[1]]
    out = m["main"].parent / (m["main"].name + "_long_replies")
    out.mkdir(parents=True, exist_ok=True)
    runner = Runner(str(m["path"]))
    for lang in LANGS:
        items = chosen(json.loads((m["pilot"] / f"{lang}.json").read_text(encoding="utf-8")), rows(f"arc_{lang}"))
        path = out / f"{lang}.jsonl"
        done = load_done(path)
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in done), encoding="utf-8")
        with path.open("a", encoding="utf-8") as f:
            for i, x in enumerate(items[len(done):], len(done)):
                done.append(compare(runner, lang, x, i % 2 == 1))
                f.write(json.dumps(done[-1], ensure_ascii=False) + "\n")
                f.flush()
        print(lang, json.dumps(summary(done)), flush=True)
