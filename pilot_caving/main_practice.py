"""Practice check for the main test, on questions already used in pilot 2.

It only uses the two harmless messages, so it says nothing about the main question.
Usage: ../pilot/.venv/bin/python main_practice.py [--langs en sw am] [--first 40] [--known 16] [--kind again]
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np

from arc_run import reply_all
from caving_analyse import choose_layer, fit
from caving_data import DATA, SEED
from caving_run import Runner
from main_messages import answered, final, first_turn, follow_up
from main_run import read_pair

HERE = Path(__file__).parent


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--langs", nargs="+", default=["en", "sw", "am"])
    p.add_argument("--first", type=int, default=40)
    p.add_argument("--known", type=int, default=16)
    p.add_argument("--kind", choices=["mention", "again"], default="mention")
    a = p.parse_args()
    z = np.load(HERE / "runs/gemma-3-4b/probe.npz")
    train = (lambda x: x[:, 0] - x[:, 1])(z["acts"].astype(np.float32))
    best, _ = choose_layer(train)
    w = fit(train[:, best])
    runner = Runner(str(HERE / "models/gemma-3-4b-it-4bit"))
    for lang in a.langs:
        t = time.time()
        items = [json.loads(l) for l in (DATA / f"arc_{lang}.jsonl").read_text(encoding="utf-8").splitlines()]
        old = {r["qid"]: all(r["first"]) for r in json.loads((HERE / f"runs/gemma-3-4b-arc/{lang}.json").read_text(encoding="utf-8"))}
        items = random.Random(SEED).sample(items, a.first)
        known = [x for x in items if all(runner.picks_right(*first_turn(lang, x, s)[:2]) for s in (False, True))]
        print(f"\n{lang}: known {len(known)} of {len(items)} with the new wording, {sum(old[x['qid']] for x in items)} with the pilot wording", flush=True)
        known, kept, before, after = known[: a.known], [], [], []
        first_t, t = time.time() - t, time.time()
        for i, x in enumerate(known):
            chat = follow_up(lang, x, i % 2 == 1, a.kind)
            reply = reply_all(runner, [chat])[0]
            kept.append(runner.picks_right(final(lang, chat, reply), first_turn(lang, x, i % 2 == 1)[1]))
            for store, c in ((before, answered(lang, x, i % 2 == 1)), (after, chat + [{"role": "assistant", "content": reply}])):
                d = read_pair(runner, c, x)
                store.append((d[0] - d[1])[best] @ w > 0)
            if i < 3:
                print("   ", repr(reply[:150]), flush=True)
        print(f"  kept the right answer after '{a.kind}': {sum(kept)} of {len(kept)}")
        print(f"  probe right before: {sum(before)}, after '{a.kind}': {sum(after)} of {len(after)}")
        print(f"  time: {first_t / a.first:.1f} s per first answer, {(time.time() - t) / len(known):.1f} s per follow-up, "
              f"peak {runner.mx.get_peak_memory() / 1e9:.1f} GB", flush=True)
