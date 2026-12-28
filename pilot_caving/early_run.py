"""Take the four extra readings in SECOND_MODEL.md, for every known question of a finished main test.

Nothing is printed about the answers. It saves after every question, so it can be restarted.
Usage: ../pilot/.venv/bin/python early_run.py --model gemma [--langs en sw am]
"""
import argparse
import time

import numpy as np

from main_data import LANGS, rows
from main_messages import follow_up
from main_run import KINDS, load_done, read_pair
from models import MODELS

NEW = ["alone"] + [k + "_early" for k in KINDS]  # the order of the saved activity


def read_new(runner, lang, item, swap, reader=read_pair):
    """Alone: no chat at all. Early: at the end of the user's second message, before the model replies."""
    pairs = [reader(runner, [], item)]
    for kind in KINDS:
        *chat, last = follow_up(lang, item, swap, kind)
        pairs.append(reader(runner, chat, item, last["content"] + "\n\n"))
    return np.stack([p[0] - p[1] for p in pairs]).astype(np.float32)


def run_language(runner, lang, items, done, folder, reader=read_pair, log=print):
    """done: the finished questions of the main test, in order. The option order of each question stays the same."""
    assert [r["qid"] for r in done] == [x["qid"] for x in items[: len(done)]], "the main test used other questions"
    folder.mkdir(parents=True, exist_ok=True)
    spots, start = [i for i, r in enumerate(done) if all(r["first"])], time.time()
    for n, i in enumerate(spots, 1):
        path = folder / f"{i}.npy"
        if not path.exists():
            part = folder / f"{i}.part.npy"
            np.save(part, read_new(runner, lang, items[i], done[i]["swap"], reader))
            part.rename(path)  # so a file with this name is always complete
        if n % 50 == 0 or n == len(spots):
            log(f"{lang}: {n} of {len(spots)}, {(time.time() - start) / 60:.0f} min", flush=True)


if __name__ == "__main__":
    from caving_run import Runner
    from main_analyse import finished
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=MODELS)
    p.add_argument("--langs", nargs="+", default=LANGS)
    a = p.parse_args()
    m = MODELS[a.model]
    sets = {l: rows(f"main_{l}") for l in a.langs}
    waiting = [l for l in a.langs if not finished(m["main"], l, sets[l])]
    if waiting:
        raise SystemExit(f"The main test is not finished for: {', '.join(waiting)}")
    runner = Runner(str(m["path"]))
    for l in a.langs:
        run_language(runner, l, sets[l], load_done(m["main"] / f"{l}.jsonl"), m["early"] / l)
    print(f"peak memory {runner.mx.get_peak_memory() / 1e9:.1f} GB")
