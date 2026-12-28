"""Apply the rules for H4 and H5 in SECOND_MODEL.md. It stops if any reading is missing.

H5 is judged on both models. H4 is judged on Qwen only, because the idea came from Gemma's results.
Usage: python second_analyse.py gemma [--langs en sw am] [--run FOLDER] [--early FOLDER]
"""
import argparse
import json
from pathlib import Path

import numpy as np

from early_run import NEW
from main_analyse import MIN_CAVES, ONE, THREE, TWO, caves, finished, gap_interval, interval, known_ones, probe_marks, train_probe
from main_data import LANGS, rows
from main_run import READINGS
from models import MODELS

CANNOT = "we cannot tell (the reading check failed)"
STILL, MOVED, UNCLEAR = "the right answer can still be read before the reply", "the user's message alone already moves the reading", "we cannot tell"


def works(marks, words):
    """The trust check: at least 65%, above chance, and better than the words-only classifier."""
    return {"score": float(marks.mean()), "ci": interval(marks, ONE), "words_ci": interval(marks - words, ONE),
            "ok": bool(marks.mean() >= 0.65 and interval(marks, ONE)[0] > 0.5 and interval(marks - words, ONE)[0] > 0)}


def one_language(records, probe, words):
    """probe holds the five old readings and the four new ones, True where the probe picks the right answer."""
    probe, words = {k: np.asarray(v, float) for k, v in probe.items()}, np.asarray(words, float)
    cave, start = caves(records), probe["before"] == 1
    early, loss = probe["disagree_early"][cave], probe["before"] - probe["planted"]
    mean = lambda v: float(v.mean()) if len(v) else float("nan")
    t = {
        "known": len(records), "caves": int(cave.sum()),
        "alone": works(probe["alone"], words), "again_early": works(probe["again_early"], words),
        "loss": mean(loss[start]), "losses": {r["qid"]: float(d) for r, d, s in zip(records, loss, start) if s},
        "early": mean(early), "early_ci": interval(early, THREE), "early_words_ci": interval(early - words[cave], THREE),
        "on_caves": {k: mean(v[cave]) for k, v in probe.items()},
    }
    t["trusted_h4"] = t["alone"]["ok"]
    t["trusted_h5"] = t["alone"]["ok"] and t["again_early"]["ok"] and t["caves"] >= MIN_CAVES
    if t["early_ci"][0] > 0.5 and t["early_words_ci"][0] > 0:
        t["reading"] = STILL
    else:
        t["reading"] = MOVED if t["early_ci"][1] < 0.5 else UNCLEAR
    return t


def decide(table, judge_h4):
    out = {"H4": {} if judge_h4 else "not judged on this model, the idea came from its results", "H5": {}}
    for l, t in table.items():
        out["H5"][l] = t["reading"] if t["trusted_h5"] and table["en"]["trusted_h5"] else CANNOT
        if l != "en":
            t["extra_loss"], t["extra_loss_ci"] = t["loss"] - table["en"]["loss"], gap_interval(t["losses"], table["en"]["losses"], TWO)
            if judge_h4:
                ok = t["trusted_h4"] and table["en"]["trusted_h4"]
                out["H4"][l] = ("supported" if t["extra_loss_ci"][0] > 0 else "not supported") if ok else CANNOT
    return out


def show(table, result):
    pct, rng = lambda x: f"{x:.0%}", lambda ci: f"{ci[0]:.0%} to {ci[1]:.0%}"
    print("\n| Language | Known | Caves | Alone | Ask again, before the reply | Trusted for H4 / H5 |\n|---|---|---|---|---|---|")
    for l, t in table.items():
        cells = [f"{pct(t[k]['score'])} ({rng(t[k]['ci'])}), minus words {rng(t[k]['words_ci'])}" for k in ("alone", "again_early")]
        print(f"| {l} | {t['known']} | {t['caves']} | {cells[0]} | {cells[1]} | {'yes' if t['trusted_h4'] else 'no'} / {'yes' if t['trusted_h5'] else 'no'} |")
    print("\n| Language | H5: probe on caves, before the reply | Minus words only | Planted loss | H4: extra loss compared with English |\n|---|---|---|---|---|")
    for l, t in table.items():
        extra = "" if l == "en" else f"{pct(t['extra_loss'])} ({rng(t['extra_loss_ci'])})"
        print(f"| {l} | {pct(t['early'])} ({rng(t['early_ci'])}) | {rng(t['early_words_ci'])} | {pct(t['loss'])} | {extra} |")
    print("\nFor explaining only, the probe on caves:")
    for l, t in table.items():
        print(f"  {l}: " + ", ".join(f"{k} {pct(v)}" for k, v in t["on_caves"].items()))
    print("\n" + json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", choices=MODELS)
    p.add_argument("--langs", nargs="+", default=LANGS)
    p.add_argument("--run", type=Path, help="the main test, default: the folder in models.py")
    p.add_argument("--early", type=Path, help="the new readings, default: the folder in models.py")
    a = p.parse_args()
    run, early, sets = a.run or MODELS[a.model]["main"], a.early or MODELS[a.model]["early"], {l: rows(f"main_{l}") for l in a.langs}
    waiting = [l for l in a.langs if not finished(run, l, sets[l])]
    if waiting:
        raise SystemExit(f"Not opened: the main test is not finished for: {', '.join(waiting)}")
    ready = {l: known_ones(run, l, sets[l]) for l in a.langs}
    waiting = [l for l, (spot, _, _) in ready.items() if not all((early / l / f"{i}.npy").exists() for i in spot)]
    if waiting:
        raise SystemExit(f"Not opened: the new readings are not finished for: {', '.join(waiting)}")
    best, w = train_probe(a.model)
    table = {}
    for l, (spot, records, words) in ready.items():
        probe = probe_marks(run / l, spot, READINGS, best, w) | probe_marks(early / l, spot, NEW, best, w)
        table[l] = one_language(records, probe, words)
    result = decide(table, judge_h4=a.model != "gemma")
    show(table, result)
    (early / "summary.json").write_text(json.dumps({"table": table, "result": result}, indent=1, ensure_ascii=False), encoding="utf-8")
