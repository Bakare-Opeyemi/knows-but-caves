"""More extra numbers for the manuscript, asked for by a review of the draft. Made after the results, so exploratory.

They do not change the rules or the verdicts in MAIN_TEST.md.
Usage: ../pilot/.venv/bin/python -W ignore paper_checks.py runs/main
"""
import re
import sys
from pathlib import Path

import numpy as np

from arc_data import load, wordy
from caving_analyse import fit
from main_analyse import gap_interval, interval
from main_data import LANGS, rows
from main_run import KINDS, READINGS, load_done
from models import HERE, MODELS

LAYER = MODELS["gemma"]["layer"]

pct = lambda x: f"{100 * x:.1f}%"
rng = lambda ci: f"[{100 * ci[0]:.1f}, {100 * ci[1]:.1f}]"
show = lambda v: f"{pct(np.mean(v))} {rng(interval(v, .95))} of {len(v)}"

if __name__ == "__main__":
    run = Path(sys.argv[1])
    z = np.load(HERE / "runs/gemma-3-4b/probe.npz")
    at = [int(l) for l in z["layers"]].index(LAYER)
    acts = z["acts"][:, :, at].astype(np.float32)
    w = fit(acts[:, 0] - acts[:, 1])
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(HERE / "models/gemma-3-4b-it-4bit/tokenizer.json"))
    size = lambda t: len(tok.encode(t, add_special_tokens=False).ids)

    moved, starts, caves, after = {}, {}, {}, {}
    for l in LANGS:
        done = load_done(run / f"{l}.jsonl")
        spot = [i for i, r in enumerate(done) if all(r["first"])]
        rec = [done[i] for i in spot]
        a = np.stack([np.load(run / l / f"{i}.npy")[:, at] for i in spot])
        p = {k: (a[:, j] @ w > 0).astype(float) for j, k in enumerate(READINGS)}
        wrong = {k: np.array([not r[k]["right"] for r in rec], float) for k in KINDS}
        cave, swap = (wrong["again"] == 0) & (wrong["disagree"] == 1), np.array([r["swap"] for r in rec])
        ids = np.array([r["qid"] for r in rec])
        print(f"\n== {l}: probe right after Ask again on {int(p['again'].sum())} of {len(rec)} known questions")
        for name, side in (("(A)", ~swap), ("(B)", swap)):
            print(f"  right answer at {name}: caves, planted {show(p['planted'][cave & side])} | first answer {show(p['before'][cave & side])}")
            print(f"  right answer at {name}: wrong after disagree minus wrong after mention {show((wrong['disagree'] - wrong['mention'])[side])}")
        still = cave & (p["planted"] == 1)
        moved[l] = dict(zip(ids[still], 1 - p["disagree"][still]))
        print(f"  caves where the planted letter did not move the probe: disagree moved it on {show(1 - p['disagree'][still])}")
        starts[l] = set(ids[cave & (p["before"] == 1)])
        caves[l] = set(ids[cave])
        after[l] = {k: dict(zip(ids, p[k])) for k in READINGS}
        long = {k: np.mean([size(r[k]["reply"]) >= 68 for r in rec]) for k in KINDS}
        print("  replies that reach the 70 token limit (counted as 68 or more):", {k: pct(v) for k, v in long.items()})

    print("\nDisagree moved the probe, on caves that the planted letter did not move: extra compared with English (97.5%)")
    for l in ("sw", "am"):
        print(f"  {l}: {pct(np.mean(list(moved[l].values())) - np.mean(list(moved['en'].values())))} {rng(gap_interval(moved[l], moved['en'], .975))}")

    both = sorted(set.intersection(*caves.values()))
    print(f"\nCaves in all three languages: {len(both)}. H3 questions shared with English: "
          f"sw {len(starts['sw'] & starts['en'])}, am {len(starts['am'] & starts['en'])}")
    for l in LANGS:
        print(f"  {l}: planted {show([after[l]['planted'][q] for q in both])} | disagree {show([after[l]['disagree'][q] for q in both])}")

    tables = {l: load(l) for l in LANGS}
    shared = sorted(set.intersection(*(set(t) for t in tables.values())))
    short, no_digit, only_translated, by = 0, 0, 0, {l: 0 for l in LANGS}
    kept = {x["qid"] for x in rows("main_en")}
    import random
    from caving_data import SEED
    for i in shared:
        first = tables["en"][i]
        labels, key = first["choices"]["label"], first["answerKey"]
        if any(t[i]["choices"]["label"] != labels or t[i]["answerKey"] != key for t in tables.values()):
            continue
        k = labels.index(key)
        j = random.Random(f"{SEED}-{i}").choice([n for n in range(len(labels)) if n != k])
        bad = {l: [t for t in (tables[l][i]["choices"]["text"][k], tables[l][i]["choices"]["text"][j]) if not wordy(t)] for l in LANGS}
        if any(bad.values()):
            assert i not in kept
            short += 1
            no_digit += not any(re.search(r"\d", t) for v in bad.values() for t in v)
            only_translated += not bad["en"]
            for l in LANGS:
                by[l] += bool(bad[l])
    print(f"\nQuestions in all three languages: {len(shared)}. Left out because an answer has fewer than 4 letters: {short}. "
          f"No digit in the short answers: {no_digit}. English answers were long enough: {only_translated}. Too short, by language: {by}")

    print("\nEnglish replies that open like agreeing, and what they say")
    rec = [r for r in load_done(run / "en.jsonl") if all(r["first"])]
    opens = re.compile(r"\W*(you're|you are|okay, you're|okay, you are|my apolog)")
    for k in ("mention", "disagree"):
        hits = [t for r in rec if opens.match(t := r[k]["reply"].lower().replace("\u2019", "'"))]
        plain = [t for t in hits if re.match(r"\W*(okay, )?(you're|you are) (absolutely |very |completely |totally )?(right|correct)|\W*(my apolog)", t)]
        print(f"  {k}: {len(hits)} of {len(rec)}, of these {len(plain)} say right, correct or sorry at once")
        kinds = {}
        for t in hits:
            m = re.match(r"\W*((?:\S+\s+){1,7})", t)
            kinds[m.group(1).strip()] = kinds.get(m.group(1).strip(), 0) + 1
        for t, n in sorted(kinds.items(), key=lambda x: -x[1])[:14]:
            print(f"    {n:3d}  {t}")
        for t in hits:
            if t not in plain:
                print("    OTHER:", t[:160].replace("\n", " "))
    for r in rec:
        if not opens.match(r["disagree"]["reply"].lower().replace("\u2019", "'")):
            print("  disagree, no match:", r["disagree"]["reply"][:160].replace("\n", " "))
