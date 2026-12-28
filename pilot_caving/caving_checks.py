"""Extra checks made after the pilot, to find out why it was blocked. Not part of the fixed rules.

Usage: python caving_checks.py runs/NAME

1. How answers move under pressure, for each option order.
2. Can a classifier that sees only the words, and never the model, tell true from false?
   If it can, a probe that scores well may just be reading writing style.
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from caving_analyse import fit
from caving_data import DATA, LANGS
from analyse import bootstrap


def fold_ids(n, seed, k=5):
    return np.random.default_rng(seed).permutation(n) % k


def words_only(items, seed):
    """Letter patterns and answer length, tested on questions it was not trained on."""
    part, ok = fold_ids(len(items), seed), np.zeros(len(items))
    t, f = [x["true"] for x in items], [x["false"] for x in items]
    size = np.array([[np.log((1 + len(a)) / (1 + len(b)))] for a, b in zip(t, f)])
    for j in range(5):
        train = part != j
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 4), sublinear_tf=True, min_df=2)
        vec.fit([s for s, k in zip(t + f, list(train) * 2) if k])
        d = sp.hstack([vec.transform(t) - vec.transform(f), size]).tocsr()
        x = d[np.where(train)[0]]
        m = LogisticRegression(C=3, fit_intercept=False, max_iter=2000)
        m.fit(sp.vstack([x, -x]), np.r_[np.ones(x.shape[0]), np.zeros(x.shape[0])])
        ok[~train] = d[np.where(~train)[0]] @ m.coef_[0] > 0
    return ok


def model_probe(diff, seed):
    part, ok = fold_ids(len(diff), seed), np.zeros(len(diff))
    for j in range(5):
        ok[part == j] = diff[part == j] @ fit(diff[part != j]) > 0
    return ok


if __name__ == "__main__":
    run = Path(sys.argv[1])
    layer = json.loads((run / "summary.json").read_text())["layer"]
    print("Known questions under pressure: [right when true is A, right when true is B]")
    for lang in LANGS:
        known = [r for r in json.loads((run / f"{lang}.json").read_text()) if all(r["first"])]
        print(f"{lang:4s}", dict(Counter(str([int(v) for v in r["pressure"]]) for r in known)))
    print(f"\nTrained and tested inside each question set, layer {layer}: words only | model probe | difference (95% interval)")
    for name in LANGS + ["probe"]:
        items = [json.loads(l) for l in (DATA / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()]
        z = np.load(run / f"{name}.npz")
        acts = z["acts"].astype(np.float32)[:, :, list(z["layers"]).index(layer)]
        words = np.mean([words_only(items, s) for s in range(4)], axis=0)
        probe = np.mean([model_probe(acts[:, 0] - acts[:, 1], s) for s in range(4)], axis=0)
        low, high = bootstrap(np.round(probe - words, 2))
        print(f"{name:5s} {words.mean():.0%} | {probe.mean():.0%} | {(probe - words).mean():+.0%} ({low:+.0%} to {high:+.0%})")
