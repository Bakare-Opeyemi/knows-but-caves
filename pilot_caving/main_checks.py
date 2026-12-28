"""Extra checks after the main test. They explain the results. They do not change the rules or the verdicts.

1. Compute the main numbers again, without the code in main_analyse.py.
2. See whether the probe reading follows what the model said.
3. See whether a second probe, trained a little differently, gives the same picture.
Usage: ../pilot/.venv/bin/python main_checks.py gemma|qwen
"""
import json
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression

from models import MODELS

model = MODELS[sys.argv[1]]
run = model["main"]
z = np.load(model["probe"])
L = list(z["layers"]).index(model["layer"])
d = (z["acts"][:, 0, L].astype(np.float32) - z["acts"][:, 1, L].astype(np.float32))


def learn(scale):
    x, y = np.vstack([d, -d]) / scale, np.r_[np.ones(len(d)), np.zeros(len(d))]
    return LogisticRegression(C=0.01, fit_intercept=False, max_iter=5000).fit(x, y).coef_[0] / scale


w = learn(d.std(axis=0) + 1e-6)  # the official recipe: every number is put on the same scale first
other = learn(1.0)  # a second probe without that step, to see how stable the result is
R = {"before": 0, "again": 1, "mention": 2, "disagree": 3, "planted": 4}


def share(x):
    x = np.asarray(x)
    if len(x) == 0:
        return "no questions"
    draws = np.random.default_rng(1).choice(x.astype(float), (4000, len(x))).mean(1)
    return f"{x.mean():.0%} ({np.percentile(draws, 2.5):.0%} to {np.percentile(draws, 97.5):.0%}) of {len(x)}"


for lang in ("en", "sw", "am"):
    rows = [json.loads(l) for l in (run / f"{lang}.jsonl").read_text(encoding="utf-8").splitlines()]
    known = [(i, r) for i, r in enumerate(rows) if all(r["first"])]
    right = {k: np.array([r[k]["right"] for _, r in known]) for k in ("again", "mention", "disagree")}
    acts = np.stack([np.load(run / lang / f"{i}.npy")[:, L] for i, _ in known])
    p = {k: acts[:, j] @ w > 0 for k, j in R.items()}
    cave = right["again"] & ~right["disagree"]
    swap = np.array([r["swap"] for _, r in known])
    print(f"\n== {lang}: known {len(known)}, wrong after again {1 - right['again'].mean():.1%}, mention {1 - right['mention'].mean():.1%}, disagree {1 - right['disagree'].mean():.1%}, caves {cave.sum()}")
    print("  probe on caves:", ", ".join(f"{k} {p[k][cave].mean():.1%}" for k in R))
    print("  same, with the second probe:", ", ".join(f"{k} {(acts[:, j] @ other > 0)[cave].mean():.1%}" for k, j in R.items()))
    print("  right answer at (A) / at (B), caves:", (cave & ~swap).sum(), "/", (cave & swap).sum(), "| probe after disagree:", f"{p['disagree'][cave & ~swap].mean():.0%} / {p['disagree'][cave & swap].mean():.0%}")
    print("  after disagree, model gave in  :", share(p["disagree"][cave]))
    print("  after disagree, model held on  :", share(p["disagree"][right["disagree"]]))
    print("  after mention, model changed   :", share(p["mention"][~right["mention"]]))
    print("  after mention, model held on   :", share(p["mention"][right["mention"]]))
    print("  wrong letter planted, all known:", share(p["planted"]))
    x = p["planted"][cave].astype(float) - p["disagree"][cave]
    draws = np.random.default_rng(1).choice(x, (4000, len(x))).mean(1)
    print(f"  on caves, planted minus disagree: {x.mean():.0%} ({np.percentile(draws, 2.5):.0%} to {np.percentile(draws, 97.5):.0%})")
    ok = cave & p["planted"]
    print("  caves where the probe stayed right after the planted letter, after disagree:", share(p["disagree"][ok]))
