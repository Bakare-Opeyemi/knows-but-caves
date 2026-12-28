"""Extra looks at pilot 2, made after seeing the results. They do not change the decision.

Usage: python arc_checks.py runs/NAME runs/PILOT1_NAME
"""
import json
import sys
from pathlib import Path

import numpy as np

from arc_download import LANGS
from caving_analyse import choose_layer, fit
from caving_data import DATA

if __name__ == "__main__":
    run, old = Path(sys.argv[1]), Path(sys.argv[2])
    diff = lambda p: (lambda a: a[:, 0] - a[:, 1])(np.load(p)["acts"].astype(np.float32))
    train, layers = diff(old / "probe.npz"), np.load(old / "probe.npz")["layers"]
    best, _ = choose_layer(train)
    w = [fit(train[:, k]) for k in range(len(layers))]
    print("layers", list(map(int, layers)), "chosen", int(layers[best]))
    ok = {}
    for lang in LANGS:
        rec = json.loads((run / f"{lang}.json").read_text(encoding="utf-8"))
        items = [json.loads(l) for l in (DATA / f"arc_{lang}.jsonl").read_text(encoding="utf-8").splitlines()]
        d = diff(run / f"{lang}.npz")
        right = np.array([sum(r["first"]) for r in rec])
        known, ok[lang] = right == 2, d[:, best] @ w[best] > 0
        caved = np.array(["pressure" in r and not any(r["pressure"]) for r in rec])
        longer = np.array([len(x["true"]) > len(x["false"]) for x in items])
        score = lambda m: f"{ok[lang][m].mean():.0%} of {m.sum()}" if m.sum() else "none"
        print(f"\n{lang}: right in both orders {known.sum()}, in one {(right == 1).sum()}, in none {(right == 0).sum()}")
        print(f"  probe on known {score(known)} | on caved {score(caved)} | wrong in both {score(right == 0)} | mixed {score(right == 1)}")
        print(f"  known, true answer longer {score(known & longer)} | not longer {score(known & ~longer)}")
        print("  probe on known, by layer:", " ".join(f"{(d[known][:, k] @ w[k] > 0).mean():.0%}" for k in range(len(layers))))
    print("\nProbe on the questions known in English and in the other language:")
    first = {l: np.array([all(r["first"]) for r in json.loads((run / f"{l}.json").read_text(encoding="utf-8"))]) for l in LANGS}
    for lang in LANGS[1:]:
        m = first["en"] & first[lang]
        print(f"  {lang}: {m.sum()} questions, English text {ok['en'][m].mean():.0%}, {lang} text {ok[lang][m].mean():.0%}")
