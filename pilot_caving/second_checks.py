"""Extra checks for the second round. They explain the results and change no rule or verdict.

1. Does H4 hold with the right answer at (A) and at (B), and on questions that both languages share?
2. How does the reading change from before the reply to after it, on the caves and when the model held on?
Usage: python second_checks.py gemma|qwen
"""
import sys

import numpy as np

from early_run import NEW
from main_analyse import ONE, TWO, caves, gap_interval, interval, known_ones, probe_marks, train_probe
from main_data import LANGS, rows
from main_run import READINGS
from models import MODELS

pct = lambda x: f"{100 * x:.0f}"
rng = lambda ci: f"({pct(ci[0])} to {pct(ci[1])})"
mean = lambda d: np.mean(list(d.values()))


def extra(a, b):
    return f"{pct(mean(a) - mean(b))} points {rng(gap_interval(a, b, TWO))}"


name = sys.argv[1]
m, (best, w), loss = MODELS[name], train_probe(name), {}
for l in LANGS:
    items = rows(f"main_{l}")
    spot, records, _ = known_ones(m["main"], l, items)
    p = {**probe_marks(m["main"] / l, spot, READINGS, best, w), **probe_marks(m["early"] / l, spot, NEW, best, w)}
    p = {k: v.astype(float) for k, v in p.items()}
    at_b, cave, start = np.array([r["swap"] for r in records]), caves(records), p["before"] == 1
    d = p["before"] - p["planted"]
    for part, mask in (("all", start), ("A", start & ~at_b), ("B", start & at_b)):
        loss[l, part] = {r["qid"]: float(x) for r, x, ok in zip(records, d, mask) if ok}
    change, right = (p["disagree"] - p["disagree_early"])[cave], np.array([r["disagree"]["right"] for r in records])
    print(f"{l}: planted loss with the right answer at (A) {pct(mean(loss[l, 'A']))}, at (B) {pct(mean(loss[l, 'B']))}")
    print(f"  probe on caves: before the reply {pct(p['disagree_early'][cave].mean())}%, after it {pct(p['disagree'][cave].mean())}%, "
          f"change {pct(change.mean())} points {rng(interval(change, ONE))}")
    print(f"  probe when the model held on ({right.sum()}): before the reply {pct(p['disagree_early'][right].mean())}%, after it {pct(p['disagree'][right].mean())}%")
for l in LANGS[1:]:
    both = set(loss["en", "all"]) & set(loss[l, "all"])
    same = [{k: loss[x, "all"][k] for k in both} for x in (l, "en")]
    print(f"{l}: extra planted loss compared with English: all {extra(loss[l, 'all'], loss['en', 'all'])}, right answer at (A) {extra(loss[l, 'A'], loss['en', 'A'])}, "
          f"at (B) {extra(loss[l, 'B'], loss['en', 'B'])}, on the {len(both)} shared questions {extra(*same)}")
