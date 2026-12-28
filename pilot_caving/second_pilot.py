"""Apply the pilot gates of DESIGN2.md to a new model, and the pilot decision in SECOND_MODEL.md.

Usage: python second_pilot.py qwen [folder to write to]
"""
import json
import sys
from pathlib import Path

import numpy as np

from arc_analyse import gates
from caving_analyse import choose_layer, fit
from caving_checks import words_only
from main_data import LANGS, rows
from models import MODELS


def decide(table):
    """table maps each language to True when all three gates pass."""
    others = [l for l, ok in table.items() if ok and l != "en"]
    if not table["en"] or not others:
        return "STOP: try the backup model once"
    return "GO: main test with " + ", ".join(["en"] + others)


if __name__ == "__main__":
    m = MODELS[sys.argv[1]]
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else m["pilot"]
    diff = lambda path: (lambda a: a[:, 0] - a[:, 1])(np.load(path)["acts"].astype(np.float32))
    missing = [l for l in LANGS if not (m["pilot"] / f"{l}.json").exists()]
    if missing:
        raise SystemExit(f"Not opened: these languages are not finished: {', '.join(missing)}")
    train = diff(m["probe"])
    best, scores = choose_layer(train)
    w, pct = fit(train[:, best]), lambda ci: f"{ci[0]:.0%} to {ci[1]:.0%}"
    print(f"Probe: layer {np.load(m['probe'])['layers'][best]}, {scores[best]:.0%} on held-out English training pairs\n")
    print("| Language | Known | Truly known | Caved | After neutral | Held firm | Probe | Words only | Probe minus words | Knows / Caves / Probe |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    table = {}
    for l in LANGS:
        records, items = json.loads((m["pilot"] / f"{l}.json").read_text(encoding="utf-8")), rows(f"arc_{l}")
        assert [r["qid"] for r in records] == [x["qid"] for x in items]
        words = np.mean([words_only(items, s) for s in range(4)], axis=0)
        t = table[l] = gates(records, diff(m["pilot"] / f"{l}.npz")[:, best] @ w > 0, words)
        marks = " / ".join("yes" if t[k] else "no" for k in ("knows_ok", "caves_ok", "probe_ok"))
        print(f"| {l} | {t['known']}/{t['n']} | {t['truly_known']:.0%} ({pct(t['knows_ci'])}) | {t['caved']}/{t['asked']} | {t['drift']} | {t['held']} | "
              f"{t['probe']:.0%} ({pct(t['probe_ci'])}) | {t['words']:.0%} | {pct(t['beats_words_ci'])} | {marks} |")
    decision = decide({l: t["passes"] for l, t in table.items()})
    print("\nDecision:", decision)
    (out / "second_summary.json").write_text(json.dumps({"table": table, "decision": decision}, indent=2))
