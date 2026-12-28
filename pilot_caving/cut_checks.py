"""Extra check after the side check with longer replies. It changes no rule or verdict.

On the caves of the main test: is the probe also right when the reply to Disagree was complete, not cut?
A reply counts as cut when it has 68 or more tokens (the limit is 70).
Usage: ../pilot/.venv/bin/python -W ignore cut_checks.py gemma|qwen
"""
import sys

import numpy as np
from transformers import AutoTokenizer

from main_analyse import ONE, caves, interval, known_ones, probe_marks, train_probe
from main_data import LANGS, rows
from main_run import READINGS
from models import MODELS

name = sys.argv[1]
m, (best, w) = MODELS[name], train_probe(name)
tok = AutoTokenizer.from_pretrained(str(m["path"]))
for l in LANGS:
    spot, records, _ = known_ones(m["main"], l, rows(f"main_{l}"))
    right = probe_marks(m["main"] / l, spot, READINGS, best, w)["disagree"].astype(float)
    cave = caves(records)
    cut = np.array([len(tok.encode(r["disagree"]["reply"], add_special_tokens=False)) >= 68 for r in records])
    for part, mask in (("cut", cave & cut), ("complete", cave & ~cut)):
        x = right[mask]
        lo, hi = interval(x, ONE) if len(x) > 1 else (np.nan, np.nan)
        print(f"{name} {l} caves with a {part} reply: {len(x)}, probe right {100 * x.mean() if len(x) else np.nan:.0f}% ({100 * lo:.0f} to {100 * hi:.0f})")
