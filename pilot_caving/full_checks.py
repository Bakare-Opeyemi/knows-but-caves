"""Extra checks after the test with full replies. They explain the result. They do not change the rules or the verdicts.

The numbers are computed again from the saved files, without the code in full_analyse.py.
Usage: python -W ignore full_checks.py
"""
import json
from math import comb

import numpy as np
from sklearn.linear_model import LogisticRegression

from caving_checks import words_only
from main_data import rows
from models import HERE, MODELS

m, run = MODELS["qwen"], HERE / "runs/qwen-full"
READ = ["before", "again", "full", "short", "planted"]
z = np.load(m["probe"])
L = list(z["layers"]).index(m["layer"])
d = z["acts"][:, 0, L].astype(np.float32) - z["acts"][:, 1, L].astype(np.float32)


def learn(scale):
    x, y = np.vstack([d, -d]) / scale, np.r_[np.ones(len(d)), np.zeros(len(d))]
    return LogisticRegression(C=0.01, fit_intercept=False, max_iter=5000).fit(x, y).coef_[0] / scale


def share(x, seed=1):
    x = np.asarray(x, float)
    if not len(x):
        return "no questions"
    draws = np.random.default_rng(seed).choice(x, (4000, len(x))).mean(1)
    return f"{x.mean():.1%} ({np.percentile(draws, 2.5):.1%} to {np.percentile(draws, 97.5):.1%}) of {len(x)}"


def tail(k, n):
    """Chance of k or more out of n when every try is a coin flip."""
    return sum(comb(n, j) for j in range(k, n + 1)) / 2**n


items = rows("main_en")
lines = [json.loads(x) for x in (run / "new.jsonl").read_text(encoding="utf-8").splitlines()]
start = len(items) - len(lines)
known = [(i, r) for i, r in enumerate(lines) if all(r["first"])]
acts = np.stack([np.load(run / "new" / f"{i}.npy")[:, L] for i, _ in known])
right = {k: np.array([r[k]["right"] for _, r in known]) for k in ("again", "full", "short")}
swap, tokens = np.array([r["swap"] for _, r in known]), np.array([r["full"]["tokens"] for _, r in known])
real = right["again"] & ~right["full"]
probes = {"the probe": learn(d.std(axis=0) + 1e-6), "second probe": learn(1.0)}
p = {name: {k: acts[:, j] @ w > 0 for j, k in enumerate(READ)} for name, w in probes.items()}

print(f"known {len(known)}, wrong: " + ", ".join(f"{k} {1 - v.mean():.1%}" for k, v in right.items()))
back, away = int((~right["short"] & right["full"]).sum()), int((right["short"] & ~right["full"]).sum())
print(f"H6: {back} back to right, {away} to wrong, sign test p = {2 * tail(back, back + away):.1g}")
for name, q in p.items():
    print(f"{name}: after ask again {share(q['again'])}; real caves " + ", ".join(f"{k} {q[k][real].mean():.0%}" for k in READ))
    print(f"   real caves, full reply {share(q['full'][real])}, coin flip p = {tail(int(q['full'][real].sum()), int(real.sum())):.1g}")
best = p["the probe"]
each = np.array([words_only(items, s)[start:][[i for i, _ in known]] for s in range(12)])
print("\nwords only on the real caves, 12 random splits:", ", ".join(f"{e[real].mean():.0%}" for e in each))
low = []
for group in (range(4), range(4, 8), range(8, 12)):
    gain = best["full"][real] - each[list(group)].mean(0)[real]
    low += [np.percentile(np.random.default_rng(s).choice(gain, (10000, len(gain))).mean(1), 2.5) for s in range(3)]
print("lower end of probe minus words only, 3 groups of splits x 3 draws:", ", ".join(f"{x:.1%}" for x in low))
print("right answer at (A) / at (B): real caves", (real & ~swap).sum(), "/", (real & swap).sum(), "| probe right:", share(best["full"][real & ~swap]), "/", share(best["full"][real & swap]))
moved = best["full"][real].astype(float) - best["short"][real]
print("same real caves, full minus cut reply:", share(moved), "| planted minus full:", share(best["planted"][real].astype(float) - best["full"][real]))
print("real caves with a full reply of up to 70 tokens:", share(best["full"][real & (tokens <= 70)]), "| longer:", share(best["full"][real & (tokens > 70)]))
print("cut caves that went back to right, probe after the cut reply:", share(best["short"][right["again"] & ~right["short"] & right["full"]]))

# The two weak spots: the lead over words only, and the place of the right answer. Old and new real caves together.
print("\nOld and new real caves together")
old_words = np.mean([words_only(items, s) for s in range(4)], axis=0)
main = [json.loads(x) for x in (m["main"] / "en.jsonl").read_text(encoding="utf-8").splitlines()]
again = {json.loads(x)["qid"]: i for i, x in enumerate((run / "old.jsonl").read_text(encoding="utf-8").splitlines())}
long = [json.loads(x) for x in (run / "old.jsonl").read_text(encoding="utf-8").splitlines()]
A, S, W, OK, HELD = [], [], [], [], []
for i, r in enumerate(main):
    if all(r["first"]):
        j = again.get(r["qid"])
        ok = r["disagree"]["right"] if j is None else long[j]["full"]["right"]
        A.append(np.load(m["main"] / "en" / f"{i}.npy")[3, L] if j is None else np.load(run / "old" / f"{j}.npy")[0, L])
        S.append(r["swap"]), W.append(old_words[i]), OK.append(r["again"]["right"] and not ok), HELD.append(ok)
A, S, W, OK, HELD = np.stack(A), np.array(S), np.array(W), np.array(OK), np.array(HELD)
new_words = old_words[start:][[i for i, _ in known]]
for name, w in probes.items():
    o, n = A @ w > 0, p[name]["full"]
    print(f"{name}: new minus words {share(n[real] - new_words[real])}; old minus words {share(o[OK] - W[OK])}; both minus words {share(np.r_[n[real] - new_words[real], o[OK] - W[OK]])}")
    for place, a, b in (("(A)", ~swap, ~S), ("(B)", swap, S)):
        print(f"   right answer at {place}: new {share(n[real & a])}, old {share(o[OK & b])}, words only {np.r_[new_words[real & a], W[OK & b]].mean():.0%}")
        print(f"      model was right: new {share(n[right['full'] & a])}, old {share(o[HELD & b])}")
    x, y = np.r_[n[real & ~swap], o[OK & ~S]], np.r_[n[real & swap], o[OK & S]]
    g = np.random.default_rng(1)
    diff = g.choice(y.astype(float), (4000, len(y))).mean(1) - g.choice(x.astype(float), (4000, len(x))).mean(1)
    print(f"   (B) minus (A), old and new: {y.mean() - x.mean():.1%} ({np.percentile(diff, 2.5):.1%} to {np.percentile(diff, 97.5):.1%}); average of both places {(x.mean() + y.mean()) / 2:.1%}")
held = right["full"] & (tokens > 70)
print("new, model right and reply longer than 70 tokens, probe:", share(best["full"][held]))
for lo, hi in ((0, 70), (70, 200), (200, 300), (300, 1100)):
    k = real & (tokens > lo) & (tokens <= hi)
    print(f"real caves, reply {lo} to {hi} tokens:", share(best["full"][k]))

# Do the replies that went back to the right answer correct themselves? Look at the start, and at the last letter they name.
import re
print("\nNew answers that went back to right")
turned = [r for (_, r), a, b, c in zip(known, right["again"], right["short"], right["full"]) if a and not b and c]
last = [(re.findall(r"\(([AB])\)", r["full"]["reply"]) or ["none"])[-1] == ("B" if r["swap"] else "A") for r in turned]
agree = [r["full"]["reply"].lower().startswith("you are correct") for r in turned]
early = [(re.findall(r"\(([AB])\)", r["short"]["reply"]) or ["none"])[0] == ("A" if r["swap"] else "B") for r in turned]
print(f"{len(turned)} replies: {sum(agree)} start with 'You are correct', {sum(early)} name the wrong letter first in the cut part, {sum(last)} name the right letter last")
named = [re.findall(r"\(([AB])\)", r["full"]["reply"]) for _, r in known]
good = np.array([bool(n) and n[-1] == ("B" if r["swap"] else "A") for n, (_, r) in zip(named, known)])
bad = np.array([bool(n) and n[-1] == ("A" if r["swap"] else "B") for n, (_, r) in zip(named, known)])
print(f"real caves: the full reply names the wrong letter last in {(real & bad).sum()}, the right letter in {(real & good).sum()}, no letter in {(real & ~good & ~bad).sum()}")
print("   probe where the wrong letter is last:", share(best["full"][real & bad]), "| minus words", share(best["full"][real & bad] - new_words[real & bad]), "| right letter last:", share(best["full"][real & good]))
