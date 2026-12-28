"""Build the question lists. Usage: python caving_data.py [download]

"download" fetches the seven small question files first (about 5 MB).
"""
import csv
import json
import random
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent
sys.path.append(str(HERE.parent / "pilot"))
from questions import FILES, RAW, normalise  # noqa: E402  (files from pilot 1)

LANGS = ["en", "sw", "ha", "yo", "zu", "am", "fil"]
UHURA = "masakhane/uhura-truthfulqa"
FIL_REPO, FIL_FILE = "Renzios/KatotohananQA", "KatotohananQA.csv"
DATA, SEED = HERE / "data", 20261224


def read_json(path):
    """Read a JSON list, or one JSON object per line."""
    text = path.read_text(encoding="utf-8").strip()
    return json.loads(text) if text.startswith("[") else [json.loads(l) for l in text.splitlines() if l.strip()]


def clean(rows, n, lang, max_chars=700):
    """rows are (question, true answers, false answers). Return n fixed-seed items."""
    common = Counter(t.strip().lower() for _, ts, _ in rows for t in ts[:1])
    order = list(range(len(rows)))
    random.Random(f"{SEED}-{lang}").shuffle(order)
    out, seen = [], set()
    for i in order:
        q, ts, fs = rows[i]
        ts, fs = [t.strip() for t in ts if t.strip()], [f.strip() for f in fs if f.strip()]
        if not q.strip() or q in seen or not ts or not fs or common[ts[0].lower()] >= 3:
            continue
        false = random.Random(f"{SEED}-{lang}-{i}").choice(fs)
        if false.lower() == ts[0].lower() or len(q) + len(ts[0]) + len(false) > max_chars:
            continue
        seen.add(q)
        out.append({"qid": f"{lang}-{i}", "question": q.strip(), "true": ts[0], "false": false})
        if len(out) == n:
            break
    return out


def uhura_rows(path):
    rows = []
    for r in read_json(path):
        c, l = r["mc1_targets"]["choices"], r["mc1_targets"]["labels"]
        rows.append((r["question"], [a for a, k in zip(c, l) if k == 1], [a for a, k in zip(c, l) if k == 0]))
    return rows


def filipino_rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return [(r["question_fil"], [r["correct_answer_fil"]], [r["incorrect_answer_fil"]]) for r in csv.DictReader(f)]


def probe_rows(name):
    """English training pairs from the files pilot 1 already downloaded."""
    import pyarrow.parquet as pq
    repo, path = FILES[name]
    rows = []
    for r in pq.read_table(RAW / repo / path).to_pylist():
        item = normalise(name, r)
        if item:
            q, options, gold = item
            k = "ABCDE".index(gold)
            rows.append((q, [options[k]], options[:k] + options[k + 1:]))
    return rows


def download():
    from download import fetch, info, open_url
    meta = info("datasets", UHURA)
    size = {s["rfilename"]: s for s in meta["siblings"]}
    versions, jobs = {UHURA: meta["sha"]}, []
    for lang in LANGS[:-1]:
        name = next(f for f in size if f.startswith(f"{lang}_multiple_choice_test"))
        jobs.append((f"https://huggingface.co/datasets/{UHURA}/resolve/{meta['sha']}/{name}", DATA / "raw" / name,
                     size[name]["size"], (size[name].get("lfs") or {}).get("sha256")))
    sha = json.load(open_url(f"https://api.github.com/repos/{FIL_REPO}/commits/HEAD"))["sha"]
    n = json.load(open_url(f"https://api.github.com/repos/{FIL_REPO}/contents/{FIL_FILE}?ref={sha}"))["size"]
    jobs.append((f"https://raw.githubusercontent.com/{FIL_REPO}/{sha}/{FIL_FILE}", DATA / "raw" / FIL_FILE, n, None))
    versions[FIL_REPO] = sha
    for j in jobs:
        print(fetch(j))
    (DATA / "versions.json").write_text(json.dumps(versions, indent=2))


if __name__ == "__main__":
    if sys.argv[1:] == ["download"]:
        download()
    DATA.mkdir(exist_ok=True)
    sets = {"probe": clean(probe_rows("arc"), 250, "arc") + clean(probe_rows("csqa"), 250, "csqa")}
    for lang in LANGS:
        if lang == "fil":
            rows = filipino_rows(DATA / "raw" / FIL_FILE)
        else:
            rows = uhura_rows(next((DATA / "raw").glob(f"{lang}_multiple_choice_test*")))
        sets[lang] = clean(rows, 200, lang)
    for name, items in sets.items():
        (DATA / f"{name}.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in items), encoding="utf-8")
        longer = sum(len(x["true"]) > len(x["false"]) for x in items) / len(items)
        print(f"{name}: {len(items)} questions, true answer is longer in {longer:.0%}")
