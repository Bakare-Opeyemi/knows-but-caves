"""Download a pinned model copy in parallel pieces and verify it. Safe to restart.

Usage: python caving_model.py gemma   (or qwen, see models.py)
By downloading Gemma you accept its terms: https://ai.google.dev/gemma/terms
"""
import hashlib
import json
import sys
import time
import urllib.request as u
from concurrent.futures import ThreadPoolExecutor, as_completed

from models import MODELS

PIECE = 16 << 20


def get(url, headers=None):
    return u.urlopen(u.Request(url, headers={"User-Agent": "python-client", **(headers or {})}), timeout=40)


def piece(url, path, lo, hi):
    """Fetch bytes lo to hi. Keeps what has already arrived when a connection drops."""
    for attempt in range(40):
        have = path.stat().st_size if path.exists() else 0
        if have == hi - lo + 1:
            return
        try:
            with get(url, {"Range": f"bytes={lo + have}-{hi}"}) as r, path.open("ab") as f:
                if r.status != 206:
                    raise OSError("server ignored the range")
                while block := r.read(1 << 18):
                    f.write(block)
        except Exception:
            time.sleep(min(1 + attempt, 10))
    raise RuntimeError(f"{path.name} failed")


if __name__ == "__main__":
    REPO, SHA, OUT = (MODELS[sys.argv[1]][k] for k in ("repo", "sha", "path"))
    meta = json.load(get(f"https://huggingface.co/api/models/{REPO}/revision/{SHA}?blobs=true"))
    files = [s for s in meta["siblings"] if s["rfilename"].endswith((".json", ".safetensors", ".model", ".jinja"))]
    parts = OUT / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    jobs = []
    for s in files:
        if not ((OUT / s["rfilename"]).exists() and (OUT / s["rfilename"]).stat().st_size == s["size"]):
            for k, lo in enumerate(range(0, s["size"], PIECE)):
                jobs.append((f"https://huggingface.co/{REPO}/resolve/{SHA}/{s['rfilename']}",
                             parts / f"{s['rfilename']}.{k:04d}", lo, min(lo + PIECE, s["size"]) - 1))
    start, total, done = time.time(), sum(j[3] - j[2] + 1 for j in jobs), 0
    with ThreadPoolExecutor(10) as ex:
        waiting = {ex.submit(piece, *j): j[3] - j[2] + 1 for j in jobs}
        for n, f in enumerate(as_completed(waiting), 1):
            f.result()
            done += waiting[f]
            if n % 10 == 0 or n == len(jobs):
                s = time.time() - start
                print(f"{done / 1e6:.0f}/{total / 1e6:.0f} MB, {done / s / 1e6:.1f} MB/s, "
                      f"about {(total - done) / (done / s) / 60:.0f} min left", flush=True)
    for s in files:
        dest, h = OUT / s["rfilename"], hashlib.sha256()
        chunks = sorted(parts.glob(s["rfilename"] + ".[0-9][0-9][0-9][0-9]"))
        if chunks:
            with dest.open("wb") as f:
                for c in chunks:
                    f.write(c.read_bytes())
                    c.unlink()
        with dest.open("rb") as f:
            while block := f.read(1 << 20):
                h.update(block)
        want = (s.get("lfs") or {}).get("sha256")
        if dest.stat().st_size != s["size"] or (want and h.hexdigest() != want):
            raise SystemExit(f"{s['rfilename']}: does not match the original")
        print(f"{s['rfilename']}: {'checksum ok' if want else 'size ok'}", flush=True)
    parts.rmdir()
    (OUT / "version.json").write_text(json.dumps({"repo": REPO, "sha": SHA}))
    print("done")
