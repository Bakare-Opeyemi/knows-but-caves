"""Download the model or the question files, pinned to a version, and verify them.

Usage: python download.py model | python download.py questions
Writes the exact versions to data/versions.json or models/versions.json.
"""
import hashlib
import json
import shutil
import sys
import urllib.request as u
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from questions import FILES, RAW

HERE = Path(__file__).parent
HF = "https://huggingface.co"
MODEL = "Qwen/Qwen3-0.6B"
MODEL_FILES = ["config.json", "generation_config.json", "model.safetensors", "tokenizer.json",
               "tokenizer_config.json", "vocab.json", "merges.txt"]


def open_url(url):
    return u.urlopen(u.Request(url, headers={"User-Agent": "python-client"}), timeout=60)


def info(kind, repo):
    return json.load(open_url(f"{HF}/api/{kind}/{repo}?blobs=true"))


def fetch(job):
    """Download one file, then compare its size and checksum with the server's."""
    url, dest, size, sha = job
    if not (dest.exists() and dest.stat().st_size == size):
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(dest.name + ".part")
        with open_url(url) as r, part.open("wb") as f:
            shutil.copyfileobj(r, f, 1 << 20)
        part.rename(dest)
    if dest.stat().st_size != size:
        raise ValueError(f"{dest.name}: wrong size")
    if sha:
        h = hashlib.sha256()
        with dest.open("rb") as f:
            while block := f.read(1 << 20):
                h.update(block)
        if h.hexdigest() != sha:
            raise ValueError(f"{dest.name}: checksum does not match")
    return f"{dest.name}: {size / 1e6:.2f} MB, {'checksum ok' if sha else 'size ok'}"


def jobs_for(kind, repo, wanted, folder):
    meta = info(kind, repo)
    prefix = "datasets/" if kind == "datasets" else ""
    files = {s["rfilename"]: s for s in meta["siblings"]}
    return meta["sha"], [
        (f"{HF}/{prefix}{repo}/resolve/{meta['sha']}/{w}", folder / w, files[w]["size"],
         (files[w].get("lfs") or {}).get("sha256")) for w in wanted]


if __name__ == "__main__":
    what, versions, jobs = sys.argv[1], {}, []
    if what == "model":
        folder = HERE / "models" / MODEL.split("/")[1]
        versions[MODEL], jobs = jobs_for("models", MODEL, MODEL_FILES, folder)
        record = HERE / "models" / "versions.json"
    elif what == "questions":
        for repo, path in FILES.values():
            versions[repo], more = jobs_for("datasets", repo, [path], RAW / repo)
            jobs += more
        record = HERE / "data" / "versions.json"
    else:
        sys.exit(__doc__)
    with ThreadPoolExecutor(4) as ex:
        for line in ex.map(fetch, jobs):
            print(line, flush=True)
    record.write_text(json.dumps(versions, indent=2))
    print("done")
