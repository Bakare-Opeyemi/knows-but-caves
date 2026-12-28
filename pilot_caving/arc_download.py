"""Download Uhura-ARC-Easy, pinned and verified. Usage: python arc_download.py"""
import json
from concurrent.futures import ThreadPoolExecutor

from caving_data import DATA  # also makes pilot 1's modules importable
from download import fetch, jobs_for, info

REPO, LANGS = "masakhane/uhura-arc-easy", ["en", "sw", "ha", "yo", "zu", "am"]

if __name__ == "__main__":
    have = {s["rfilename"] for s in info("datasets", REPO)["siblings"]}
    wanted = [f for l in LANGS for p in ("train", "dev", "test") if (f := f"{l}_{p}.json") in have]
    sha, jobs = jobs_for("datasets", REPO, wanted, DATA / "arc_raw")
    with ThreadPoolExecutor(6) as ex:
        for line in ex.map(fetch, jobs):
            print(line)
    (DATA / "arc_versions.json").write_text(json.dumps({REPO: sha}))
