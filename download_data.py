"""Download MELD's pre-extracted features (~1 GB) and the label CSVs into ./data.

Usage:  python download_data.py
"""
import glob
import os
import tarfile
import urllib.request

from config import DATA_DIR, TEXT_PKL_NAME, CSV_NAMES

FEATURE_URLS = [
    "https://huggingface.co/datasets/declare-lab/MELD/resolve/main/MELD.Features.Models.tar.gz",
    "http://web.eecs.umich.edu/~mihalcea/downloads/MELD.Features.Models.tar.gz",
]
CSV_BASES = [
    "https://raw.githubusercontent.com/declare-lab/MELD/master/data/MELD/",
    "https://raw.githubusercontent.com/SenticNet/MELD/master/data/MELD/",
]


def _progress(block, block_size, total):
    if total > 0:
        pct = min(100, block * block_size * 100 // total)
        print(f"\r  {pct}%", end="", flush=True)


def download(urls, dest):
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        print("already have", os.path.basename(dest))
        return True
    for u in urls:
        try:
            print("downloading", u)
            urllib.request.urlretrieve(u, dest, _progress)
            print()
            return True
        except Exception as e:
            print("\n  failed:", e)
            if os.path.exists(dest):
                os.remove(dest)
    return False


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    tar_path = os.path.join(DATA_DIR, "MELD.Features.Models.tar.gz")

    if glob.glob(os.path.join(DATA_DIR, "**", TEXT_PKL_NAME), recursive=True):
        print("features already extracted")
    else:
        if not download(FEATURE_URLS, tar_path):
            raise SystemExit("Could not download features. Download MELD.Features.Models.tar.gz "
                             f"manually and put it in {DATA_DIR}, then rerun.")
        print("extracting (takes a minute)...")
        with tarfile.open(tar_path) as t:
            t.extractall(DATA_DIR)
        for inner in glob.glob(os.path.join(DATA_DIR, "**", "*.tar.gz"), recursive=True):
            if os.path.abspath(inner) != os.path.abspath(tar_path):
                with tarfile.open(inner) as t:
                    t.extractall(os.path.dirname(inner))

    for name in CSV_NAMES.values():
        if not download([b + name for b in CSV_BASES], os.path.join(DATA_DIR, name)):
            raise SystemExit(f"Could not download {name}. Get it from the MELD GitHub repo "
                             f"(data/MELD/) and put it in {DATA_DIR}.")
    print("done. data is in", DATA_DIR)


if __name__ == "__main__":
    main()
