"""Download and unpack MELD's raw video clips (needed only to make modern features).

Usage:  python modern/prepare_raw.py [--raw-dir /content/meld_raw]

- Downloads MELD.Raw.tar.gz (~11 GB) with resume support (rerun to continue a broken download).
- Unpacks it and the train/dev/test archives inside it.
- Writes a DONE marker so a rerun skips everything.
Keep the raw files on Colab's local disk (/content), NOT on Google Drive - they are too big.
"""
import argparse
import glob
import os
import shutil
import subprocess
import tarfile
import urllib.request

URLS = [
    "https://huggingface.co/datasets/declare-lab/MELD/resolve/main/MELD.Raw.tar.gz",
    "http://web.eecs.umich.edu/~mihalcea/downloads/MELD.Raw.tar.gz",
]


def download(dest):
    for url in URLS:
        print("downloading", url, "(about 11 GB, 5-15 minutes)")
        if shutil.which("wget"):
            ok = subprocess.call(["wget", "-c", "-q", "--show-progress", "--progress=bar:force:noscroll",
                                  url, "-O", dest]) == 0
        else:
            try:
                urllib.request.urlretrieve(url, dest)
                ok = True
            except Exception as e:
                print("  failed:", e)
                ok = False
        if ok and os.path.getsize(dest) > 1_000_000_000:
            return
        print("  download failed or incomplete, trying next source")
    raise SystemExit("Could not download MELD.Raw.tar.gz")


def untar(path, where):
    print("unpacking", os.path.basename(path))
    if shutil.which("tar"):
        subprocess.check_call(["tar", "-xzf", path, "-C", where])
    else:
        with tarfile.open(path) as t:
            t.extractall(where)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="/content/meld_raw")
    ap.add_argument("--keep-archives", action="store_true", help="don't delete .tar.gz files after unpacking")
    args = ap.parse_args()
    os.makedirs(args.raw_dir, exist_ok=True)
    done = os.path.join(args.raw_dir, "DONE")
    if os.path.exists(done):
        print("raw videos already prepared in", args.raw_dir)
        return

    outer = os.path.join(args.raw_dir, "MELD.Raw.tar.gz")
    download(outer)
    untar(outer, args.raw_dir)
    if not args.keep_archives:
        os.remove(outer)
    # the outer archive contains train.tar.gz / dev.tar.gz / test.tar.gz
    for inner in sorted(glob.glob(os.path.join(args.raw_dir, "**", "*.tar.gz"), recursive=True)):
        untar(inner, os.path.dirname(inner))
        if not args.keep_archives:
            os.remove(inner)

    n = len([p for p in glob.glob(os.path.join(args.raw_dir, "**", "*.mp4"), recursive=True)
             if not os.path.basename(p).startswith("._")])
    print(f"found {n} video clips (expected about 13,700)")
    open(done, "w").write(str(n))


if __name__ == "__main__":
    main()
