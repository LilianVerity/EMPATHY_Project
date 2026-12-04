"""Turn every MELD line into modern features: RoBERTa (text) and wav2vec2 (audio).

Usage (Colab, GPU runtime):
    python modern/extract_features.py --raw-dir /content/meld_raw --out /content/drive/MyDrive/empathy_modern_features

- Works in chunks of 500 lines and saves each chunk to --out (put this on Google Drive).
  If Colab disconnects, just rerun: finished chunks are skipped.
- When a split is complete, its chunks are merged into <split>.npz, which run_experiment.py reads
  (set MELD_FEATURES=modern).

Models (general-purpose, NOT trained on MELD, so no test-set leakage):
- text : roberta-base         -> mean of the last layer over tokens          (768-d)
- audio: facebook/wav2vec2-base -> mean over time of the average of all layers (768-d)
"""
import argparse
import glob
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import CSV_NAMES, DATA_DIR  # noqa: E402

TEXT_MODEL = "roberta-base"
AUDIO_MODEL = "facebook/wav2vec2-base"
SR = 16000
MAX_SECONDS = 20          # longer clips are cut (a handful of MELD clips are very long)
CHUNK = 500
SPLIT_DIR_HINT = {"train": "train", "dev": "dev", "test": "test"}


# ------------------------------------------------------------------ finding and decoding clips
def index_clips(raw_dir):
    """Map (split, dialogue, utterance) -> mp4 path, using the split folder name and dia{d}_utt{u}.mp4."""
    idx = {}
    for p in glob.glob(os.path.join(raw_dir, "**", "*.mp4"), recursive=True):
        name = os.path.basename(p)
        if name.startswith("._"):          # macOS junk files inside the archive
            continue
        m = re.match(r"dia(\d+)_utt(\d+)\.mp4$", name)
        if not m:
            continue
        folder = os.path.basename(os.path.dirname(p)).lower()
        split = next((s for s, hint in SPLIT_DIR_HINT.items() if hint in folder), None)
        if split:
            idx[(split, int(m.group(1)), int(m.group(2)))] = p
    return idx


def decode(path):
    """mp4 -> mono 16 kHz float32 waveform via ffmpeg. Returns None if unreadable."""
    if path is None:
        return None
    cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", path, "-vn", "-ac", "1", "-ar", str(SR),
           "-t", str(MAX_SECONDS), "-f", "f32le", "-"]
    try:
        out = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=60).stdout
    except Exception:
        return None
    wav = np.frombuffer(out, dtype=np.float32)
    return wav if wav.size >= SR // 10 else None          # need at least 0.1 s


# ------------------------------------------------------------------ encoders
class HFEncoders:
    def __init__(self):
        import torch
        from transformers import AutoModel, AutoTokenizer, Wav2Vec2FeatureExtractor, Wav2Vec2Model
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.device == "cpu":
            print("WARNING: no GPU found - this will be very slow. Runtime -> Change runtime type -> T4 GPU")
        self.tok = AutoTokenizer.from_pretrained(TEXT_MODEL)
        self.tmodel = AutoModel.from_pretrained(TEXT_MODEL).to(self.device).eval()
        self.fe = Wav2Vec2FeatureExtractor.from_pretrained(AUDIO_MODEL)
        self.amodel = Wav2Vec2Model.from_pretrained(AUDIO_MODEL).to(self.device).eval()
        self.text_dim = self.tmodel.config.hidden_size
        self.audio_dim = self.amodel.config.hidden_size

    def text(self, sentences, batch=64):
        torch, outs = self.torch, []
        for i in range(0, len(sentences), batch):
            enc = self.tok(sentences[i:i + batch], padding=True, truncation=True, max_length=128,
                           return_tensors="pt").to(self.device)
            with torch.no_grad():
                h = self.tmodel(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            outs.append(((h * mask).sum(1) / mask.sum(1)).cpu().numpy())
        return np.concatenate(outs).astype(np.float32)

    def audio(self, wav):
        torch = self.torch
        x = self.fe(wav, sampling_rate=SR, return_tensors="pt").input_values.to(self.device)
        with torch.no_grad():
            hs = self.amodel(x, output_hidden_states=True).hidden_states[1:]   # 12 transformer layers
        return torch.stack(hs).mean(0).mean(1).squeeze(0).cpu().numpy().astype(np.float32)


class DummyEncoders:
    """For testing the pipeline without a GPU/transformers: deterministic random features."""
    text_dim = audio_dim = 768

    def text(self, sentences, batch=64):
        return np.stack([np.random.default_rng(abs(hash(s)) % 2**32).normal(size=768) for s in sentences]).astype(np.float32)

    def audio(self, wav):
        return np.random.default_rng(int(wav.size)).normal(size=768).astype(np.float32) + float(np.abs(wav).mean())


# ------------------------------------------------------------------ main loop
def find_csv(name):
    hits = glob.glob(os.path.join(DATA_DIR, "**", name), recursive=True)
    if not hits:
        raise SystemExit(f"{name} not found in {DATA_DIR}. Run: python download_data.py")
    return hits[0]


def process_split(split, enc, idx, out_dir, workers):
    final = os.path.join(out_dir, f"{split}.npz")
    if os.path.exists(final):
        print(f"[{split}] already done -> {final}")
        return
    df = pd.read_csv(find_csv(CSV_NAMES[split]), encoding_errors="replace")
    dia = df["Dialogue_ID"].astype(int).values
    utt = df["Utterance_ID"].astype(int).values
    texts = df["Utterance"].astype(str).tolist()
    n_chunks = (len(df) + CHUNK - 1) // CHUNK
    for c in range(n_chunks):
        part = os.path.join(out_dir, f"{split}_part{c:03d}.npz")
        if os.path.exists(part):
            continue
        t0 = time.time()
        sl = slice(c * CHUNK, min((c + 1) * CHUNK, len(df)))
        T = enc.text(texts[sl])
        paths = [idx.get((split, d, u)) for d, u in zip(dia[sl], utt[sl])]
        A = np.zeros((len(paths), enc.audio_dim), dtype=np.float32)
        ok = np.zeros(len(paths), dtype=bool)
        with ThreadPoolExecutor(workers) as pool:            # decode videos in parallel, encode on GPU
            for i, wav in enumerate(pool.map(decode, paths)):
                if wav is not None:
                    A[i] = enc.audio(wav)
                    ok[i] = True
        tmp = part + ".tmp.npz"
        np.savez(tmp, dia=dia[sl], utt=utt[sl], text=T, audio=A, ok=ok)
        os.replace(tmp, part)                                # atomic: a half-written chunk is never kept
        print(f"[{split}] chunk {c + 1}/{n_chunks} saved ({ok.sum()}/{len(paths)} clips ok, {time.time() - t0:.0f}s)")
    parts = [np.load(os.path.join(out_dir, f"{split}_part{c:03d}.npz")) for c in range(n_chunks)]
    merged = {k: np.concatenate([p[k] for p in parts]) for k in ["dia", "utt", "text", "audio", "ok"]}
    np.savez(final, **merged)
    print(f"[{split}] DONE: {merged['ok'].sum()}/{len(merged['ok'])} lines have audio -> {final}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="/content/meld_raw")
    ap.add_argument("--out", default="/content/drive/MyDrive/empathy_modern_features")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--dummy", action="store_true", help="test mode: random features, no models")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    if all(os.path.exists(os.path.join(args.out, f"{s}.npz")) for s in CSV_NAMES):
        print("All features already extracted in", args.out)
        return
    idx = index_clips(args.raw_dir)
    print(f"indexed {len(idx)} video clips:",
          {s: sum(1 for k in idx if k[0] == s) for s in CSV_NAMES})
    if not idx:
        raise SystemExit(f"No clips found in {args.raw_dir}. Run modern/prepare_raw.py first.")
    enc = DummyEncoders() if args.dummy else HFEncoders()
    for split in ["test", "dev", "train"]:                 # small splits first: early sanity check
        process_split(split, enc, idx, args.out, args.workers)
    print("All done. Now run:  MELD_FEATURES=modern python run_experiment.py")


if __name__ == "__main__":
    main()
