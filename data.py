"""Load MELD features and labels, aligned by (Dialogue_ID, Utterance_ID)."""
import glob
import os
import pickle
import re

import numpy as np
import pandas as pd

from config import DATA_DIR, E2I, TEXT_PKL_NAME, AUDIO_PKL_NAME, CSV_NAMES, FEATURES, MODERN_DIR


def _find(name):
    hits = glob.glob(os.path.join(DATA_DIR, "**", name), recursive=True)
    if not hits:
        raise FileNotFoundError(f"{name} not found under {DATA_DIR}. Run: python download_data.py")
    return hits[0]


def _load_pkl(path):
    with open(path, "rb") as f:
        try:
            return pickle.load(f, encoding="latin1")   # MELD pickles were written with Python 2
        except TypeError:
            f.seek(0)
            return pickle.load(f)


def _key_ids(k):
    """'12_3' / '12-3' / (12, 3) -> (12, 3)"""
    if isinstance(k, (tuple, list)):
        return int(k[0]), int(k[1])
    nums = re.findall(r"\d+", str(k))
    return int(nums[0]), int(nums[1])


def load_meld():
    """Returns dict split -> (X_text, X_audio, y, meta DataFrame)."""
    if FEATURES == "modern":
        return load_meld_modern()
    text_dicts = _load_pkl(_find(TEXT_PKL_NAME))
    audio_dicts = _load_pkl(_find(AUDIO_PKL_NAME))
    assert len(text_dicts) == 3 and len(audio_dicts) == 3, "expected [train, dev, test] dicts"

    out = {}
    for i, (split, csv_name) in enumerate(CSV_NAMES.items()):
        df = pd.read_csv(_find(csv_name), encoding_errors="replace")
        df["key"] = list(zip(df["Dialogue_ID"].astype(int), df["Utterance_ID"].astype(int)))
        df = df.set_index("key")
        tmap = {_key_ids(k): np.asarray(v, dtype=np.float32).ravel() for k, v in text_dicts[i].items()}
        amap = {_key_ids(k): np.asarray(v, dtype=np.float32).ravel() for k, v in audio_dicts[i].items()}
        keys = [k for k in df.index if k in tmap and k in amap]
        Xt = np.stack([tmap[k] for k in keys])
        Xa = np.stack([amap[k] for k in keys])
        y = np.array([E2I[str(e).strip().lower()] for e in df.loc[keys, "Emotion"]])
        meta = df.loc[keys, ["Utterance", "Speaker"]].reset_index()
        print(f"{split:5s}: {len(keys)} utterances (dropped {len(df) - len(keys)} without both features)"
              f" | text {Xt.shape[1]}-d, audio {Xa.shape[1]}-d")
        out[split] = (Xt, Xa, y, meta)
    return out


def load_meld_modern():
    """Same output as load_meld(), but with RoBERTa + wav2vec2 features from modern/extract_features.py."""
    out = {}
    for split, csv_name in CSV_NAMES.items():
        path = os.path.join(MODERN_DIR, f"{split}.npz")
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} not found. Run modern/extract_features.py first.")
        z = np.load(path)
        ok = z["ok"].astype(bool)
        feats = {(int(d), int(u)): (t, a) for d, u, t, a, k in zip(z["dia"], z["utt"], z["text"], z["audio"], ok) if k}
        df = pd.read_csv(_find(csv_name), encoding_errors="replace")
        df["key"] = list(zip(df["Dialogue_ID"].astype(int), df["Utterance_ID"].astype(int)))
        df = df.set_index("key")
        keys = [k for k in df.index if k in feats]
        Xt = np.stack([feats[k][0] for k in keys]).astype(np.float32)
        Xa = np.stack([feats[k][1] for k in keys]).astype(np.float32)
        y = np.array([E2I[str(e).strip().lower()] for e in df.loc[keys, "Emotion"]])
        meta = df.loc[keys, ["Utterance", "Speaker"]].reset_index()
        print(f"{split:5s}: {len(keys)} utterances (dropped {len(df) - len(keys)} with missing/unreadable video)"
              f" | text {Xt.shape[1]}-d (RoBERTa), audio {Xa.shape[1]}-d (wav2vec2)")
        out[split] = (Xt, Xa, y, meta)
    return out
