"""Combine groupmates' cost-matrix ratings and measure how much they agree.

1. Each groupmate fills in their own copy of Cost_Matrix_Rating_Form.xlsx (or cost_rating_template.csv)
   on their own, without looking at each other's, and you put the files in raters/
   (e.g. raters/maria.xlsx, raters/jose.xlsx)
2. Run:  python cost_agreement.py
3. Output:
   - agreement score (Krippendorff's alpha) + how much each pair of raters agrees
   - cost_matrix_group.csv  (average of all raters; run_experiment.py picks it up automatically)
   - results/cost_agreement.txt
"""
import glob
import itertools
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from config import COST, EMOTIONS, GROUP_COST_FILE, RESULTS_DIR

HERE = os.path.dirname(os.path.abspath(__file__))
RATER_DIR = os.path.join(HERE, "raters")
OFF_DIAG = ~np.eye(len(EMOTIONS), dtype=bool)


def read_rater(path):
    if path.lower().endswith(".xlsx"):     # Cost_Matrix_Rating_Form.xlsx: grid starts at row 3 of sheet "Rating"
        df = pd.read_excel(path, sheet_name="Rating", header=2, index_col=0, nrows=7)
    else:
        df = pd.read_csv(path, index_col=0)
    df.index = df.index.astype(str)
    df.columns = df.columns.astype(str)
    df.index = df.index.str.strip().str.lower()
    df.columns = df.columns.str.strip().str.lower()
    def emo(label):   # "Celebrate (joy)" -> "joy", "true anger" -> "anger"
        for e in EMOTIONS:
            if e in label:
                return e
        return label
    df.index = [emo(i) for i in df.index]
    df.columns = [emo(c) for c in df.columns]
    M = df.loc[EMOTIONS, EMOTIONS].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float, copy=True)
    vals = M[OFF_DIAG]
    if np.isnan(vals).any():
        raise SystemExit(f"{os.path.basename(path)} has empty cells - every off-diagonal cell needs 0-3")
    if ((vals < 0) | (vals > 3)).any():
        raise SystemExit(f"{os.path.basename(path)} has values outside 0-3")
    np.fill_diagonal(M, 0)
    return M


def krippendorff_alpha_interval(ratings):
    """ratings: (n_raters, n_items), no missing values. Interval-scale Krippendorff's alpha."""
    m, n = ratings.shape
    N = m * n
    d_o = sum(((r[:, None] - r[None, :]) ** 2).sum() / (m - 1) for r in ratings.T) / N
    allv = ratings.ravel()
    d_e = ((allv[:, None] - allv[None, :]) ** 2).sum() / (N * (N - 1))
    return 1 - d_o / d_e if d_e > 0 else 1.0


def interpret(alpha):
    if alpha >= 0.8:
        return "good agreement"
    if alpha >= 0.667:
        return "acceptable agreement (enough for tentative conclusions)"
    return "low agreement - discuss the cells you disagree on most, then rate again"


def main():
    files = sorted(glob.glob(os.path.join(RATER_DIR, "*.csv")) + glob.glob(os.path.join(RATER_DIR, "*.xlsx")))
    files = [f for f in files if not os.path.basename(f).startswith("~$")]   # skip Excel lock files
    if len(files) < 2:
        raise SystemExit(f"Need at least 2 filled-in ratings in {RATER_DIR} (found {len(files)}).")
    names = [os.path.splitext(os.path.basename(f))[0] for f in files]
    mats = np.stack([read_rater(f) for f in files])
    items = mats[:, OFF_DIAG]                        # (raters, 42 cells)

    lines = [f"Raters: {', '.join(names)}"]
    alpha = krippendorff_alpha_interval(items)
    lines.append(f"Krippendorff's alpha (interval) = {alpha:.3f}  -> {interpret(alpha)}")
    lines.append("\nPairwise Spearman correlation between raters:")
    for (i, a), (j, b) in itertools.combinations(enumerate(names), 2):
        rho, _ = spearmanr(items[i], items[j])
        lines.append(f"  {a} vs {b}: {rho:.3f}")
    rho_orig = np.mean([spearmanr(items[i], COST[OFF_DIAG])[0] for i in range(len(names))])
    lines.append(f"\nAverage correlation of raters with the ORIGINAL matrix in config.py: {rho_orig:.3f}")

    mean = mats.mean(0)
    sd = mats.std(0)
    disagree = [(EMOTIONS[i], EMOTIONS[j], sd[i, j]) for i in range(7) for j in range(7) if i != j]
    disagree.sort(key=lambda t: -t[2])
    lines.append("\nCells with the MOST disagreement (true -> predicted, std. dev.):")
    for t, p, s in disagree[:5]:
        lines.append(f"  {t} -> {p}: {s:.2f}")

    out = pd.DataFrame(mean.round(3), index=EMOTIONS, columns=EMOTIONS)
    out.to_csv(GROUP_COST_FILE)
    lines.append("\nGroup-averaged cost matrix (rows = true, cols = predicted):")
    lines.append(out.round(2).to_string())
    lines.append(f"\nSaved to {GROUP_COST_FILE}. run_experiment.py will now also report results with it.")

    text = "\n".join(lines)
    print(text)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, "cost_agreement.txt"), "w") as f:
        f.write(text)


if __name__ == "__main__":
    main()
