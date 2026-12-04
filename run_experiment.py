"""Text-only vs. text+audio emotion recognition on MELD, evaluated by empathic response cost.

Usage:  python run_experiment.py
Output: tables printed to the terminal + CSVs and figures in ./results
"""
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

import re

from config import (FEATURES, ASK_THRESHOLDS, MAX_CLARIFY, AUDIO_PCA_DIM, BINARY_COST, CLARIFY_EMOTION, COST, E2I, EMOTIONS, FLAT_COST,
                    GRID_LOGREG, GRID_MLP, GROUP_COST_FILE, HEAD, INCLUDE_AUDIO_ONLY, IRR_THRESHOLD,
                    RESULTS_DIR, SEEDS_MLP, SHORT_LINE_WORDS, STRATEGY)
from data import load_meld

warnings.filterwarnings("ignore")
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)
K = len(EMOTIONS)


def section(title):
    print("\n" + "=" * 80 + f"\n{title}\n" + "=" * 80)


def save(df, name, index=True):
    df.to_csv(os.path.join(RESULTS_DIR, name), index=index)


# ---------------------------------------------------------------- training
def oversample(X, y, seed):
    rng = np.random.default_rng(seed)
    n = np.bincount(y).max()
    idx = np.concatenate([rng.choice(np.where(y == c)[0], n, replace=True) for c in np.unique(y)])
    return X[idx], y[idx]


def make_model(h, seed):
    if HEAD == "logreg":
        return LogisticRegression(C=h, class_weight="balanced", max_iter=3000)
    return MLPClassifier(hidden_layer_sizes=(256,), alpha=h, max_iter=60, random_state=seed)


def fit(model, X, y, seed):
    if HEAD == "mlp":
        X, y = oversample(X, y, seed)   # MLPClassifier has no class_weight option
    return model.fit(X, y)


def train_all(data):
    (Xt_tr, Xa_tr, y_tr, _), (Xt_dv, Xa_dv, y_dv, _), (Xt_te, Xa_te, _, _) = (
        data["train"], data["dev"], data["test"])
    # audio: standardize, then (optionally) PCA - both fit on TRAIN only
    a_scaler = StandardScaler().fit(Xa_tr)
    Xa_tr, Xa_dv, Xa_te = (a_scaler.transform(x) for x in (Xa_tr, Xa_dv, Xa_te))
    if AUDIO_PCA_DIM:
        pca = PCA(n_components=AUDIO_PCA_DIM, random_state=0).fit(Xa_tr)
        Xa_tr, Xa_dv, Xa_te = (pca.transform(x) for x in (Xa_tr, Xa_dv, Xa_te))
        print(f"audio PCA: {pca.n_features_in_} -> {AUDIO_PCA_DIM} dims "
              f"({100 * pca.explained_variance_ratio_.sum():.1f}% of variance kept)")
    conditions = {
        "text": (Xt_tr, Xt_dv, Xt_te),
        "text+audio": (np.hstack([Xt_tr, Xa_tr]), np.hstack([Xt_dv, Xa_dv]), np.hstack([Xt_te, Xa_te])),
    }
    if INCLUDE_AUDIO_ONLY:
        conditions["audio"] = (Xa_tr, Xa_dv, Xa_te)
    seeds = [0] if HEAD == "logreg" else SEEDS_MLP
    grid = GRID_LOGREG if HEAD == "logreg" else GRID_MLP
    runs, grid_log = {}, []
    for cond, (Xtr, Xdv, Xte) in conditions.items():
        scaler = StandardScaler().fit(Xtr)
        Xtr_s, Xdv_s, Xte_s = scaler.transform(Xtr), scaler.transform(Xdv), scaler.transform(Xte)
        runs[cond] = []
        for seed in seeds:
            best = None
            for h in grid:
                m = fit(make_model(h, seed), Xtr_s, y_tr, seed)
                p = m.predict(Xdv_s)
                f1 = f1_score(y_dv, p, average="macro")
                grid_log.append({"condition": cond, "seed": seed, "hyperparam": h,
                                 "dev_macroF1": f1, "dev_mean_cost": COST[y_dv, p].mean()})
                if best is None or f1 > best[0]:
                    best = (f1, h, m)
            f1, h, m = best
            runs[cond].append({"seed": seed, "hyperparam": h, "pred": m.predict(Xte_s),
                               "proba_dev": m.predict_proba(Xdv_s), "proba_test": m.predict_proba(Xte_s)})
            print(f"{cond:11s} seed {seed}: best hyperparam={h} (dev macro-F1 {f1:.3f})")
            if h in (grid[0], grid[-1]):
                print(f"  WARNING: best setting {h} is at the edge of the grid - consider widening it in config.py")
    return runs, pd.DataFrame(grid_log)


# ---------------------------------------------------------------- decision-rule and data helpers
def n_words(text):
    return len(re.findall(r"[A-Za-z0-9']+", str(text)))


def decide(proba, rule, clar, tau=None):
    """Turn class probabilities into a chosen emotion/strategy."""
    if rule == "guess":
        return proba.argmax(1)
    if rule == "ask":                     # ask (Clarify) when the top confidence is below tau
        p = proba.argmax(1)
        p[proba.max(1) < tau] = clar
        return p
    if rule == "safe":                    # minimum expected cost: sum_i P(true=i) * COST[i, choice]
        return (proba @ COST).argmin(1)
    raise ValueError(rule)


def tune_threshold(proba_dev, y_dev, clar):
    """Pick the 'ask if unsure' threshold on the DEV set: fewest inappropriate responses,
    while asking (Clarify) on at most MAX_CLARIFY of the lines. Ties -> lower mean cost."""
    best = None
    for tau in ASK_THRESHOLDS:
        p = decide(proba_dev, "ask", clar, tau)
        if (p == clar).mean() > MAX_CLARIFY:
            continue
        c = COST[y_dev, p]
        key = ((c >= IRR_THRESHOLD).mean(), c.mean())
        if best is None or key < best[0]:
            best = (key, tau)
    return best[1] if best else ASK_THRESHOLDS[0]


def rule_metrics(y, p, clar):
    c = COST[y, p]
    return {"mean_cost": c.mean(), "IRR_%": 100 * (c >= IRR_THRESHOLD).mean(),
            "severe_%": 100 * (c == 3).mean(), "clarify_%": 100 * (p == clar).mean(),
            "right_strategy_%": 100 * (p == y).mean()}


def load_group_cost():
    if not os.path.exists(GROUP_COST_FILE):
        return None
    M = pd.read_csv(GROUP_COST_FILE, index_col=0).loc[EMOTIONS, EMOTIONS].values.astype(float)
    return M


def data_quality(data):
    rows = []
    for split in ["train", "dev", "test"]:
        meta = data[split][3]
        utt = meta["Utterance"].astype(str)
        w = np.array([n_words(u) for u in utt])
        rows.append({"split": split, "lines": len(utt),
                     "avg_words": w.mean(),
                     "1_word": int((w <= 1).sum()),
                     f"<= {SHORT_LINE_WORDS} words": int((w <= SHORT_LINE_WORDS).sum()),
                     "no_letters": int((w == 0).sum()),
                     "repeated_text": int(utt.str.strip().str.lower().duplicated().sum()),
                     "odd_characters": int(utt.str.contains("\ufffd|Ã|Â|â€").sum())})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- metrics
def metrics(y, p):
    c = COST[y, p]
    return {"accuracy": accuracy_score(y, p),
            "macro_F1": f1_score(y, p, average="macro"),
            "weighted_F1": f1_score(y, p, average="weighted"),
            "mean_cost": c.mean(),
            "IRR_%": 100 * (c >= IRR_THRESHOLD).mean(),
            "severe_%": 100 * (c == 3).mean(),
            "binary_cost": BINARY_COST[y, p].mean()}


def bootstrap_diff(a, b, n=5000, seed=0):
    """Paired bootstrap CI for mean(b) - mean(a) over test utterances."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n, len(a)))
    d = b[idx].mean(1) - a[idx].mean(1)
    lo, hi = np.percentile(d, [2.5, 97.5])
    p = max(2 * min((d >= 0).mean(), (d <= 0).mean()), 1 / n)
    return b.mean() - a.mean(), lo, hi, p


def bootstrap_f1(y, pt, pf, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    ds = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        ds.append(f1_score(y[i], pf[i], average="macro") - f1_score(y[i], pt[i], average="macro"))
    ds = np.array(ds)
    lo, hi = np.percentile(ds, [2.5, 97.5])
    return ds.mean(), lo, hi, max(2 * min((ds >= 0).mean(), (ds <= 0).mean()), 1 / n)


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    section(f"1. DATA  (features: {'RoBERTa + wav2vec2' if FEATURES == 'modern' else 'GloVe + openSMILE'})")
    data = load_meld()
    y_te, meta_te = data["test"][2], data["test"][3]
    dist = pd.DataFrame({s: np.bincount(data[s][2], minlength=K) for s in ["train", "dev", "test"]},
                        index=EMOTIONS)
    dist["train_%"] = (100 * dist["train"] / dist["train"].sum()).round(1)
    print("\nClass distribution:\n", dist.to_string())
    save(dist, "class_distribution.csv")
    dq = data_quality(data)
    print("\nData quality check (MELD is pre-cleaned; this documents what is in it):\n", dq.round(2).to_string(index=False))
    print("Note: repeated_text counts identical lines like 'Okay.' - normal in conversation, kept as-is."
          "\nNo lines were removed. Section 10 checks whether very short lines change the results.")
    save(dq, "data_quality.csv", index=False)

    section(f"2. TRAINING (head = {HEAD}; same head for every condition)")
    runs, grid = train_all(data)
    save(grid, "all_models_dev.csv", index=False)

    # ------------------------------------------------ RQ1 main results
    section("3. MAIN RESULTS (test set)  - lower is better for cost, IRR, severe, binary_cost")
    rows = []
    for cond, rs in runs.items():
        ms = pd.DataFrame([metrics(y_te, r["pred"]) for r in rs])
        row = {"condition": cond}
        for c in ms.columns:
            row[c] = f"{ms[c].mean():.3f}" + (f" ± {ms[c].std():.3f}" if len(rs) > 1 else "")
        rows.append(row)
    results = pd.DataFrame(rows).set_index("condition")
    print(results.to_string())
    if "audio" in runs:
        print("(audio-only is a diagnostic: it shows how much emotion signal the audio features carry alone;"
              " chance macro-F1 is about 0.14)")
    save(results, "main_results.csv")

    def per_utt(cond, M):
        return np.mean([M[y_te, r["pred"]] for r in runs[cond]], axis=0)

    def per_utt_irr(cond):
        return np.mean([(COST[y_te, r["pred"]] >= IRR_THRESHOLD).astype(float) for r in runs[cond]], axis=0)

    tests = {
        "mean cost": bootstrap_diff(per_utt("text", COST), per_utt("text+audio", COST)),
        "IRR (fraction)": bootstrap_diff(per_utt_irr("text"), per_utt_irr("text+audio")),
        "binary cost": bootstrap_diff(per_utt("text", BINARY_COST), per_utt("text+audio", BINARY_COST)),
        "macro-F1 (seed 0)": bootstrap_f1(y_te, runs["text"][0]["pred"], runs["text+audio"][0]["pred"]),
    }
    sig = pd.DataFrame(tests, index=["diff (audio - text)", "CI_low", "CI_high", "p"]).T.round(4)
    sig["significant"] = np.where((sig.CI_low > 0) | (sig.CI_high < 0), "yes", "no")
    print("\nPaired bootstrap (5000 resamples). Negative diff on a cost row = audio reduced cost:\n",
          sig.to_string())
    save(sig, "significance.csv")

    # ------------------------------------------------ RQ3
    section("4. RQ3: DOES COST DROP MORE THAN F1 RISES?")
    mt = pd.DataFrame([metrics(y_te, r["pred"]) for r in runs["text"]]).mean()
    mf = pd.DataFrame([metrics(y_te, r["pred"]) for r in runs["text+audio"]]).mean()
    rel = pd.DataFrame({"text": mt, "text+audio": mf, "relative_change_%": 100 * (mf - mt) / mt})
    rel = rel.loc[["macro_F1", "mean_cost", "IRR_%", "severe_%", "binary_cost"]]
    print(rel.round(3).to_string())
    save(rel, "f1_vs_cost.csv")

    g2 = grid[grid.condition.isin(["text", "text+audio"])]
    rho, p = spearmanr(g2.dev_macroF1, g2.dev_mean_cost)
    v = g2[["dev_macroF1", "dev_mean_cost"]].values
    inv = sum(1 for i in range(len(v)) for j in range(len(v)) if v[i, 0] > v[j, 0] and v[i, 1] > v[j, 1])
    print(f"\nAcross all {len(g2)} text / text+audio models (dev set): Spearman rho(macro-F1, cost) = {rho:.3f} (p={p:.3g})")
    print(f"Model pairs where the higher-F1 model ALSO had higher cost: {inv} of {len(v) * (len(v) - 1) // 2}")
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for cond, mk in [("text", "o"), ("text+audio", "s"), ("audio", "^")]:
        s = grid[grid.condition == cond]
        if s.empty:
            continue
        ax.scatter(s.dev_macroF1, s.dev_mean_cost, marker=mk, s=60, label=cond, alpha=.8)
    ax.set_xlabel("macro-F1 (dev)"); ax.set_ylabel("mean response cost (dev)")
    ax.set_title("macro-F1 vs. response cost"); ax.legend(); ax.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(os.path.join(RESULTS_DIR, "fig_f1_vs_cost.png"), dpi=200); plt.close()

    # ------------------------------------------------ H2 per emotion
    section("5. PER-EMOTION RESULTS (which emotions does audio help?)")

    def per_emotion(cond):
        f1s = np.mean([f1_score(y_te, r["pred"], average=None, labels=range(K)) for r in runs[cond]], 0)
        irr = np.mean([[100 * (COST[k, r["pred"][y_te == k]] >= IRR_THRESHOLD).mean() for k in range(K)]
                       for r in runs[cond]], 0)
        cost = np.mean([[COST[k, r["pred"][y_te == k]].mean() for k in range(K)] for r in runs[cond]], 0)
        return f1s, irr, cost

    f1_t, irr_t, c_t = per_emotion("text")
    f1_f, irr_f, c_f = per_emotion("text+audio")
    pe = pd.DataFrame({"n_test": np.bincount(y_te, minlength=K),
                       "F1_text": f1_t, "F1_audio": f1_f, "dF1": f1_f - f1_t,
                       "IRR%_text": irr_t, "IRR%_audio": irr_f, "dIRR": irr_f - irr_t,
                       "cost_text": c_t, "cost_audio": c_f, "dcost": c_f - c_t}, index=EMOTIONS)
    print(pe.round(3).sort_values("dF1", ascending=False).to_string())
    print("(note: neutral IRR is always 0 because every mistake on a neutral line costs 1)")
    save(pe, "per_emotion.csv")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    x, w = np.arange(K), .38
    for ax, (a, b), lab, title in [(axes[0], (f1_t, f1_f), "F1", "Per-emotion F1"),
                                   (axes[1], (irr_t, irr_f), "IRR % (cost ≥ 2)",
                                    "Inappropriate responses by TRUE emotion")]:
        ax.bar(x - w / 2, a, w, label="text"); ax.bar(x + w / 2, b, w, label="text+audio")
        ax.set_xticks(x, EMOTIONS, rotation=30); ax.set_ylabel(lab); ax.set_title(title)
        ax.legend(); ax.grid(axis="y", alpha=.3)
    plt.tight_layout(); plt.savefig(os.path.join(RESULTS_DIR, "fig_per_emotion.png"), dpi=200); plt.close()

    # ------------------------------------------------ RQ2 confusion
    section("6. CONFUSION ANALYSIS (which emotion pairs does audio separate?)")

    def norm_cm(cond):
        return np.mean([confusion_matrix(y_te, r["pred"], labels=range(K), normalize="true")
                        for r in runs[cond]], 0)

    cm_t, cm_f = norm_cm("text"), norm_cm("text+audio")
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2))
    for ax, M, title, cmap, vmin, vmax in [
            (axes[0], cm_t, "Text-only", "Blues", 0, 1),
            (axes[1], cm_f, "Text+Audio", "Blues", 0, 1),
            (axes[2], cm_f - cm_t, "Difference (audio − text)\nblue off-diagonal = less confusion",
             "RdBu_r", -.3, .3)]:
        im = ax.imshow(M, cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_xticks(range(K), EMOTIONS, rotation=45); ax.set_yticks(range(K), EMOTIONS)
        ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(title)
        for i in range(K):
            for j in range(K):
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if (cmap == "Blues" and M[i, j] > .55) else "black")
        plt.colorbar(im, ax=ax, fraction=.046)
    plt.tight_layout(); plt.savefig(os.path.join(RESULTS_DIR, "fig_confusion.png"), dpi=200); plt.close()
    save(pd.DataFrame(cm_t, index=EMOTIONS, columns=EMOTIONS), "confusion_text.csv")
    save(pd.DataFrame(cm_f, index=EMOTIONS, columns=EMOTIONS), "confusion_text_audio.csv")

    pairs = []
    for i in range(K):
        for j in range(i + 1, K):
            a, b = (cm_t[i, j] + cm_t[j, i]) / 2, (cm_f[i, j] + cm_f[j, i]) / 2
            pairs.append({"pair": f"{EMOTIONS[i]} <-> {EMOTIONS[j]}", "confusion_text": a,
                          "confusion_audio": b, "change": b - a,
                          "max_cost": max(COST[i, j], COST[j, i])})
    pairs = pd.DataFrame(pairs).sort_values("change")
    print("Pairs audio SEPARATES most:\n", pairs.head(6).round(3).to_string(index=False))
    print("\nPairs that get MORE confused with audio:\n", pairs.tail(4).round(3).to_string(index=False))
    save(pairs, "confusion_pairs.csv", index=False)

    contrib = []
    ct = np.zeros((K, K)); cf = np.zeros((K, K))
    for M, cond in [(ct, "text"), (cf, "text+audio")]:
        for r in runs[cond]:
            np.add.at(M, (y_te, r["pred"]), COST[y_te, r["pred"]])
        M /= len(runs[cond]) * len(y_te)
    for i in range(K):
        for j in range(K):
            if COST[i, j] >= IRR_THRESHOLD:
                contrib.append({"error": f"{EMOTIONS[i]} -> {EMOTIONS[j]}",
                                "strategy_given": STRATEGY[EMOTIONS[j]], "cost": COST[i, j],
                                "share_text": ct[i, j], "share_audio": cf[i, j],
                                "change": cf[i, j] - ct[i, j]})
    contrib = pd.DataFrame(contrib).sort_values("share_text", ascending=False)
    print("\nTop inappropriate-response errors (contribution to mean cost):\n",
          contrib.head(10).round(4).to_string(index=False))
    save(contrib, "cost_contributions.csv", index=False)

    # ------------------------------------------------ robustness
    section("7. ROBUSTNESS: does the conclusion depend on the cost weights?")
    schemes = {"weighted (ours)": COST, "binary (any error = 1)": BINARY_COST,
               "flattened (3 -> 2)": FLAT_COST}
    group_cost = load_group_cost()
    if group_cost is not None:
        schemes["group-rated (average of raters)"] = group_cost
    rob = []
    for name, M in schemes.items():
        a = np.mean([M[y_te, r["pred"]].mean() for r in runs["text"]])
        b = np.mean([M[y_te, r["pred"]].mean() for r in runs["text+audio"]])
        ia = np.mean([100 * (M[y_te, r["pred"]] >= IRR_THRESHOLD).mean() for r in runs["text"]])
        ib = np.mean([100 * (M[y_te, r["pred"]] >= IRR_THRESHOLD).mean() for r in runs["text+audio"]])
        rob.append({"cost_scheme": name, "mean_cost_text": a, "mean_cost_audio": b,
                    "IRR%_text": ia, "IRR%_audio": ib,
                    "audio_lower_cost": "yes" if b < a else "no",
                    "audio_lower_IRR": "yes" if ib < ia else ("same" if ib == ia else "no")})
    rob = pd.DataFrame(rob)
    print(rob.round(3).to_string(index=False))
    if group_cost is None:
        print("(no cost_matrix_group.csv yet - run cost_agreement.py after your groupmates rate the matrix)")
    save(rob, "robustness.csv", index=False)

    # ------------------------------------------------ decision rules
    section("8. ASK WHEN UNSURE: does a smarter decision rule reduce inappropriate responses?")
    print("always guess   = pick the most likely emotion (what sections 3-7 use)\n"
          f"ask if unsure  = if top confidence < threshold, choose Clarify (ask) instead; threshold tuned on dev,\n"
          f"                 asking on at most {int(MAX_CLARIFY*100)}% of lines\n"
          "safest choice  = pick the strategy with the lowest EXPECTED cost (Elkan, 2001); no limit on asking\n")
    y_dv = data["dev"][2]
    clar = E2I[CLARIFY_EMOTION]
    rule_rows, rule_preds = [], {}
    for cond in ["text", "text+audio"]:
        taus = []
        for r in runs[cond]:
            tau = tune_threshold(r["proba_dev"], y_dv, clar)
            taus.append(tau)
            r["pred_ask"] = decide(r["proba_test"], "ask", clar, tau)
            r["pred_safe"] = decide(r["proba_test"], "safe", clar)
        for rule, key in [("always guess", "pred"), ("ask if unsure", "pred_ask"), ("safest choice", "pred_safe")]:
            vals = pd.DataFrame([rule_metrics(y_te, r[key], clar) for r in runs[cond]]).mean()
            rule_rows.append({"condition": cond, "rule": rule, **vals.to_dict(),
                              "threshold": np.mean(taus) if key == "pred_ask" else np.nan})
            rule_preds[(cond, rule)] = runs[cond][0][key]
    rules = pd.DataFrame(rule_rows)
    print(rules.round(3).to_string(index=False))
    save(rules, "decision_rules.csv", index=False)

    comps = {
        "text: ask-if-unsure vs always-guess": (("text", "always guess"), ("text", "ask if unsure")),
        "text+audio: ask-if-unsure vs always-guess": (("text+audio", "always guess"), ("text+audio", "ask if unsure")),
        "text+ask vs text+audio+guess (rule vs modality)": (("text+audio", "always guess"), ("text", "ask if unsure")),
        "text: safest vs always-guess": (("text", "always guess"), ("text", "safest choice")),
    }
    rows = []
    for name, (a, b) in comps.items():
        ca, cb = COST[y_te, rule_preds[a]], COST[y_te, rule_preds[b]]
        d_irr = bootstrap_diff((ca >= IRR_THRESHOLD).astype(float), (cb >= IRR_THRESHOLD).astype(float))
        d_cost = bootstrap_diff(ca.astype(float), cb.astype(float))
        rows.append({"comparison (second minus first)": name,
                     "IRR diff (pts)": 100 * d_irr[0], "IRR CI": f"[{100*d_irr[1]:.1f}, {100*d_irr[2]:.1f}]",
                     "IRR significant": "yes" if d_irr[1] > 0 or d_irr[2] < 0 else "no",
                     "cost diff": d_cost[0], "cost CI": f"[{d_cost[1]:.3f}, {d_cost[2]:.3f}]",
                     "cost significant": "yes" if d_cost[1] > 0 or d_cost[2] < 0 else "no"})
    rule_sig = pd.DataFrame(rows)
    print("\nPaired bootstrap (negative = second option makes FEWER inappropriate responses / lower cost):")
    print(rule_sig.round(3).to_string(index=False))
    save(rule_sig, "decision_rules_significance.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 4.2))
    rlabels = ["always guess", "ask if unsure", "safest choice"]
    x, w = np.arange(3), .38
    for k, cond in enumerate(["text", "text+audio"]):
        vals = [rules[(rules.condition == cond) & (rules.rule == rl)]["IRR_%"].values[0] for rl in rlabels]
        bars = ax.bar(x + (k - .5) * w, vals, w, label=cond)
        ax.bar_label(bars, fmt="%.1f", fontsize=8)
    ax.set_xticks(x, rlabels); ax.set_ylabel("IRR % (cost ≥ 2)")
    ax.set_title("Inappropriate responses by decision rule"); ax.legend(); ax.grid(axis="y", alpha=.3)
    plt.tight_layout(); plt.savefig(os.path.join(RESULTS_DIR, "fig_decision_rules.png"), dpi=200); plt.close()

    # ------------------------------------------------ when does audio help
    section("9. WHEN DOES AUDIO HELP? (results by type of line, 'always guess' rule)")
    words = np.array([n_words(u) for u in meta_te["Utterance"]])
    utt = meta_te["Utterance"].astype(str)
    groups = {
        "1-2 words": words <= 2, "3-5 words": (words >= 3) & (words <= 5),
        "6-10 words": (words >= 6) & (words <= 10), "11+ words": words >= 11,
        "has '!'": utt.str.contains("!").values, "has '?'": utt.str.contains(r"\?").values,
        "no ! or ?": ~utt.str.contains(r"[!?]").values,
    }
    rows = []
    for name, mask in groups.items():
        if mask.sum() == 0:
            continue
        ct = np.mean([COST[y_te[mask], r["pred"][mask]] for r in runs["text"]], 0)
        cf = np.mean([COST[y_te[mask], r["pred"][mask]] for r in runs["text+audio"]], 0)
        rows.append({"line type": name, "n": int(mask.sum()),
                     "IRR%_text": 100 * (ct >= IRR_THRESHOLD).mean(), "IRR%_audio": 100 * (cf >= IRR_THRESHOLD).mean(),
                     "IRR_change": 100 * ((cf >= IRR_THRESHOLD).mean() - (ct >= IRR_THRESHOLD).mean()),
                     "severe%_text": 100 * (ct == 3).mean(), "severe%_audio": 100 * (cf == 3).mean(),
                     "note": "small group - interpret carefully" if mask.sum() < 100 else ""})
    when = pd.DataFrame(rows)
    print(when.round(2).to_string(index=False))
    print("(negative IRR_change = audio reduced inappropriate responses for that kind of line)")
    save(when, "when_audio_helps.csv", index=False)

    fig, ax = plt.subplots(figsize=(9, 4.2))
    x = np.arange(len(when))
    ax.bar(x - .2, when["IRR%_text"], .4, label="text"); ax.bar(x + .2, when["IRR%_audio"], .4, label="text+audio")
    ax.set_xticks(x, when["line type"], rotation=20); ax.set_ylabel("IRR % (cost ≥ 2)")
    ax.set_title("When does audio help? Inappropriate responses by type of line")
    ax.legend(); ax.grid(axis="y", alpha=.3)
    plt.tight_layout(); plt.savefig(os.path.join(RESULTS_DIR, "fig_when_audio_helps.png"), dpi=200); plt.close()

    # ------------------------------------------------ with / without very short lines
    section(f"10. DATA CHECK: do results change without very short lines (<= {SHORT_LINE_WORDS} words)?")
    keep = words > SHORT_LINE_WORDS
    rows = []
    for subset, mask in [("all test lines", np.ones(len(y_te), bool)), ("without very short lines", keep)]:
        for cond in ["text", "text+audio"]:
            m = pd.DataFrame([metrics(y_te[mask], r["pred"][mask]) for r in runs[cond]]).mean()
            rows.append({"subset": subset, "n": int(mask.sum()), "condition": cond,
                         "macro_F1": m["macro_F1"], "mean_cost": m["mean_cost"],
                         "IRR_%": m["IRR_%"], "severe_%": m["severe_%"]})
    short = pd.DataFrame(rows)
    print(short.round(3).to_string(index=False))
    save(short, "with_without_short_lines.csv", index=False)

    # ------------------------------------------------ predictions for the demo
    r0t, r0f = runs["text"][0], runs["text+audio"][0]
    pt, pf = r0t["pred"], r0f["pred"]
    preds = pd.DataFrame({
        "speaker": meta_te["Speaker"], "utterance": meta_te["Utterance"],
        "true": [EMOTIONS[i] for i in y_te],
        "pred_text": [EMOTIONS[i] for i in pt], "pred_text_audio": [EMOTIONS[i] for i in pf],
        "cost_text": COST[y_te, pt], "cost_text_audio": COST[y_te, pf],
        "confidence_text": r0t["proba_test"].max(1).round(3),
        "confidence_text_audio": r0f["proba_test"].max(1).round(3),
        "ask_text": [EMOTIONS[i] for i in r0t["pred_ask"]],
        "ask_text_audio": [EMOTIONS[i] for i in r0f["pred_ask"]],
        "cost_ask_text": COST[y_te, r0t["pred_ask"]], "cost_ask_text_audio": COST[y_te, r0f["pred_ask"]]})
    save(preds, "test_predictions.csv", index=False)
    fixed = int(((preds.cost_text >= 2) & (preds.cost_text_audio == 0)).sum())
    broke = int(((preds.cost_text == 0) & (preds.cost_text_audio >= 2)).sum())
    section("DONE")
    print(f"Audio fixed {fixed} inappropriate responses and broke {broke} correct ones.")
    print(f"All tables and figures saved in {RESULTS_DIR}")
    print("Run the demo with:  python demo.py")


if __name__ == "__main__":
    main()
