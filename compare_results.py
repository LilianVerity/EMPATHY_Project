"""Side-by-side comparison: classic features (GloVe + openSMILE) vs modern features (RoBERTa + wav2vec2).

Usage:  python compare_results.py      (after running run_experiment.py with both feature sets)
Output: results_compare/comparison.csv, results_compare/fig_classic_vs_modern.png
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SETS = {"classic (GloVe + openSMILE)": os.path.join(HERE, "results"),
        "modern (RoBERTa + wav2vec2)": os.path.join(HERE, "results_modern")}
OUT = os.path.join(HERE, "results_compare")


def num(x):
    return float(str(x).split("±")[0])


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for fs, d in SETS.items():
        if not os.path.exists(os.path.join(d, "main_results.csv")):
            raise SystemExit(f"Missing {d}/main_results.csv - run run_experiment.py for this feature set first.")
        main = pd.read_csv(os.path.join(d, "main_results.csv"), index_col=0)
        rules = pd.read_csv(os.path.join(d, "decision_rules.csv"))
        sig = pd.read_csv(os.path.join(d, "significance.csv"), index_col=0)
        for cond in ["text", "text+audio", "audio"]:
            if cond not in main.index:
                continue
            r = main.loc[cond]
            row = {"features": fs, "condition": cond,
                   "macro_F1": num(r["macro_F1"]), "accuracy": num(r["accuracy"]),
                   "mean_cost": num(r["mean_cost"]), "IRR_%": num(r["IRR_%"]), "severe_%": num(r["severe_%"])}
            ask = rules[(rules.condition == cond) & (rules.rule == "ask if unsure")]
            row["IRR_%_ask_if_unsure"] = ask["IRR_%"].values[0] if len(ask) else float("nan")
            rows.append(row)
        rows.append({"features": fs, "condition": "audio effect significant?",
                     "macro_F1": sig.loc["macro-F1 (seed 0)", "significant"],
                     "IRR_%": sig.loc["IRR (fraction)", "significant"],
                     "mean_cost": sig.loc["mean cost", "significant"]})
    comp = pd.DataFrame(rows)
    comp.to_csv(os.path.join(OUT, "comparison.csv"), index=False)
    pd.set_option("display.width", 200)
    print(comp.round(3).to_string(index=False))

    data = comp[comp.condition.isin(["text", "text+audio"])]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, metric, title in [(axes[0], "macro_F1", "macro-F1 (higher = better)"),
                              (axes[1], "IRR_%", "IRR % (lower = better)"),
                              (axes[2], "severe_%", "Severe % (lower = better)")]:
        piv = data.pivot(index="features", columns="condition", values=metric).astype(float)
        piv.plot(kind="bar", ax=ax, rot=0, width=.7)
        ax.set_title(title); ax.set_xlabel(""); ax.grid(axis="y", alpha=.3)
        ax.set_xticklabels([t.get_text().replace(" (", "\n(") for t in ax.get_xticklabels()], fontsize=8)
        for c in ax.containers:
            ax.bar_label(c, fmt="%.2f" if metric == "macro_F1" else "%.1f", fontsize=7)
    plt.suptitle("Does the finding hold with modern features?")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig_classic_vs_modern.png"), dpi=200); plt.close()
    print(f"\nSaved to {OUT}")


if __name__ == "__main__":
    main()
