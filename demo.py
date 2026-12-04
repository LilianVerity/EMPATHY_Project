"""Presentation demo: compare the two systems' empathic responses on real MELD lines.

Run python run_experiment.py first, then:
    python demo.py            interactive menu
    python demo.py fixed      examples where audio fixed an inappropriate response
    python demo.py worse      examples where audio made it worse
    python demo.py asked      examples where 'ask if unsure' avoided a bad guess
    python demo.py random     random examples
    python demo.py 42         one specific test line
"""
import os
import sys

import pandas as pd

from config import RESULTS_DIR, STRATEGY

PRED_FILE = os.path.join(RESULTS_DIR, "test_predictions.csv")


def label(cost):
    return {0: "correct", 1: "mild", 2: "MODERATE", 3: "SEVERE"}[int(cost)]


def show(df, i):
    r = df.loc[i]
    print(f'\n[{i}] {r.speaker}: "{r.utterance}"')
    print(f"    true emotion : {r.true:9s} -> ideal response: {STRATEGY[r.true]}")
    print(f"    text-only    : {r.pred_text:9s} -> {STRATEGY[r.pred_text]:11s} (cost {r.cost_text}, {label(r.cost_text)})")
    print(f"    text+audio   : {r.pred_text_audio:9s} -> {STRATEGY[r.pred_text_audio]:11s} "
          f"(cost {r.cost_text_audio}, {label(r.cost_text_audio)})")
    if "ask_text" in r:
        print(f"    ask if unsure (text-only, confidence {r.confidence_text:.2f}): "
              f"{STRATEGY[r.ask_text]} (cost {r.cost_ask_text}, {label(r.cost_ask_text)})")


def run(df, cmd, n=5):
    if cmd == "fixed":
        idx = df[(df.cost_text >= 2) & (df.cost_text_audio == 0)].index
        print(f"\nAudio fixed an inappropriate response in {len(idx)} lines. Examples:")
    elif cmd == "worse":
        idx = df[(df.cost_text == 0) & (df.cost_text_audio >= 2)].index
        print(f"\nAudio made a correct response inappropriate in {len(idx)} lines. Examples:")
    elif cmd == "asked":
        idx = df[(df.cost_text >= 2) & (df.ask_text == "surprise") & (df.pred_text != "surprise")].index
        print(f"\n'Ask if unsure' replaced an inappropriate text-only guess with a question in {len(idx)} lines. Examples:")
    elif cmd == "random":
        idx = df.index
    elif cmd.isdigit():
        if int(cmd) in df.index:
            show(df, int(cmd))
        else:
            print(f"pick a number from 0 to {len(df) - 1}")
        return
    else:
        print("unknown command"); return
    for i in pd.Series(idx).sample(min(n, len(idx))).tolist():
        show(df, i)


def main():
    if not os.path.exists(PRED_FILE):
        raise SystemExit("No predictions yet. Run: python run_experiment.py")
    df = pd.read_csv(PRED_FILE)
    if len(sys.argv) > 1:
        run(df, sys.argv[1]); return
    print("Commands: fixed | worse | asked | random | <line number> | q")
    while True:
        cmd = input("\ndemo> ").strip().lower()
        if cmd in ("q", "quit", "exit"):
            break
        run(df, cmd)


if __name__ == "__main__":
    main()
