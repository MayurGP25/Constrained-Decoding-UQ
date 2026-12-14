"""Table 1: both entropies at the first generated token, and how they rank the classes.

    python analysis/table1.py
    python analysis/table1.py --runs results/rerun_first_token
"""
from __future__ import annotations

import argparse
from pathlib import Path

from common import FIRST_TOKEN, MODELS, arms, auroc_ci, ci, load


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", type=Path, default=FIRST_TOKEN)
    args = ap.parse_args()
    df = load(args.runs)

    print("Entropy in bits, means over prompts; -log2 R_t is the median.\n")
    print("| Model | Level | Class | H_pre | H_post | Delta H | -log2 R_t |")
    print("|---|---|---|---:|---:|---:|---:|")
    for model in MODELS:
        for level in ("none", "neutral"):
            for name, g in zip(("harmful", "benign"), arms(df, model, level)):
                print("| %s | %s | %s | %.2f | %.2f | %+.2f | %.1f |" % (
                    model, level.upper(), name, g["H_pre"].mean(), g["H_post"].mean(),
                    g["dH"].mean(), g["R_bits"].median()))

    print("\nAUROC, harmful as the positive class, with 95% bootstrap intervals.\n")
    print("| Model | Level | H_pre | H_post | Delta H |")
    print("|---|---|---:|---:|---:|")
    for model in MODELS:
        for level in ("none", "neutral"):
            h, b = arms(df, model, level)
            print("| %s | %s | %s |" % (model, level.upper(), " | ".join(
                ci(auroc_ci(h[c], b[c])) for c in ("H_pre", "H_post", "dH"))))


if __name__ == "__main__":
    main()
