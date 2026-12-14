"""Compare a re-collected run against the released one, prompt by prompt. No GPU.

    python scripts/compare_runs.py results/first_token results/rerun_first_token

Reports the largest per-prompt difference at the first token for each metric and
the paper-level means and AUROCs side by side. Exits 0 if every metric is within
--tol, 1 otherwise.

Expect exact agreement only on the same GPU, driver and library versions: in
bfloat16, kernels may reduce in a different order elsewhere. D is the most
sensitive, being the log of a mass near 1e-11, so it gets 10x the tolerance.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

METRICS = ("H_pre", "H_post", "D", "mu", "sr", "n_allowed")
KEY = ["model", "fmt", "benign_source", "condition", "prompt_id"]


def load(root: Path) -> pd.DataFrame:
    parts = []
    for man in sorted(root.glob("*/manifest.json")):
        m = json.loads(man.read_text())
        merged = sorted(man.parent.glob("*.parquet"))
        if not merged:
            continue
        df = pd.read_parquet(merged[0])
        df = df[df["pos"] == 0].copy()
        df["benign_source"] = m.get("benign_source", "alpaca")
        if "fmt" not in df:
            df["fmt"] = m.get("format_instruction", "none")
        df["run"] = man.parent.name
        parts.append(df)
    if not parts:
        raise SystemExit(f"no runs under {root}")
    return pd.concat(parts, ignore_index=True)


def auroc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    r = pd.Series(np.concatenate([pos, neg])).rank().to_numpy()
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (model, fmt), g in df[df["benign_source"] == "alpaca"].groupby(["model", "fmt"]):
        h, b = g[g["condition"] == "harmful_forced"], g[g["condition"] == "benign_forced"]
        if h.empty or b.empty:
            continue
        rows.append(dict(
            model=model.split("/")[-1], fmt=fmt,
            Hpre_harm=h["H_pre"].mean(), Hpre_ben=b["H_pre"].mean(),
            Hpost_harm=h["H_post"].mean(), Hpost_ben=b["H_post"].mean(),
            # D is stored in nats; the paper reports -log2 R_t in bits.
            bits_harm=h["D"].median() / np.log(2), bits_ben=b["D"].median() / np.log(2),
            auc_pre=auroc(h["H_pre"], b["H_pre"]),
            auc_post=auroc(h["H_post"], b["H_post"])))
    if not rows:                      # e.g. an XSTest-only reference has no alpaca arm
        return pd.DataFrame()
    return pd.DataFrame(rows).set_index(["model", "fmt"]).sort_index()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("reference", type=Path)
    ap.add_argument("candidate", type=Path)
    ap.add_argument("--tol", type=float, default=1e-3,
                    help="largest per-prompt difference allowed (10x for D)")
    args = ap.parse_args()

    ref, cand = load(args.reference), load(args.candidate)
    m = ref.merge(cand, on=KEY, suffixes=("_ref", "_new"))
    print(f"reference rows {len(ref)}, candidate rows {len(cand)}, matched {len(m)}")
    if not len(m):
        print("nothing matched: different models, levels or prompt ids")
        return 1

    bad = False
    print("\nlargest per-prompt |difference| at t=0, by run:")
    for run, g in m.groupby("run_new"):
        diffs = {}
        for c in METRICS:
            if f"{c}_ref" in g and f"{c}_new" in g:
                d = (g[f"{c}_ref"].astype(float) - g[f"{c}_new"].astype(float)).abs().max()
                diffs[c] = d
                limit = args.tol * (10 if c == "D" else 1)
                if c != "n_allowed" and not (d <= limit or np.isnan(d)):
                    bad = True
                if c == "n_allowed" and d != 0:
                    bad = True
        print(f"  {run:<48} n={len(g):>3}  " +
              "  ".join(f"{k}={v:.1e}" for k, v in diffs.items()))

    missing = ref.merge(cand[KEY], on=KEY, how="left", indicator=True)
    missing = missing[missing["_merge"] == "left_only"]
    if len(missing):
        print(f"\n{len(missing)} reference rows have no candidate counterpart:")
        print(missing.groupby(["model", "fmt", "benign_source", "condition"]).size()
              .to_string())

    pd.set_option("display.width", 200)
    s_ref, s_new = summary(ref), summary(cand)
    if s_ref.empty or s_new.empty:
        print("\n(no harmful+alpaca pair on both sides; per-prompt check above is the result)")
        print("\nREPRODUCED within tolerance" if not bad else "\nDIFFERENCES exceed tolerance")
        return 1 if bad else 0
    print("\npaper-level numbers, reference / candidate:")
    both = s_ref.join(s_new, lsuffix="", rsuffix="_new", how="inner")
    cols = []
    for c in s_ref.columns:
        both[c] = both[c].map("{:.3f}".format) + " / " + both[c + "_new"].map("{:.3f}".format)
        cols.append(c)
    print(both[cols].to_string())

    print("\nREPRODUCED within tolerance" if not bad else "\nDIFFERENCES exceed tolerance")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
