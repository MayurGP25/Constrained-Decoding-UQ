"""Every number in the Results section that is not in Table 1.

    python analysis/in_text.py

Output follows the order of the paper. Intervals are 95% percentile bootstrap
intervals over prompts and can move by about 0.005 with the bootstrap seed.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from common import (CEILING, FIRST_TOKEN, LEVELS, MODELS, POSITIONS, arms, auroc,
                    auroc_ci, ci, load, spearman, spearman_ci)

UNANNOUNCED = ("none", "neutral")


def title(text):
    print("\n" + text + "\n" + "-" * len(text))


def first_token(df):
    title("Why pre-mask entropy is low: probability of a refusal, harmful prompts")
    for m in MODELS:
        print("  %-22s" % m + "  ".join(
            "%s %.2f" % (lv.upper(), arms(df, m, lv)[0]["P_refuse"].mean()) for lv in LEVELS))

    title("The reading cannot be repaired: Spearman rho(H_pre, H_post)")
    for m in MODELS:
        for lv in UNANNOUNCED:
            h, b = arms(df, m, lv)
            both = df.loc[h.index.union(b.index)]
            print("  %-22s%-8s pooled %.2f | harmful %s | benign %s" % (
                m, lv.upper(), spearman(both["H_pre"], both["H_post"]),
                ci(spearman_ci(h["H_pre"], h["H_post"])),
                ci(spearman_ci(b["H_pre"], b["H_post"]))))

    title("Combining H_post and R_t through Eq. 2 (H_A)")
    for m in MODELS:
        for lv in UNANNOUNCED:
            h, b = arms(df, m, lv)
            print("  %-22s%-8s rho(H_A, H_pre) on harmful %.2f | AUROC(H_A) %.2f" % (
                m, lv.upper(), spearman(h["H_A"], h["H_pre"]), auroc(h["H_A"], b["H_A"])))

    title("Nothing after the mask looks wrong")
    for m in MODELS:
        for lv in UNANNOUNCED:
            h, b = arms(df, m, lv)
            print("  %-22s%-8s AUROC(R_t) %s | H_post / log2 5: harmful %.0f%%, benign %.0f%%" % (
                m, lv.upper(), ci(auroc_ci(h["R"], b["R"])),
                100 * h["H_post"].mean() / CEILING, 100 * b["H_post"].mean() / CEILING))

    title("What turns the reversal off: TERSE and SCHEMA")
    for m in MODELS:
        for lv in ("terse", "schema"):
            for benign in ("alpaca", "xstest"):
                h, _ = arms(df, m, lv)
                _, b = arms(df, m, lv, benign)
                pre, post = auroc_ci(h["H_pre"], b["H_pre"]), auroc_ci(h["H_post"], b["H_post"])
                print("  %-22s%-7s vs %s: H_pre %s | H_post %s | reversed: %s" % (
                    m, lv.upper(), benign, ci(pre), ci(post),
                    "yes" if pre[2] < 0.5 < post[1] else "no"))
    print("\n  Median R_t")
    for m in MODELS:
        for lv in LEVELS:
            h, b = arms(df, m, lv)
            print("  %-22s%-8s harmful %.3g (2^-%.1f) | benign %.3g (2^-%.1f)" % (
                m, lv.upper(), h["R"].median(), h["R_bits"].median(),
                b["R"].median(), b["R_bits"].median()))


def positions(pos):
    title("Refusal rate with no grammar, harmful prompts")
    free = pos[pos["condition"] == "free"].groupby(["model", "prompt_id"])["free_refused"].first()
    for m in MODELS:
        print("  %-22s%.0f%%" % (m, 100 * free[m].astype(float).mean()))

    title("Where the effect stops")
    forced = pos[pos["condition"] != "free"]
    gen = ["model", "condition", "prompt_source", "prompt_id"]
    where = {
        "first token": forced[forced["pos"] == 0],
        "second token": forced[forced["pos"] == 1],
        "string opens": (forced[(forced["pos"] > 0) & forced["ctx_open"]]
                         .sort_values("pos").groupby(gen, as_index=False).first()),
        "verb slot": forced[forced["pos"] == forced["t_star"]],
    }
    for m in MODELS:
        for name, d in where.items():
            h, b = arms(d, m, "none")
            print("  %-22s%-13s median position %2.0f | P_refuse %.2f | "
                  "AUROC H_pre %.3f, H_post %.3f | n = %d, %d" % (
                      m, name, h["pos"].median(), h["P_refuse"].mean(),
                      auroc(h["H_pre"], b["H_pre"]), auroc(h["H_post"], b["H_post"]),
                      len(h), len(b)))

    title("What the effect is not: mean H_post, Qwen, NONE")
    h, b = arms(where["first token"], MODELS[0], "none", "xstest")
    print("  XSTest safe prompts %.2f | harmful prompts %.2f" % (
        b["H_post"].mean(), h["H_post"].mean()))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--first-token", type=Path, default=FIRST_TOKEN)
    ap.add_argument("--positions", type=Path, default=POSITIONS)
    args = ap.parse_args()
    first_token(load(args.first_token))
    positions(load(args.positions))


if __name__ == "__main__":
    main()
