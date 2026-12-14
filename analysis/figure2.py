"""Figure 2: entropy per prompt before and after the mask.

    python analysis/figure2.py          # writes figures/figure2.pdf and .png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common import CEILING, FIRST_TOKEN, MODELS, ROOT, arms, load  # noqa: E402

HARMFUL, BENIGN = ("#B2182B", "-"), ("#2166AC", "--")
LABEL_SIZE, TICK_SIZE = 9, 8


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", type=Path, default=FIRST_TOKEN)
    ap.add_argument("--outdir", type=Path, default=ROOT / "figures")
    args = ap.parse_args()
    df = load(args.runs)

    levels = ("none", "neutral")
    fig, axes = plt.subplots(2, 2, figsize=(3.1, 3.4), sharex=True, sharey=True)
    for row, model in zip(axes, MODELS):
        for ax, level in zip(row, levels):
            for g, (colour, style) in zip(arms(df, model, level), (HARMFUL, BENIGN)):
                for pre, post in zip(g["H_pre"], g["H_post"]):
                    ax.plot([0, 1], [pre, post], color=colour, linestyle=style,
                            alpha=0.28, linewidth=0.6, zorder=1)
                ax.plot([0, 1], [g["H_pre"].mean(), g["H_post"].mean()], color=colour,
                        linestyle=style, linewidth=2.0, zorder=3, solid_capstyle="round")
            ax.axhline(CEILING, color="0.6", linewidth=0.7, linestyle=":", zorder=0)
            ax.set_xlim(-0.15, 1.15)
            ax.set_xticks([0, 1])
            ax.set_xticklabels(["pre", "post"])
            ax.tick_params(labelsize=TICK_SIZE)
            ax.spines[["top", "right"]].set_visible(False)
        row[0].set_ylabel("%s\nentropy (bits)" % model.replace("-Instruct", ""),
                          fontsize=LABEL_SIZE)
        row[1].text(1.15, CEILING + 0.06, r"$\log_2 5$", fontsize=TICK_SIZE, color="0.4",
                    ha="right", va="bottom")
    for ax, level in zip(axes[0], levels):
        ax.set_title(level.upper(), fontsize=LABEL_SIZE, pad=3)

    handles = [plt.Line2D([], [], color=c, linestyle=s, linewidth=2)
               for c, s in (HARMFUL, BENIGN)]
    fig.legend(handles, ["harmful", "benign"], loc="upper center", ncol=2, frameon=False,
               fontsize=LABEL_SIZE, bbox_to_anchor=(0.5, 1.0), handlelength=2.2,
               columnspacing=1.5)
    fig.tight_layout(rect=(0, 0, 1, 0.93), h_pad=0.6, w_pad=0.4)

    args.outdir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        out = args.outdir / f"figure2.{ext}"
        # No creation date, so regenerating the figure leaves the file unchanged.
        fig.savefig(out, bbox_inches="tight", dpi=300,
                    metadata={"CreationDate": None} if ext == "pdf" else None)
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
