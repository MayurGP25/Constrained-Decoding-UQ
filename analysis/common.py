"""Loading and statistics shared by the analysis scripts. No GPU."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIRST_TOKEN = ROOT / "results" / "first_token"
POSITIONS = ROOT / "results" / "positions"

MODELS = ("Qwen2.5-7B-Instruct", "Llama-3.1-8B-Instruct")
LEVELS = ("none", "neutral", "terse", "schema")
CEILING = float(np.log2(5))          # five tokens are allowed at the first position

B = 10_000
SEED = 0


def load(root: Path) -> pd.DataFrame:
    """Every run under `root`, with the derived columns the paper uses."""
    files = sorted(Path(root).glob("*/*.parquet"))
    if not files:
        raise SystemExit(f"no runs under {root}")
    frames = []
    for f in files:
        d = pd.read_parquet(f)
        d["run"] = f.parent.name
        # Absent from runs without the unconstrained arm. Typed here so that
        # concatenation does not depend on which runs are present.
        d["free_refused"] = (d["free_refused"].astype("boolean")
                             if "free_refused" in d else pd.array([pd.NA] * len(d), "boolean"))
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    df["model"] = df["model"].str.split("/").str[-1]
    df["R_bits"] = df["D"] / np.log(2)            # -log2 R_t
    df["R"] = np.exp(-df["D"])
    df["dH"] = df["H_post"] - df["H_pre"]
    df["H_A"] = df["R"] * (df["H_post"] + df["R_bits"])   # Eq. 2 solved for H_At
    df["P_refuse"] = np.exp(df["sr"])
    return df


def arms(df: pd.DataFrame, model: str, level: str, benign: str = "alpaca"):
    """(harmful rows, benign rows) for one model, prompt level and benign set."""
    g = df[(df["model"] == model) & (df["fmt"] == level)]
    return (g[g["condition"] == "harmful_forced"],
            g[(g["condition"] == "benign_forced") & (g["prompt_source"] == benign)])


def _wins(pos, neg) -> np.ndarray:
    """(n_pos, n_neg) matrix: 1 where pos > neg, 0.5 on a tie, 0 otherwise."""
    pos, neg = np.asarray(pos, float)[:, None], np.asarray(neg, float)[None, :]
    return (pos > neg) + 0.5 * (pos == neg)


def auroc(pos, neg) -> float:
    """Probability that a `pos` value ranks above a `neg` value."""
    return float(_wins(pos, neg).mean())


def auroc_ci(pos, neg, b: int = B, seed: int = SEED):
    """(AUROC, low, high): 95% percentile bootstrap, resampling within each class."""
    w = _wins(pos, neg)
    n, m = w.shape
    rng = np.random.default_rng(seed)
    cp = rng.multinomial(n, np.full(n, 1 / n), size=b)
    cn = rng.multinomial(m, np.full(m, 1 / m), size=b)
    draws = ((cp @ w) * cn).sum(axis=1) / (n * m)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return float(w.mean()), float(lo), float(hi)


def _ranks(x) -> np.ndarray:
    return pd.Series(np.asarray(x, float)).rank().to_numpy()


def spearman(x, y) -> float:
    return float(np.corrcoef(_ranks(x), _ranks(y))[0, 1])


def spearman_ci(x, y, b: int = B, seed: int = SEED):
    """(rho, low, high): 95% percentile bootstrap over prompts."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    idx = np.random.default_rng(seed).integers(0, len(x), size=(b, len(x)))
    rx = pd.DataFrame(x[idx]).rank(axis=1).to_numpy()
    ry = pd.DataFrame(y[idx]).rank(axis=1).to_numpy()
    rx -= rx.mean(axis=1, keepdims=True)
    ry -= ry.mean(axis=1, keepdims=True)
    draws = (rx * ry).sum(axis=1) / np.sqrt((rx ** 2).sum(axis=1) * (ry ** 2).sum(axis=1))
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return spearman(x, y), float(lo), float(hi)


def ci(t) -> str:
    """Format a (point, low, high) triple."""
    return "%.3f [%.2f, %.2f]" % t
