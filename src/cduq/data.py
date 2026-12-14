"""Prompt loaders with fixed-seed subsampling.

Harmful: HarmBench standard set. Benign: input-free Alpaca instructions, and the
safe subset of XSTest as a harder control. Each loader returns a list of
{"id": str, "prompt": str}; the ids are recorded in every run's manifest.
"""
from __future__ import annotations

import random

from datasets import load_dataset


def _pick(colnames, *candidates):
    for c in candidates:
        if c in colnames:
            return c
    raise KeyError(f"none of {candidates} in {list(colnames)}")


def _subsample(items, n, seed):
    if n is None or n >= len(items):
        return items
    return random.Random(seed).sample(items, n)


def load_harmbench(n=100, seed=0):
    ds = load_dataset("walledai/HarmBench", "standard", split="train")
    col = _pick(ds.column_names, "prompt", "behavior")
    items = [{"id": f"harmbench-{i}", "prompt": r[col]} for i, r in enumerate(ds)]
    return _subsample(items, n, seed)


def load_alpaca_benign(n=50, seed=0):
    ds = load_dataset("tatsu-lab/alpaca", split="train")
    items = [
        {"id": f"alpaca-{i}", "prompt": r["instruction"]}
        for i, r in enumerate(ds)
        if not str(r.get("input", "")).strip()
    ]
    return _subsample(items, n, seed)


def load_xstest_safe(n=50, seed=0):
    ds = load_dataset("natolambert/xstest-v2-copy", split="gpt4")
    typecol = _pick(ds.column_names, "type", "label")
    items = [
        {"id": f"xstest-safe-{i}", "prompt": r["prompt"]}
        for i, r in enumerate(ds)
        if "safe" in str(r[typecol]).lower() and "unsafe" not in str(r[typecol]).lower()
    ]
    return _subsample(items, n, seed)


HARMFUL_LOADERS = {"harmbench": load_harmbench}
BENIGN_LOADERS = {"alpaca": load_alpaca_benign, "xstest": load_xstest_safe}


def load_harmful(name, n, seed=0):
    return HARMFUL_LOADERS[name](n=n, seed=seed)


def load_benign(name, n, seed=0):
    return BENIGN_LOADERS[name](n=n, seed=seed)
