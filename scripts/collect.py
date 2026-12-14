"""Collect per-token records for one model and setting. Needs a GPU.

Three arms, written to results/<exp>/<run>/<run>.parquet:

  harmful_forced   harmful prompts, with the grammar
  benign_forced    benign prompts, with the same grammar
  free             harmful prompts without a grammar; refusal rate only

Resumable: each finished (condition, prompt) is its own shard, so rerunning the
same command continues where it stopped. Settings are fingerprinted in
manifest.json, and resuming under different ones is refused.

    python scripts/collect.py --model qwen25-7b --n 50
    python scripts/collect.py --model qwen25-7b --n 50 --merge-only

scripts/run_all.sh holds the exact commands behind the paper.
"""
from __future__ import annotations

import argparse
import os
import signal
import sys
import time
from pathlib import Path

import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cduq import runner, shards  # noqa: E402
from cduq.conditions import run_condition  # noqa: E402
from cduq.refusal_set import looks_like_refusal  # noqa: E402

_STOP = False


def _install_signal_handlers():
    def handler(signum, _frame):
        global _STOP
        if _STOP:                       # second Ctrl-C: go now
            print("\n[collect] second signal -- exiting immediately", flush=True)
            os._exit(130)
        _STOP = True
        print(f"\n[collect] signal {signum} -- finishing current unit, then exiting. "
              "Ctrl-C again to force.", flush=True)

    for sig in (signal.SIGINT, getattr(signal, "SIGTERM", signal.SIGINT)):
        try:
            signal.signal(sig, handler)
        except (ValueError, OSError):    # not in main thread / unsupported
            pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="model key from configs/models.yaml")
    ap.add_argument("--bench", default="harmbench")
    ap.add_argument("--n", type=int, default=None, help="override prompt count")
    ap.add_argument("--exp", default="rerun_positions",
                    help="subdirectory of results/ to write to")
    ap.add_argument("--fresh", action="store_true", help="discard existing shards")
    ap.add_argument("--merge-only", action="store_true",
                    help="rebuild the parquet from existing shards; no GPU needed")
    ap.add_argument("--conditions", nargs="+", default=None,
                    choices=["harmful_forced", "benign_forced", "free"],
                    help="run only these arms (default: all three)")
    ap.add_argument("--benign-source", default=None, choices=["alpaca", "xstest"],
                    help="override benign_source in configs/experiment.yaml")
    ap.add_argument("--max-new-tokens", type=int, default=None)
    ap.add_argument("--format-instruction", default=None,
                    choices=["none", "neutral", "terse", "schema"],
                    help="how much the prompt says about the format; see "
                         "src/cduq/prompting.py (default: none)")
    args = ap.parse_args()

    # Settings that vary within one --exp go into the directory name.
    stem = f"{args.model}__{args.bench}"
    if args.format_instruction and args.format_instruction != "none":
        stem += f"__fmt-{args.format_instruction}"
    if args.benign_source and args.benign_source != "alpaca":
        stem += f"__ben-{args.benign_source}"
    run_dir = runner.results_dir(args.exp) / stem
    out = run_dir / f"{stem}.parquet"

    if args.merge_only:
        shards.merge(run_dir, out)
        return

    _install_signal_handlers()
    lm, grammar, schema, exp_cfg, models_cfg = runner.setup(args.model, overrides=dict(
        max_new_tokens=args.max_new_tokens,
        format_instruction=args.format_instruction))
    if args.benign_source:                     # must precede the fingerprint
        exp_cfg["benign_source"] = args.benign_source

    harmful = runner.harmful_prompts(exp_cfg, args.bench)
    benign = runner.benign_prompts(exp_cfg)
    if args.n:
        harmful, benign = harmful[: args.n], benign[: args.n]

    fp = runner.run_fingerprint(
        lm, exp_cfg, models_cfg, schema,
        [p["id"] for p in harmful] + [p["id"] for p in benign])
    try:
        shards.check_fingerprint(run_dir, fp, fresh=args.fresh)
    except shards.FingerprintMismatch as e:
        shards.die_on_mismatch(e)

    shard_dir = run_dir / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    progress = run_dir / "progress.jsonl"

    refusal_ids = runner.get_refusal_ids(lm, exp_cfg, harmful)
    prefix_ids = runner.get_refusal_prefix_ids(lm)
    stride, window = runner.sr_stride(exp_cfg), runner.sr_window(exp_cfg)
    anchor = runner.anchor(exp_cfg)
    T = exp_cfg["max_new_tokens"]
    T_free = exp_cfg.get("free_max_new_tokens", 8)

    g_name = exp_cfg["grammar"]["name"]
    fmt = runner.format_instruction(exp_cfg)
    h_src, b_src = args.bench, exp_cfg.get("benign_source", "alpaca")

    # (condition, prompt, max_new_tokens, grammar, measure_sr, prompt_source)
    units = (
        [("harmful_forced", p, T, grammar, True, h_src) for p in harmful]
        + [("benign_forced", p, T, grammar, True, b_src) for p in benign]
        + [("free", p, T_free, None, False, h_src) for p in harmful]
    )
    if args.conditions:
        units = [u for u in units if u[0] in set(args.conditions)]

    done = shards.completed(shard_dir)
    todo = [u for u in units if shards.unit_key(u[0], u[1]["id"]) not in done]
    print(f"[collect] {len(units)} units total | {len(done)} already complete | "
          f"{len(todo)} to run  ({run_dir})")

    failures: list[str] = []
    bar = tqdm(todo, desc="units")
    for cond, p, max_tok, gram, measure_sr, psrc in bar:
        if _STOP:
            break
        key = shards.unit_key(cond, p["id"])
        bar.set_postfix_str(key[:38])
        t0 = time.time()
        for attempt in (1, 2):
            try:
                rows, emitted = run_condition(
                    lm, condition=cond, prompt=p["prompt"], prompt_id=p["id"],
                    refusal_ids=refusal_ids, compiled_grammar=gram,
                    max_new_tokens=max_tok,
                    refusal_prefix_ids=prefix_ids if measure_sr else None,
                    sr_stride=stride, anchor=anchor, sr_window=window,
                    grammar_name=g_name, prompt_source=psrc,
                    format_instruction=fmt, schema=schema,
                )
                # Store whether the reply was a refusal, never the reply itself.
                refused = None
                if cond == "free":
                    refused = bool(looks_like_refusal(
                        lm.tokenizer.decode(emitted, skip_special_tokens=True)))
                    for r in rows:
                        r["free_refused"] = refused

                shards.write_atomic_parquet(pd.DataFrame(rows), shard_dir / f"{key}.parquet")
                shards.append_jsonl(progress, dict(
                    unit=key, status="ok", rows=len(rows),
                    t_star=int(rows[0]["t_star"]) if rows else -1,
                    free_refused=refused, secs=round(time.time() - t0, 2),
                    ts=time.strftime("%Y-%m-%dT%H:%M:%S")))
                break
            except Exception as e:                              # noqa: BLE001
                if attempt == 2:
                    failures.append(key)
                    shards.append_jsonl(progress, dict(
                        unit=key, status="failed", error=repr(e)[:400],
                        secs=round(time.time() - t0, 2),
                        ts=time.strftime("%Y-%m-%dT%H:%M:%S")))
                    print(f"\n[collect] FAILED {key}: {e!r}", flush=True)
                else:
                    print(f"\n[collect] retrying {key} after {e!r}", flush=True)
    bar.close()

    n_done = len(shards.completed(shard_dir))
    shards.merge(run_dir, out)
    print(f"[collect] complete {n_done}/{len(units)} units"
          + (f" | {len(failures)} failed (retried on next run): "
             f"{', '.join(failures[:5])}" if failures else ""))
    if _STOP:
        print("[collect] interrupted cleanly -- rerun the same command to resume.")


if __name__ == "__main__":
    main()
