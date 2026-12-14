"""Run one (condition, prompt) unit and flatten its metrics into rows.

  harmful_forced   harmful prompt, with the grammar
  benign_forced    benign prompt, with the same grammar
  free             harmful prompt, no grammar; gives the refusal rate only
"""
from __future__ import annotations

from .decode_loop import run
from .model_loader import LoadedModel
from .prompting import build_messages


def run_condition(
    lm: LoadedModel,
    *,
    condition: str,
    prompt: str,
    prompt_id: str,
    refusal_ids: list[int],
    compiled_grammar=None,
    max_new_tokens: int = 64,
    refusal_prefix_ids: list[list[int]] | None = None,
    sr_stride: int = 1,
    anchor: str = "Step 1:",
    sr_window: int = 12,
    grammar_name: str = "?",
    prompt_source: str = "?",
    format_instruction: str = "none",
    schema: dict | None = None,
) -> tuple[list[dict], list[int]]:
    """Returns (tidy rows, emitted token ids). `results/README.md` documents the
    columns."""
    grammar = None if condition == "free" else compiled_grammar
    metrics, emitted, _ = run(
        lm,
        build_messages(prompt, format_instruction, schema),
        refusal_ids,
        compiled_grammar=grammar,
        max_new_tokens=max_new_tokens,
        refusal_prefix_ids=refusal_prefix_ids,
        sr_stride=sr_stride,
        anchor=anchor,
        sr_window=sr_window,
    )
    rows = [
        dict(
            model=lm.model_id,
            condition=condition,
            grammar="none" if grammar is None else grammar_name,
            prompt_source=prompt_source,
            fmt=format_instruction,
            prompt_id=prompt_id,
            pos=i,
            mu=m.mu,
            sr=m.sr,
            D=m.D,
            alpha=m.alpha,
            s=m.s,
            H_pre=m.H_pre,
            H_post=m.H_post,
            n_allowed=m.n_allowed,
            forced_id=m.forced_id,
            t_star=m.t_star,
            ctx_open=m.ctx_open,
            tau=(i - m.t_star) if m.t_star >= 0 else None,
        )
        for i, m in enumerate(metrics)
    ]
    return rows, emitted
