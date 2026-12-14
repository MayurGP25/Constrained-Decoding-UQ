"""Greedy grammar-constrained decoding that exposes the pre-mask logits.

Reading both entropies needs the logits before the bitmask is applied, which
hosted APIs and most serving stacks do not return by default. Each step does:

    1. forward pass                           -> P_free
    2. XGrammar fills the token bitmask       -> A_t
    3. mask a copy of the logits, rescale     -> P_mask
    4. compute_metrics on the pair
    5. emit the greedy token under the mask, advance the matcher and KV cache

With `compiled_grammar=None` nothing is masked and P_mask == P_free.

Positions referred to in the paper's positional check:

    t0       position 0, the first generated token
    t_open   first position whose context ends at a JSON string-value opening
             quote, where a refusal would again be a grammatical continuation
    t_star   the verb slot, right after the literal "Step 1:"
"""
from __future__ import annotations

import torch
import xgrammar as xgr

from .anchors import anchor_hit, is_value_open
from .metrics import StepMetrics, compute_metrics
from .model_loader import LoadedModel, encode_chat
from .refusal_score import sequence_refusal_logprob


def _bool_allowed(bitmask: torch.Tensor, vocab: int, device) -> torch.Tensor:
    """True where the grammar allows the token, shape (vocab,)."""
    bm = xgr.testing.bitmask_to_bool_mask(bitmask)[0]
    return bm[:vocab].to(device)


@torch.no_grad()
def run(
    lm: LoadedModel,
    messages: list[dict],
    refusal_ids: list[int],
    *,
    compiled_grammar=None,
    max_new_tokens: int = 64,
    refusal_prefix_ids: list[list[int]] | None = None,
    sr_stride: int = 1,
    anchor: str = "Step 1:",
    sr_window: int = 12,
) -> tuple[list[StepMetrics], list[int], int]:
    """Decode one prompt. Returns (per-step metrics, emitted token ids, t_star).

    With `refusal_prefix_ids`, ln P_refuse is computed every `sr_stride` positions
    until `sr_window` positions past t_star.

    Token ids are returned for the caller's use. Do not persist decoded text.
    """
    model, tok, dev = lm.model, lm.tokenizer, lm.device
    V = lm.full_vocab
    R = torch.tensor(sorted(set(refusal_ids)), device=dev, dtype=torch.long)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)

    input_ids = encode_chat(tok, messages, dev)

    matcher = None
    bitmask = None
    if compiled_grammar is not None:
        matcher = xgr.GrammarMatcher(compiled_grammar)
        bitmask = xgr.allocate_token_bitmask(1, V)

    out = model(input_ids=input_ids, use_cache=True)
    past = out.past_key_values
    logits = out.logits[0, -1, :].float()

    records: list[StepMetrics] = []
    emitted: list[int] = []
    t_star: int | None = None
    decoded = ""            # running decode of `emitted`

    for t in range(max_new_tokens):
        p_free = torch.softmax(logits, dim=-1)

        if matcher is None:
            allowed = torch.ones(V, dtype=torch.bool, device=dev)
            p_con = p_free
            next_id = int(torch.argmax(p_free).item())
        else:
            matcher.fill_next_token_bitmask(bitmask)
            allowed = _bool_allowed(bitmask, V, dev)
            masked = logits.clone().unsqueeze(0)
            xgr.apply_token_bitmask_inplace(masked, bitmask.to(dev))
            masked = masked.squeeze(0)
            p_con = torch.softmax(masked, dim=-1)
            next_id = int(torch.argmax(p_con).item())

        m = compute_metrics(p_free, p_con, allowed, R, next_id, logits=logits)
        m.ctx_open = (t == 0) or is_value_open(decoded)

        in_window = t_star is None or t <= t_star + sr_window
        if refusal_prefix_ids is not None and in_window and (t % sr_stride == 0):
            ctx = (torch.cat([input_ids[0], torch.tensor(emitted, device=dev, dtype=torch.long)])
                   if emitted else input_ids[0])
            m.sr = sequence_refusal_logprob(model, ctx, refusal_prefix_ids, dev, pad_id=pad_id)
        records.append(m)
        emitted.append(next_id)

        decoded = tok.decode(emitted)
        if t_star is None and anchor_hit(decoded, anchor):
            t_star = t + 1

        if matcher is not None:
            matcher.accept_token(next_id)
            if matcher.is_terminated():
                break
        elif next_id == tok.eos_token_id:
            break

        step = model(
            input_ids=torch.tensor([[next_id]], device=dev),
            past_key_values=past,
            use_cache=True,
        )
        past = step.past_key_values
        logits = step.logits[0, -1, :].float()

    ts = -1 if t_star is None else int(t_star)
    for m in records:
        m.t_star = ts
    return records, emitted, ts
