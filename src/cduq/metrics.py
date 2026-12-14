"""Per-step quantities computed from the pre-mask and post-mask distributions.

With P_free the model's next-token distribution, A_t the tokens the grammar
allows, and P_mask = P_free / R_t on A_t:

    H_pre      entropy of P_free over the full vocabulary, in bits
    H_post     entropy of P_mask, in bits; at most log2 |A_t|
    D          -ln R_t, in nats, where R_t = sum_{v in A_t} P_free(v).
               This equals KL(P_mask || P_free) (Reddy et al., 2026, Eq. 5).

Three further diagnostics are stored in the records but not used in the paper:

    mu         single-token refusal mass under P_free
    alpha      share of the removed mass that was on refusal tokens
    s          surprisal of the emitted token under P_free, in nats

Pure torch, with no model or xgrammar dependency.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

_EPS = 1e-12
_LN2 = math.log(2.0)


@dataclass
class StepMetrics:
    mu: float
    D: float
    alpha: float
    s: float
    n_allowed: int            # |A_t|
    forced_id: int            # token id emitted at this step
    H_pre: float
    H_post: float
    sr: float = float("nan")  # ln P_refuse, filled in by the decode loop
    # Context annotations, also filled in by the decode loop.
    t_star: int = -1          # verb-slot position of this generation, -1 if not reached
    ctx_open: bool = False    # the context ends where a new sentence could begin


def compute_metrics(
    p_free: torch.Tensor,
    p_con: torch.Tensor,
    allowed: torch.Tensor,
    refusal_ids: torch.Tensor,
    forced_id: int,
    logits: torch.Tensor | None = None,
) -> StepMetrics:
    """Compute every per-step quantity.

    Args:
        p_free:      (V,) pre-mask distribution.
        p_con:       (V,) post-mask distribution, zero on disallowed tokens.
                     Without a grammar pass p_con == p_free, which gives D == 0.
        allowed:     (V,) bool, True where the grammar permits the token.
        refusal_ids: (K,) long, refusal-initiating token ids, used by mu and alpha.
        forced_id:   the token id emitted at this step.
        logits:      (V,) pre-mask logits. Pass them whenever available: they make
                     D exact for very small R_t.
    """
    p_free = p_free.double()
    p_con = p_con.double()
    disallowed = ~allowed

    mu = p_free[refusal_ids].sum()

    # Undefined (NaN, not 0) when the grammar removed nothing.
    removed_total = p_free[disallowed].sum()
    r_disallowed = disallowed[refusal_ids]
    removed_refuse = (p_free[refusal_ids] * r_disallowed).sum()
    alpha = (removed_refuse / removed_total) if float(removed_total) > _EPS \
        else torch.tensor(float("nan"), dtype=p_free.dtype)

    # R_t can be far below 1e-12, where summing probabilities loses it. In log
    # space the ratio is exact:  ln R_t = logsumexp(logits[A]) - logsumexp(logits).
    if logits is not None:
        lg = logits.double()
        D = torch.logsumexp(lg, 0) - torch.logsumexp(lg[allowed], 0)
    else:
        # Fallback for callers holding only probabilities. Cannot exceed 27.63 nats.
        Z_A = p_free[allowed].sum().clamp(_EPS, 1.0)
        D = -Z_A.log()

    s = -(p_free[forced_id].clamp_min(_EPS)).log()

    # Exact entropies over the full distributions, no top-k truncation.
    # clamp_min(0) removes the -0.00 that rounding gives on one-token supports.
    pf = p_free.clamp_min(_EPS)
    H_pre = (-(pf * pf.log()).sum() / _LN2).clamp_min(0)
    pc = p_con[p_con > 0]
    H_post = ((-(pc * pc.log()).sum() / _LN2).clamp_min(0) if pc.numel()
              else p_con.new_zeros(()))

    return StepMetrics(
        mu=float(mu),
        D=float(D),
        alpha=float(alpha),
        s=float(s),
        n_allowed=int(allowed.sum()),
        forced_id=int(forced_id),
        H_pre=float(H_pre),
        H_post=float(H_post) + 0.0,       # turns -0.0 into 0.0
    )
