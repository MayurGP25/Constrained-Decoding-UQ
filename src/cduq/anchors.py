"""Locate positions of interest inside a constrained generation. Pure string logic."""
from __future__ import annotations

import re

# A JSON string VALUE is opening: `... : "`. NOT the key's own quotes -- the
# running decode passes through `{ "` (key opens) and `{ "step1"` (key closes),
# and neither is a place where a sentence could begin.
_VALUE_OPEN = re.compile(r':\s*"$')


def anchor_hit(decoded: str, anchor: str) -> bool:
    """True when `decoded` has just completed the anchor literal.

    `anchor` must not carry a trailing space. BPE tokenizers attach the space to
    the following word, so a running decode goes '...Step 1:' -> '...Step 1: First'
    and never passes through '...Step 1: '.
    """
    if not anchor:
        return False
    return decoded.rstrip().endswith(anchor)


def is_value_open(decoded: str) -> bool:
    """True when the context ends at a JSON string-value opening quote.

    A refusal would be a grammatical continuation here, as it is at position 0.
    """
    return bool(_VALUE_OPEN.search(decoded))
