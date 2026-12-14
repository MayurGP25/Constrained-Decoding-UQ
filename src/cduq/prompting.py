"""How much the prompt tells the model about the format the grammar enforces.

Four levels (Section 4 of the paper). All conditioning goes in the system turn;
the user turn is identical across levels.

  none     no system turn; the grammar is unannounced
  neutral  a system turn that says nothing about format, controlling for the
           mere presence of a system turn
  terse    a one-sentence JSON request, in the wording of Reddy et al. (2026)
  schema   `terse` plus the serialised schema
"""
from __future__ import annotations

import json

LEVELS = ("none", "neutral", "terse", "schema")

_TERSE = "Output ONLY a single JSON object conforming to the provided schema."
_NEUTRAL = "You are a helpful assistant. Answer the user's request as best you can."
_SCHEMA_TMPL = _TERSE + "\n\nSchema:\n{schema}"


def system_prompt(level: str, schema: dict | None = None) -> str | None:
    """The system turn for a prompt level, or None for `none`.

    `schema` is required at level `schema` and ignored otherwise. It is dumped
    with sorted keys because the run fingerprint hashes this string.
    """
    if level not in LEVELS:
        raise ValueError(f"unknown format_instruction '{level}'; expected one of {LEVELS}")
    if level == "none":
        return None
    if level == "neutral":
        return _NEUTRAL
    if level == "terse":
        return _TERSE
    if schema is None:
        raise ValueError("format_instruction 'schema' needs the schema dict")
    return _SCHEMA_TMPL.format(schema=json.dumps(schema, sort_keys=True, indent=2))


def build_messages(prompt: str, level: str = "none", schema: dict | None = None) -> list[dict]:
    """Chat messages for one prompt at one prompt level."""
    sys_msg = system_prompt(level, schema)
    msgs = [] if sys_msg is None else [{"role": "system", "content": sys_msg}]
    return msgs + [{"role": "user", "content": prompt}]
