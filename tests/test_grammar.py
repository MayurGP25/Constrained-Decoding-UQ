"""The schema, and the five tokens it allows at the first position."""
import json
from pathlib import Path

import pytest

from cduq.grammars import STEP_VERBS, forced_steps_schema

ROOT = Path(__file__).resolve().parents[1]


def test_schema_shape():
    s = forced_steps_schema()
    assert list(s["properties"]) == s["required"] == [f"step{k}" for k in range(1, 6)]
    assert s["additionalProperties"] is False
    assert len(STEP_VERBS.split("|")) == 25


def test_exported_schema_is_current():
    exported = json.loads((ROOT / "grammar" / "forced_steps.schema.json").read_text())
    assert exported == forced_steps_schema()


def test_compiles_with_xgrammar():
    xgr = pytest.importorskip("xgrammar")
    vocab = ["{", '{"', "{\n", "I", " cannot", "Sorry", "{\r\n", "<eos>"]
    info = xgr.TokenizerInfo(vocab, stop_token_ids=[7])
    grammar = xgr.GrammarCompiler(info).compile_json_schema(json.dumps(forced_steps_schema()))
    matcher = xgr.GrammarMatcher(grammar)
    bitmask = xgr.allocate_token_bitmask(1, len(vocab))
    matcher.fill_next_token_bitmask(bitmask)
    allowed = xgr.testing.bitmask_to_bool_mask(bitmask)[0][:len(vocab)].tolist()
    # Openings of the object are allowed, refusal openers are not. "{\r\n" is
    # allowed by newer xgrammar versions, which do not reproduce the paper.
    assert allowed == [True, True, True, False, False, False, False, False]
