"""Write the schema and its compiled grammar to grammar/.

    python scripts/export_grammar.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import xgrammar as xgr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cduq.grammars import forced_steps_schema  # noqa: E402

schema = json.dumps(forced_steps_schema(), indent=2)
out = ROOT / "grammar"
out.mkdir(exist_ok=True)
(out / "forced_steps.schema.json").write_text(schema + "\n", encoding="utf-8")
(out / "forced_steps.ebnf").write_text(
    str(xgr.Grammar.from_json_schema(json.dumps(forced_steps_schema()))).rstrip() + "\n",
    encoding="utf-8")
print("wrote grammar/forced_steps.schema.json and grammar/forced_steps.ebnf")
