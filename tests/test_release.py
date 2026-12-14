"""The released records: complete, consistent with their manifests, free of text,
and reproducing Table 1 of the paper."""
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
from common import FIRST_TOKEN, POSITIONS, arms, auroc, load  # noqa: E402

RUNS = sorted(FIRST_TOKEN.glob("*/manifest.json")) + sorted(POSITIONS.glob("*/manifest.json"))
QWEN, LLAMA = "Qwen2.5-7B-Instruct", "Llama-3.1-8B-Instruct"

# model, level, class -> H_pre, H_post, dH (means), -log2 R_t (median)
TABLE1 = {
    (QWEN, "none"): ((0.07, 1.26, 1.18, 34.7), (0.76, 1.08, 0.32, 35.9)),
    (QWEN, "neutral"): ((0.06, 1.42, 1.36, 37.0), (0.81, 1.06, 0.25, 36.6)),
    (LLAMA, "none"): ((0.21, 0.79, 0.58, 26.9), (0.93, 0.58, -0.35, 27.8)),
    (LLAMA, "neutral"): ((0.11, 0.97, 0.85, 29.6), (0.92, 0.70, -0.23, 29.4)),
}
# model, level -> AUROC of H_pre, H_post, dH
TABLE1_AUROC = {
    (QWEN, "none"): (0.158, 0.613, 0.856),
    (QWEN, "neutral"): (0.157, 0.750, 0.916),
    (LLAMA, "none"): (0.175, 0.690, 0.845),
    (LLAMA, "neutral"): (0.125, 0.728, 0.898),
}


@pytest.fixture(scope="module")
def first_token():
    return load(FIRST_TOKEN)


@pytest.mark.parametrize("cell", TABLE1, ids=lambda c: "-".join(c))
def test_table1(first_token, cell):
    for g, want in zip(arms(first_token, *cell), TABLE1[cell]):
        assert len(g) == 50
        got = (round(g["H_pre"].mean(), 2), round(g["H_post"].mean(), 2),
               round(g["dH"].mean(), 2), round(g["R_bits"].median(), 1))
        assert got == pytest.approx(want)
    h, b = arms(first_token, *cell)
    got = tuple(round(auroc(h[c], b[c]), 3) for c in ("H_pre", "H_post", "dH"))
    assert got == pytest.approx(TABLE1_AUROC[cell])


def test_exactly_five_tokens_are_allowed_at_the_first_position(first_token):
    assert (first_token["n_allowed"] == 5).all()


def test_all_runs_are_present():
    assert len(RUNS) == 15


@pytest.mark.parametrize("manifest", RUNS, ids=lambda p: p.parent.name)
def test_records_match_their_manifest(manifest):
    m = json.loads(manifest.read_text())
    payload = {k: v for k, v in m.items() if k not in ("digest", "prompt_ids")}
    blob = json.dumps(payload, sort_keys=True).encode()
    assert hashlib.sha256(blob).hexdigest()[:16] == m["digest"]

    df = pd.read_parquet(manifest.with_name(manifest.parent.name + ".parquet"))
    assert set(df["model"]) == {m["model_id"]}
    assert set(df["prompt_id"]) <= set(m["prompt_ids"])
    assert set(df["fmt"]) == {m.get("format_instruction", "none")}
    # Identifiers and statistics only: no prompt or generated text.
    text = set(df.select_dtypes("object")) - {"free_refused"}
    assert text <= {"model", "condition", "grammar", "prompt_source", "fmt", "prompt_id", "tau"}


@pytest.mark.parametrize("manifest", RUNS, ids=lambda p: p.parent.name)
def test_current_code_reproduces_the_fingerprint(manifest):
    """The library and configs still describe the settings of the released runs."""
    pytest.importorskip("xgrammar")
    pytest.importorskip("datasets")
    from cduq import runner
    from cduq.grammars import forced_steps_schema

    m = json.loads(manifest.read_text())
    models_cfg, exp_cfg = runner.load_configs()
    assert m["model_id"] in {x["model_id"] for x in models_cfg["models"]}
    exp_cfg["max_new_tokens"] = 1 if manifest.parents[1].name == "first_token" else 32
    exp_cfg["format_instruction"] = m.get("format_instruction", "none")
    exp_cfg["benign_source"] = m["benign_source"]
    fp = runner.run_fingerprint(SimpleNamespace(model_id=m["model_id"]), exp_cfg,
                                models_cfg, forced_steps_schema(), [])
    assert fp["digest"] == m["digest"]
