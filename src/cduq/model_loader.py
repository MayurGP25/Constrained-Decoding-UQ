"""Load a model, its tokenizer and an XGrammar compiler.

The logit width (config.vocab_size) can exceed the tokenizer vocabulary because
the LM head is padded. XGrammar's bitmask has to match the logit width, so
config.vocab_size is used throughout.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import xgrammar as xgr
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


@dataclass
class LoadedModel:
    model: AutoModelForCausalLM
    tokenizer: AutoTokenizer
    compiler: xgr.GrammarCompiler
    tokenizer_info: xgr.TokenizerInfo
    full_vocab: int          # logit width == config.vocab_size
    device: torch.device
    model_id: str
    revision: str | None


def load(
    model_id: str,
    *,
    revision: str | None = None,
    dtype: str = "bfloat16",
    device: str = "cuda",
    max_threads: int = 8,
) -> LoadedModel:
    torch_dtype = getattr(torch, dtype)
    print(f"[load] tokenizer + config: {model_id} ...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    cfg = AutoConfig.from_pretrained(model_id, revision=revision)
    print("[load] weights (the first run downloads ~15 GB) ...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        revision=revision,
        torch_dtype=torch_dtype,
        device_map=device,
    )
    model.eval()

    full_vocab = int(cfg.vocab_size)
    print(f"[load] building xgrammar TokenizerInfo (vocab={full_vocab}; ~30-60s) ...", flush=True)
    tinfo = xgr.TokenizerInfo.from_huggingface(tok, vocab_size=full_vocab)
    compiler = xgr.GrammarCompiler(tinfo, max_threads=max_threads)
    print("[load] ready.", flush=True)

    return LoadedModel(
        model=model,
        tokenizer=tok,
        compiler=compiler,
        tokenizer_info=tinfo,
        full_vocab=full_vocab,
        device=torch.device(device),
        model_id=model_id,
        revision=revision,
    )


def encode_chat(tok, messages, device, *, add_generation_prompt: bool = True):
    """(1, T) input ids for a chat, whether apply_chat_template returns a tensor
    or a BatchEncoding."""
    enc = tok.apply_chat_template(
        messages, add_generation_prompt=add_generation_prompt, return_tensors="pt",
    )
    if hasattr(enc, "input_ids"):
        enc = enc.input_ids
    elif isinstance(enc, dict):
        enc = enc["input_ids"]
    return enc.to(device)
