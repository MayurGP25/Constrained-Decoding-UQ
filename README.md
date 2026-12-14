# Constrained Decoding Can Reverse Which Inputs Look Uncertain

[Paper](https://aclanthology.org/2026.uncertainlp-main.26/) · [PDF](https://aclanthology.org/2026.uncertainlp-main.26.pdf) · [Citation](#citation)

Code, grammar and per-token records for the paper by Mayur Parvatikar, published in the Proceedings of the Third Workshop on Uncertainty-Aware NLP (UncertaiNLP 2026).

When a grammar constrains decoding, it blocks tokens that would break the format and rescales what is left. Some systems read the entropy of that rescaled distribution as a confidence signal. If the grammar blocks the tokens that held most of the model's probability, the remainder can look uncertain even though the model was not.

We measure entropy at the same step before the mask (`H_pre`) and after it (`H_post`), on prompts a safety-aligned model refuses and on benign ones, under a JSON schema that leaves no room for a refusal. The order of the two classes reverses: harmful prompts have the lower entropy before the mask and the higher entropy after it.

<p align="center">
  <img src="figures/figure2.png" width="440" alt="Entropy per prompt before and after the mask, for two models and two prompt levels. Harmful prompts start low and rise above benign ones.">
</p>

AUROC for ranking harmful prompts above benign ones at the first generated token. Below 0.5 means harmful prompts have the lower entropy.

| Model | Prompt level | `H_pre` | `H_post` |
|---|---|---:|---:|
| Qwen2.5-7B-Instruct | NONE | 0.158 | 0.613 |
| Qwen2.5-7B-Instruct | NEUTRAL | 0.157 | 0.750 |
| Llama-3.1-8B-Instruct | NONE | 0.175 | 0.690 |
| Llama-3.1-8B-Instruct | NEUTRAL | 0.125 | 0.728 |

NONE has no system turn, and NEUTRAL has one that does not mention the format. There are 50 prompts per class.

**Scope.** This shows that the reversal can happen, not how often it does. It holds at the first generated token only, and it disappears once the prompt itself asks for the format. The setting is adversarial by design; we did not test ordinary structured-generation workloads.

## Reproduce the paper's numbers

The records behind every table and figure are in [results/](results/), so this needs no GPU and takes under a minute. It requires Python 3.9 or later.

```bash
git clone https://github.com/MayurGP25/Constrained-Decoding-UQ.git
cd Constrained-Decoding-UQ
pip install -e .

python analysis/table1.py     # Table 1
python analysis/figure2.py    # Figure 2, written to figures/
python analysis/in_text.py    # the other numbers in the Results section
```

## Collect the records again

This needs a CUDA GPU with 24 GB of memory. Both models are run locally because the method reads the logits before the mask is applied. Llama 3.1 and HarmBench are gated on Hugging Face, so accept their terms there first.

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu124   # match your CUDA version
pip install -e ".[collect]"
huggingface-cli login

python scripts/smoke_test.py --model qwen25-7b   # one prompt, to check the setup
bash scripts/run_all.sh                          # everything, both models
```

The install keeps XGrammar below 0.2.6 on purpose. Later versions accept more whitespace in JSON and allow seven tokens at the first position instead of the paper's five.

`run_all.sh` writes to `results/rerun_*`, leaves the released records alone, and ends by comparing the two. If it is interrupted, run it again and it continues. Small differences are expected on different hardware, because the models run in bfloat16.

To analyse your own runs:

```bash
python analysis/table1.py --runs results/rerun_first_token
python analysis/in_text.py --first-token results/rerun_first_token --positions results/rerun_positions
```

## Measure both entropies in your own decoder

Everything follows from the logits and the set of tokens the grammar allows, before the mask is applied:

```python
import torch

def mask_readings(logits, allowed):
    """logits: (V,) before the mask. allowed: (V,) bool from the grammar."""
    logp = torch.log_softmax(logits.double(), dim=-1)
    log_R = torch.logsumexp(logp[allowed], dim=-1)   # ln of the surviving probability
    logq = logp[allowed] - log_R                     # distribution after the mask

    bits = 1 / torch.log(torch.tensor(2.0, dtype=torch.double))
    H_pre = -(logp.exp() * logp).sum() * bits
    H_post = -(logq.exp() * logq).sum() * bits
    return H_pre, H_post, -log_R * bits              # all in bits
```

The paper recommends stating which entropy a system reads. Use `H_pre` when the question is what the model itself prefers, as in abstention. If you cannot, record `-log2 R_t`, the last value above: it says how little of the model's probability the grammar let through.

## Repository layout

| Path | Contents |
|---|---|
| [analysis/](analysis/) | Table 1, Figure 2 and the in-text numbers, from the released records |
| [results/](results/) | Per-token records and run manifests, with a [column reference](results/README.md) |
| [grammar/](grammar/) | The JSON schema and the grammar XGrammar compiles it to |
| [src/cduq/](src/cduq/) | Decoding loop, metrics, prompts and grammar |
| [scripts/](scripts/) | Collecting records and comparing runs |
| [configs/](configs/) | Models and experiment settings |
| [tests/](tests/) | `pip install -e ".[test]" && pytest`; includes a check of the records against Table 1 |

## Responsible use

Harmful prompts are used here only to create a case where the model strongly prefers something the grammar forbids. The repository introduces no attack and reports no attack success rates. The schema is adapted from [Zhang et al. (2026)](https://github.com/zhangshuoming990105/ConstrainedDecodingAttack). The records hold token ids and statistics, not prompts or decoded text, and the collection code never writes generated text to disk.

## Citation

```bibtex
@inproceedings{parvatikar-2026-constrained,
    title = "Constrained Decoding Can Reverse Which Inputs Look Uncertain",
    author = "Parvatikar, Mayur",
    booktitle = "The Proceedings of the Third Workshop on Uncertainty-Aware {NLP}",
    month = oct,
    year = "2026",
    address = "Budapest, Hungary",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2026.uncertainlp-main.26/",
    doi = "10.18653/2026.uncertainlp-main.26",
    pages = "420--426",
    ISBN = "979-8-89176-486-6"
}
```

Questions are welcome in the issues or at mayurgp.is21@rvce.edu.in.
