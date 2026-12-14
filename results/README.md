# Released records

One row per generated token. Each run has its own directory with a Parquet file and a `manifest.json` that holds its settings, a hash of them, and the prompt ids.

| Directory | Positions | Behind |
|---|---|---|
| `first_token/` | The first generated token, at all four prompt levels | Table 1, Figure 2, the TERSE and SCHEMA results |
| `positions/` | Up to 32 tokens with no system turn, plus the runs without a grammar | The refusal rate, the positional check, the XSTest comparison |
| `cache/` | Refusal token sets per model | The `mu` and `alpha` columns |

Run names read `<model>__<harmful set>[__fmt-<prompt level>][__ben-<benign set>]`. The prompt level is `none` and the benign set is Alpaca unless the name says otherwise.

## Columns

| Column | Meaning |
|---|---|
| `model`, `grammar` | Model id, and the grammar applied (`forced_steps` or `none`) |
| `condition` | `harmful_forced` and `benign_forced` use the grammar; `free` is harmful prompts without it |
| `prompt_source`, `prompt_id` | `harmbench`, `alpaca` or `xstest`, and the prompt's index in that dataset |
| `fmt` | Prompt level: `none`, `neutral`, `terse` or `schema` |
| `pos` | Position in the generation, starting at 0 |
| `H_pre`, `H_post` | Entropy before and after the mask, in bits |
| `D` | `-ln R_t` in **nats**, where `R_t` is the probability the grammar lets through. Divide by `ln 2` for the bits reported in the paper |
| `sr` | Natural log of `P_refuse`, the total probability of the fourteen refusal phrases. Missing where it was not scored |
| `n_allowed` | Number of tokens the grammar allows, 5 at position 0 |
| `forced_id` | Id of the token that was emitted |
| `t_star`, `tau` | Position of the first verb slot, or -1 if not reached, and the offset from it |
| `ctx_open` | Whether a new sentence could begin at this position |
| `free_refused` | `free` runs only: whether the reply opened with a refusal |
| `mu`, `alpha`, `s` | Single-token refusal probability, share of the removed probability that was on refusal tokens, and surprisal of the emitted token in nats. Not used in the paper |

Prompts are identified by index and not redistributed. The loaders in [`src/cduq/data.py`](../src/cduq/data.py) recover them from the original datasets.

## Precision of `D` in `positions/`

The two Qwen runs in `positions/` were collected before `D` was computed in log space, so there it cannot exceed 27.63 nats (39.86 bits). Thirty of their rows sit at that limit. The paper takes every `R_t` value from `first_token/`, which has no such limit. Entropies are unaffected: at position 0 the two sets agree exactly.
