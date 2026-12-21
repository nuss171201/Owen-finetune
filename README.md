# Qwen3.5-4B reasoning fine-tune

Improving math reasoning of **Qwen/Qwen3.5-4B** with distillation + LoRA SFT, then GRPO.
All training ran on Modal H100s.

## Results (thinking off)

| Model | MATH-500 (3 seeds) | GSM8K (3 seeds) | MMLU (1k subset) |
|---|---|---|---|
| Base | 69.0 ± 0.3 | – | 70.5 |
| SFT v1 (final answers only) | 57.9 ± 0.7 | 89.3 ± 0.8 | – |
| **SFT v2 (full reasoning traces)** | **72.7 ± 0.6** | **95.2 ± 0.2** | **72.3** |
| GRPO (on SFT v2) | 72.9 ± 1.0 | 95.0 ± 0.4 | 71.8 |

**SFT v2: +3.7 points on MATH-500 (+5.4% relative, 12% fewer errors), +1.8 on MMLU (no forgetting).**

![Results](results.png)

## Pipeline

| Step | Script | What it does | H100 time |
|---|---|---|---|
| 1 | `01_modal_setup.py`, `02_smoke_test.py` | Modal setup + smoke test | – |
| 2 | `03_baseline_eval.py`, `05_mmlu_eval.py` | vLLM eval: GSM8K, MATH-500 (math-verify), MMLU | ~10 min |
| 3 | `06_distill_data.py` | gpt-oss-120b teacher writes reasoning traces (13,993 of 14,973 kept) | 29 min |
| 4 | `07_sft.py` | LoRA r16 SFT on 5k traces, len 3072, lr 1e-4 | 20 min |
| 5 | `08_merge.py` | Merge LoRA into base | CPU |
| 6 | `09_grpo.py` | TRL GRPO, colocated vLLM, MATH L3–5, 250 steps | 99 min |
| 7 | `10_plots.py` | Plots | local |

Training compute: about $10.60 at $4.29/h (SFT v2 path alone: about $3.50).

## GRPO

![GRPO reward](grpo_reward.png)

Reward stayed flat (~0.8), and MATH-500 moved +0.2 (within noise).
Likely causes: 17–48% of completions clipped at 2048 tokens, and a short run (250 steps × 8 problems).

## Lessons

- Training on final answers only **hurt** MATH by 11 points; keeping the teacher's reasoning fixed it.
- Short-answer MMLU grading undercounted the SFT model (66.6 → 72.3 after regex grading of the last A–D).
- Qwen3.5-4B is multimodal: pass `processing_class=AutoTokenizer` to TRL; merge with `AutoModelForImageTextToText`.

## Setup

```
pip install -r requirements.txt
modal run --detach 07_sft.py
```
GRPO uses its own image pins inside `09_grpo.py` (vLLM 0.35 needs transformers 5.25.1).
