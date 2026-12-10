# Parameter-Efficient Fine-Tuning

**EN4554 Deep Learning for Vision, Assignment 1.**

This repo has two small studies of LoRA-style parameter-efficient fine-tuning. Both run inside one free Google Colab session on a T4 GPU.

**Report:** [`report/EN4554_Assignment_01 (1).pdf`](<report/EN4554_Assignment_01 (1).pdf>)

| Part | Question | Model | Data |
|---|---|---|---|
| **1. DoRA on a vision-language model** | Does DoRA's "learning pattern" claim from NLP also hold for a vision-language model? | SmolVLM-256M-Instruct | DocVQA subset (2,000 train / 300 validation) |
| **2. Tool-calling agent** | How much does LoRA fine-tuning improve a small LLM's tool calls inside an agent loop? | Qwen2.5-0.5B-Instruct | Template-generated requests (710 train / 100 held-out test) |

---

## Part 1: DoRA learning pattern in a VLM

**Paper claim.** DoRA [(Liu et al., 2024)](https://arxiv.org/abs/2402.09353) splits each pretrained weight into a *magnitude* part and a *direction* part. Its Fig. 2 makes this claim:
- In full fine-tuning, the magnitude change (ΔM) and the direction change (ΔD) are **negatively** correlated across layers and checkpoints.
- In LoRA they are **positively** correlated.
- DoRA behaves like full fine-tuning.

**Hypothesis.** The same pattern appears when SmolVLM-256M is fine-tuned for document VQA. We test this separately in the **vision encoder**, the **vision–language connector** and the **language model**.

**Method.**
- Three runs: full fine-tuning, LoRA and DoRA (r = 8, α = 16), 1 epoch (250 steps). All three update the same weights: the q, k, v and o attention projections in both towers, plus the connector.
- ΔM and ΔD are recorded per layer at 8 checkpoints.
- The main test is the sign of the ΔM–ΔD correlation across layers at the final checkpoint, per tower and projection. Pooling over checkpoints, as the paper's figure does, mostly measures training time in a run this short, because every layer's ΔM and ΔD grow together.
- DocVQA ANLS measures accuracy, for zero-shot, LoRA, DoRA and full fine-tuning. Differences are tested with a paired bootstrap.

**Bonus.**
- Per-tower analysis: how much each method changes the vision encoder, the connector and the language model.
- Tower ablation: DoRA retrained on the vision encoder only (`dora_vision`) and on the language model only (`dora_text`), with the connector frozen.

**Results** (300 DocVQA validation questions).

| Model | ANLS | Δ vs zero-shot [95% CI] |
|---|---|---|
| Zero-shot | 52.2 | – |
| LoRA | 56.7 | +4.6 [+0.7, +8.5] |
| DoRA | 57.5 | +5.3 [+1.3, +9.3] |
| Full FT | 57.1 | +4.9 [+0.0, +9.8] |
| DoRA, vision encoder only | 51.7 | −0.5 [−4.5, +3.5] |
| DoRA, language model only | 55.3 | +3.2 [−0.5, +6.9] |

- Full FT shows the paper's negative ΔM–ΔD slope for the query projection, and LoRA a positive one. DoRA's slope is positive, like LoRA, in both towers, so the DoRA part of the claim does not transfer.
- DoRA vs LoRA is within noise (+0.8 ANLS [−0.6, +2.2]).
- Bonus: under full FT the vision encoder changes direction about 32× more than the language model. Adapting the vision encoder alone gives no gain over zero-shot, so this change only helps when the language model adapts too.

**Files** (in `part1_vlm_dora/`):
- `dora_vlm.py`: data caching, training, ΔM/ΔD tracking, ANLS evaluation and analysis plots.
- `run_colab.ipynb`: Colab runner that pulls the code from this repo.

## Part 2: LoRA fine-tuning for tool calling

**Agent.** The loop runs Goal → Act → Observe → Done:
1. Generate a reply.
2. Parse any `<tool_call>{json}</tool_call>`.
3. Run the tool and feed its result back to the model.
4. Stop on a plain-text answer, or after 4 steps.

**Tools.** Five tools; the lookup tools return made-up data, so the model cannot answer from memory:
- `calculator`
- `convert_units`
- `get_weather`
- `get_stock_price` (fictional tickers)
- `get_events` (a calendar)

**Data.**
- 710 training requests, generated from templates: 610 need a tool, including 90 two-step chains, and 100 need none.
- 100 test requests: 80 need a tool, including 12 two-step chains, and 20 need none.
- Train and test use separate phrasing templates. Some test cities, tickers and dates never appear in training.

**Training.** LoRA with r = 16, α = 32, dropout 0.05 on all attention and MLP projections (8.8M trainable parameters, 1.75%). 2 epochs, learning rate 2e-4, fp16. The loss covers only the assistant turns. Training takes about 5 minutes.

**Metrics.**
- **Call validity:** the first reply parses as a tool call in the expected format.
- **Call accuracy:** right tools and right arguments.
- **Abstention:** makes no tool call when none is needed.
- **Task success:** the final answer is correct end to end.

**Results** (same 100 test requests, %).

| Metric | Base | Base + stronger prompt | LoRA | LoRA + stronger prompt |
|---|---|---|---|---|
| Call validity | 45 | 89 | **96** | **96** |
| Call accuracy | 35 | 48 | **90** | 84 |
| Abstention | 90 | 35 | **100** | **100** |
| Task success | 46 | 52 | **88** | 84 |
| Task success, two-step chains | 0 | 0 | **100** | 58 |

- LoRA raises task success from 46% to 88% and solves all 12 two-step chains. The base model solves none.
- A stronger prompt alone is not enough. It improves the call format, but the model then calls tools when none is needed.
- Counting any wrong call or wrong answer as a failure, failures drop from 56 to 13. LoRA fixes 50, leaves 6 and introduces 7. The report has the full breakdown.

**File:** [`part2/part2_tool_calling.ipynb`](part2/part2_tool_calling.ipynb) contains everything: tools, dataset generation, agent loop, metrics, training and failure analysis, with saved outputs.

---

## Running

**Part 1 (Colab, T4 GPU):** open `part1_vlm_dora/run_colab.ipynb` in Colab, select a T4 runtime and click **Run all**. The runner clones this repo and writes every result to Google Drive, so a disconnect is not fatal. Training cells skip work that is already finished.

To download the Part 1 results, set up an rclone remote named `gdrive` once, then:

```bash
./sync_results.sh        # metrics, traces, logs, plots -> colab_results/
./sync_results.sh --all  # also model weights
```

The sync only downloads from Drive. It never changes anything on Drive.

**Part 2 (any 16 GB GPU, such as a Colab T4):** open `part2/part2_tool_calling.ipynb` and run all cells. Results go to `outputs/`. On Colab, set the `OUT_DIR` environment variable to a Google Drive folder to keep them.

## Reproducibility

- Seed 42 everywhere.
- fp16 mixed precision on the GPU (the T4 has no bf16).
- Dataset subset sizes are fixed and listed above.
- Each run saves its configuration with its results.

## References

- S.-Y. Liu et al. *DoRA: Weight-Decomposed Low-Rank Adaptation.* arXiv:2402.09353, 2024.
- E. J. Hu et al. *LoRA: Low-Rank Adaptation of Large Language Models.* ICLR 2022.
- A. Marafioti et al. *SmolVLM: Redefining small and efficient multimodal models.* 2025.
- Qwen Team. *Qwen2.5 Technical Report.* 2024.
