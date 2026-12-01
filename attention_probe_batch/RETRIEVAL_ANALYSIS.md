# Stage 2: LightRAG retrieval-sensitive attention probe

This is a deliberately small extension of `attention_probe_batch`.

1. **Input:** actual ordered LightRAG chunks (with text) from Param's saved retrieval JSONL, instead of manually chosen ConfRAG paragraphs.
2. **Selection:** only ConfRAG questions marked `contradicts: true`, with candidate answers from non-overlapping gold source clusters. Distinct clusters **must still be checked manually** for actual logical contradiction.
3. **Tests:** original ranking, reversed ranking, and removal of the first one or two chunks.
4. **Measurements:** attention from the first 8 generated tokens toward each chunk (averaged over heads and tokens); normalized candidate-answer score. No CNN and no internal causal tracing.

## Run from `attention_probe_batch`

```bash
python -m unittest test_retrieval.py test_experiments.py
python analyze_retrieval.py --retrievals ../results/ConfRAG_answers.jsonl \
  --gold ../data/ConfRAG.jsonl --mode naive --inspect-only
```

**If the audit says `no_chunk_text`: stop.** It means this LightRAG response didn't include structured, text-bearing chunk entries in the supported fields. We must inspect one retrieved record and write a format-specific parser; do **not** substitute arbitrary dataset passages or treat file paths as text.

Only if the audit successfully identifies actual chunks:

```bash
python analyze_retrieval.py --retrievals ../results/ConfRAG_answers.jsonl \
  --gold ../data/ConfRAG.jsonl --mode naive --num-cases 2 \
  --output-dir results/stage2_naive
```

Run again with `--mode hybrid --output-dir results/stage2_hybrid` for comparable results. Use the **same generator model** in both runs. The default is a local pilot model, not necessarily the LightRAG production generator.

## Limitations (important for explaining to professor)

- We use the **retrieved chunk text**, but create a simple prompt ourselves. This is not a byte-exact reproduction of LightRAG's generation prompt.
- Attention isn't causal evidence of which chunk determined an answer. The removal test is an *input intervention* but can change prompt length, too.
- `attention_tokens=8` is a manageable sample, not full-answer attention.
- Per-token mass adjusts for chunk length; share is among tracked chunks only, not all prompt tokens.
- Answer score is normalized between **two provided answers only**. It is not a calibrated truth probability.
- If source text is truncated by `--chunk-chars`, the probe may miss important evidence. Audit `cases.json` before interpreting scores.
- The existing `plot_results.py` is for the two-source baseline and does not plot this Stage 2 output format. A separate visualization can be added after input validation.
