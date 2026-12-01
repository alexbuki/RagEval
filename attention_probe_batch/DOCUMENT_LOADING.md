# Stage 2: Simple retrieved-document reconstruction

This is an **optional, lightweight extension** to `analyze_retrieval.py`. It accepts saved LightRAG `references` containing `file_path` IDs and `content: null` and matches the IDs to ConfRAG original documents using the same global, non-empty-document indexing order as `confrag_eval/common.py`.

**Important limitation:** source documents are not necessarily the exact snippets/chunks supplied by LightRAG. This is a **retrieval-informed document-excerpt probe**, not an exact replay. We keep the retrieved reference order, clean obvious Markdown formatting, and truncate each document to a consistent character count. This may omit crucial evidence. Manually review selected examples and record any omissions.

## Commands (from `attention_probe_batch/`)

```bash
python -m unittest test_documents.py test_retrieval.py test_experiments.py
python analyze_retrieval.py --retrievals ../results/ConfRAG_answers.jsonl \
  --gold ../data/ConfRAG.jsonl --mode naive --num-cases 2 \
  --max-chunks 3 --chunk-chars 350 --reconstruct-documents --inspect-only
```

If the audit finds suitable cases, **inspect which source questions and gold clusters are included** (not all different clusters are genuinely contradictory), then use the same command without `--inspect-only`, adding `--output-dir results/stage2_naive_pilot`. Use the default 0.5B model for a low-cost pilot. The source-document ID mapping assumes the loader indexed the first 50 dataset records in the documented order; confirm against Param's indexing settings before interpreting results.

For a future exact-context probe, export true LightRAG chunk text in its retrieved order and run without `--reconstruct-documents`.
