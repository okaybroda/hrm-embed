# HRM-0.6B - BRIGHT eval

Reproducible eval of an HRM-Text-0.6B embedding checkpoint on the BRIGHT reasoning-retrieval
benchmark. Reports NDCG@10 for three query variants: **raw** (the original BRIGHT query),
**rewrite** (an LLM-rewritten query), **merged** (both concatenated).

## Files
- `eval_bright_hrm_lancedb.py` - self-contained harness. Streams each domain's corpus into a
  local LanceDB table, encodes queries on the fly (queries are NOT stored), cosine search
  top_k=1000, drops BRIGHT excluded/ignored doc ids per query, scores with `pytrec_eval`.
  The embedding fn (`encode06b`) right-pads, runs bidirectionally (`token_type_ids=attention_mask`),
  masked mean-pools the final recurrence hidden state z_h, and L2-normalizes (dim 1280).
  Writes a combined JSON at the END of a run.
- `run_one_domain.sh <domain> <checkpoint_dir> [rewrite_data_dir]` - run one domain, write its
  `<domain>/results.json`, and refresh the combined `results.json` board.

## Quick start
```bash
# raw variant - fully reproducible from the public BRIGHT datasets, no extra data needed
python eval_bright_hrm_lancedb.py --checkpoint /path/to/hrm06b-checkpoint \
    --domains biology --batch_size 8 --max_length 2048
```
`--checkpoint` is a local dir with `model*.safetensors` (e.g. a downloaded copy of the released
model). The architecture code + tokenizer are pulled from `--base_model`
(default `Xiaoye08/HRM-Text-0.6B`, `trust_remote_code`).

### Rewrite / merged variants
The **rewrite** and **merged** numbers require a directory of LLM-rewritten queries - one
`<domain>_queries.json` per domain, each a list of `{"id": ..., "query": <rewritten text>}`.
Pass it with `--rewrite_data DIR`. Without it, only **raw** is computed. (Query rewriting is done
by an external LLM front-end; that pipeline is not included here.)

## Results layout (this dir)
- `<domain>/results.json` - per-domain raw/rewrite/merged metric dicts.
- `results.json` - combined board + `mean_ndcg10` across all completed domains.
- `bright_lancedb/<checkpoint>/<domain>.lance` - corpus embeddings (created at run time; gitignored).

## Environment notes
- `--db` sets the LanceDB directory (default `./bright_lancedb/<ckpt-tag>`).
- `aops` and `theoremqa_questions` share a byte-identical corpus. The tool does not dedup them
  automatically; to skip re-encoding the second, copy the first's LanceDB table dir under the other
  domain's name before running it.

## Verdict
A modest knowledge-retrieval embedder. Relatively strongest on theorem/definition LOOKUP
(theoremqa) and vocabulary-overlapping scientific QA (biology/psychology); weak on
reasoning-transfer retrieval (aops, leetcode), community/procedural QA (stackoverflow, robotics),
and code without a query rewriter. Headline numbers are rewrite-assisted; the raw (bare-embedder)
mean is ≈ 0.18. Both are reported per domain - no cherry-picking.
