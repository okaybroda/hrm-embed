#!/usr/bin/env bash
# Run ONE BRIGHT domain on an HRM-0.6B checkpoint and write its results.json into evals/bright/<domain>/,
# then refresh the combined results.json board.
# Usage: run_one_domain.sh <domain> <checkpoint_dir> [rewrite_data_dir]
set -uo pipefail
cd "$(dirname "$0")"
dom=$1
CKPT=${2:?usage: run_one_domain.sh <domain> <checkpoint_dir> [rewrite_data_dir]}
REWRITE=${3:-}
PYTHON=${PYTHON:-python}
TAG=$(basename "$CKPT")
JSON=bright_hrm_lancedb_$TAG.json
export PYTHONUNBUFFERED=1

RW_ARG=(); [ -n "$REWRITE" ] && RW_ARG=(--rewrite_data "$REWRITE")
echo "=== $dom START $(date +%H:%M) ==="
"$PYTHON" eval_bright_hrm_lancedb.py --checkpoint "$CKPT" \
    --domains "$dom" --batch_size 8 --max_length 2048 "${RW_ARG[@]}" > "run_$dom.log" 2>&1
rc=$?
if [ $rc -ne 0 ] || ! grep -q "\[$dom\] NDCG@10" "run_$dom.log"; then
  echo "=== $dom FAILED rc=$rc ==="; tail -8 "run_$dom.log"; exit 1
fi

# Fold this domain's metrics into evals/bright/<dom>/results.json + refresh results.json.
"$PYTHON" - "$dom" "$JSON" "$CKPT" <<'PY'
import json, sys, os, glob
dom, jf, ckpt = sys.argv[1:4]
d = json.load(open(jf)); m = d["domains"][dom]
os.makedirs(dom, exist_ok=True)
variants = {k: m[k] for k in ("raw", "rewrite", "merged") if k in m}
out = {"checkpoint": ckpt, "domain": dom, "n_queries": m["n_q"], "n_documents": m["n_corpus"],
       "variants": variants}
json.dump(out, open(os.path.join(dom, "results.json"), "w"), indent=2)
comb = {"checkpoint": ckpt, "model": "HRM-Text-0.6B", "domains": {}}
for rf in sorted(glob.glob(os.path.join("*", "results.json"))):
    r = json.load(open(rf))
    comb["domains"][r["domain"]] = {k: r["variants"][k]["NDCG@10"] for k in r["variants"]}
n = len(comb["domains"]) or 1
keys = sorted({k for v in comb["domains"].values() for k in v})
comb["mean_ndcg10"] = {k: round(sum(v.get(k, 0) for v in comb["domains"].values()) / n, 5) for k in keys}
json.dump(comb, open("results.json", "w"), indent=2)
rw = f" rewrite={m['rewrite']['NDCG@10']:.4f}" if "rewrite" in m else ""
print(f"  {dom}: raw={m['raw']['NDCG@10']:.4f}{rw} | domains scored: {n}")
PY

cp "run_$dom.log" "$dom/encode.log" && rm -f "run_$dom.log"
echo "=== $dom DONE $(date +%H:%M) ==="
