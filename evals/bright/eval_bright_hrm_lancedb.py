#!/usr/bin/env python3
"""Full BRIGHT eval (all 12 domains) for an HRM-0.6B embedding checkpoint. Doc embeddings are
written to a local LanceDB table and retrieval is exact cosine over it. Resumable: a domain whose
table is already complete is skipped.

Reports NDCG@10 for three query variants:
  raw      - the original BRIGHT query.
  rewrite  - an LLM-rewritten query (needs --rewrite_data DIR with <domain>_queries.json files).
  merged   - raw + rewrite concatenated.
Without --rewrite_data only the raw variant is computed (fully reproducible from the HF datasets).

  python eval_bright_hrm_lancedb.py --checkpoint /path/to/hrm06b-checkpoint \
      --batch_size 8 --max_length 2048
  python eval_bright_hrm_lancedb.py --checkpoint <ckpt> --rewrite_data ./rewrite_data
"""
import argparse, glob, json, os, queue, threading, time
import numpy as np, torch, pytrec_eval, lancedb, pyarrow as pa
from transformers import AutoTokenizer, AutoModelForCausalLM
from safetensors.torch import load_file
from datasets import load_dataset

DOMAINS = ["biology", "earth_science", "economics", "psychology", "robotics", "stackoverflow",
           "sustainable_living", "leetcode", "pony", "aops", "theoremqa_questions", "theoremqa_theorems"]
BASE_MODEL = "Xiaoye08/HRM-Text-0.6B"   # source of the architecture code + tokenizer (trust_remote_code)
DIM = 1280
WRITE_EVERY = 2048   # docs per write batch


@torch.no_grad()
def encode06b(model, tok, texts, max_length, device, label="", batch_size=1):
    """Encode -> L2-normalized mean-pool of z_h. Bidirectional encoding via token_type_ids =
    attention_mask, with right-padding so pads are excluded from attention and from the masked mean."""
    tok.padding_side = "right"
    out = [None] * len(texts)
    t0 = time.time()
    order = sorted(range(len(texts)), key=lambda i: len(texts[i] or " "))   # length-bucket for tight pads
    for s in range(0, len(order), batch_size):
        idxs = order[s:s + batch_size]
        enc = tok([texts[i] or " " for i in idxs], truncation=True, max_length=max_length,
                  padding=True, return_tensors="pt")
        ids = enc["input_ids"].to(device)
        am = enc["attention_mask"].to(device)
        seq = ids.shape[1]
        pos = torch.arange(seq, device=device).unsqueeze(0).expand(ids.shape[0], -1)
        z_h, _ = model.model(ids, position_ids=pos, use_cache=False, token_type_ids=am)  # ttype=mask
        m = am.unsqueeze(-1).to(z_h.dtype)
        v = (z_h * m).sum(1) / m.sum(1).clamp_min(1.0)
        v = torch.nn.functional.normalize(v.float(), p=2, dim=-1).cpu().numpy()
        for j, i in enumerate(idxs):
            out[i] = v[j]
        if label and (s + batch_size) % 512 < batch_size:
            print(f"    {label} {min(s+batch_size,len(order))}/{len(order)} ({time.time()-t0:.0f}s)", flush=True)
    return np.stack(out)


def load_model(ckpt, base_model, device):
    """Load the base architecture + tokenizer from `base_model` (trust_remote_code) and overlay the
    fine-tuned weights from a local `ckpt` dir (its model*.safetensors shards)."""
    tok = AutoTokenizer.from_pretrained(base_model, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(base_model, trust_remote_code=True, torch_dtype=torch.bfloat16)
    model.lm_head = torch.nn.Identity()
    sd = {}
    for shard in sorted(glob.glob(os.path.join(ckpt, "model*.safetensors"))):
        sd.update(load_file(shard))
    if not sd:
        raise FileNotFoundError(f"no model*.safetensors found in --checkpoint {ckpt}")
    model.load_state_dict(sd, strict=False)
    return tok, model.to(device).eval()


def build_table(db, name, docs, tok, model, batch_size, max_length, device):
    """Encode `docs` (list of (id, content)) into LanceDB table `name`."""
    schema = pa.schema([pa.field("id", pa.string()),
                        pa.field("vector", pa.list_(pa.float32(), DIM))])
    if name in db.table_names():
        db.drop_table(name)
    tbl = db.create_table(name, schema=schema)

    q = queue.Queue(maxsize=4)
    err = []

    def writer():
        try:
            while True:
                item = q.get()
                if item is None:
                    q.task_done(); break
                ids, vecs = item
                tbl.add(pa.table({"id": pa.array(ids, type=pa.string()),
                                  "vector": pa.array([v for v in vecs], type=pa.list_(pa.float32(), DIM))}))
                q.task_done()
        except Exception as e:  # surface writer errors to main
            err.append(e)

    wt = threading.Thread(target=writer, daemon=True); wt.start()
    t0 = time.time()
    buf_id, buf_txt = [], []
    n = 0
    for did, content in docs:
        buf_id.append(str(did)); buf_txt.append(content or " ")
        if len(buf_txt) >= WRITE_EVERY:
            with torch.inference_mode():
                vecs = encode06b(model, tok, buf_txt, max_length, device, "", batch_size).astype(np.float32)
            q.put((buf_id, vecs)); n += len(buf_id); torch.cuda.empty_cache()
            print(f"    [{name}] encoded {n}/{len(docs)} ({time.time()-t0:.0f}s)", flush=True)
            buf_id, buf_txt = [], []
            if err: raise err[0]
    if buf_txt:
        with torch.inference_mode():
            vecs = encode06b(model, tok, buf_txt, max_length, device, "", batch_size).astype(np.float32)
        q.put((buf_id, vecs)); n += len(buf_id)
    q.put(None); wt.join()
    if err: raise err[0]
    print(f"    [{name}] streamed {n} docs -> LanceDB ({time.time()-t0:.0f}s)", flush=True)
    return tbl


def calculate_metrics(results, qrels, k_values=(1, 5, 10, 25, 50, 100)):
    """NDCG/MAP/Recall/P/MRR via pytrec_eval (standard BRIGHT scoring)."""
    ks = list(k_values)
    evaluator = pytrec_eval.RelevanceEvaluator(qrels, {
        "map_cut." + ",".join(map(str, ks)), "ndcg_cut." + ",".join(map(str, ks)),
        "recall." + ",".join(map(str, ks)), "P." + ",".join(map(str, ks)), "recip_rank"})
    scores = evaluator.evaluate(results)
    n = len(scores) or 1
    out = {"MRR": round(sum(s["recip_rank"] for s in scores.values()) / n, 5)}
    for k in ks:
        out[f"NDCG@{k}"] = round(sum(s[f"ndcg_cut_{k}"] for s in scores.values()) / n, 5)
        out[f"MAP@{k}"] = round(sum(s[f"map_cut_{k}"] for s in scores.values()) / n, 5)
        out[f"Recall@{k}"] = round(sum(s[f"recall_{k}"] for s in scores.values()) / n, 5)
        out[f"P@{k}"] = round(sum(s[f"P_{k}"] for s in scores.values()) / n, 5)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True, help="fine-tuned checkpoint dir (model*.safetensors)")
    ap.add_argument("--base_model", default=BASE_MODEL, help="arch code + tokenizer source (trust_remote_code)")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--max_length", type=int, default=2048)
    ap.add_argument("--db", default=None, help="LanceDB dir (default ./bright_lancedb/<ckpt-tag>)")
    ap.add_argument("--domains", default=",".join(DOMAINS))
    ap.add_argument("--rewrite_data", default=None,
                    help="dir of <domain>_queries.json rewritten queries; enables rewrite+merged variants")
    ap.add_argument("--top_k", type=int, default=1000, help="docs fetched per query (before excluded-id filter)")
    ap.add_argument("--h_cycles", type=int, default=None,
                    help="override H_cycles (recurrence block count = #of 3L1H blocks). native=2; e.g. 3 = [3L1H]x3")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tag = os.path.basename(args.checkpoint.rstrip("/"))
    if args.h_cycles is not None:
        tag += f"_h{args.h_cycles}"   # separate DB: N-block embeds must not reuse the 2-block tables
    dbpath = args.db or f"./bright_lancedb/{tag}"
    os.makedirs(dbpath, exist_ok=True)
    db = lancedb.connect(dbpath)
    print(f"== BRIGHT full eval == ckpt={args.checkpoint} bs={args.batch_size} max_len={args.max_length}")
    print(f"   LanceDB: {dbpath}\n", flush=True)

    tok, model = load_model(args.checkpoint, args.base_model, device)
    if args.h_cycles is not None:
        old = model.model.H_cycles
        model.model.H_cycles = args.h_cycles
        print(f"   OVERRIDE H_cycles {old} -> {args.h_cycles}  ([3L1H]x{args.h_cycles} recurrence)\n", flush=True)
    domains = [d.strip() for d in args.domains.split(",") if d.strip()]
    summary = {}
    for dom in domains:
        ds = load_dataset("xlangai/BRIGHT", "documents", split=dom)
        doc_ids = [str(d["id"]) for d in ds]
        n_corpus = len(doc_ids)
        # resumable: skip encode if table already complete
        if dom in db.table_names() and db.open_table(dom).count_rows() == n_corpus:
            tbl = db.open_table(dom)
            print(f"  [{dom}] LanceDB table complete ({n_corpus} docs) -> skip encode", flush=True)
        else:
            print(f"  [{dom}] encoding {n_corpus} docs ...", flush=True)
            tbl = build_table(db, dom, [(str(d["id"]), d["content"]) for d in ds],
                              tok, model, args.batch_size, args.max_length, device)

        # RAW query + gold/excluded ids come from BRIGHT's own examples split (canonical, reproducible).
        ex = load_dataset("xlangai/BRIGHT", "examples", split=dom)
        qids, raws, qrels, excl_by_id = [], [], {}, {}
        for e in ex:
            qid = str(e["id"])
            gold = {str(g): 1 for g in (e.get("gold_ids") or [])}
            if not gold:
                continue
            qids.append(qid); raws.append(e["query"]); qrels[qid] = gold
            # BRIGHT "excluded"/ignored docs: drop from candidate pool for THIS query before scoring.
            excl_by_id[qid] = set(str(x) for x in (e.get("excluded_ids") or []))

        # REWRITE queries (optional): an LLM-rewritten query per id, joined by id.
        rwqs = None
        if args.rewrite_data:
            rw = json.load(open(os.path.join(args.rewrite_data, f"{dom}_queries.json")))
            rw_by_id = {str(q["id"]): q["query"] for q in rw}
            rwqs = [rw_by_id.get(qid, raws[i]) for i, qid in enumerate(qids)]

        def score(texts):
            with torch.inference_mode():
                qe = encode06b(model, tok, texts, args.max_length, device, "", args.batch_size)
            run = {}
            for qi, qid in enumerate(qids):
                excl = excl_by_id[qid]
                # over-fetch top_k, then remove excluded -> clean ranked pool (NDCG@<=100 well-defined)
                hits = tbl.search(qe[qi]).metric("cosine").limit(args.top_k).select(["id"]).to_list()
                run[qid] = {h["id"]: 1.0 / (1.0 + h["_distance"])
                            for h in hits if h["id"] not in excl and h["id"] != "N/A"}
            return calculate_metrics(run, qrels)

        summary[dom] = {"raw": score(raws), "n_q": len(qids), "n_corpus": n_corpus}
        if rwqs is not None:
            mrgs = [f"{raws[i]}\n\n{rwqs[i]}" for i in range(len(qids))]
            summary[dom]["rewrite"] = score(rwqs)
            summary[dom]["merged"] = score(mrgs)
        s = summary[dom]
        extra = (f"  rewrite={s['rewrite']['NDCG@10']:.4f}  merged={s['merged']['NDCG@10']:.4f}"
                 if "rewrite" in s else "")
        print(f"  [{dom}] NDCG@10  raw={s['raw']['NDCG@10']:.4f}{extra}  (q={len(qids)}, corpus={n_corpus})\n", flush=True)

    have_rw = any("rewrite" in summary[d] for d in summary)
    print("=" * 68)
    hdr = f"{'domain':<24}{'raw':>9}" + (f"{'rewrite':>9}{'merged':>9}" if have_rw else "") + "   (NDCG@10)"
    print(hdr); print("-" * 68)
    for dom in domains:
        if dom in summary:
            s = summary[dom]
            row = f"{dom:<24}{s['raw']['NDCG@10']:>9.4f}"
            if have_rw and "rewrite" in s:
                row += f"{s['rewrite']['NDCG@10']:>9.4f}{s['merged']['NDCG@10']:>9.4f}"
            print(row)
    print("-" * 68)
    mr = float(np.mean([summary[d]["raw"]["NDCG@10"] for d in summary]))
    means = {"raw": mr}
    line = f"{'MEAN NDCG@10':<24}{mr:>9.4f}"
    if have_rw:
        mw = float(np.mean([summary[d]["rewrite"]["NDCG@10"] for d in summary if "rewrite" in summary[d]]))
        mm = float(np.mean([summary[d]["merged"]["NDCG@10"] for d in summary if "merged" in summary[d]]))
        means.update(rewrite=mw, merged=mm)
        line += f"{mw:>9.4f}{mm:>9.4f}"
    print(line)
    out = f"bright_hrm_lancedb_{tag}.json"
    json.dump({"checkpoint": args.checkpoint, "mean_ndcg10": means, "domains": summary},
              open(out, "w"), indent=2)
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
