"""Build STaRK-Prime (129k nodes, 8.1M edges) and MultiHop-RAG (609 news articles + metadata) for c002."""
import ast
import collections
import json
from pathlib import Path
import pickle
import random
import re

from huggingface_hub import hf_hub_download
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SEED = 42


def write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def write_ids(path: Path, qids):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(qids) + "\n", encoding="utf-8")


def _clean(s: str, max_chars: int = 4000) -> str:
    s = re.sub(r"[ \t]+", " ", (s or "").replace("\r\n", "\n").replace("\r", "\n"))
    s = re.sub(r"\n{3,}", "\n\n", s).strip()
    return s[:max_chars] if max_chars and len(s) > max_chars else s


def _format_prime_node(info: dict, ntype: str) -> str:
    parts = [f"Type: {ntype}"]
    if info.get("source"):
        parts.append(f"Source: {info['source']}")
    det = info.get("details")
    if isinstance(det, dict):
        skip = {"query", "_id", "_score", "mondo_id", "group_id_bert", "group_name_bert", "genomic_pos"}
        for k, v in det.items():
            if k in skip or v is None:
                continue
            if isinstance(v, float) and np.isnan(v):
                continue
            sv = str(v).strip()
            if not sv or sv.lower() == "nan":
                continue
            parts.append(f"{k}: {sv[:800]}")
    elif det is not None:
        sv = str(det).strip()
        if sv and sv.lower() != "nan":
            parts.append(sv[:2000])
    return _clean("\n".join(parts), max_chars=3500)


def build_stark_prime():
    print("=== Building STaRK-Prime ===", flush=True)
    out = DATA / "stark_prime"
    proc = out / "processed"
    assert proc.exists(), f"Missing {proc}"

    ni = pickle.load(open(proc / "node_info.pkl", "rb"))
    ntd = pickle.load(open(proc / "node_type_dict.pkl", "rb"))
    etd = pickle.load(open(proc / "edge_type_dict.pkl", "rb"))
    nt = torch.load(proc / "node_types.pt", weights_only=False).numpy().astype(np.int16)
    ei = torch.load(proc / "edge_index.pt", weights_only=False).numpy().astype(np.int32)
    et = torch.load(proc / "edge_types.pt", weights_only=False).numpy().astype(np.int16)

    n_nodes = len(ni)
    corpus_rows = []
    for i in range(n_nodes):
        info = ni[i]
        ntype = ntd[int(nt[i])]
        name = str(info.get("name") or info.get("id") or f"node_{i}").strip()
        corpus_rows.append({
            "doc_id": f"sp_{i}",
            "title": name,
            "text": _format_prime_node(info, ntype),
            "meta": {"node_type": ntype, "source": str(info.get("source") or "")},
        })
    write_jsonl(out / "corpus.jsonl", corpus_rows)

    # Build fast undirected CSR adjacency so `neighbors` works seamlessly in both edge directions
    src = np.concatenate([ei[0], ei[1]])
    dst = np.concatenate([ei[1], ei[0]])
    etype = np.concatenate([et, et])
    order = np.argsort(src, kind="mergesort")
    src, dst, etype = src[order], dst[order], etype[order]
    counts = np.bincount(src, minlength=n_nodes)
    indptr = np.zeros(n_nodes + 1, dtype=np.int64)
    np.cumsum(counts, out=indptr[1:])
    np.savez(
        out / "graph.npz",
        indptr=indptr,
        indices=dst.astype(np.int32),
        edge_types=etype.astype(np.int16),
        node_types=nt.astype(np.int16),
    )

    schema = {
        "has_graph": True,
        "node_types": [ntd[k] for k in sorted(ntd)],
        "edge_types": [etd[k] for k in sorted(etd)],
        "meta_fields": ["node_type", "source"],
        "description": (
            "Biomedical Knowledge Base (PrimeKG, 129,375 entities, 8.1M edges).\n"
            f"Node types: {', '.join(ntd[k] for k in sorted(ntd))}.\n"
            f"Edge types (undirected): {', '.join(etd[k] for k in sorted(etd))}."
        ),
    }
    (out / "schema.json").write_text(json.dumps(schema, indent=2), encoding="utf-8")

    # Official splits: test.index (2,801) + test-0.1.index (280) + human (98)
    df = pd.read_csv(hf_hub_download("snap-stanford/stark", "qa/prime/stark_qa/stark_qa.csv", repo_type="dataset"))
    test_ids = [int(x) for x in open(hf_hub_download("snap-stanford/stark", "qa/prime/split/test.index", repo_type="dataset")).read().split() if x.strip()]
    t01_ids = set(int(x) for x in open(hf_hub_download("snap-stanford/stark", "qa/prime/split/test-0.1.index", repo_type="dataset")).read().split() if x.strip())
    df_by_id = df.set_index("id")

    queries = []
    ablation_qids = []
    by_atype = collections.defaultdict(list)
    for qid_int in test_ids:
        r = df_by_id.loc[qid_int]
        ans = [int(a) for a in ast.literal_eval(r["answer_ids"]) if 0 <= int(a) < n_nodes]
        if not ans:
            continue
        primary_type = ntd[int(nt[ans[0]])]
        qid = f"sp-{qid_int:05d}"
        queries.append({
            "qid": qid,
            "benchmark": "stark_prime",
            "qtype": primary_type,
            "question": str(r["query"]).strip(),
            "gold": [f"sp_{a}" for a in ans],
            "hard_negatives": [],
            "answers": [corpus_rows[a]["title"] for a in ans],
            "meta": {"orig_id": qid_int, "is_test01": qid_int in t01_ids, "n_gold": len(ans)},
        })
        if qid_int in t01_ids:
            ablation_qids.append(qid)
            by_atype[primary_type].append(qid)

    write_jsonl(out / "queries.jsonl", queries)
    write_ids(out / "ablation_qids.txt", ablation_qids)  # Official test-0.1 (280)

    # Stratified 30-query pilot from official test-0.1
    rng = random.Random(SEED)
    pilot_qids = []
    for k in sorted(by_atype):
        pool = sorted(by_atype[k])
        pilot_qids.extend(rng.sample(pool, min(4, len(pool))))
    pilot_qids = pilot_qids[:30]
    write_ids(out / "pilot_qids.txt", pilot_qids)
    print(f"STaRK-Prime: corpus={len(corpus_rows)}, edges={len(dst)//2}, queries={len(queries)}, test01={len(ablation_qids)}, pilot={len(pilot_qids)}", flush=True)


def build_multihop_rag():
    print("=== Building MultiHop-RAG ===", flush=True)
    out = DATA / "multihop_rag"
    out.mkdir(parents=True, exist_ok=True)
    mq = json.load(open(hf_hub_download("yixuantt/MultiHopRAG", "MultiHopRAG.json", repo_type="dataset")))
    mc = json.load(open(hf_hub_download("yixuantt/MultiHopRAG", "corpus.json", repo_type="dataset")))

    url_to_id, title_to_id = {}, {}
    corpus_rows = []
    sources, categories = set(), set()
    for i, c in enumerate(mc):
        did = f"mhr_{i:04d}"
        url = (c.get("url") or "").strip()
        title = (c.get("title") or "").strip()
        src = (c.get("source") or "").strip()
        cat = (c.get("category") or "").strip()
        pub = str(c.get("published_at") or "").strip()[:10]  # YYYY-MM-DD
        auth = str(c.get("author") or "").strip()
        if url:
            url_to_id[url] = did
        if title:
            title_to_id[title] = did
        if src:
            sources.add(src)
        if cat:
            categories.add(cat)
        meta_hdr = f"[Source: {src} | Date: {pub} | Category: {cat} | Author: {auth}]\n"
        corpus_rows.append({
            "doc_id": did,
            "title": title,
            "text": _clean(meta_hdr + (c.get("body") or ""), max_chars=8000),
            "meta": {"source": src, "published_at": pub, "category": cat, "author": auth},
        })
    write_jsonl(out / "corpus.jsonl", corpus_rows)

    schema = {
        "has_graph": False,
        "node_types": [],
        "edge_types": [],
        "meta_fields": ["source", "published_at", "category", "author"],
        "description": (
            f"News article corpus ({len(corpus_rows)} articles, 2023) with structured metadata.\n"
            f"Metadata fields for filter_meta(ref, field, value, op): source, published_at (YYYY-MM-DD, supports gte/lte/eq), category, author.\n"
            f"Categories: {', '.join(sorted(categories))}.\n"
            f"Top sources: {', '.join(sorted(sources)[:15])}."
        ),
    }
    (out / "schema.json").write_text(json.dumps(schema, indent=2), encoding="utf-8")

    # Build 1,000 stratified non-null queries (comparison, inference, temporal)
    by_type = collections.defaultdict(list)
    for idx, q in enumerate(mq):
        evs = q.get("evidence_list") or []
        if not evs:
            continue
        gold = []
        for e in evs:
            did = url_to_id.get((e.get("url") or "").strip()) or title_to_id.get((e.get("title") or "").strip())
            if did and did not in gold:
                gold.append(did)
        if not gold:
            continue
        qt = q.get("question_type", "other")
        row = {
            "qid": f"mhr-{idx:04d}",
            "benchmark": "multihop_rag",
            "qtype": qt,
            "question": str(q["query"]).strip(),
            "gold": gold,
            "hard_negatives": [],
            "answers": [str(q.get("answer", ""))],
            "meta": {"n_gold": len(gold)},
        }
        by_type[qt].append(row)

    rng = random.Random(SEED)
    selected, ablation_qids, pilot_qids = [], [], []
    per_type_main = {"comparison_query": 400, "inference_query": 300, "temporal_query": 300}
    for qt in sorted(per_type_main):
        pool = sorted(by_type[qt], key=lambda x: x["qid"])
        chosen = rng.sample(pool, min(per_type_main[qt], len(pool)))
        selected.extend(chosen)
        ablation_qids.extend(r["qid"] for r in chosen[:100])
        pilot_qids.extend(r["qid"] for r in chosen[:10])

    write_jsonl(out / "queries.jsonl", selected)
    write_ids(out / "ablation_qids.txt", ablation_qids)
    write_ids(out / "pilot_qids.txt", pilot_qids)
    print(f"MultiHop-RAG: corpus={len(corpus_rows)}, queries={len(selected)}, ablation={len(ablation_qids)}, pilot={len(pilot_qids)}", flush=True)


if __name__ == "__main__":
    build_stark_prime()
    build_multihop_rag()
    print("DONE", flush=True)
