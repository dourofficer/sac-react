"""Build STaRK-MAG (1.87M nodes, 19.9M edges) and STaRK-Amazon (1.03M nodes, 5.38M edges) for c002."""
import ast
import collections
import json
import os
from pathlib import Path
import pickle
import random
import re

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def _find_stark_snapshot() -> Path:
    if os.environ.get("STARK_SNAPSHOT_DIR"):
        return Path(os.environ["STARK_SNAPSHOT_DIR"])
    hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "hub"
    snaps = sorted((hub / "datasets--snap-stanford--stark" / "snapshots").glob("*"))
    if snaps:
        return snaps[-1]
    raise FileNotFoundError(
        "Set STARK_SNAPSHOT_DIR to your local snap-stanford/stark snapshot directory."
    )


SNAP = _find_stark_snapshot() if (os.environ.get("STARK_SNAPSHOT_DIR") or (Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "hub/datasets--snap-stanford--stark/snapshots").exists()) else None
SEED = 42


def _clean(s: str, max_chars: int = 2000) -> str:
    s = re.sub(r"[ \t]+", " ", (s or "").replace("\r\n", "\n").replace("\r", "\n"))
    s = re.sub(r"\n{3,}", "\n\n", s).strip()
    return s[:max_chars] if max_chars and len(s) > max_chars else s


def _s(v) -> str:
    if v is None:
        return ""
    if isinstance(v, float) and np.isnan(v):
        return ""
    sv = str(v).strip()
    return "" if sv in ("", "-1", "nan", "None") else sv


def _save_csr(out: Path, n_nodes: int, ei: np.ndarray, et: np.ndarray, nt: np.ndarray):
    # Undirected CSR adjacency so `neighbors()` traverses both directions seamlessly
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


def build_stark_mag():
    print("=== Building STaRK-MAG ===", flush=True)
    out = DATA / "stark_mag"
    proc = out / "processed"
    assert proc.exists(), f"Missing {proc}"

    ntd = pickle.load(open(proc / "node_type_dict.pkl", "rb"))
    etd_raw = pickle.load(open(proc / "edge_type_dict.pkl", "rb"))
    # Normalize verbose MAG edge names: "author___writes___paper" -> "writes"
    etd = {}
    for k, v in etd_raw.items():
        parts = v.split("___")
        etd[k] = parts[1] if len(parts) == 3 else v

    nt = torch.load(proc / "node_types.pt", weights_only=False).numpy().astype(np.int16)
    ei = torch.load(proc / "edge_index.pt", weights_only=False).numpy().astype(np.int32)
    et = torch.load(proc / "edge_types.pt", weights_only=False).numpy().astype(np.int16)
    ni = pickle.load(open(proc / "node_info.pkl", "rb"))
    n_nodes = len(nt)
    assert len(ni) == n_nodes

    # Stream corpus.jsonl to keep memory low
    titles = {}
    with (out / "corpus.jsonl").open("w", encoding="utf-8") as f:
        for i in range(n_nodes):
            info = ni[i]
            ntype = ntd[int(nt[i])]
            if ntype == "paper":
                title = _s(info.get("title")) or _s(info.get("OriginalTitle")) or f"paper_{i}"
                year = _s(info.get("Year"))
                if year and "." in year:
                    year = year.split(".")[0]
                venue = _s(info.get("JournalDisplayName")) or _s(info.get("ConferenceSeriesDisplayName")) or _s(info.get("OriginalVenue"))
                pub = _s(info.get("Publisher"))
                abst = _s(info.get("abstract"))
                parts = [f"Type: paper"]
                if year:
                    parts.append(f"Year: {year}")
                if venue:
                    parts.append(f"Venue: {venue}")
                if pub:
                    parts.append(f"Publisher: {pub}")
                if abst:
                    parts.append(f"Abstract: {abst[:1500]}")
                text = _clean("\n".join(parts), max_chars=2000)
                meta = {"node_type": "paper", "year": year, "venue": venue}
            else:
                title = _s(info.get("DisplayName")) or f"{ntype}_{i}"
                pc = _s(info.get("PaperCount"))
                cc = _s(info.get("CitationCount"))
                text = f"Type: {ntype} | Name: {title}"
                if pc:
                    text += f" | Papers: {pc}"
                if cc:
                    text += f" | Citations: {cc}"
                meta = {"node_type": ntype}
            if ntype == "paper":
                titles[i] = title
            f.write(json.dumps({"doc_id": f"sm_{i}", "title": title, "text": text, "meta": meta}, ensure_ascii=False) + "\n")

    del ni
    _save_csr(out, n_nodes, ei, et, nt)

    node_type_list = [ntd[k] for k in sorted(ntd)]
    edge_type_list = [etd[k] for k in sorted(etd)]
    schema = {
        "has_graph": True,
        "node_types": node_type_list,
        "edge_types": edge_type_list,
        "meta_fields": ["node_type", "year", "venue"],
        "description": (
            f"Academic Knowledge Base (MAG, {n_nodes:,} entities: 700k papers, 1.1M authors, 59k fields_of_study, 8.7k institutions; 19.9M edges).\n"
            f"Node types: {', '.join(node_type_list)}.\n"
            f"Edge types (undirected): {', '.join(edge_type_list)} "
            "(affiliated_with: author<->institution; writes: author<->paper; has_topic: paper<->field_of_study; cites: paper<->paper).\n"
            "Metadata fields for filter_meta(ref, field, value, op): node_type, year (YYYY, supports gte/lte/eq), venue (supports contains/eq)."
        ),
    }
    (out / "schema.json").write_text(json.dumps(schema, indent=2), encoding="utf-8")

    df = pd.read_csv(SNAP / "qa/mag/stark_qa/stark_qa.csv").set_index("id")
    test_ids = [int(x) for x in (SNAP / "qa/mag/split/test.index").read_text().split() if x.strip()]
    t01_ids = set(int(x) for x in (SNAP / "qa/mag/split/test-0.1.index").read_text().split() if x.strip())

    queries, ablation_qids = [], []
    for qid_int in test_ids:
        r = df.loc[qid_int]
        ans = [int(a) for a in ast.literal_eval(r["answer_ids"]) if 0 <= int(a) < n_nodes]
        if not ans:
            continue
        qid = f"sm-{qid_int:05d}"
        qtype = "single_gold" if len(ans) == 1 else ("small_set" if len(ans) <= 5 else "large_set")
        queries.append({
            "qid": qid,
            "benchmark": "stark_mag",
            "qtype": qtype,
            "question": str(r["query"]).strip(),
            "gold": [f"sm_{a}" for a in ans],
            "hard_negatives": [],
            "answers": [titles.get(a, f"node_{a}") for a in ans],
            "meta": {"orig_id": qid_int, "is_test01": qid_int in t01_ids, "n_gold": len(ans)},
        })
        if qid_int in t01_ids:
            ablation_qids.append(qid)

    with (out / "queries.jsonl").open("w", encoding="utf-8") as f:
        for q in queries:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")
    (out / "ablation_qids.txt").write_text("\n".join(ablation_qids) + "\n", encoding="utf-8")

    # Deterministic 30-query pilot from official test-0.1
    rng = random.Random(SEED)
    pilot_qids = rng.sample(sorted(ablation_qids), min(30, len(ablation_qids)))
    (out / "pilot_qids.txt").write_text("\n".join(pilot_qids) + "\n", encoding="utf-8")
    print(f"STaRK-MAG: corpus={n_nodes}, edges={ei.shape[1]}, queries={len(queries)}, test01={len(ablation_qids)}, pilot={len(pilot_qids)}", flush=True)


def build_stark_amazon():
    print("=== Building STaRK-Amazon ===", flush=True)
    out = DATA / "stark_amazon"
    proc = out / "processed"
    assert proc.exists(), f"Missing {proc}"

    ntd = pickle.load(open(proc / "node_type_dict.pkl", "rb"))
    etd = pickle.load(open(proc / "edge_type_dict.pkl", "rb"))
    nt = torch.load(proc / "node_types.pt", weights_only=False).numpy().astype(np.int16)
    ei = torch.load(proc / "edge_index.pt", weights_only=False).numpy().astype(np.int32)
    et = torch.load(proc / "edge_types.pt", weights_only=False).numpy().astype(np.int16)
    ni = pickle.load(open(proc / "node_info.pkl", "rb"))
    n_nodes = len(nt)
    assert len(ni) == n_nodes

    titles = {}
    with (out / "corpus.jsonl").open("w", encoding="utf-8") as f:
        for i in range(n_nodes):
            info = ni[i]
            ntype = ntd[int(nt[i])]
            if ntype == "product":
                title = _s(info.get("title")) or f"product_{i}"
                brand = _s(info.get("brand"))
                gcat = _s(info.get("global_category"))
                cats = info.get("category") or []
                cat_str = ", ".join(str(c) for c in cats[:6]) if isinstance(cats, list) else _s(cats)
                price = _s(info.get("price"))
                parts = [f"Type: product"]
                if brand:
                    parts.append(f"Brand: {brand}")
                if gcat:
                    parts.append(f"Category: {gcat}" + (f" ({cat_str})" if cat_str else ""))
                if price:
                    parts.append(f"Price: {price}")
                feats = info.get("feature") or []
                if isinstance(feats, list) and feats:
                    parts.append("Features: " + "; ".join(_s(x)[:160] for x in feats[:5] if _s(x)))
                desc = info.get("description") or []
                if isinstance(desc, list) and desc:
                    dstr = " ".join(_s(x) for x in desc[:3] if _s(x))
                else:
                    dstr = _s(desc)
                if dstr:
                    parts.append(f"Description: {dstr[:600]}")
                revs = info.get("review") or []
                if isinstance(revs, list) and revs:
                    rs = []
                    for rv in revs[:4]:
                        if isinstance(rv, dict):
                            sm = _s(rv.get("summary"))
                            tx = _s(rv.get("reviewText"))
                            line = f"{sm}: {tx[:200]}" if sm else tx[:200]
                            if line.strip():
                                rs.append(line.strip())
                    if rs:
                        parts.append("Reviews: " + " | ".join(rs))
                text = _clean("\n".join(parts), max_chars=2200)
                meta = {"node_type": "product", "brand": brand, "category": gcat, "price": price}
                titles[i] = title
            else:
                key = f"{ntype}_name"
                title = _s(info.get(key)) or _s(info.get("name")) or f"{ntype}_{i}"
                text = f"Type: {ntype} | Name: {title}"
                meta = {"node_type": ntype}
            f.write(json.dumps({"doc_id": f"sa_{i}", "title": title, "text": text, "meta": meta}, ensure_ascii=False) + "\n")

    del ni
    _save_csr(out, n_nodes, ei, et, nt)

    node_type_list = [ntd[k] for k in sorted(ntd)]
    edge_type_list = [etd[k] for k in sorted(etd)]
    schema = {
        "has_graph": True,
        "node_types": node_type_list,
        "edge_types": edge_type_list,
        "meta_fields": ["node_type", "brand", "category", "price"],
        "description": (
            f"E-Commerce Product Knowledge Base (Amazon, {n_nodes:,} entities: 957k products, 75k brands, 1.4k categories, 1.7k colors; 5.38M edges).\n"
            f"Node types: {', '.join(node_type_list)}.\n"
            f"Edge types (undirected): {', '.join(edge_type_list)} "
            "(also_buy: product<->product; also_view: product<->product; has_brand: product<->brand; has_category: product<->category; has_color: product<->color).\n"
            "Metadata fields for filter_meta(ref, field, value, op): node_type, brand, category, price."
        ),
    }
    (out / "schema.json").write_text(json.dumps(schema, indent=2), encoding="utf-8")

    df = pd.read_csv(SNAP / "qa/amazon/stark_qa/stark_qa.csv").set_index("id")
    test_ids = [int(x) for x in (SNAP / "qa/amazon/split/test.index").read_text().split() if x.strip()]
    t01_ids = set(int(x) for x in (SNAP / "qa/amazon/split/test-0.1.index").read_text().split() if x.strip())

    queries, ablation_qids = [], []
    for qid_int in test_ids:
        r = df.loc[qid_int]
        ans = [int(a) for a in ast.literal_eval(r["answer_ids"]) if 0 <= int(a) < n_nodes]
        if not ans:
            continue
        qid = f"sa-{qid_int:05d}"
        qtype = "single_gold" if len(ans) == 1 else ("small_set" if len(ans) <= 5 else "large_set")
        queries.append({
            "qid": qid,
            "benchmark": "stark_amazon",
            "qtype": qtype,
            "question": str(r["query"]).strip(),
            "gold": [f"sa_{a}" for a in ans],
            "hard_negatives": [],
            "answers": [titles.get(a, f"node_{a}") for a in ans],
            "meta": {"orig_id": qid_int, "is_test01": qid_int in t01_ids, "n_gold": len(ans)},
        })
        if qid_int in t01_ids:
            ablation_qids.append(qid)

    with (out / "queries.jsonl").open("w", encoding="utf-8") as f:
        for q in queries:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")
    (out / "ablation_qids.txt").write_text("\n".join(ablation_qids) + "\n", encoding="utf-8")

    rng = random.Random(SEED)
    pilot_qids = rng.sample(sorted(ablation_qids), min(30, len(ablation_qids)))
    (out / "pilot_qids.txt").write_text("\n".join(pilot_qids) + "\n", encoding="utf-8")
    print(f"STaRK-Amazon: corpus={n_nodes}, edges={ei.shape[1]}, queries={len(queries)}, test01={len(ablation_qids)}, pilot={len(pilot_qids)}", flush=True)


if __name__ == "__main__":
    build_stark_mag()
    build_stark_amazon()
    print("DONE", flush=True)
