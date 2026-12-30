"""Resumable multi-method experiment runner sharing one retrieval Env per corpus.

Usage:
  python runner.py --corpus quest --split pilot --methods fixed:0 react_accum:6 llmcompiler:6 dag_sac:6 full_sac:6 \
      --model qwen3.5-9b --tag pilot_qwen9b --workers 24
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import threading
import time

from controllers import ALL_METHODS, run_controller
from env import DATA, Env, ROOT


def load_clean(path: Path):
    rows = {}
    if path.exists():
        for line in path.open("r", encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("stop_reason") != "llm_error":
                rows[r["qid"]] = r
        tmp = path.with_suffix(".tmp.jsonl")
        with tmp.open("w", encoding="utf-8") as f:
            for r in rows.values():
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        tmp.replace(path)
    return rows


def load_queries(corpus: str, split: str, limit: int = None):
    q_path = DATA / corpus / "queries.jsonl"
    all_q = [json.loads(l) for l in q_path.open("r", encoding="utf-8")]
    if split == "full":
        selected = all_q
    elif split in ("ablation", "pilot"):
        ids_path = DATA / corpus / f"{split}_qids.txt"
        keep = set(ids_path.read_text(encoding="utf-8").split())
        selected = [q for q in all_q if q["qid"] in keep]
    else:
        raise ValueError(f"unknown split {split}")
    return selected[:limit] if limit else selected


def quick_ndcg20(gold, top20):
    import math
    g = set(gold)
    if not g:
        return 0.0
    dcg = sum(1.0 / math.log2(r + 2) for r, d in enumerate(top20[:20]) if d in g)
    idcg = sum(1.0 / math.log2(r + 2) for r in range(min(len(g), 20)))
    return dcg / idcg if idcg else 0.0


def run_one_spec(env, questions, corpus, method, budget, model, thinking, out_dir: Path, workers: int):
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{corpus}__{method}_b{budget}.jsonl"
    done = load_clean(out)
    pending = [q for q in questions if q["qid"] not in done]
    qmap = {q["qid"]: q for q in questions}

    ndcg_sum = sum(quick_ndcg20(qmap[qid]["gold"], r["final_top20"]) for qid, r in done.items() if qid in qmap)
    n_done = sum(1 for qid in done if qid in qmap)
    if not pending:
        print(f"[{corpus}:{method}_b{budget}] ALREADY DONE n={n_done} nDCG@20={ndcg_sum/max(n_done,1):.3f}", flush=True)
        return

    lock = threading.Lock()
    stats = {"n": n_done, "ndcg": ndcg_sum, "err": 0}
    t0 = time.time()

    def work(q):
        row = run_controller(env, q, method=method, budget=budget, model=model, enable_thinking=thinking)
        with lock:
            with out.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            stats["n"] += 1
            stats["ndcg"] += quick_ndcg20(q["gold"], row["final_top20"])
            stats["err"] += int(row["stop_reason"] == "llm_error")
            if stats["n"] % 50 == 0 or stats["n"] == len(questions):
                print(f"[{corpus}:{method}_b{budget}] {stats['n']}/{len(questions)} "
                      f"nDCG@20={stats['ndcg']/stats['n']:.3f} llm_err={stats['err']} {time.time()-t0:.0f}s",
                      flush=True)

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(work, pending))
    print(f"[{corpus}:{method}_b{budget}] DONE n={stats['n']} nDCG@20={stats['ndcg']/max(stats['n'],1):.3f} "
          f"llm_err={stats['err']} ({time.time()-t0:.0f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", choices=["quest", "excluir", "fanoutqa", "multihop", "stark_prime", "stark_mag", "stark_amazon", "multihop_rag"], required=True)
    ap.add_argument("--split", choices=["pilot", "ablation", "full"], default="pilot")
    ap.add_argument("--methods", nargs="+", required=True, help="method:budget pairs, e.g. full_sac:6")
    ap.add_argument("--model", default="qwen3.5-9b")
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--tag", default="exp1")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--concurrent-methods", type=int, default=3)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    specs = []
    for item in args.methods:
        m, b = item.split(":")
        assert m in ALL_METHODS, f"Unknown method {m}"
        specs.append((m, int(b)))

    questions = load_queries(args.corpus, args.split, args.limit)
    out_dir = ROOT / "runs" / args.tag
    env = Env(args.corpus)

    # Run up to `concurrent_methods` method threads sharing this Env
    sem = threading.Semaphore(args.concurrent_methods)

    def launch(m, b):
        with sem:
            run_one_spec(env, questions, args.corpus, m, b, args.model, args.thinking, out_dir, args.workers)

    threads = [threading.Thread(target=launch, args=(m, b)) for m, b in specs]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print(f"=== RUNNER COMPLETE ({args.corpus} / {args.tag}) ===", flush=True)


if __name__ == "__main__":
    main()
