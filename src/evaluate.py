"""Unified evaluator for Campaign 002.

Computes identical metrics across all 5 benchmarks (QUEST, ExcluIR, FanOutQA, 2Wiki-BC, MuSiQue-2h):
  - nDCG@20   (Primary ranking & retrieval quality, normalized by IDCG@20)
  - R-Prec    (Primary exact-set accuracy = |G ∩ Top_|G|| / |G|)
  - Recall@20 (Secondary completeness = |G ∩ Top_20| / |G|)
  - Unified cost & reliability: llm_calls, prompt_tokens, completion_tokens, retrieval_calls,
    invalid_rate (%), latency_p50 / latency_p95.
  - Paired bootstrap 95% CIs (10,000 resamples, seed 0) and paired permutation p-values.
"""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

import numpy as np

from env import DATA, ROOT

BENCHMARKS = ("stark_prime", "stark_mag", "stark_amazon", "multihop_rag", "excluir", "quest", "fanoutqa", "2wiki_bc", "musique_2h")
CORPORA = ("stark_prime", "stark_mag", "stark_amazon", "multihop_rag", "excluir", "quest", "fanoutqa", "multihop")


def ndcg_at_k(gold, ranked, k=20) -> float:
    g = set(gold)
    if not g:
        return 0.0
    dcg = sum(1.0 / math.log2(r + 2) for r, d in enumerate(ranked[:k]) if d in g)
    idcg = sum(1.0 / math.log2(r + 2) for r in range(min(len(g), k)))
    return dcg / idcg if idcg else 0.0


def r_precision(gold, ranked) -> float:
    g = set(gold)
    if not g:
        return 0.0
    r = len(g)
    return len(g.intersection(ranked[:r])) / r


def recall_at_k(gold, ranked, k=20) -> float:
    g = set(gold)
    if not g:
        return 0.0
    return len(g.intersection(ranked[:k])) / len(g)


def score_row(q: dict, run: dict) -> dict:
    gold = q["gold"]
    top = run.get("final_top20") or []
    pooled = run.get("pooled_top20") or top
    tiered = list(top)
    seen = set(tiered)
    for d in pooled:
        if d not in seen and len(tiered) < 20:
            tiered.append(d)
            seen.add(d)
    snaps = run.get("snapshots") or []
    is_static = run.get("method") in ("fixed", "rewoo")
    anytime = {}
    for t in (1, 2, 3, 6):
        pred = top if is_static else (snaps[min(t - 1, len(snaps) - 1)] if snaps else [])
        anytime[f"ndcg_t{t}"] = ndcg_at_k(gold, pred, 20)
    return {
        "qid": q["qid"],
        "benchmark": q["benchmark"],
        "qtype": q["qtype"],
        "ndcg20": ndcg_at_k(gold, top, 20),
        "rprec": r_precision(gold, top),
        "recall20": recall_at_k(gold, top, 20),
        "t_ndcg20": ndcg_at_k(gold, tiered, 20),
        "t_rprec": r_precision(gold, tiered),
        "t_recall20": recall_at_k(gold, tiered, 20),
        "p_ndcg20": ndcg_at_k(gold, pooled, 20),
        "p_rprec": r_precision(gold, pooled),
        "p_recall20": recall_at_k(gold, pooled, 20),
        **anytime,
        "llm_calls": run.get("llm_calls", 0),
        "prompt_tokens": run.get("prompt_tokens", 0),
        "completion_tokens": run.get("completion_tokens", 0),
        "retrieval_calls": run.get("retrieval_calls", 0),
        "invalid": int(run.get("n_errors", 0) > 0),
        "latency_s": run.get("latency_s", 0.0),
        "llm_error": int(run.get("stop_reason") == "llm_error"),
    }


def aggregate(rows):
    if not rows:
        return None
    lat = [r["latency_s"] for r in rows]
    return {
        "n": len(rows),
        "ndcg20": float(np.mean([r["ndcg20"] for r in rows])),
        "rprec": float(np.mean([r["rprec"] for r in rows])),
        "recall20": float(np.mean([r["recall20"] for r in rows])),
        "t_ndcg20": float(np.mean([r["t_ndcg20"] for r in rows])),
        "t_rprec": float(np.mean([r["t_rprec"] for r in rows])),
        "t_recall20": float(np.mean([r["t_recall20"] for r in rows])),
        "p_ndcg20": float(np.mean([r["p_ndcg20"] for r in rows])),
        "p_recall20": float(np.mean([r["p_recall20"] for r in rows])),
        "ndcg_t1": float(np.mean([r["ndcg_t1"] for r in rows])),
        "ndcg_t2": float(np.mean([r["ndcg_t2"] for r in rows])),
        "ndcg_t3": float(np.mean([r["ndcg_t3"] for r in rows])),
        "ndcg_t6": float(np.mean([r["ndcg_t6"] for r in rows])),
        "llm_calls": float(np.mean([r["llm_calls"] for r in rows])),
        "prompt_tokens": float(np.mean([r["prompt_tokens"] for r in rows])),
        "completion_tokens": float(np.mean([r["completion_tokens"] for r in rows])),
        "retrieval_calls": float(np.mean([r["retrieval_calls"] for r in rows])),
        "invalid_rate": float(np.mean([r["invalid"] for r in rows])),
        "llm_errors": int(sum(r["llm_error"] for r in rows)),
        "latency_p50": float(np.percentile(lat, 50)),
        "latency_p95": float(np.percentile(lat, 95)),
    }


def paired_test(a_map: dict, b_map: dict, metric: str, n_boot: int = 10000, seed: int = 0):
    common = sorted(a_map.keys() & b_map.keys())
    if not common:
        return None
    delta = np.array([a_map[i][metric] - b_map[i][metric] for i in common], dtype=np.float64)
    n = len(delta)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot = delta[idx].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    # Two-sided paired sign-flip permutation test
    obs = abs(delta.mean())
    signs = rng.choice([-1.0, 1.0], size=(n_boot, n))
    perm = np.abs((signs * delta).mean(axis=1))
    pval = float((np.sum(perm >= obs - 1e-12) + 1) / (n_boot + 1))
    return {"n": n, "diff": float(delta.mean()), "ci95": [float(lo), float(hi)], "p": pval}


def load_all_queries():
    qmap = {}
    for c in CORPORA:
        p = DATA / c / "queries.jsonl"
        if p.exists():
            for line in p.open("r", encoding="utf-8"):
                q = json.loads(line)
                qmap[q["qid"]] = q
    return qmap


def evaluate_dir(runs_dir: Path, out_dir: Path):
    qmap = load_all_queries()
    # Group scored rows by method_key (e.g. full_sac_b6)
    by_method = defaultdict(dict)
    for path in sorted(runs_dir.glob("*.jsonl")):
        if "__" not in path.stem:
            continue
        _, method_key = path.stem.split("__", 1)
        for line in path.open("r", encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            qid = r["qid"]
            if qid in qmap:
                by_method[method_key][qid] = score_row(qmap[qid], r)

    summary = {}
    for mkey, rows_map in sorted(by_method.items()):
        rows = list(rows_map.values())
        per_bench = {}
        for b in BENCHMARKS:
            brows = [r for r in rows if r["benchmark"] == b]
            if brows:
                per_bench[b] = aggregate(brows)
        per_qtype = {}
        qtypes = sorted({(r["benchmark"], r["qtype"]) for r in rows})
        for b, qt in qtypes:
            per_qtype[f"{b}:{qt}"] = aggregate([r for r in rows if r["benchmark"] == b and r["qtype"] == qt])

        # Equal-weight Macro Average across available benchmarks
        bstats = list(per_bench.values())
        macro = {}
        if bstats:
            for k in ("ndcg20", "rprec", "recall20", "t_ndcg20", "t_rprec", "t_recall20",
                      "p_ndcg20", "p_recall20", "ndcg_t1", "ndcg_t2", "ndcg_t3", "ndcg_t6",
                      "llm_calls", "prompt_tokens", "completion_tokens", "retrieval_calls", "invalid_rate"):
                macro[k] = float(np.mean([s[k] for s in bstats]))
            macro["n_benchmarks"] = len(bstats)
            macro["n_total"] = sum(s["n"] for s in bstats)
        summary[mkey] = {"macro": macro, "benchmark": per_bench, "qtype": per_qtype}

    # Paired comparisons vs full_sac_b6 (or highest-budget full_sac present)
    hero = "full_sac_b6" if "full_sac_b6" in by_method else next((k for k in sorted(by_method) if k.startswith("full_sac")), None)
    pairs = {}
    if hero:
        for other in sorted(by_method):
            if other == hero:
                continue
            p_entry = {}
            for b in BENCHMARKS:
                a_b = {k: v for k, v in by_method[hero].items() if v["benchmark"] == b}
                b_b = {k: v for k, v in by_method[other].items() if v["benchmark"] == b}
                if a_b and b_b:
                    p_entry[b] = {m: paired_test(a_b, b_b, m) for m in ("ndcg20", "rprec", "recall20")}
            p_entry["overall"] = {m: paired_test(by_method[hero], by_method[other], m) for m in ("ndcg20", "rprec", "recall20")}
            pairs[f"{hero} - {other}"] = p_entry

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps({"methods": summary, "pairs": pairs}, indent=2), encoding="utf-8")

    active_benches = [b for b in BENCHMARKS if any(b in s["benchmark"] for s in summary.values())]

    # Render clean Markdown report
    lines = ["# Campaign 002 Evaluation Summary", "", "All retrieval metrics are reported as percentages (0–100).", ""]
    lines.append("## Table 1: Main Benchmark Matrix (nDCG@20 / R-Prec)")
    header = ["Method"] + active_benches + ["Macro nDCG@20", "Macro R-Prec", "Macro R@20", "Calls", "Prompt Tok", "Err%"]
    lines.append(" | ".join(header))
    lines.append(" | ".join(["---"] * len(header)))
    for mkey, s in summary.items():
        cells = [mkey]
        for b in active_benches:
            bs = s["benchmark"].get(b)
            cells.append(f"{bs['ndcg20']*100:.1f} / {bs['rprec']*100:.1f}" if bs else "—")
        mc = s["macro"]
        if mc:
            cells.extend([
                f"{mc['ndcg20']*100:.1f}", f"{mc['rprec']*100:.1f}", f"{mc['recall20']*100:.1f}",
                f"{mc['llm_calls']:.2f}", f"{mc['prompt_tokens']:.0f}", f"{mc['invalid_rate']*100:.1f}%",
            ])
        else:
            cells.extend(["—"] * 6)
        lines.append(" | ".join(cells))

    # Table 1b: Symmetric Tiered Final+Pool (final_top20 first, empty slots backfilled from pooled_top20)
    lines.extend(["", "## Table 1b: Symmetric Tiered Backfill Matrix (nDCG@20 / R-Prec)"])
    header_t = ["Method"] + active_benches + ["Macro nDCG@20", "Macro R-Prec", "Macro R@20"]
    lines.append(" | ".join(header_t))
    lines.append(" | ".join(["---"] * len(header_t)))
    for mkey, s in summary.items():
        cells = [mkey]
        for b in active_benches:
            bs = s["benchmark"].get(b)
            cells.append(f"{bs['t_ndcg20']*100:.1f} / {bs['t_rprec']*100:.1f}" if bs else "—")
        mc = s["macro"]
        cells.extend([f"{mc['t_ndcg20']*100:.1f}", f"{mc['t_rprec']*100:.1f}", f"{mc['t_recall20']*100:.1f}"] if mc else ["—"] * 3)
        lines.append(" | ".join(cells))

    # Table 1c: Anytime nDCG@20 by LLM Call Budget (t=1, 2, 3, 6)
    lines.extend(["", "## Table 1c: Macro Anytime nDCG@20 by LLM Calls"])
    lines.append("Method | t=1 | t=2 | t=3 | t=6 (pre-finalize) | Final (raw) | Final (tiered)")
    lines.append(" | ".join(["---"] * 7))
    for mkey, s in summary.items():
        mc = s["macro"]
        if mc:
            lines.append(
                f"{mkey} | {mc['ndcg_t1']*100:.1f} | {mc['ndcg_t2']*100:.1f} | "
                f"{mc['ndcg_t3']*100:.1f} | {mc['ndcg_t6']*100:.1f} | "
                f"{mc['ndcg20']*100:.1f} | {mc['t_ndcg20']*100:.1f}"
            )

    # QUEST breakdown (only emit if QUEST is present)
    if "quest" in active_benches:
        quest_types = ["single", "union_2", "union_3", "intersect_2", "intersect_3", "except", "intersect_except"]
        lines.extend(["", "## Table 2: QUEST Operator Breakdown (nDCG@20 / R-Prec)"])
        lines.append(" | ".join(["Method"] + quest_types))
        lines.append(" | ".join(["---"] * (len(quest_types) + 1)))
        for mkey, s in summary.items():
            cells = [mkey]
            for qt in quest_types:
                qs = s["qtype"].get(f"quest:{qt}")
                cells.append(f"{qs['ndcg20']*100:.1f} / {qs['rprec']*100:.1f}" if qs else "—")
            lines.append(" | ".join(cells))

    if "fanoutqa" in active_benches:
        fo_types = ["width_4_5", "width_6_8", "width_9plus"]
        lines.extend(["", "## Table 2b: FanOutQA Width Scaling (nDCG@20 / R-Prec / R@20)"])
        lines.append(" | ".join(["Method"] + fo_types))
        lines.append(" | ".join(["---"] * (len(fo_types) + 1)))
        for mkey, s in summary.items():
            cells = [mkey]
            for qt in fo_types:
                qs = s["qtype"].get(f"fanoutqa:{qt}")
                cells.append(f"{qs['ndcg20']*100:.1f} / {qs['rprec']*100:.1f} / {qs['recall20']*100:.1f}" if qs else "—")
            lines.append(" | ".join(cells))

    # Paired tests
    if pairs:
        lines.extend(["", f"## Paired Significance Tests ({hero} minus baseline, percentage points)"])
        lines.append("Pair | Benchmark | n | Δ nDCG@20 [95% CI] | p | Δ R-Prec [95% CI] | p")
        lines.append(" | ".join(["---"] * 7))
        for pname, bmap in pairs.items():
            for b in list(BENCHMARKS) + ["overall"]:
                if b not in bmap or not bmap[b]["ndcg20"]:
                    continue
                nd = bmap[b]["ndcg20"]
                rp = bmap[b]["rprec"]
                lines.append(
                    f"{pname} | {b} | {nd['n']} | "
                    f"{nd['diff']*100:+.1f} [{nd['ci95'][0]*100:+.1f}, {nd['ci95'][1]*100:+.1f}] | {nd['p']:.4g} | "
                    f"{rp['diff']*100:+.1f} [{rp['ci95'][0]*100:+.1f}, {rp['ci95'][1]*100:+.1f}] | {rp['p']:.4g}"
                )

    md = "\n".join(lines) + "\n"
    (out_dir / "tables.md").write_text(md, encoding="utf-8")
    print(md)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    evaluate_dir(ROOT / "runs" / args.tag, ROOT / "report" / args.tag)


if __name__ == "__main__":
    main()
