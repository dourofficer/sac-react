"""Build BM25 (CSC sparse) and BGE-M3 dense (fp16) indices for c002 corpora.

Supports sharded dense encoding (--shard i/N) across multiple GPUs.
Reuses QUEST dense vectors for FanOutQA's 50k Wikipedia distractors (encoding only 1,594 gold docs).
"""
import argparse
from array import array
from collections import Counter
import json
from pathlib import Path
import re
from time import perf_counter

import numpy as np
import scipy.sparse as sp
import torch
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
INDEX = ROOT / "index"
M_EMB = str(ROOT / "models" / "bge-m3")

STOP = set("""a an the of in on at to for from by with and or but is are was were be been being do does did
which who whom whose what when where why how that this these those it its as than then there their they he she his her
him we you your i me my our not no yes same both either""".split())
TOK = re.compile(r"\w+", re.UNICODE)


def tokenize(s: str):
    return [t for t in TOK.findall(s.lower()) if t not in STOP]


def build_bm25(corpus_name: str, max_bm25_chars: int = 15000):
    idx_dir = INDEX / corpus_name
    idx_dir.mkdir(parents=True, exist_ok=True)
    npz_path = idx_dir / "bm25.npz"
    vocab_path = idx_dir / "vocab.json"
    if npz_path.exists() and vocab_path.exists():
        print(f"[{corpus_name}] BM25 already exists, skipping", flush=True)
        return

    t0 = perf_counter()
    vocab, lengths, ptr = {}, [], [0]
    cols, counts = array("i"), array("i")
    n = 0
    with open(DATA / corpus_name / "corpus.jsonl", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            text = d["title"] + " " + d["text"][:max_bm25_chars]
            words = tokenize(text)
            lengths.append(len(words))
            for term, tf in Counter(words).items():
                cols.append(vocab.setdefault(term, len(vocab)))
                counts.append(tf)
            ptr.append(len(cols))
            n += 1

    mat = sp.csr_matrix((counts, cols, ptr), shape=(n, len(vocab)), dtype=np.float32).tocsc()
    df = np.diff(mat.indptr)
    idf = np.log1p((n - df + 0.5) / (df + 0.5))
    avg_len = max(float(np.mean(lengths)), 1.0)
    norm = 1.5 * (0.25 + 0.75 * np.array(lengths) / avg_len)
    tf = mat.data.astype(np.float64)
    mat.data[:] = np.repeat(idf, df) * (2.5 * tf / (tf + norm[mat.indices]))

    vocab_path.write_text(json.dumps(vocab), encoding="utf-8")
    tmp = idx_dir / "bm25.tmp.npz"
    np.savez(tmp, data=mat.data, indices=mat.indices, indptr=mat.indptr, shape=mat.shape)
    tmp.replace(npz_path)
    print(f"[{corpus_name}] BM25 {mat.shape} nnz={mat.nnz} in {perf_counter()-t0:.1f}s", flush=True)


def build_dense_shard(corpus_name: str, shard_idx: int = 0, num_shards: int = 1, batch_size: int = 192):
    idx_dir = INDEX / corpus_name
    idx_dir.mkdir(parents=True, exist_ok=True)
    final_path = idx_dir / "dense_fp16.npy"
    if final_path.exists():
        print(f"[{corpus_name}] dense_fp16.npy already exists, skipping", flush=True)
        return

    # Special fast path for fanoutqa: reuse QUEST dense vectors for the 50k Wiki distractors
    if corpus_name == "fanoutqa":
        docs = [json.loads(l) for l in open(DATA / corpus_name / "corpus.jsonl", encoding="utf-8")]
        n = len(docs)
        quest_dense = INDEX / "quest" / "dense_fp16.npy"
        dist_idx_path = DATA / "fanoutqa" / "quest_distractor_indices.json"
        assert quest_dense.exists(), "Build quest dense index before fanoutqa!"
        dist_idx = json.loads(dist_idx_path.read_text())
        n_gold = n - len(dist_idx)
        print(f"[fanoutqa] Encoding {n_gold} gold Wiki docs + copying {len(dist_idx)} QUEST vectors", flush=True)
        model = SentenceTransformer(M_EMB, device="cuda", model_kwargs={"torch_dtype": torch.float16})
        model.max_seq_length = 512
        gold_texts = [f"{d['title']}\n{d['text'][:3000]}" for d in docs[:n_gold]]
        gold_vecs = model.encode(gold_texts, batch_size=batch_size, normalize_embeddings=True,
                                 show_progress_bar=False).astype(np.float16)
        q_emb = np.load(quest_dense, mmap_mode="r")
        out = np.empty((n, 1024), dtype=np.float16)
        out[:n_gold] = gold_vecs
        out[n_gold:] = q_emb[dist_idx]
        tmp = idx_dir / "dense.tmp.npy"
        np.save(tmp, out)
        tmp.replace(final_path)
        print(f"[fanoutqa] dense_fp16.npy saved {out.shape}", flush=True)
        return

    # Strided sharded encoding for large corpora (balances short/long node types across GPUs)
    shard_path = idx_dir / f"dense_shard_{shard_idx}_of_{num_shards}.npy"
    sub_texts = []
    n = 0
    with open(DATA / corpus_name / "corpus.jsonl", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            n += 1
            if idx % num_shards == shard_idx:
                d = json.loads(line)
                sub_texts.append(f"{d['title']}\n{d['text'][:3000]}")
    if shard_path.exists():
        arr = np.load(shard_path, mmap_mode="r")
        if arr.shape == (len(sub_texts), 1024):
            print(f"[{corpus_name}] shard {shard_idx}/{num_shards} already done", flush=True)
            return

    t0 = perf_counter()
    print(f"[{corpus_name}] shard {shard_idx}/{num_shards}: {len(sub_texts)}/{n} docs (strided)", flush=True)
    model = SentenceTransformer(M_EMB, device="cuda", model_kwargs={"torch_dtype": torch.float16})
    model.max_seq_length = 512

    # Sort by length for minimal padding overhead
    order = sorted(range(len(sub_texts)), key=lambda i: len(sub_texts[i]), reverse=True)
    out = np.empty((len(sub_texts), 1024), dtype=np.float16)
    chunk = 8192
    for pos in range(0, len(order), chunk):
        idxs = order[pos:pos + chunk]
        vecs = model.encode([sub_texts[i] for i in idxs], batch_size=batch_size,
                            normalize_embeddings=True, show_progress_bar=False)
        out[idxs] = vecs.astype(np.float16)
        print(f"[{corpus_name} s{shard_idx}] {min(pos+chunk, len(order))}/{len(order)} ({perf_counter()-t0:.0f}s)", flush=True)

    tmp = idx_dir / f"dense_shard_{shard_idx}.tmp.npy"
    np.save(tmp, out)
    tmp.replace(shard_path)
    print(f"[{corpus_name}] shard {shard_idx}/{num_shards} saved in {perf_counter()-t0:.1f}s", flush=True)


def merge_dense_shards(corpus_name: str, num_shards: int):
    idx_dir = INDEX / corpus_name
    final_path = idx_dir / "dense_fp16.npy"
    if final_path.exists():
        return
    shards = [np.load(idx_dir / f"dense_shard_{i}_of_{num_shards}.npy") for i in range(num_shards)]
    total = sum(s.shape[0] for s in shards)
    merged = np.empty((total, shards[0].shape[1]), dtype=shards[0].dtype)
    for i, s in enumerate(shards):
        merged[i::num_shards] = s
    tmp = idx_dir / "dense.tmp.npy"
    np.save(tmp, merged)
    tmp.replace(final_path)
    for i in range(num_shards):
        (idx_dir / f"dense_shard_{i}_of_{num_shards}.npy").unlink(missing_ok=True)
    print(f"[{corpus_name}] Merged {num_shards} strided shards -> {merged.shape}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", choices=["quest", "excluir", "fanoutqa", "stark_prime", "stark_mag", "stark_amazon", "multihop_rag"], required=True)
    ap.add_argument("--mode", choices=["bm25", "dense", "merge"], required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=192)
    args = ap.parse_args()
    if args.mode == "bm25":
        build_bm25(args.corpus)
    elif args.mode == "dense":
        build_dense_shard(args.corpus, args.shard, args.num_shards, args.batch_size)
    elif args.mode == "merge":
        merge_dense_shards(args.corpus, args.num_shards)


if __name__ == "__main__":
    main()
