"""Shared retrieval environment (BM25 + BGE-M3 + bge-reranker-v2-m3) and budgeted relational SDK.

Every controller (fixed / ircot / rewoo / react / react_accum / react_par / llmcompiler / dag_sac / full_sac)
interacts with the corpus strictly through `Session` under identical caps.
"""
from collections import defaultdict
from dataclasses import dataclass, field
import json
from pathlib import Path
import re
import threading
import time

import numpy as np
import scipy.sparse as sp
import torch

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
INDEX = ROOT / "index"
M_EMB = str(ROOT / "models" / "bge-m3")
M_RR = str(ROOT / "models" / "bge-reranker-v2-m3")

STOP = set("""a an the of in on at to for from by with and or but is are was were be been being do does did
which who whom whose what when where why how that this these those it its as than then there their they he she his her
him we you your i me my our not no yes same both either""".split())
TOK = re.compile(r"\w+", re.UNICODE)

# Identical budget caps across every method and benchmark
CAPS = dict(
    max_k=500,
    max_retrieval_calls=24,
    max_rerank_docs=1000,
    rerank_in_max=100,
    final_k=20,
    max_ops=500,
)


def tokenize(s: str):
    return [t for t in TOK.findall(s.lower()) if t not in STOP]


class BudgetExceeded(Exception):
    pass


@dataclass(frozen=True)
class Doc:
    """Read-only view of a single retrieved document."""
    doc_id: str
    title: str
    text: str
    score: float
    _idx: int
    meta: dict = field(default_factory=dict, hash=False, compare=False)

    @property
    def node_type(self) -> str:
        return str((self.meta or {}).get("node_type", ""))

    @property
    def type(self) -> str:
        return self.node_type

    @property
    def source(self) -> str:
        return str((self.meta or {}).get("source", ""))

    @property
    def published_at(self) -> str:
        return str((self.meta or {}).get("published_at", ""))

    @property
    def category(self) -> str:
        return str((self.meta or {}).get("category", ""))

    @property
    def author(self) -> str:
        return str((self.meta or {}).get("author", ""))

    @property
    def year(self) -> str:
        return str((self.meta or {}).get("year", ""))

    @property
    def brand(self) -> str:
        return str((self.meta or {}).get("brand", ""))

    @property
    def price(self) -> str:
        return str((self.meta or {}).get("price", ""))

    @property
    def venue(self) -> str:
        return str((self.meta or {}).get("venue", ""))

    def get(self, key: str, default=None):
        if key in ("doc_id", "title", "text", "score", "meta"):
            return getattr(self, key)
        return (self.meta or {}).get(key, default)


class Ref:
    """Ranked, deduplicated result set of documents.

    Supports indexing, slicing, iteration, and relational set operators (|, &, -) for Full-SaC
    while remaining an opaque handle for tool-calling controllers.
    """
    __slots__ = ("items", "_env", "_idx_set")

    def __init__(self, items, env=None):
        seen = set()
        dedup = []
        for idx, sc in items:
            if idx not in seen:
                seen.add(idx)
                dedup.append((int(idx), float(sc)))
        self.items = dedup
        self._env = env
        self._idx_set = seen

    def __contains__(self, item):
        if isinstance(item, Doc):
            return item._idx in self._idx_set
        if isinstance(item, str) and self._env is not None:
            id2i = getattr(self._env, "id2i", None)
            if id2i is not None:
                idx = id2i.get(item)
                return idx in self._idx_set if idx is not None else False
            return item in self.doc_ids
        return False

    @property
    def doc_ids(self):
        if self._env is None:
            return [str(i) for i, _ in self.items]
        return [self._env.docs[i]["doc_id"] for i, _ in self.items]

    @property
    def titles(self):
        if self._env is None:
            return []
        return [self._env.docs[i]["title"] for i, _ in self.items]

    def top(self, n: int):
        return self[:n]

    def __len__(self):
        return len(self.items)

    def __bool__(self):
        return bool(self.items)

    def __getitem__(self, key):
        if isinstance(key, slice):
            return Ref(self.items[key], self._env)
        idx, sc = self.items[key]
        if self._env is None:
            return Doc(str(idx), "", "", sc, idx)
        d = self._env.docs[idx]
        return Doc(d["doc_id"], d["title"], d["text"], sc, idx, dict(d.get("meta") or {}))

    def __iter__(self):
        for i in range(len(self.items)):
            yield self[i]

    def __or__(self, other):
        if not isinstance(other, Ref):
            return NotImplemented
        return rrf_union([self, other], CAPS["max_k"], self._env or other._env)

    def __add__(self, other):
        if isinstance(other, Ref):
            return Ref(list(self.items) + list(other.items), self._env or other._env)
        if isinstance(other, Doc):
            return Ref(list(self.items) + [(other._idx, other.score)], self._env)
        if isinstance(other, list) and all(isinstance(x, Doc) for x in other):
            return Ref(list(self.items) + [(x._idx, x.score) for x in other], self._env)
        return NotImplemented

    def __radd__(self, other):
        if isinstance(other, Doc):
            return Ref([(other._idx, other.score)] + list(self.items), self._env)
        if isinstance(other, list) and all(isinstance(x, Doc) for x in other):
            return Ref([(x._idx, x.score) for x in other] + list(self.items), self._env)
        return NotImplemented

    def __and__(self, other):
        if not isinstance(other, Ref):
            return NotImplemented
        return rrf_intersect([self, other], CAPS["max_k"], self._env or other._env)

    def __sub__(self, other):
        if not isinstance(other, Ref):
            return NotImplemented
        return set_subtract(self, [other], CAPS["max_k"], self._env or other._env)


def rrf_union(refs, k, env=None):
    sc = defaultdict(float)
    for r in refs:
        for rank, (i, _) in enumerate(r.items):
            sc[i] += 1.0 / (60.0 + rank + 1.0)
    top = sorted(sc.items(), key=lambda x: -x[1])[:k]
    return Ref(top, env)


def rrf_intersect(refs, k, env=None):
    if not refs:
        return Ref([], env)
    common = set(i for i, _ in refs[0].items)
    for r in refs[1:]:
        common &= {i for i, _ in r.items}
    if not common:
        return Ref([], env)
    sc = defaultdict(float)
    for r in refs:
        for rank, (i, _) in enumerate(r.items):
            if i in common:
                sc[i] += 1.0 / (60.0 + rank + 1.0)
    top = sorted(sc.items(), key=lambda x: -x[1])[:k]
    return Ref(top, env)


def set_subtract(pos_ref, neg_refs, k, env=None):
    excluded = set()
    for nr in neg_refs:
        excluded.update(i for i, _ in nr.items)
    kept = [(i, sc) for i, sc in pos_ref.items if i not in excluded][:k]
    return Ref(kept, env)


class Env:
    """Loads one corpus and its BM25 + BGE-M3 + CrossEncoder models once; thread-safe."""

    def __init__(self, corpus_name: str, device: str = "cuda"):
        t0 = time.time()
        self.corpus_name = corpus_name
        corpus_path = DATA / corpus_name / "corpus.jsonl"
        idx_dir = INDEX / corpus_name

        self.docs = [json.loads(l) for l in open(corpus_path, encoding="utf-8")]
        self.id2i = {d["doc_id"]: i for i, d in enumerate(self.docs)}
        schema_path = DATA / corpus_name / "schema.json"
        self.schema = json.loads(schema_path.read_text(encoding="utf-8")) if schema_path.exists() else {}

        # Optional relational graph CSR (e.g. STaRK-Prime / MAG / Amazon)
        graph_path = DATA / corpus_name / "graph.npz"
        self.has_graph = graph_path.exists()
        if self.has_graph:
            g = np.load(graph_path)
            self.g_indptr = g["indptr"]
            self.g_indices = g["indices"]
            self.g_edge_types = g["edge_types"]
            self.g_node_types = g["node_types"]
            self.ntype_to_id = {name.lower(): idx for idx, name in enumerate(self.schema.get("node_types", []))}
            self.etype_to_id = {name.lower(): idx for idx, name in enumerate(self.schema.get("edge_types", []))}
            self.type_masks = {
                tid: (self.g_node_types == tid) for tid in set(self.ntype_to_id.values())
            }
        else:
            self.ntype_to_id, self.etype_to_id, self.type_masks = {}, {}, {}

        z = np.load(idx_dir / "bm25.npz")
        self.bm25 = sp.csc_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"]))
        self.vocab = json.load(open(idx_dir / "vocab.json", encoding="utf-8"))
        emb = np.load(idx_dir / "dense_fp16.npy")
        self.emb = torch.from_numpy(emb).to(device)
        self.type_masks_gpu = {
            tid: torch.from_numpy(mask).to(device) for tid, mask in self.type_masks.items()
        }

        from sentence_transformers import CrossEncoder, SentenceTransformer
        self.enc = SentenceTransformer(M_EMB, device=device, model_kwargs={"torch_dtype": torch.float16})
        self.enc.max_seq_length = 512
        self.rr = CrossEncoder(M_RR, device=device, max_length=512, model_kwargs={"torch_dtype": torch.float16})
        self.gpu_lock = threading.Lock()
        print(f"[env:{corpus_name}] {len(self.docs)} docs loaded in {time.time()-t0:.1f}s", flush=True)

    def doc_str(self, i: int, max_chars: int = 2000) -> str:
        d = self.docs[i]
        txt = d["text"][:max_chars] if max_chars else d["text"]
        return f"{d['title']}: {txt}" if d["title"] else txt

    def _resolve_ntype(self, node_type):
        if node_type is None or not self.has_graph:
            return None
        key = str(node_type).strip().lower()
        if key in self.ntype_to_id:
            return self.ntype_to_id[key]
        # Fuzzy substring match (e.g. "gene" -> "gene/protein", "phenotype" -> "effect/phenotype")
        for name, tid in self.ntype_to_id.items():
            if key in name or name in key:
                return tid
        raise ValueError(f"unknown node_type '{node_type}'; valid: {self.schema.get('node_types', [])}")

    def _resolve_etype(self, edge_type):
        if edge_type is None or not self.has_graph:
            return None
        key = str(edge_type).strip().lower().replace("_", " ").replace("-", " ")
        for name, eid in self.etype_to_id.items():
            norm = name.replace("_", " ").replace("-", " ")
            if key == norm:
                return eid
        for name, eid in self.etype_to_id.items():
            norm = name.replace("_", " ").replace("-", " ")
            if key in norm or norm in key:
                return eid
        raise ValueError(f"unknown edge_type '{edge_type}'; valid: {self.schema.get('edge_types', [])}")

    def sparse(self, q: str, k: int, node_type=None):
        cols = [self.vocab[t] for t in tokenize(q) if t in self.vocab]
        if not cols:
            return []
        s = np.asarray(self.bm25[:, cols].sum(axis=1)).ravel()
        tid = self._resolve_ntype(node_type)
        if tid is not None:
            s = np.where(self.type_masks[tid], s, 0.0)
        k = min(k, len(s))
        if k <= 0:
            return []
        top = np.argpartition(-s, k - 1)[:k]
        top = top[np.argsort(-s[top])]
        return [(int(i), float(s[i])) for i in top if s[i] > 0]

    def dense(self, q: str, k: int, node_type=None):
        tid = self._resolve_ntype(node_type)
        k = min(k, self.emb.shape[0])
        with self.gpu_lock, torch.inference_mode():
            v = self.enc.encode([q], convert_to_tensor=True, normalize_embeddings=True,
                                show_progress_bar=False).to(self.emb.dtype)
            s = self.emb @ v[0]
            if tid is not None:
                s = s.masked_fill(~self.type_masks_gpu[tid], -1e4)
            val, idx = torch.topk(s, k)
        return [(int(i), float(x)) for i, x in zip(idx.tolist(), val.tolist()) if x > -1e3]

    def neighbors(self, items, edge_type=None, target_type=None, k=200):
        if not self.has_graph:
            raise ValueError("neighbors() is only available on graph corpora")
        eid = self._resolve_etype(edge_type)
        tid = self._resolve_ntype(target_type)
        nbr_chunks, w_chunks = [], []
        for rank, (u, _) in enumerate(items):
            s, e = int(self.g_indptr[u]), int(self.g_indptr[u + 1])
            if s == e:
                continue
            nbrs = self.g_indices[s:e]
            if eid is not None:
                nbrs = nbrs[self.g_edge_types[s:e] == eid]
            if tid is not None and nbrs.size:
                nbrs = nbrs[self.g_node_types[nbrs] == tid]
            if nbrs.size:
                nbr_chunks.append(nbrs)
                w_chunks.append(np.full(nbrs.size, 1.0 / (60.0 + rank + 1.0), dtype=np.float64))
        if not nbr_chunks:
            return []
        all_nbrs = np.concatenate(nbr_chunks)
        all_w = np.concatenate(w_chunks)
        uniq, inv = np.unique(all_nbrs, return_inverse=True)
        sc = np.bincount(inv, weights=all_w)
        kk = min(k, uniq.size)
        if uniq.size > kk:
            top = np.argpartition(-sc, kk - 1)[:kk]
            top = top[np.argsort(-sc[top])]
        else:
            top = np.argsort(-sc)
        return [(int(uniq[j]), float(sc[j])) for j in top]

    def rerank(self, q: str, items, k: int):
        if not items:
            return []
        pairs = [(q, self.doc_str(i, max_chars=2000)) for i, _ in items]
        with self.gpu_lock, torch.inference_mode():
            sc = self.rr.predict(pairs, batch_size=128, show_progress_bar=False)
        order = np.argsort(-np.asarray(sc))[:k]
        return [(items[j][0], float(sc[j])) for j in order]


class Session:
    """Per-question budgeted relational retrieval SDK. Identical for every controller."""

    def __init__(self, env: Env):
        self.env = env
        self.retrieval_calls = 0
        self.reranked = 0
        self.ops = 0
        self.seen = set()
        self.trace = []

    def _count_retrieval(self):
        self.retrieval_calls += 1
        if self.retrieval_calls > CAPS["max_retrieval_calls"]:
            raise BudgetExceeded(f"retrieval budget ({CAPS['max_retrieval_calls']}) exhausted")

    def _count_op(self):
        self.ops += 1
        if self.ops > CAPS["max_ops"]:
            raise BudgetExceeded(f"operation budget ({CAPS['max_ops']}) exhausted")

    @staticmethod
    def _k(k):
        if isinstance(k, bool):
            raise ValueError("k must be an integer")
        try:
            k = int(k)
        except Exception:
            raise ValueError("k must be an integer")
        return max(1, min(k, CAPS["max_k"]))

    @staticmethod
    def _q(q):
        if not isinstance(q, str) or not q.strip():
            raise ValueError("query must be a non-empty string")
        return q.strip()[:500]

    def _as_ref(self, obj, name="ref") -> Ref:
        if isinstance(obj, Ref):
            return obj
        if isinstance(obj, Doc):
            return Ref([(obj._idx, obj.score)], self.env)
        if isinstance(obj, (list, tuple)) and all(isinstance(x, Doc) for x in obj):
            return Ref([(x._idx, x.score) for x in obj], self.env)
        raise ValueError(f"{name} must be a result set")

    def _as_ref_list(self, refs, name="refs"):
        if isinstance(refs, Ref):
            return [refs]
        if not isinstance(refs, (list, tuple)) or not refs:
            raise ValueError(f"{name} must be a non-empty list of result sets")
        return [self._as_ref(r, name) for r in refs]

    def search_sparse(self, query, k=30, node_type=None) -> Ref:
        self._count_op()
        self._count_retrieval()
        q, k = self._q(query), self._k(k)
        r = self.env.sparse(q, k, node_type=node_type) if node_type is not None else self.env.sparse(q, k)
        self.seen.update(i for i, _ in r)
        self.trace.append(("search_sparse", q, k, len(r)))
        return Ref(r, self.env)

    def search_dense(self, query, k=30, node_type=None) -> Ref:
        self._count_op()
        self._count_retrieval()
        q, k = self._q(query), self._k(k)
        r = self.env.dense(q, k, node_type=node_type) if node_type is not None else self.env.dense(q, k)
        self.seen.update(i for i, _ in r)
        self.trace.append(("search_dense", q, k, len(r)))
        return Ref(r, self.env)

    def neighbors(self, ref, edge_type=None, target_type=None, k=200) -> Ref:
        """1-hop relational graph JOIN over connected entities (0 retrieval calls)."""
        self._count_op()
        r = self._as_ref(ref, "ref")
        k = self._k(k)
        out = self.env.neighbors(r.items, edge_type=edge_type, target_type=target_type, k=k)
        self.seen.update(i for i, _ in out)
        self.trace.append(("neighbors", edge_type, target_type, len(out)))
        return Ref(out, self.env)

    def filter_meta(self, ref, field, value, op="eq", k=100) -> Ref:
        """Deterministic metadata filter: op in {eq, neq, contains, gte, lte, in} (0 retrieval calls)."""
        self._count_op()
        r = self._as_ref(ref, "ref")
        k = self._k(k)
        field = str(field).strip()
        op = str(op).strip().lower()
        if op not in ("eq", "neq", "contains", "gte", "lte", "in"):
            raise ValueError(f"unsupported op '{op}'; use eq, neq, contains, gte, lte, in")
        kept = []
        for idx, sc in r.items:
            meta = self.env.docs[idx].get("meta") or {}
            mv = meta.get(field)
            if mv is None:
                continue
            smv = str(mv).strip().lower()
            ok = False
            if op == "eq":
                ok = smv == str(value).strip().lower()
            elif op == "neq":
                ok = smv != str(value).strip().lower()
            elif op == "contains":
                ok = str(value).strip().lower() in smv
            elif op == "in":
                vals = [str(x).strip().lower() for x in (value if isinstance(value, (list, tuple, set)) else [value])]
                ok = smv in vals
            elif op in ("gte", "lte"):
                try:
                    ok = (float(mv) >= float(value)) if op == "gte" else (float(mv) <= float(value))
                except (ValueError, TypeError):
                    ok = (smv >= str(value).strip().lower()) if op == "gte" else (smv <= str(value).strip().lower())
            if ok:
                kept.append((idx, sc))
                if len(kept) >= k:
                    break
        self.trace.append(("filter_meta", field, op, len(kept)))
        return Ref(kept, self.env)

    def union(self, *args, refs=None, k=50) -> Ref:
        self._count_op()
        if refs is not None:
            ref_list = self._as_ref_list(refs, "refs")
            if args:
                k = args[0]
        elif len(args) == 1:
            ref_list = self._as_ref_list(args[0], "refs")
        elif len(args) == 2 and isinstance(args[0], (list, tuple)) and isinstance(args[1], int):
            ref_list = self._as_ref_list(args[0], "refs")
            k = args[1]
        elif len(args) >= 2:
            if isinstance(args[-1], int):
                ref_list = self._as_ref_list(list(args[:-1]), "refs")
                k = args[-1]
            else:
                ref_list = self._as_ref_list(list(args), "refs")
        else:
            raise ValueError("union expects a non-empty list of result sets")
        k = self._k(k)
        out = rrf_union(ref_list, k, self.env)
        self.trace.append(("union", len(ref_list), k, len(out)))
        return out

    def intersect(self, *args, refs=None, k=50) -> Ref:
        self._count_op()
        if refs is not None:
            ref_list = self._as_ref_list(refs, "refs")
            if args:
                k = args[0]
        elif len(args) == 1:
            ref_list = self._as_ref_list(args[0], "refs")
        elif len(args) == 2 and isinstance(args[0], (list, tuple)) and isinstance(args[1], int):
            ref_list = self._as_ref_list(args[0], "refs")
            k = args[1]
        elif len(args) >= 2:
            if isinstance(args[-1], int):
                ref_list = self._as_ref_list(list(args[:-1]), "refs")
                k = args[-1]
            else:
                ref_list = self._as_ref_list(list(args), "refs")
        else:
            raise ValueError("intersect expects a non-empty list of result sets")
        k = self._k(k)
        out = rrf_intersect(ref_list, k, self.env)
        self.trace.append(("intersect", len(ref_list), k, len(out)))
        return out

    def subtract(self, pos_ref, neg_ref, k=50) -> Ref:
        self._count_op()
        pos = self._as_ref(pos_ref, "pos_ref")
        neg = self._as_ref_list(neg_ref, "neg_ref")
        k = self._k(k)
        out = set_subtract(pos, neg, k, self.env)
        self.trace.append(("subtract", len(pos), sum(len(x) for x in neg), len(out)))
        return out

    def filter_docs(self, ref, include=None, exclude=None, k=50) -> Ref:
        """Deterministic case-insensitive substring filter over title + text (0 retrieval cost)."""
        self._count_op()
        r = self._as_ref(ref, "ref")
        k = self._k(k)

        def to_terms(x):
            if x is None:
                return []
            if isinstance(x, str):
                return [x.lower()] if x.strip() else []
            if isinstance(x, (list, tuple)):
                return [str(t).lower() for t in x if str(t).strip()]
            raise ValueError("include/exclude must be a string or list of strings")

        inc = to_terms(include)
        exc = to_terms(exclude)
        kept = []
        for idx, sc in r.items:
            d = self.env.docs[idx]
            blob = (d["title"] + "\n" + d["text"]).lower()
            if inc and not all(t in blob for t in inc):
                continue
            if exc and any(t in blob for t in exc):
                continue
            kept.append((idx, sc))
            if len(kept) >= k:
                break
        self.trace.append(("filter_docs", len(inc), len(exc), len(kept)))
        return Ref(kept, self.env)

    def rerank(self, query, ref, k=20) -> Ref:
        self._count_op()
        r = self._as_ref(ref, "ref")
        self._count_retrieval()
        q, k = self._q(query), self._k(k)
        items = r.items[: CAPS["rerank_in_max"]]
        self.reranked += len(items)
        if self.reranked > CAPS["max_rerank_docs"]:
            raise BudgetExceeded(f"rerank budget ({CAPS['max_rerank_docs']}) exhausted")
        out = self.env.rerank(q, items, k)
        self.trace.append(("rerank", q, k, len(out)))
        return Ref(out, self.env)

    def read_doc(self, ref, rank=1, query=None, max_chars=1800) -> str:
        """Read a larger excerpt of the `rank`-th (1-indexed) document in `ref`."""
        self._count_op()
        r = self._as_ref(ref, "ref")
        if not len(r):
            return "(empty result set)"
        try:
            rank = int(rank)
        except Exception:
            raise ValueError("rank must be an integer")
        if not 1 <= rank <= len(r):
            raise ValueError(f"rank {rank} out of range 1..{len(r)}")
        idx, _ = r.items[rank - 1]
        d = self.env.docs[idx]
        text = d["text"]
        max_chars = max(200, min(int(max_chars), 3000))
        if query and isinstance(query, str) and len(text) > max_chars:
            terms = [t for t in tokenize(query) if len(t) >= 2]
            if terms:
                low = text.lower()
                best_pos, best_hits = 0, -1
                step = max(200, max_chars // 3)
                for pos in range(0, max(1, len(text) - max_chars + 1), step):
                    window = low[pos: pos + max_chars]
                    hits = sum(1 for t in terms if t in window)
                    if hits > best_hits:
                        best_hits, best_pos = hits, pos
                snippet = text[best_pos: best_pos + max_chars]
                prefix = "..." if best_pos > 0 else ""
                suffix = "..." if best_pos + max_chars < len(text) else ""
                return f"[{rank}] {d['title']}:\n{prefix}{snippet}{suffix}"
        suffix = "..." if len(text) > max_chars else ""
        return f"[{rank}] {d['title']}:\n{text[:max_chars]}{suffix}"

    def make_ref(self, docs, k=100) -> Ref:
        """Convert a Ref, Doc, or (possibly mixed) list of Docs/Refs into a deduplicated Ref."""
        self._count_op()
        k = self._k(k)
        if isinstance(docs, Ref):
            return Ref(docs.items[:k], self.env)
        if isinstance(docs, Doc):
            return Ref([(docs._idx, docs.score)], self.env)
        if isinstance(docs, (list, tuple)):
            if not docs:
                return Ref([], self.env)
            if all(isinstance(x, Ref) for x in docs):
                return rrf_union(docs, k, self.env)
            flat = []
            for x in docs:
                if isinstance(x, Doc):
                    flat.append((x._idx, x.score))
                elif isinstance(x, Ref):
                    flat.extend(x.items)
                else:
                    raise ValueError("make_ref expects a Ref, Doc, or list of Docs/Refs")
            return Ref(flat[:k * 2], self.env)[:k]
        raise ValueError("make_ref expects a Ref, Doc, or list of Docs/Refs")

    def finalize(self, question: str, ref, k=None):
        """Shared finalizer applied identically to every controller: cross-encoder rerank up to 100 docs."""
        k = k or CAPS["final_k"]
        if ref is None or not len(ref):
            return []
        items = ref.items[: CAPS["rerank_in_max"]]
        ranked = self.env.rerank(question, items, k)
        return [self.env.docs[i]["doc_id"] for i, _ in ranked]

    def observe(self, ref, n=8, chars=260) -> str:
        """Identical observation format across every controller."""
        if ref is None or not len(ref):
            return "(empty result set)"
        lines = []
        for rank, (idx, _) in enumerate(ref.items[:n], 1):
            d = self.env.docs[idx]
            snippet = re.sub(r"\s+", " ", d["text"][:chars + 40]).strip()
            if len(snippet) > chars:
                snippet = snippet[:chars] + "..."
            lines.append(f"[{rank}] {d['title']}: {snippet}" if d["title"] else f"[{rank}] {snippet}")
        more = len(ref) - n
        if more > 0:
            lines.append(f"... ({more} more documents)")
        return "\n".join(lines)

    def to_doc_ids(self, ref, k=None):
        k = k or CAPS["final_k"]
        if ref is None:
            return []
        return [self.env.docs[i]["doc_id"] for i, _ in ref.items[:k]]
