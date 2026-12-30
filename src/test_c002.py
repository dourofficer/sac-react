"""Unit tests for Campaign 002 SDK, relational ops, AST sandboxes, all 9 controllers, and metrics."""
import unittest
from unittest.mock import patch

import controllers
import env as env_mod
import evaluate
import llm
import sandbox


class FakeEnv:
    def __init__(self):
        self.docs = [
            {"doc_id": f"d{i}", "title": f"Entity {i}",
             "text": f"Alpha item {i} year {2000+i} {'hans zimmer' if i % 2 == 0 else 'ludwig'}.",
             "meta": {"source": "TechCrunch" if i % 2 == 0 else "Fortune", "published_at": f"2023-10-{(i%28)+1:02d}"}}
            for i in range(40)
        ]
        self.schema = {"description": "Fake test schema"}
        self.has_graph = True

    def sparse(self, q, k, node_type=None):
        if "even" in q or "zimmer" in q:
            return [(i, 10.0 - i * 0.1) for i in range(0, 40, 2)][:k]
        return [(i, 10.0 - i * 0.1) for i in range(k)]

    def dense(self, q, k, node_type=None):
        if "high" in q:
            return [(i, 1.0 - i * 0.01) for i in range(10, 40)][:k]
        return [(i, 1.0 - i * 0.01) for i in range(k)]

    def neighbors(self, items, edge_type=None, target_type=None, k=200):
        # Map each node i to i+1
        return [((i + 1) % 40, 1.0) for i, _ in items][:k]

    def rerank(self, q, items, k):
        return items[:k]


Q = {"qid": "q1", "benchmark": "quest", "qtype": "except", "question": "test query", "gold": ["d1", "d3"]}


class TestC002(unittest.TestCase):
    def test_sdk_relational_ops(self):
        s = env_mod.Session(FakeEnv())
        a = s.search_sparse("all", 10)          # 0..9
        b = s.search_sparse("even", 10)         # 0,2,4,6,8,10..
        diff = s.subtract(a, b, 20)
        self.assertEqual([i for i, _ in diff.items], [1, 3, 5, 7, 9])
        inter = s.intersect([a, b], 20)
        self.assertEqual({i for i, _ in inter.items}, {0, 2, 4, 6, 8})
        filt = s.filter_docs(a, exclude="hans zimmer", k=20)
        self.assertEqual([i for i, _ in filt.items], [1, 3, 5, 7, 9])
        txt = s.read_doc(a, rank=2, query="ludwig")
        self.assertIn("Entity 1", txt)
        nbrs = s.neighbors(s.search_sparse("all", 3), edge_type="ppi", k=10)
        self.assertEqual([i for i, _ in nbrs.items], [1, 2, 3])
        fm = s.filter_meta(a, "source", "TechCrunch", op="eq", k=20)
        self.assertEqual([i for i, _ in fm.items], [0, 2, 4, 6, 8])
        fm_dt = s.filter_meta(a, "published_at", "2023-10-08", op="gte", k=20)
        self.assertEqual([i for i, _ in fm_dt.items], [7, 8, 9])

    def test_full_sac_sandbox_features_and_security(self):
        s = env_mod.Session(FakeEnv())
        ns = {}
        code = """
import re
a = search_sparse("all", 10)
b = search_sparse("even", 10)
diff = a - b
f = filter_docs(diff, include="ludwig", exclude="zimmer", k=10)
u = union(a, b, 10)
c = a + b
kept = [d for d in f if re.search("ludwig", d.text, re.IGNORECASE)]
print("found:", len(kept), [d.title for d in kept[:2]])
result = kept[:3]
"""
        created, out, _ = sandbox.run_full_sac(code, s, ns)
        self.assertIn("found: 5", out)
        self.assertEqual(s.to_doc_ids(ns["result"], 20), ["d1", "d3", "d5"])

        # Security blocks
        for bad in [
            "import os",
            "x = open('/etc/passwd')",
            "x = ().__class__.__bases__",
            "while True: pass",
            "x = eval('1+1')",
            "for i in range(2500): y = i",
        ]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                sandbox.run_full_sac(bad, env_mod.Session(FakeEnv()), {})

    def test_dag_sac_rejects_loops_and_allows_assignments(self):
        s = env_mod.Session(FakeEnv())
        ns = {}
        sandbox.run_dag_sac('a = search_sparse("all", 10)\nb = search_sparse("even", 10)\nresult = subtract(a, b, 10)', s, ns)
        self.assertEqual(s.to_doc_ids(ns["result"], 5), ["d1", "d3", "d5", "d7", "d9"])
        with self.assertRaises(ValueError):
            sandbox.run_dag_sac('for i in range(3): a = search_sparse("x", 5)', s, {})

    def _run(self, method, replies, budget=6):
        it = iter(replies)
        with patch.object(llm, "chat", side_effect=lambda *a, **kw: (next(it), 20, 10)):
            return controllers.run_controller(FakeEnv(), Q, method=method, budget=budget)

    def test_all_9_controllers(self):
        # 1. fixed
        r = controllers.run_controller(FakeEnv(), Q, method="fixed", budget=0)
        self.assertEqual(len(r["final_top20"]), 20)

        # 2. ircot
        r = self._run("ircot", ["Thought: search\nSearch: all", "Thought: ok\nDONE"])
        self.assertEqual((r["stop_reason"], r["n_errors"]), ("done", 0))

        # 3. rewoo
        r = self._run("rewoo", ['Plan: p\n#E1 = search_sparse("all", 10)\n#E2 = search_sparse("even", 10)\n#E3 = subtract(#E1, #E2, 10)\nFINAL: #E3'])
        self.assertEqual(r["final_top20"][:3], ["d1", "d3", "d5"])

        # 4. react
        r = self._run("react", [
            'Thought: a\nAction: {"tool":"search_sparse","args":{"query":"all","k":10}}',
            'Thought: b\nAction: {"tool":"search_sparse","args":{"query":"even","k":10}}',
            'Thought: diff\nAction: {"tool":"subtract","args":{"pos_ref":"r1","neg_ref":"r2","k":10}}',
            'Thought: done\nAction: {"tool":"finish","args":{"ref":"r3"}}',
        ])
        self.assertEqual(r["final_top20"][:3], ["d1", "d3", "d5"])

        # 5. react_accum
        r = self._run("react_accum", [
            'Thought: a\nAction: {"tool":"search_sparse","args":{"query":"all","k":5}}',
            'Thought: keep\nAction: {"tool":"keep","args":{"ref":"r1"}}',
            'Thought: fin\nAction: {"tool":"finish","args":{"ref":"pool"}}',
        ])
        self.assertEqual((r["stop_reason"], r["final_top20"][:2]), ("finish", ["d0", "d1"]))

        # 6. react_par
        r = self._run("react_par", [
            'Thought: all in one\nAction: [{"tool":"search_sparse","args":{"query":"all","k":10}},'
            '{"tool":"search_sparse","args":{"query":"even","k":10}},'
            '{"tool":"subtract","args":{"pos_ref":"r1","neg_ref":"r2","k":10}},'
            '{"tool":"finish","args":{"ref":"r3"}}]',
        ])
        self.assertEqual(r["final_top20"][:3], ["d1", "d3", "d5"])

        # 7. llmcompiler
        r = self._run("llmcompiler", [
            'Thought: dag\n1. search_sparse("all", 10)\n2. search_sparse("even", 10)\n3. subtract($1, $2, 10)\nFINISH: $3',
        ])
        self.assertEqual(r["final_top20"][:3], ["d1", "d3", "d5"])

        # 8. dag_sac
        r = self._run("dag_sac", [
            'Thought: dag\n```python\na = search_sparse("all", 10)\nb = search_sparse("even", 10)\nresult = subtract(a, b, 10)\n```\nDONE',
        ])
        self.assertEqual((r["stop_reason"], r["final_top20"][:3]), ("done", ["d1", "d3", "d5"]))

        # 9. full_sac (with loop!)
        r = self._run("full_sac", [
            'Thought: loop\n```python\na = search_sparse("all", 10)\nresult = [d for d in a if "hans zimmer" not in d.text]\n```\nDONE',
        ])
        self.assertEqual((r["stop_reason"], r["final_top20"][:3]), ("done", ["d1", "d3", "d5"]))

    def test_metrics_exact(self):
        self.assertAlmostEqual(evaluate.ndcg_at_k(["a"], ["a", "b"], 20), 1.0)
        self.assertAlmostEqual(evaluate.ndcg_at_k(["a"], ["b", "a"], 20), 1.0 / 1.584962500721156, places=5)
        self.assertAlmostEqual(evaluate.r_precision(["a"], ["b", "a"]), 0.0)
        self.assertAlmostEqual(evaluate.r_precision(["a", "b"], ["a", "c", "b"]), 0.5)
        self.assertAlmostEqual(evaluate.recall_at_k(["a", "b"], ["a", "c", "b"], 20), 1.0)


if __name__ == "__main__":
    unittest.main()
