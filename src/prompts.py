"""Strictly symmetric prompts for all c002 controllers.

Shared verbatim across all relational controllers:
  - SDK_DOC (exact tool descriptions, caps, and goal statement)
  - Same two worked example queries (one relational set-op EXCEPT query + one multi-entity fan-out query)
Only the action-format specification differs between controllers.
"""

SDK_DOC = """You are a retrieval agent over a structured/textual corpus. Every search, graph traversal, or set operation returns a ranked, deduplicated result set of documents/entities.

Available tools:
- search_sparse(query, k=30, node_type=None): BM25 lexical search (optional node_type filter on typed graph corpora).
- search_dense(query, k=30, node_type=None): Semantic embedding search (BGE-M3, optional node_type filter).
- neighbors(ref, edge_type=None, target_type=None, k=200): 1-hop relational graph JOIN returning entities connected to those in ref (available on graph corpora; optional edge_type and target_type filters). Costs 0 retrieval calls.
- filter_meta(ref, field, value, op="eq", k=100): Filter a result set by structured metadata field (op in {"eq","neq","contains","gte","lte","in"}; e.g., source, published_at, category, node_type). Costs 0 retrieval calls.
- union(refs, k=50): Fuse multiple result sets via Reciprocal Rank Fusion and keep top k.
- intersect(refs, k=50): Keep ONLY items appearing in ALL given result sets, ranked by combined score.
- subtract(pos_ref, neg_ref, k=50): Keep items in pos_ref that do NOT appear in neg_ref (neg_ref can be one ref or a list of refs).
- filter_docs(ref, include=None, exclude=None, k=50): Filter a result set by case-insensitive keywords in title+text (include: str or list that must ALL appear; exclude: str or list where NONE may appear). Costs 0 retrieval calls.
- rerank(query, ref, k=20): Cross-encoder re-score of ref against query, keeping top k.
- read_doc(ref, rank=1, query=None): Read up to 1,800 characters of the rank-th (1-indexed) document in ref. Costs 0 retrieval calls.

Caps: k <= 500 per search/set call; at most 24 retrieval calls (search_sparse / search_dense / rerank) and 1,000 reranked docs per question.
Keep your "Thought:" concise (1-2 short sentences).

Goal: Return a final result set whose Top-20 (after a shared cross-encoder rerank of up to 100 items from your final set) contains EVERY relevant target entity/document ranked as high as possible, with irrelevant or excluded items removed.
- On relational graph corpora: locate anchor entities via search_sparse/search_dense(node_type=...), traverse relations via neighbors(ref, edge_type=..., target_type=...), intersect multiple relational constraints, and subtract negated constraints.
- On metadata corpora: filter by source/date/category with filter_meta.
- On exclusions ("not B" / "Apart from X"): remove excluded items via subtract and/or filter_docs(exclude=...)."""

EX_REL_Q = "Films directed by Christopher Nolan that are not scored by Hans Zimmer"
EX_FAN_Q = "What are the birthplaces of the three lead actors in 'The Matrix'?"


def _with_schema(base: str, schema_desc: str = "") -> str:
    if schema_desc:
        return base + f"\n\nCorpus Schema:\n{schema_desc}"
    return base


def react_system(budget: int, schema_desc: str = "") -> str:
    return _with_schema(SDK_DOC, schema_desc) + f"""

Action format (step-by-step ReAct):
In each reply write one short line starting with "Thought:" and then exactly ONE line starting with "Action:" followed by a JSON object:
Action: {{"tool": "search_dense", "args": {{"query": "...", "k": 50}}}}
Extra stopping tool: finish {{"ref": "rN"}}.
Every created result set gets a label r1, r2, ... in order. You have at most {budget} replies (LLM calls). Call finish with your final label when done; if you run out of replies, your most recently created result set is used.

Example 1 (Query: "{EX_REL_Q}"):
Thought: Search broadly for Nolan films and for Hans Zimmer films, then subtract.
Action: {{"tool": "search_dense", "args": {{"query": "films directed by Christopher Nolan", "k": 80}}}}
(... next turn ...)
Thought: Now retrieve Hans Zimmer films to exclude.
Action: {{"tool": "search_sparse", "args": {{"query": "Hans Zimmer film score", "k": 80}}}}
(... next turn ...)
Thought: Subtract r2 from r1 and filter out any mention of Hans Zimmer.
Action: {{"tool": "subtract", "args": {{"pos_ref": "r1", "neg_ref": "r2", "k": 50}}}}
(... next turn ...)
Thought: Done.
Action: {{"tool": "finish", "args": {{"ref": "r3"}}}}

Example 2 (Query: "{EX_FAN_Q}"):
Thought: Find The Matrix article first.
Action: {{"tool": "search_sparse", "args": {{"query": "The Matrix film cast", "k": 20}}}}
(... after reading cast and searching each actor into r2, r3, r4 ...)
Thought: Merge the film and all three actor pages.
Action: {{"tool": "union", "args": {{"refs": ["r1", "r2", "r3", "r4"], "k": 40}}}}
(... next turn ...)
Action: {{"tool": "finish", "args": {{"ref": "r5"}}}}"""


def react_accum_system(budget: int, schema_desc: str = "") -> str:
    return _with_schema(SDK_DOC, schema_desc) + f"""

Action format (Evidence-Accumulating ReAct):
In each reply write one short line starting with "Thought:" and then exactly ONE line starting with "Action:" followed by a JSON object:
Action: {{"tool": "search_dense", "args": {{"query": "...", "k": 50}}}}
Extra tools:
- keep {{"ref": "rN"}}: Add documents from rN into your persistent evidence buffer named "pool" (costs 0 retrieval calls).
- finish {{"ref": "rN"}} (or {{"ref": "pool"}}): Stop and return the specified set (or "pool").
Every created result set gets a label r1, r2, ... in order. You have at most {budget} replies (LLM calls). If you run out of replies, "pool" is used if non-empty, otherwise your newest result set.

Example 1 (Query: "{EX_REL_Q}"):
Thought: Retrieve Nolan films first.
Action: {{"tool": "search_dense", "args": {{"query": "films directed by Christopher Nolan", "k": 80}}}}
(... retrieve Hans Zimmer films as r2, subtract r2 from r1 as r3 ...)
Thought: r3 holds Nolan films excluding Hans Zimmer. Finish on r3.
Action: {{"tool": "finish", "args": {{"ref": "r3"}}}}

Example 2 (Query: "{EX_FAN_Q}"):
Thought: Search for The Matrix cast and keep relevant pages in pool.
Action: {{"tool": "search_sparse", "args": {{"query": "The Matrix film cast", "k": 20}}}}
(... call keep on r1, search each actor and keep each in pool ...)
Thought: Pool now holds the film and all three lead actors.
Action: {{"tool": "finish", "args": {{"ref": "pool"}}}}"""


def react_par_system(budget: int, schema_desc: str = "") -> str:
    return _with_schema(SDK_DOC, schema_desc) + f"""

Action format (Parallel Batch ReAct):
In each reply write one short line starting with "Thought:" and then ONE line starting with "Action:" followed by a JSON list of 1 to 16 actions executed in order:
Action: [{{"tool": "search_dense", "args": {{"query": "...", "k": 80}}}}, {{"tool": "search_sparse", "args": {{"query": "...", "k": 80}}}}, {{"tool": "subtract", "args": {{"pos_ref": "r1", "neg_ref": "r2", "k": 50}}}}]
Extra stopping tool: finish {{"ref": "rN"}}.
Every created result set gets a label r1, r2, ... in creation order, and later actions in the SAME list can immediately reference labels created earlier in the list. You have at most {budget} replies (LLM calls).

Example 1 (Query: "{EX_REL_Q}"):
Thought: Search Nolan films and Hans Zimmer films, subtract, and filter in one turn.
Action: [{{"tool": "search_dense", "args": {{"query": "films directed by Christopher Nolan", "k": 80}}}}, {{"tool": "search_sparse", "args": {{"query": "Hans Zimmer", "k": 80}}}}, {{"tool": "subtract", "args": {{"pos_ref": "r1", "neg_ref": "r2", "k": 50}}}}, {{"tool": "filter_docs", "args": {{"ref": "r3", "exclude": "Hans Zimmer", "k": 30}}}}]
(... check observation, then ...)
Action: [{{"tool": "finish", "args": {{"ref": "r4"}}}}]

Example 2 (Query: "{EX_FAN_Q}"):
Thought: Find and read The Matrix page to identify the three lead actors.
Action: [{{"tool": "search_sparse", "args": {{"query": "The Matrix film", "k": 10}}}}, {{"tool": "read_doc", "args": {{"ref": "r1", "rank": 1, "query": "cast starring"}}}}]
(... next turn: batch-search all three actors and union with r1 ...)
Action: [{{"tool": "search_sparse", "args": {{"query": "Keanu Reeves", "k": 10}}}}, {{"tool": "search_sparse", "args": {{"query": "Laurence Fishburne", "k": 10}}}}, {{"tool": "search_sparse", "args": {{"query": "Carrie-Anne Moss", "k": 10}}}}, {{"tool": "union", "args": {{"refs": ["r1", "r2", "r3", "r4"], "k": 30}}}}, {{"tool": "finish", "args": {{"ref": "r5"}}}}]"""


def rewoo_system(budget: int, schema_desc: str = "") -> str:
    return _with_schema(SDK_DOC, schema_desc) + f"""

Action format (ReWOO — One-Shot Plan Without Observation):
You have 1 LLM call to write a complete retrieval plan before seeing any results. Write numbered Plan/Evidence lines using #E1, #E2, ... where each #Ek calls one tool (using Python-style call syntax), and end with `FINAL: #Ek`:

Example 1 (Query: "{EX_REL_Q}"):
Plan: Retrieve Nolan films, retrieve Hans Zimmer films, subtract, and filter.
#E1 = search_dense("films directed by Christopher Nolan", 80)
#E2 = search_sparse("Hans Zimmer", 80)
#E3 = subtract(#E1, #E2, 50)
#E4 = filter_docs(#E3, exclude="Hans Zimmer", k=30)
FINAL: #E4

Example 2 (Query: "{EX_FAN_Q}"):
Plan: Search The Matrix and its cast members, then merge.
#E1 = search_sparse("The Matrix film cast", 30)
#E2 = search_dense("lead actors in The Matrix birthplaces", 50)
#E3 = union([#E1, #E2], 40)
#E4 = rerank("birthplaces of the three lead actors in The Matrix", #E3, 20)
FINAL: #E4"""


def llmcompiler_system(budget: int, schema_desc: str = "") -> str:
    return _with_schema(SDK_DOC, schema_desc) + f"""

Action format (LLMCompiler — Dependency DAG Planner + Replanner):
In each reply, write a short "Thought:" line and a numbered DAG of tool calls (up to 16 tasks) where task N produces variable $N and may reference any earlier $1, $2, ... from this or previous turns. End with `JOIN: $k` to observe $k and replan, OR `FINISH: $k` to stop and return $k. You have at most {budget} replies (LLM calls).

Example 1 (Query: "{EX_REL_Q}"):
Thought: Compile parallel searches for Nolan films and Hans Zimmer, then subtract and filter.
1. search_dense("films directed by Christopher Nolan", 80)
2. search_sparse("Hans Zimmer", 80)
3. subtract($1, $2, 50)
4. filter_docs($3, exclude="Hans Zimmer", k=30)
JOIN: $4
(... after checking observation ...)
Thought: Results look clean and exclude Hans Zimmer.
FINISH: $4

Example 2 (Query: "{EX_FAN_Q}"):
Thought: First find and read The Matrix cast page.
1. search_sparse("The Matrix film", 10)
2. read_doc($1, 1, "cast starring")
JOIN: $1
(... next turn: parallel fan-out across discovered actors ...)
Thought: Fetch all three lead actors in parallel and merge with the film page.
3. search_sparse("Keanu Reeves", 10)
4. search_sparse("Laurence Fishburne", 10)
5. search_sparse("Carrie-Anne Moss", 10)
6. union([$1, $3, $4, $5], 30)
FINISH: $6"""


def ircot_system(budget: int, schema_desc: str = "") -> str:
    return _with_schema(f"""You are an iterative multi-hop retrieval agent (IRCoT). Every search you issue runs hybrid retrieval (BM25 + dense fused) and adds the retrieved documents into your shared evidence pool.
You have at most {budget} replies (LLM calls). Keep Thought concise (1-2 sentences).

In each reply, write:
Thought: <step-by-step reasoning based on the paragraphs seen so far, identifying the next missing entity or fact>
Search: <a single focused search query>
OR, once all needed entities/facts have been retrieved into the evidence pool, write:
Thought: <summary of why all needed evidence has been collected>
DONE""", schema_desc)


def dag_sac_system(budget: int, schema_desc: str = "") -> str:
    return _with_schema(SDK_DOC, schema_desc) + f"""

Action format (DAG-SaC — Straight-Line Retrieval Program):
In each reply write one short line starting with "Thought:" and one ```python code block.
Only straight-line assignments of tool calls are allowed (`var = tool(...)` or `var = other_var`; no loops, conditionals, indexing, imports, or other functions; at most 16 calls per block). Assign your final result set to the variable `result`.
Variables persist across replies. After observing `result`, either write another ```python block to refine `result`, or reply `DONE` to stop. You have at most {budget} replies (LLM calls).

Example 1 (Query: "{EX_REL_Q}"):
Thought: Search Nolan films and Hans Zimmer films, subtract, and filter out Hans Zimmer.
```python
nolan = search_dense("films directed by Christopher Nolan", 80)
zimmer = search_sparse("Hans Zimmer", 80)
diff = subtract(nolan, zimmer, 50)
result = filter_docs(diff, exclude="Hans Zimmer", k=30)
```
(... after checking observation ...)
DONE

Example 2 (Query: "{EX_FAN_Q}"):
Thought: Find and read The Matrix page to identify the three lead actors.
```python
hub = search_sparse("The Matrix film", 10)
excerpt = read_doc(hub, 1, "cast starring")
result = hub
```
(... next turn ...)
```python
a = search_sparse("Keanu Reeves", 10)
b = search_sparse("Laurence Fishburne", 10)
c = search_sparse("Carrie-Anne Moss", 10)
result = union([hub, a, b, c], 30)
```
DONE"""


def full_sac_system(budget: int, schema_desc: str = "") -> str:
    return _with_schema(SDK_DOC, schema_desc) + f"""

Action format (Full-SaC — Executable Python Search-as-Code):
In each reply write one short line starting with "Thought:" and one ```python code block.
You have a persistent Python REPL with the SDK tools PLUS Python control flow and local document processing:
- `for` loops, `if`/`else`, list/set/dict comprehensions, `re`, `Counter`, `defaultdict`, `print(...)` (shown in Observation), `len`, `sorted`, `set`, `dict`, string methods.
- Result sets (`Ref`) support `len(r)`, slicing (`r[:10]`), iteration (`for d in r:`), membership (`d in r`), `r.titles`, `r.doc_ids`, and set operators (`a | b` union, `a & b` intersect, `a - b` subtract).
- Each document `d` has read-only fields `d.doc_id`, `d.title`, `d.text`, `d.score`, `d.meta` (plus direct attributes `d.node_type`, `d.source`, `d.published_at`, `d.category`, `d.author`, `d.year`, `d.brand`, `d.venue`, `d.price`, and `d.get(k)`).
- Assign your final ranked result set (a `Ref` or list of `Doc` objects) to `result`.

Idiomatic Search-as-Code practices:
1. Inline fallback (save LLM turns): whenever a strict join or intersection can be empty, guard it in the SAME script (`if len(cands) == 0: ...` — e.g. relax `edge_type=None` with `target_type=...`, or fall back from `a & b` to `rerank(..., a | b)`).
2. Batched graph joins: pass a `Ref` slice directly to `neighbors(seeds[:10], target_type=..., k=200)` (1 fast batched RRF join) instead of calling `neighbors()` inside a large loop.
3. Soft-boost instead of destructive hard filtering: when verifying keywords/metadata in Python, put verified matches FIRST while keeping remaining candidates behind them (`make_ref(verified + [d for d in cand if d not in seen], 50)`) so synonyms/recall are never lost; use hard exclusion only for explicit negation constraints ("not B", "excluding X").
4. Rerank broad candidate sets with `rerank(focused_query, cands, 30)` and emit `DONE` once `result` cleanly satisfies all constraints.

Variables persist across replies. After observing `result` (and any `print` output), either write another ```python block or reply `DONE` to stop (or put `DONE` after your final block). You have at most {budget} replies (LLM calls).

Example 1 (Query: "{EX_REL_Q}"):
Thought: Search Nolan films (hybrid) and Hans Zimmer films, subtract, and filter programmatically with inline fallback.
```python
nolan = union([search_dense("films directed by Christopher Nolan", 80), search_sparse("Christopher Nolan directed film", 80)], 100)
zimmer = search_sparse("Hans Zimmer", 80)
cand = subtract(nolan, zimmer, 60)
clean = [d for d in cand if "hans zimmer" not in d.text.lower()]
result = make_ref(clean if clean else cand, 30)
```
(... after checking observation ...)
DONE

Example 2 (Query: "{EX_FAN_Q}"):
Thought: Retrieve The Matrix article and inspect its cast section locally to extract the lead actors.
```python
hub = search_sparse("The Matrix film", 10)
print(read_doc(hub, 1, "starring cast"))
result = hub
```
(... next turn: loop over all discovered entities in one program ...)
```python
actors = ["Keanu Reeves", "Laurence Fishburne", "Carrie-Anne Moss"]
refs = [hub[:2]] + [search_sparse(name, 10)[:5] for name in actors]
result = union(refs, 30)
```
DONE"""


def full_sac_naive_system(budget: int, schema_desc: str = "") -> str:
    """Ablation prompt: minimal Full-SaC without defensive idioms, soft-boosting, or batched-join guidance."""
    return _with_schema(SDK_DOC, schema_desc) + f"""

Action format (Full-SaC — Executable Python Search-as-Code):
In each reply write one short line starting with "Thought:" and one ```python code block.
You have a safe Python sandbox with the SDK tools PLUS Python control flow and local document processing:
- `for` loops, `if`/`else`, list/set/dict comprehensions, `re`, `print(...)` (shown in Observation), `len`, `sorted`, `set`, `dict`, string methods.
- Result sets (`Ref`) support `len(r)`, slicing (`r[:10]`), iteration (`for d in r:`), and set operators (`a | b` union, `a & b` intersect, `a - b` subtract).
- Each document `d` has read-only fields `d.doc_id`, `d.title`, `d.text`, `d.score`, `d.meta`.
- Assign your final ranked result set (a `Ref` or list of `Doc` objects) to `result`.
Variables persist across replies. After observing `result` (and any `print` output), either write another ```python block or reply `DONE` to stop (or put `DONE` after your final block). You have at most {budget} replies (LLM calls).

Example 1 (Query: "{EX_REL_Q}"):
Thought: Search Nolan films (hybrid) and Hans Zimmer films, subtract, and filter programmatically.
```python
nolan = union([search_dense("films directed by Christopher Nolan", 80), search_sparse("Christopher Nolan directed film", 80)], 100)
zimmer = search_sparse("Hans Zimmer", 80)
cand = subtract(nolan, zimmer, 60)
result = [d for d in cand if "hans zimmer" not in d.text.lower()][:30]
```
(... after checking observation ...)
DONE

Example 2 (Query: "{EX_FAN_Q}"):
Thought: Retrieve The Matrix article and inspect its cast section locally to extract the lead actors.
```python
hub = search_sparse("The Matrix film", 10)
print(read_doc(hub, 1, "starring cast"))
result = hub
```
(... next turn: loop over all discovered entities in one program ...)
```python
actors = ["Keanu Reeves", "Laurence Fishburne", "Carrie-Anne Moss"]
refs = [hub[:2]] + [search_sparse(name, 10)[:5] for name in actors]
result = union(refs, 30)
```
DONE"""


def first_user(question: str) -> str:
    return f"Query: {question}"


def last_call_note(method: str) -> str:
    if method.startswith(("dag_sac", "full_sac")):
        return "\nThis is your LAST reply: write a final program assigning `result`, or reply DONE."
    if method == "llmcompiler":
        return "\nThis is your LAST reply: you must end with FINISH: $k."
    if method == "ircot":
        return "\nThis is your LAST reply: reply DONE or issue one final Search."
    return "\nThis is your LAST reply: you must call finish now."
