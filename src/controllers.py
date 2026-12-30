"""All 9 retrieval controllers for Campaign 002, sharing identical Env, Session, caps, and observation format.

Methods:
  fixed        - Non-agentic BM25(100) + BGE-M3(100) -> RRF(100) -> CrossEncoder Rerank(20)
  ircot        - Interleaved CoT + hybrid search with accumulated pool -> Rerank(20)
  rewoo        - 1-call upfront planner (#E1 = tool(...)) -> worker execution
  react        - Step-by-step 1-action JSON tool calling
  react_accum  - Evidence-accumulating ReAct (explicit keep -> pool + finish)
  react_par    - Symmetric batch JSON tool calling (up to 16 actions/turn with intra-turn chaining)
  llmcompiler  - Parallel dependency-DAG planner ($1, $2, ...) + replanner
  dag_sac      - Straight-line Python assignments only (ablation)
  full_sac     - Executable Python Search-as-Code with loops, regex, and local Doc inspection
"""
import ast
import inspect
import json
import re
import time

from env import BudgetExceeded, CAPS, Doc, Ref, Session, rrf_union
import llm
import prompts
from sandbox import SDK_TOOLS, SacExecError, run_dag_sac, run_full_sac

ALL_METHODS = (
    "fixed", "ircot", "rewoo", "react", "react_accum",
    "react_par", "llmcompiler", "dag_sac", "full_sac",
    "full_sac_naive", "full_sac_no_repl", "full_sac_no_graph",
)


def format_obs(session: Session, created, name, ref, left: int, stdout: str = "") -> str:
    parts = ["Observation:"]
    if created:
        parts.extend(created)
    if stdout:
        parts.append("Output:")
        parts.append(stdout[:1800])
    if name is not None and ref is not None:
        parts.append(f"Top documents of {name}:")
        parts.append(session.observe(ref))
    parts.append(f"LLM calls left: {left}")
    return "\n".join(parts)


def _bind_tool_call(tool: str, args, session: Session, namespace: dict, allow_extra=()):
    if tool not in SDK_TOOLS and tool not in allow_extra:
        raise ValueError(f"unknown tool '{tool}'")
    if tool == "finish":
        fn = lambda ref: ref
    elif tool == "keep":
        fn = lambda ref: ref
    elif tool in ("union", "intersect"):
        fn = lambda refs, k=50: None
    else:
        fn = getattr(session, tool)

    sig = inspect.signature(fn)
    if isinstance(args, list):
        bound = sig.bind(*args)
    elif isinstance(args, dict):
        bound = sig.bind(**args)
    else:
        raise ValueError("args must be a JSON object or list")

    def resolve_ref(label):
        if isinstance(label, Ref):
            return label
        if not isinstance(label, str) or label not in namespace:
            raise ValueError(f"unknown label '{label}'")
        val = namespace[label]
        if not isinstance(val, Ref):
            raise ValueError(f"label '{label}' is not a result set")
        return val

    kwargs = dict(bound.arguments)
    for key in ("ref", "pos_ref"):
        if key in kwargs:
            kwargs[key] = resolve_ref(kwargs[key])
    if "neg_ref" in kwargs:
        v = kwargs["neg_ref"]
        kwargs["neg_ref"] = [resolve_ref(x) for x in v] if isinstance(v, list) else resolve_ref(v)
    if "refs" in kwargs:
        v = kwargs["refs"]
        if not isinstance(v, list):
            raise ValueError("refs must be a list of labels")
        kwargs["refs"] = [resolve_ref(x) for x in v]
    return tool, kwargs


def _eval_call_expr(expr_str: str, session: Session, namespace: dict, var_prefix: str):
    """Safely parse and execute a single Python-like tool call `tool(args...)` for ReWOO/LLMCompiler.

    Replaces `#E1` or `$1` tokens with valid identifiers before AST parsing.
    """
    if var_prefix == "#E":
        sanitized = re.sub(r"#E(\d+)\b", r"__VAR_E\1__", expr_str)
    else:
        sanitized = re.sub(r"\$(\d+)\b", r"__VAR_\1__", expr_str)

    node = ast.parse(sanitized.strip(), mode="eval").body
    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
        raise ValueError(f"expected tool(...), got: {expr_str}")
    tool = node.func.id
    if tool not in SDK_TOOLS:
        raise ValueError(f"unknown tool '{tool}'")

    def eval_arg(n):
        if isinstance(n, ast.Constant) and (n.value is None or type(n.value) in (str, int, float, bool)):
            return n.value
        if isinstance(n, ast.Name):
            m = re.fullmatch(r"__VAR_(E?\d+)__", n.id)
            if m:
                key = f"#{m.group(1)}" if var_prefix == "#E" else f"${m.group(1)}"
                if key not in namespace:
                    raise ValueError(f"unknown reference '{key}'")
                return namespace[key]
            if n.id in namespace:
                return namespace[n.id]
            raise ValueError(f"unknown identifier '{n.id}'")
        if isinstance(n, (ast.List, ast.Tuple)):
            return [eval_arg(x) for x in n.elts]
        raise ValueError(f"unsupported argument syntax in '{expr_str}'")

    args = [eval_arg(a) for a in node.args]
    kwargs = {kw.arg: eval_arg(kw.value) for kw in node.keywords}
    return tool, getattr(session, tool)(*args, **kwargs)


def _extract_action_line(reply: str) -> str:
    lines = reply.splitlines()
    for idx, line in enumerate(lines):
        s = line.strip()
        if s.startswith("Action:"):
            rest = s[7:].strip()
            if rest and not rest.startswith("```"):
                return rest
            # Handle JSON placed on subsequent line(s) or inside ```json block
            tail = "\n".join(lines[idx + 1:]).strip()
            m = re.search(r"```(?:json)?\s*\n(.*?)```", tail, re.S)
            if m:
                return m.group(1).strip()
            return tail
    raise ValueError("missing Action: line")


def _extract_python_block(reply: str):
    block = re.search(r"```(?:python|py)?\s*\n(.*?)```", reply, re.S)
    if block:
        return block.group(1).strip()
    if re.search(r"^\s*DONE\b", reply, re.M):
        return None
    raise ValueError("expected a ```python code block or DONE")


def _make_record(q, method, budget, model, enable_thinking, session, final_ref, all_refs,
                 turns, snapshots, reason, start, error=None):
    # Symmetric fallback across all 9 methods: if final_ref is empty, use last non-empty Ref produced
    if not error and (final_ref is None or len(final_ref) == 0) and all_refs:
        non_empty = [r for r in all_refs if isinstance(r, Ref) and len(r) > 0]
        if non_empty:
            final_ref = non_empty[-1]
    top20 = [] if error else session.finalize(q["question"], final_ref, CAPS["final_k"])
    pooled20 = []
    if not error and all_refs:
        u = rrf_union(all_refs, CAPS["rerank_in_max"], session.env)
        pooled20 = session.finalize(q["question"], u, CAPS["final_k"])
    row = {
        "qid": q["qid"],
        "benchmark": q["benchmark"],
        "qtype": q["qtype"],
        "method": method,
        "budget": budget,
        "model": model,
        "enable_thinking": bool(enable_thinking),
        "final_top20": top20,
        "pooled_top20": pooled20,
        "snapshots": snapshots,
        "turns": turns,
        "llm_calls": len(turns),
        "prompt_tokens": sum(t["prompt_tokens"] for t in turns),
        "completion_tokens": sum(t["completion_tokens"] for t in turns),
        "retrieval_calls": session.retrieval_calls,
        "reranked_docs": session.reranked,
        "seen_docs": len(session.seen),
        "latency_s": round(time.monotonic() - start, 4),
        "stop_reason": reason,
        "n_errors": sum(bool(t["error"]) for t in turns) + int(bool(error)),
    }
    if error:
        row["error"] = error
    return row


def run_controller(env, q, method: str, budget: int = 6, model: str = None, enable_thinking: bool = False):
    assert method in ALL_METHODS, f"Unknown method {method}"
    start = time.monotonic()
    session = Session(env)
    question = q["question"]
    schema_desc = (getattr(env, "schema", None) or {}).get("description", "")
    turns, snapshots, all_refs = [], [], []
    model_name = model or "qwen3.5-9b"

    try:
        # -------------------------------------------------- 1. FIXED (no LLM)
        if method == "fixed":
            s = session.search_sparse(question, 100)
            d = session.search_dense(question, 100)
            final_ref = session.union([s, d], 100)
            all_refs = [s, d]
            snapshots.append(session.to_doc_ids(final_ref, CAPS["final_k"]))
            return _make_record(q, method, 0, "none", False, session, final_ref, all_refs,
                                turns, snapshots, "finish", start)

        # -------------------------------------------------- 2. IRCOT
        if method == "ircot":
            messages = [
                {"role": "system", "content": prompts.ircot_system(budget, schema_desc)},
                {"role": "user", "content": prompts.first_user(question)},
            ]
            pool_ref = None
            reason = None
            for left in reversed(range(budget)):
                if left == 0:
                    messages[-1]["content"] += prompts.last_call_note("ircot")
                reply, pt, ct = llm.chat(messages, model=model, enable_thinking=enable_thinking)
                parsed = error = None
                obs = ""
                try:
                    m = re.search(r"^\s*Search:\s*(.+)$", reply, re.M)
                    if m:
                        query = m.group(1).strip().strip('"').strip("'")
                        parsed = query
                        s = session.search_sparse(query, 40)
                        d = session.search_dense(query, 40)
                        step_ref = session.union([s, d], 40)
                        all_refs.append(step_ref)
                        pool_ref = rrf_union(all_refs, 100, env)
                        obs = format_obs(session, [f"search({query!r}) -> {len(step_ref)} docs; pool -> {len(pool_ref)} docs"],
                                         "step_result", step_ref, left)
                    elif re.search(r"^\s*DONE\b", reply, re.M):
                        parsed = "DONE"
                        reason = "done"
                    else:
                        raise ValueError("expected `Search: <query>` or `DONE`")
                except (ValueError, BudgetExceeded) as exc:
                    error = str(exc)
                    obs = f"Observation: ERROR: {error}"
                    if isinstance(exc, BudgetExceeded):
                        reason = "retrieval_budget"
                snapshots.append(session.to_doc_ids(pool_ref, CAPS["final_k"]))
                turns.append(dict(reply=reply, parsed=parsed, observation=obs[:600], error=error,
                                  prompt_tokens=pt, completion_tokens=ct))
                if reason:
                    break
                messages.extend([{"role": "assistant", "content": reply}, {"role": "user", "content": obs}])
            final_ref = pool_ref
            return _make_record(q, method, budget, model_name, enable_thinking, session, final_ref, all_refs,
                                turns, snapshots, reason or "budget", start)

        # -------------------------------------------------- 3. REWOO (1-shot planner)
        if method == "rewoo":
            messages = [
                {"role": "system", "content": prompts.rewoo_system(1, schema_desc)},
                {"role": "user", "content": prompts.first_user(question)},
            ]
            reply, pt, ct = llm.chat(messages, model=model, enable_thinking=enable_thinking)
            ns = {}
            latest = None
            final_label = None
            error = None
            parsed_lines = []
            try:
                for line in reply.splitlines():
                    line = line.strip()
                    m_assign = re.match(r"^(#E\d+)\s*=\s*(.+)$", line)
                    if m_assign:
                        key, expr = m_assign.group(1), m_assign.group(2)
                        parsed_lines.append(f"{key} = {expr}")
                        _, val = _eval_call_expr(expr, session, ns, "#E")
                        ns[key] = val
                        if isinstance(val, Ref):
                            latest = val
                            all_refs.append(val)
                        continue
                    m_fin = re.match(r"^FINAL:\s*(#E\d+)", line)
                    if m_fin:
                        final_label = m_fin.group(1)
                if not parsed_lines:
                    raise ValueError("no #Ek = tool(...) steps found")
            except (ValueError, TypeError, KeyError, SyntaxError, BudgetExceeded) as exc:
                error = str(exc)
            final_ref = ns.get(final_label) if isinstance(ns.get(final_label), Ref) else latest
            snapshots.append(session.to_doc_ids(final_ref, CAPS["final_k"]))
            turns.append(dict(reply=reply, parsed="\n".join(parsed_lines), observation="", error=error,
                              prompt_tokens=pt, completion_tokens=ct))
            return _make_record(q, method, 1, model_name, enable_thinking, session, final_ref, all_refs,
                                turns, snapshots, "finish" if not error else "budget", start)

        # -------------------------------------------------- 4–6. REACT / REACT_ACCUM / REACT_PAR
        if method in ("react", "react_accum", "react_par"):
            sys_fn = getattr(prompts, f"{method}_system")
            messages = [
                {"role": "system", "content": sys_fn(budget, schema_desc)},
                {"role": "user", "content": prompts.first_user(question)},
            ]
            ns = {"pool": Ref([], env)} if method == "react_accum" else {}
            pool_refs = []
            latest = None
            final_ref = None
            reason = None
            extra = ("finish", "keep") if method == "react_accum" else ("finish",)

            for left in reversed(range(budget)):
                if left == 0:
                    messages[-1]["content"] += prompts.last_call_note(method)
                reply, pt, ct = llm.chat(messages, model=model, enable_thinking=enable_thinking)
                parsed = error = None
                obs = ""
                created, stdout_lines = [], []
                last_ref_name, last_ref = None, None
                try:
                    parsed = _extract_action_line(reply)
                    obj = json.loads(parsed)
                    batch = obj if (method == "react_par" and isinstance(obj, list)) else [obj]
                    if not (1 <= len(batch) <= (16 if method == "react_par" else 1)):
                        raise ValueError("invalid number of actions")
                    for act in batch:
                        if not isinstance(act, dict) or "tool" not in act or "args" not in act:
                            raise ValueError("action must be {\"tool\": ..., \"args\": ...}")
                        if method == "react_accum" and pool_refs:
                            ns["pool"] = rrf_union(pool_refs, 100, env)
                        tool, kwargs = _bind_tool_call(act["tool"], act["args"], session, ns, allow_extra=extra)
                        if tool == "finish":
                            final_ref = kwargs["ref"] if len(kwargs["ref"]) else latest
                            reason = "finish"
                            break
                        if tool == "keep":
                            pool_refs.append(kwargs["ref"])
                            ns["pool"] = rrf_union(pool_refs, 100, env)
                            last_ref_name, last_ref = "pool", ns["pool"]
                            created.append(f"pool += ref -> {len(ns['pool'])} docs")
                            continue
                        val = getattr(session, tool)(**kwargs)
                        if isinstance(val, Ref):
                            n_r = sum(1 for k in ns if k.startswith("r") and k[1:].isdigit()) + 1
                            label = f"r{n_r}"
                            ns[label] = latest = last_ref = val
                            last_ref_name = label
                            all_refs.append(val)
                            created.append(f"{label} = {tool} -> {len(val)} docs")
                        elif isinstance(val, str):
                            created.append(f"{tool} -> {len(val)} chars")
                            stdout_lines.append(val)
                    if not reason:
                        obs = format_obs(session, created, last_ref_name, last_ref, left, "\n".join(stdout_lines))
                except (ValueError, TypeError, KeyError, json.JSONDecodeError, BudgetExceeded) as exc:
                    error = str(exc)
                    obs = f"Observation: ERROR: {error}"
                    if isinstance(exc, BudgetExceeded):
                        reason = "retrieval_budget"
                cand = final_ref or (ns.get("pool") if (method == "react_accum" and pool_refs) else latest)
                snapshots.append(session.to_doc_ids(cand, CAPS["final_k"]))
                turns.append(dict(reply=reply, parsed=parsed, observation=obs[:600], error=error,
                                  prompt_tokens=pt, completion_tokens=ct))
                if reason:
                    break
                messages.extend([{"role": "assistant", "content": reply}, {"role": "user", "content": obs}])
            if final_ref is None:
                final_ref = ns.get("pool") if (method == "react_accum" and pool_refs) else latest
            return _make_record(q, method, budget, model_name, enable_thinking, session, final_ref, all_refs,
                                turns, snapshots, reason or "budget", start)

        # -------------------------------------------------- 7. LLMCOMPILER (DAG + Replanner)
        if method == "llmcompiler":
            messages = [
                {"role": "system", "content": prompts.llmcompiler_system(budget, schema_desc)},
                {"role": "user", "content": prompts.first_user(question)},
            ]
            ns = {}
            latest = None
            final_ref = None
            reason = None
            for left in reversed(range(budget)):
                if left == 0:
                    messages[-1]["content"] += prompts.last_call_note("llmcompiler")
                reply, pt, ct = llm.chat(messages, model=model, enable_thinking=enable_thinking)
                parsed_lines, created, stdout_lines = [], [], []
                error = None
                obs = ""
                join_key = None
                finish_key = None
                try:
                    n_tasks = 0
                    for line in reply.splitlines():
                        s = line.strip()
                        m_task = re.match(r"^(\d+)\.\s*(.+)$", s)
                        if m_task:
                            tid, expr = m_task.group(1), m_task.group(2)
                            # Strip trailing inline comment if outside quotes
                            if " #" in expr:
                                expr = expr.split(" #", 1)[0].strip()
                            n_tasks += 1
                            if n_tasks > 16:
                                raise ValueError("at most 16 DAG tasks per turn")
                            parsed_lines.append(f"{tid}. {expr}")
                            tool, val = _eval_call_expr(expr, session, ns, "$")
                            key = f"${tid}"
                            ns[key] = val
                            if isinstance(val, Ref):
                                latest = val
                                all_refs.append(val)
                                created.append(f"{key} = {tool} -> {len(val)} docs")
                            elif isinstance(val, str):
                                created.append(f"{key} = {tool} -> {len(val)} chars")
                                stdout_lines.append(val)
                            continue
                        m_fin = re.match(r"^FINISH:\s*(\$\d+)", s)
                        if m_fin:
                            finish_key = m_fin.group(1)
                            continue
                        m_join = re.match(r"^JOIN:\s*(\$\d+)", s)
                        if m_join:
                            join_key = m_join.group(1)
                    if finish_key:
                        if finish_key not in ns or not isinstance(ns[finish_key], Ref):
                            raise ValueError(f"FINISH target {finish_key} is not a valid result set")
                        final_ref = ns[finish_key]
                        reason = "finish"
                    elif not parsed_lines:
                        raise ValueError("expected numbered DAG tasks `1. tool(...)` or `FINISH: $k`")
                    else:
                        obs_key = join_key if (join_key in ns and isinstance(ns[join_key], Ref)) else None
                        obs_ref = ns[obs_key] if obs_key else latest
                        obs_name = obs_key or "latest"
                        obs = format_obs(session, created, obs_name, obs_ref, left, "\n".join(stdout_lines))
                except (ValueError, TypeError, KeyError, SyntaxError, BudgetExceeded) as exc:
                    error = str(exc)
                    obs = f"Observation: ERROR: {error}"
                    if isinstance(exc, BudgetExceeded):
                        reason = "retrieval_budget"
                cand = final_ref or (ns.get(join_key) if isinstance(ns.get(join_key), Ref) else latest)
                snapshots.append(session.to_doc_ids(cand, CAPS["final_k"]))
                turns.append(dict(reply=reply, parsed="\n".join(parsed_lines) or finish_key,
                                  observation=obs[:600], error=error, prompt_tokens=pt, completion_tokens=ct))
                if reason:
                    break
                messages.extend([{"role": "assistant", "content": reply}, {"role": "user", "content": obs}])
            if final_ref is None:
                final_ref = latest
            return _make_record(q, method, budget, model_name, enable_thinking, session, final_ref, all_refs,
                                turns, snapshots, reason or "budget", start)

        # -------------------------------------------------- 8 & 9. DAG_SAC and FULL_SAC (+ ablations)
        if method in ("dag_sac", "full_sac", "full_sac_naive", "full_sac_no_repl", "full_sac_no_graph"):
            if method == "dag_sac":
                sys_fn = prompts.dag_sac_system
                runner_fn = run_dag_sac
            elif method == "full_sac_naive":
                sys_fn = prompts.full_sac_naive_system
                runner_fn = run_full_sac
            elif method == "full_sac_no_repl":
                sys_fn = prompts.full_sac_system
                runner_fn = lambda src, sess, ns_: run_full_sac(src, sess, ns_, persist_on_error=False)
            elif method == "full_sac_no_graph":
                sys_fn = prompts.full_sac_system
                runner_fn = lambda src, sess, ns_: run_full_sac(src, sess, ns_, allow_neighbors=False)
                schema_desc = "\n".join(l for l in schema_desc.splitlines() if "edge" not in l.lower() and "<->" not in l)
            else:
                sys_fn = prompts.full_sac_system
                runner_fn = run_full_sac
            messages = [
                {"role": "system", "content": sys_fn(budget, schema_desc)},
                {"role": "user", "content": prompts.first_user(question)},
            ]
            ns = {}
            latest_ref = None
            reason = None

            for left in reversed(range(budget)):
                if left == 0:
                    messages[-1]["content"] += prompts.last_call_note(method)
                reply, pt, ct = llm.chat(messages, model=model, enable_thinking=enable_thinking)
                parsed = error = None
                obs = ""
                done_after = bool(re.search(r"```.*?```.*^\s*DONE\b", reply, re.S | re.M)) or bool(
                    re.search(r"^\s*DONE\s*$", reply, re.M)
                )
                try:
                    parsed = _extract_python_block(reply)
                    if parsed is None:
                        reason = "done"
                    else:
                        created, stdout, last_name = runner_fn(parsed, session, ns)
                        for v in ns.values():
                            if isinstance(v, Ref) and v not in all_refs:
                                all_refs.append(v)
                        if last_name and isinstance(ns.get(last_name), Ref):
                            latest_ref = ns[last_name]
                        if done_after:
                            reason = "done"
                        else:
                            obs_name = "result" if isinstance(ns.get("result"), Ref) else last_name
                            obs_ref = ns.get(obs_name) if obs_name else latest_ref
                            obs = format_obs(session, created, obs_name, obs_ref, left, stdout)
                except SacExecError as exc:
                    for v in ns.values():
                        if isinstance(v, Ref) and v not in all_refs:
                            all_refs.append(v)
                    error = str(exc)
                    parts = [f"Observation: ERROR: {error}"]
                    if exc.created:
                        parts.append("Persisted before error: " + ", ".join(exc.created[:10]))
                    if exc.stdout:
                        parts.append("Output before error:\n" + exc.stdout[:600])
                    parts.append(f"(Variables above are kept; fix only the failed step. Remaining calls: {left})")
                    obs = "\n".join(parts)
                    if done_after:
                        reason = "done"
                except (ValueError, TypeError, KeyError, IndexError, ZeroDivisionError,
                        AttributeError, NameError, RuntimeError, re.error,
                        SyntaxError, RecursionError, BudgetExceeded) as exc:
                    error = str(exc)
                    obs = f"Observation: ERROR: {error}"
                    if isinstance(exc, BudgetExceeded):
                        reason = "retrieval_budget"
                    elif done_after:
                        reason = "done"
                cand = ns.get("result") if isinstance(ns.get("result"), Ref) else latest_ref
                snapshots.append(session.to_doc_ids(cand, CAPS["final_k"]))
                turns.append(dict(reply=reply, parsed="DONE" if reason == "done" and parsed is None else parsed,
                                  observation=obs[:600], error=error, prompt_tokens=pt, completion_tokens=ct))
                if reason:
                    break
                messages.extend([{"role": "assistant", "content": reply}, {"role": "user", "content": obs}])

            final_ref = ns.get("result") if isinstance(ns.get("result"), Ref) else latest_ref
            return _make_record(q, method, budget, model_name, enable_thinking, session, final_ref, all_refs,
                                turns, snapshots, reason or "budget", start)

    except Exception as exc:
        return _make_record(q, method, budget, model_name, enable_thinking, session, None, all_refs,
                            turns, snapshots, "llm_error", start, repr(exc))
