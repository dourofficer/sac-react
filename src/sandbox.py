"""Safe AST-validated Python execution sandboxes for DAG-SaC and Full-SaC.

- DAG-SaC: straight-line tool-call assignments only (no loops, conditionals, or doc inspection).
  Isolates Python DAG syntax vs JSON/DAG schemas (LLMCompiler / ReAct-Parallel).
- Full-SaC: safe Python subset supporting bounded for-loops, conditionals, list/set/dict
  comprehensions, string/regex ops, slicing, set operators (|, &, -), and read-only Doc inspection.
  Blocks all imports, I/O, dunder access, while-loops, and arbitrary code execution.
"""
import ast
import re as _re
import traceback as _tb

from env import Doc, Ref, Session


class SacExecError(ValueError):
    """Runtime error inside a SaC program carrying partial execution context."""
    def __init__(self, message: str, created=None, stdout: str = ""):
        super().__init__(message)
        self.created = created or []
        self.stdout = stdout

SDK_TOOLS = {
    "search_sparse", "search_dense", "union", "intersect",
    "subtract", "filter_docs", "filter_meta", "neighbors", "rerank", "read_doc", "make_ref",
}

# ------------------------------------------------------------------ DAG-SaC (strict straight-line)
def _dag_arg(node, names):
    if isinstance(node, ast.Constant) and (node.value is None or type(node.value) in (str, int)):
        return node.value
    if isinstance(node, ast.Name):
        if node.id not in names:
            raise ValueError(f"unknown variable '{node.id}'")
        return names[node.id]
    if isinstance(node, (ast.List, ast.Tuple)):
        return [_dag_arg(x, names) for x in node.elts]
    raise ValueError("DAG-SaC arguments must be strings, integers, None, variables, or lists")


def run_dag_sac(source: str, session: Session, namespace: dict):
    """Validate and execute a straight-line DAG-SaC program. Returns (created_log, stdout, latest_name)."""
    tree = ast.parse(source)
    sim_names = set(namespace.keys())
    plan = []
    call_count = 0
    for stmt in tree.body:
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
            continue
        if (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name)):
            target = stmt.targets[0].id
            if target in SDK_TOOLS or target.startswith("_"):
                raise ValueError(f"invalid variable name '{target}'")
            if isinstance(stmt.value, ast.Name):
                if stmt.value.id not in sim_names:
                    raise ValueError(f"unknown variable '{stmt.value.id}'")
                sim_names.add(target)
                plan.append((target, stmt.value))
                continue
            if isinstance(stmt.value, ast.Call) and isinstance(stmt.value.func, ast.Name):
                tool = stmt.value.func.id
                if tool not in SDK_TOOLS:
                    raise ValueError(f"tool '{tool}' not allowed in DAG-SaC")
                keys = [kw.arg for kw in stmt.value.keywords]
                if None in keys or len(set(keys)) != len(keys):
                    raise ValueError("invalid keyword arguments")
                for arg in [*stmt.value.args, *(kw.value for kw in stmt.value.keywords)]:
                    _dag_arg(arg, {k: None for k in sim_names})
                call_count += 1
                if call_count > 16:
                    raise ValueError("at most 16 calls per DAG-SaC turn")
                sim_names.add(target)
                plan.append((target, stmt.value))
                continue
        raise ValueError("DAG-SaC only allows `var = tool(...)` or `var = other_var` statements")

    created = []
    stdout_lines = []
    latest_name = None
    for target, rhs in plan:
        if isinstance(rhs, ast.Name):
            val = namespace[rhs.id]
            namespace[target] = val
            latest_name = target
            if isinstance(val, Ref):
                created.append(f"{target} = {rhs.id} -> {len(val)} docs")
            continue
        tool = rhs.func.id
        args = [_dag_arg(a, namespace) for a in rhs.args]
        kwargs = {kw.arg: _dag_arg(kw.value, namespace) for kw in rhs.keywords}
        val = getattr(session, tool)(*args, **kwargs)
        namespace[target] = val
        latest_name = target
        if isinstance(val, Ref):
            created.append(f"{target} = {tool} -> {len(val)} docs")
        elif isinstance(val, str):
            created.append(f"{target} = {tool} -> {len(val)} chars")
            stdout_lines.append(val)
    return created, "\n".join(stdout_lines), latest_name


# ------------------------------------------------------------------ Full-SaC (safe Python subset)
ALLOWED_NODES = (
    ast.Module, ast.Assign, ast.AugAssign, ast.AnnAssign, ast.Expr,
    ast.For, ast.If, ast.IfExp, ast.Break, ast.Continue, ast.Pass,
    ast.Try, ast.ExceptHandler,
    ast.FunctionDef, ast.Return,
    ast.BoolOp, ast.BinOp, ast.UnaryOp, ast.Compare, ast.Call, ast.keyword,
    ast.Name, ast.Load, ast.Store, ast.Constant,
    ast.List, ast.Tuple, ast.Set, ast.Dict, ast.Starred,
    ast.Subscript, ast.Slice, ast.Attribute,
    ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp, ast.comprehension,
    ast.JoinedStr, ast.FormattedValue,
    ast.Lambda, ast.arguments, ast.arg,
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod,
    ast.BitOr, ast.BitAnd, ast.BitXor,
    ast.And, ast.Or, ast.Not, ast.USub, ast.UAdd,
    ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.In, ast.NotIn, ast.Is, ast.IsNot,
)

FORBIDDEN_NAMES = {
    "__import__", "eval", "exec", "compile", "open", "input", "globals", "locals",
    "vars", "dir", "getattr", "setattr", "delattr", "type", "object", "super",
    "breakpoint", "memoryview", "bytearray", "classmethod", "staticmethod", "property",
}

MAX_LOOP_STEPS = 2000


class _LoopGuard:
    def __init__(self, limit=MAX_LOOP_STEPS):
        self.limit = limit
        self.steps = 0

    def step(self):
        self.steps += 1
        if self.steps > self.limit:
            raise ValueError(f"loop/call iteration limit ({self.limit}) exceeded")

    def wrap(self, iterable):
        for item in iterable:
            self.step()
            yield item


class _InstrumentLoops(ast.NodeTransformer):
    def visit_FunctionDef(self, node):
        self.generic_visit(node)
        guard_call = ast.Expr(value=ast.Call(func=ast.Name(id="_loop_step", ctx=ast.Load()), args=[], keywords=[]))
        node.body.insert(0, guard_call)
        return node

    def visit_For(self, node):
        self.generic_visit(node)
        node.iter = ast.Call(
            func=ast.Name(id="_loop_wrap", ctx=ast.Load()),
            args=[node.iter],
            keywords=[],
        )
        return node

    def visit_comprehension(self, node):
        self.generic_visit(node)
        node.iter = ast.Call(
            func=ast.Name(id="_loop_wrap", ctx=ast.Load()),
            args=[node.iter],
            keywords=[],
        )
        return node


class _SafeRe:
    IGNORECASE = _re.IGNORECASE
    MULTILINE = _re.MULTILINE
    DOTALL = _re.DOTALL

    @staticmethod
    def findall(pattern, string, flags=0):
        return _re.findall(pattern, str(string)[:50000], flags)

    @staticmethod
    def search(pattern, string, flags=0):
        return _re.search(pattern, str(string)[:50000], flags)

    @staticmethod
    def sub(pattern, repl, string, count=0, flags=0):
        return _re.sub(pattern, repl, str(string)[:50000], count=count, flags=flags)

    @staticmethod
    def split(pattern, string, maxsplit=0, flags=0):
        return _re.split(pattern, str(string)[:50000], maxsplit=maxsplit, flags=flags)


def validate_full_ast(source: str) -> ast.Module:
    # Strip harmless standard imports (re / collections already available) and bare DONE lines
    cleaned = _re.sub(r"^\s*import\s+(re|collections|math)\s*$", "pass", source, flags=_re.M)
    cleaned = _re.sub(r"^\s*from\s+(re|collections|math)\s+import\s+[^\n]+$", "pass", cleaned, flags=_re.M)
    cleaned = _re.sub(r"^\s*DONE\s*$", "pass", cleaned, flags=_re.M)
    tree = ast.parse(cleaned)
    for node in ast.walk(tree):
        if not isinstance(node, ALLOWED_NODES):
            raise ValueError(f"disallowed syntax: {type(node).__name__}")
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise ValueError(f"access to private attribute '{node.attr}' is forbidden")
        if isinstance(node, ast.Name):
            if (node.id != "_" and node.id.startswith("_")) or node.id in FORBIDDEN_NAMES:
                raise ValueError(f"disallowed identifier '{node.id}'")
            if isinstance(node.ctx, ast.Store) and node.id in SDK_TOOLS:
                raise ValueError(f"cannot overwrite SDK tool '{node.id}' with a variable; choose a different variable name (e.g. '{node.id}_res')")
        if isinstance(node, ast.FunctionDef):
            if node.name.startswith("_") or node.name in FORBIDDEN_NAMES or node.name in SDK_TOOLS:
                raise ValueError(f"disallowed function name '{node.name}'")
            if node.decorator_list:
                raise ValueError("decorators are not allowed in Full-SaC")
    tree = _InstrumentLoops().visit(tree)
    ast.fix_missing_locations(tree)
    return tree


def run_full_sac(source: str, session: Session, namespace: dict,
                 persist_on_error: bool = True, allow_neighbors: bool = True):
    """Validate and execute a Full-SaC program inside a hardened sandbox.

    Returns (created_log, stdout, latest_ref_name).
    """
    tree = validate_full_ast(source)
    code = compile(tree, "<sac>", "exec")

    stdout_buf = []

    def safe_print(*args, sep=" ", end="\n"):
        text = sep.join(str(a) for a in args) + end
        if sum(len(x) for x in stdout_buf) < 4000:
            stdout_buf.append(text[:2000])

    from collections import Counter, defaultdict
    guard = _LoopGuard()
    safe_builtins = {
        "len": len, "range": lambda *a: range(*a) if len(a) <= 3 else (_ for _ in ()).throw(ValueError("bad range")),
        "min": min, "max": max, "sum": sum, "sorted": sorted,
        "enumerate": enumerate, "zip": zip, "reversed": reversed,
        "list": list, "set": set, "dict": dict, "tuple": tuple,
        "str": str, "int": int, "float": float, "bool": bool,
        "any": any, "all": all, "abs": abs, "round": round,
        "isinstance": isinstance, "print": safe_print,
        "hasattr": lambda o, a: isinstance(a, str) and not a.startswith("_") and hasattr(o, a),
        "Counter": Counter, "defaultdict": defaultdict,
        "Exception": Exception, "ValueError": ValueError, "KeyError": KeyError, "IndexError": IndexError,
        "None": None, "True": True, "False": False,
    }
    reserved = {"__builtins__", "_loop_wrap", "_loop_step", "re", "Doc", "Ref", "Counter", "defaultdict"} | SDK_TOOLS
    # Single namespace dict so generator expressions / comprehensions / lambdas see all top-level vars!
    exec_ns = dict(namespace)
    exec_ns.update({
        "__builtins__": safe_builtins,
        "_loop_wrap": guard.wrap,
        "_loop_step": guard.step,
        "re": _SafeRe,
        "Doc": Doc,
        "Ref": Ref,
        "Counter": Counter,
        "defaultdict": defaultdict,
    })
    for tool in SDK_TOOLS:
        if tool == "neighbors" and not allow_neighbors:
            def _no_nbr(*_a, **_kw):
                raise ValueError("neighbors() is disabled in this text-only ablation")
            exec_ns[tool] = _no_nbr
        else:
            exec_ns[tool] = getattr(session, tool)

    before_ids = {k: id(v) for k, v in namespace.items()}
    prev_res = namespace.get("result") if isinstance(namespace.get("result"), Ref) and len(namespace.get("result")) > 0 else None
    exc_raised = None
    exc_line = None
    try:
        exec(code, exec_ns)
    except Exception as exc:
        exc_raised = exc
        tb_entries = _tb.extract_tb(exc.__traceback__)
        sac_frames = [f for f in tb_entries if f.filename == "<sac>"]
        if sac_frames:
            exc_line = sac_frames[-1].lineno

    # Coerce `result` if model assigned a list[Doc], list[Ref], or Doc
    if "result" in exec_ns and not isinstance(exec_ns["result"], Ref) and exec_ns["result"] is not None:
        val = exec_ns["result"]
        if isinstance(val, (Doc, list, tuple)):
            try:
                exec_ns["result"] = session.make_ref(val, k=100)
            except Exception:
                pass

    # If a non-empty `result` was overwritten by an empty Ref, preserve it as `prev_result`
    if prev_res is not None and isinstance(exec_ns.get("result"), Ref) and len(exec_ns["result"]) == 0:
        namespace["prev_result"] = prev_res

    # Persist user variables created before any runtime error (matches sequential execution semantics)
    created = []
    latest_ref_name = None
    for k, v in exec_ns.items():
        if k.startswith("_") or k in reserved:
            continue
        namespace[k] = v
        if before_ids.get(k) != id(v):
            if isinstance(v, Ref):
                tag = " (EMPTY)" if len(v) == 0 else ""
                created.append(f"{k} -> {len(v)} docs{tag}")
                latest_ref_name = k
            elif isinstance(v, list) and v and all(isinstance(x, Doc) for x in v):
                created.append(f"{k} -> list[{len(v)} Docs]")
            elif isinstance(v, (list, set, tuple)):
                tag = " (EMPTY)" if len(v) == 0 else ""
                created.append(f"{k} -> {type(v).__name__}({len(v)}){tag}")
            elif isinstance(v, str) and len(v) <= 120:
                created.append(f"{k} = {v!r}")

    out_text = "".join(stdout_buf).strip()[:1800]
    if exc_raised is not None:
        from env import BudgetExceeded
        if isinstance(exc_raised, BudgetExceeded):
            raise exc_raised
        if not persist_on_error:
            # Ablation: roll back variables from the failed turn & emit generic error only
            for k in list(namespace.keys()):
                if k not in before_ids:
                    namespace.pop(k, None)
            raise ValueError(f"{type(exc_raised).__name__}: {exc_raised}")
        src_lines = source.splitlines()
        loc = ""
        if exc_line and 1 <= exc_line <= len(src_lines):
            loc = f"Line {exc_line} (`{src_lines[exc_line - 1].strip()[:90]}`): "
        raise SacExecError(f"{loc}{type(exc_raised).__name__}: {exc_raised}", created=created, stdout=out_text)

    return created, out_text, latest_ref_name
