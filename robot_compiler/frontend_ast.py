"""Static AST source-span instrumentation and print-hoisting frontend.

Rewrites agent Python cells so every fusable motion call records its exact
`(lineno, end_lineno, snippet)` anchor and pure `print(...)` calls between
consecutive motions are deferred and dropped cleanly if their stage is truncated.
"""

from __future__ import annotations

import ast

DEFAULT_TARGET_OBJECTS: tuple[str, ...] = ("cad", "robot")

DEFAULT_FUSABLE_METHODS: frozenset[str] = frozenset({
    "move_to",
    "move_chain",
    "move_both",
    "move_both_chain",
    "grip",
    "hand",
    "wait",
    "goto",
    "gripper",
    "step_hand_segments",
    "step_hand_path",
})

_HARD_BARRIER_NAMES: frozenset[str] = frozenset({
    "snap",
    "state",
    "show",
    "finish",
    "input",
    "open",
})

_PURE_BUILTIN_CALLS: frozenset[str] = frozenset({
    "print",
    "bool",
    "int",
    "float",
    "str",
    "repr",
    "len",
    "round",
    "abs",
    "min",
    "max",
    "sum",
    "list",
    "tuple",
    "dict",
    "set",
    "sorted",
    "enumerate",
    "zip",
})


def _is_fusable_call(
    node: ast.AST | None,
    target_objects: tuple[str, ...],
    fusable_methods: frozenset[str],
) -> bool:
    if not isinstance(node, ast.Call):
        return False
    fn = node.func
    is_target_method = (
        isinstance(fn, ast.Attribute)
        and isinstance(fn.value, ast.Name)
        and fn.value.id in target_objects
        and fn.attr in fusable_methods
    )
    is_bare_wait = isinstance(fn, ast.Name) and fn.id == "wait"
    if not (is_target_method or is_bare_wait):
        return False
    for kw in node.keywords:
        if kw.arg == "dry_run" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
            return False
    return True


def _stmt_is_fusable(
    stmt: ast.stmt,
    target_objects: tuple[str, ...],
    fusable_methods: frozenset[str],
) -> bool:
    if isinstance(stmt, ast.Expr):
        return _is_fusable_call(stmt.value, target_objects, fusable_methods)
    if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
        return _is_fusable_call(stmt.value, target_objects, fusable_methods)
    if isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
        return _is_fusable_call(stmt.value, target_objects, fusable_methods)
    return False


def _is_pure_deferrable_print(stmt: ast.stmt, target_objects: tuple[str, ...]) -> bool:
    if not isinstance(stmt, ast.Expr) or not isinstance(stmt.value, ast.Call):
        return False
    call = stmt.value
    if not (isinstance(call.func, ast.Name) and call.func.id == "print"):
        return False
    for node in ast.walk(call):
        if isinstance(node, (ast.NamedExpr, ast.Await, ast.Yield, ast.YieldFrom, ast.Lambda)):
            return False
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            return False
        if isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Name):
                if fn.id in _HARD_BARRIER_NAMES or fn.id not in _PURE_BUILTIN_CALLS:
                    return False
            elif isinstance(fn, ast.Attribute):
                if isinstance(fn.value, ast.Name) and fn.value.id in target_objects:
                    return False
                if fn.attr not in (
                    "get",
                    "keys",
                    "values",
                    "items",
                    "to_dict",
                    "round",
                    "tolist",
                    "strip",
                    "lower",
                    "upper",
                    "format",
                ):
                    return False
            else:
                return False
    return True


def _stmt_is_hard_barrier(
    stmt: ast.stmt,
    target_objects: tuple[str, ...],
    fusable_methods: frozenset[str],
) -> bool:
    if isinstance(
        stmt,
        (
            ast.If,
            ast.While,
            ast.For,
            ast.AsyncFor,
            ast.With,
            ast.AsyncWith,
            ast.Try,
            ast.Assert,
            ast.Return,
            ast.Raise,
            ast.Break,
            ast.Continue,
            ast.FunctionDef,
            ast.AsyncFunctionDef,
            ast.ClassDef,
        ),
    ):
        return True
    for node in ast.walk(stmt):
        if isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Name) and fn.id in _HARD_BARRIER_NAMES:
                return True
            if (
                isinstance(fn, ast.Attribute)
                and isinstance(fn.value, ast.Name)
                and fn.value.id in target_objects
                and fn.attr not in fusable_methods
            ):
                return True
    return False


def _collect_load_names(call: ast.Call, target_objects: tuple[str, ...]) -> list[str]:
    names: list[str] = []
    seen: set[str] = set()
    skip = set(_PURE_BUILTIN_CALLS) | set(target_objects)
    for arg in list(call.args) + [kw.value for kw in call.keywords]:
        for node in ast.walk(arg):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                nm = node.id
                if nm not in skip and nm not in seen:
                    seen.add(nm)
                    names.append(nm)
    return names


def _source_snippet(source_lines: list[str], stmt: ast.stmt) -> str:
    lineno = int(getattr(stmt, "lineno", 1))
    end_lineno = int(getattr(stmt, "end_lineno", lineno))
    if 1 <= lineno <= len(source_lines):
        raw = " ".join(
            ln.strip() for ln in source_lines[lineno - 1 : min(end_lineno, lineno + 1)]
        )
    else:
        raw = ast.unparse(stmt)
    raw = " ".join(raw.split())
    return raw[:120]


class _CompilerFrontendTransformer(ast.NodeTransformer):
    def __init__(
        self,
        source_lines: list[str],
        target_objects: tuple[str, ...],
        fusable_methods: frozenset[str],
        defer_print_fn: str,
        stage_ctx_fn: str,
        barrier_fn: str | None = None,
    ) -> None:
        self.source_lines = source_lines
        self.target_objects = target_objects
        self.fusable_methods = fusable_methods
        self.defer_print_fn = defer_print_fn
        self.stage_ctx_fn = stage_ctx_fn
        self.barrier_fn = barrier_fn

    def _wrap_call(self, stmt: ast.AST, call: ast.Call) -> ast.Call:
        lineno = int(getattr(stmt, "lineno", getattr(call, "lineno", 1)))
        end_lineno = int(getattr(stmt, "end_lineno", lineno))
        snippet = _source_snippet(self.source_lines, stmt)  # type: ignore[arg-type]
        lam = ast.Lambda(
            args=ast.arguments(
                posonlyargs=[],
                args=[],
                vararg=None,
                kwonlyargs=[],
                kw_defaults=[],
                kwarg=None,
                defaults=[],
            ),
            body=call,
        )
        wrapped = ast.Call(
            func=ast.Name(id=self.stage_ctx_fn, ctx=ast.Load()),
            args=[
                ast.Constant(value=lineno),
                ast.Constant(value=end_lineno),
                ast.Constant(value=snippet),
                lam,
            ],
            keywords=[],
        )
        return ast.copy_location(wrapped, call)

    def _wrap_call_node(self, call: ast.Call) -> ast.Call:
        return self._wrap_call(call, call)

    def visit_Call(self, node: ast.Call) -> ast.AST:
        self.generic_visit(node)
        if _is_fusable_call(node, self.target_objects, self.fusable_methods):
            return self._wrap_call_node(node)
        return node

    def _wrap_deferred_print(self, stmt: ast.Expr) -> ast.Expr:
        call = stmt.value
        assert isinstance(call, ast.Call)
        bound = _collect_load_names(call, self.target_objects)
        defaults = [ast.Name(id=nm, ctx=ast.Load()) for nm in bound]
        lam = ast.Lambda(
            args=ast.arguments(
                posonlyargs=[],
                args=[ast.arg(arg=nm) for nm in bound],
                vararg=None,
                kwonlyargs=[],
                kw_defaults=[],
                kwarg=None,
                defaults=defaults,
            ),
            body=call,
        )
        wrapped = ast.Expr(
            value=ast.Call(
                func=ast.Name(id=self.defer_print_fn, ctx=ast.Load()),
                args=[lam],
                keywords=[],
            )
        )
        return ast.copy_location(wrapped, stmt)

    def _rewrite_body(self, body: list[ast.stmt]) -> list[ast.stmt]:
        out: list[ast.stmt] = []
        seen_motion = False
        for raw_stmt in body:
            is_fusable_stmt = _stmt_is_fusable(raw_stmt, self.target_objects, self.fusable_methods)
            is_hard_bar = (not is_fusable_stmt) and _stmt_is_hard_barrier(
                raw_stmt, self.target_objects, self.fusable_methods
            )
            is_impure = (
                (not is_fusable_stmt)
                and (not is_hard_bar)
                and (not _is_pure_deferrable_print(raw_stmt, self.target_objects))
                and _stmt_has_impure_call(raw_stmt, self.target_objects, self.fusable_methods)
            )
            has_nested_fusable = (not is_fusable_stmt) and any(
                _is_fusable_call(n, self.target_objects, self.fusable_methods)
                for n in ast.walk(raw_stmt)
            )

            stmt = self.visit(raw_stmt)
            if is_fusable_stmt:
                # visit_Call already wrapped the fusable call node with its exact source span.
                seen_motion = True
                out.append(stmt)
                continue

            if seen_motion and _is_pure_deferrable_print(raw_stmt, self.target_objects):
                # Always defer pure prints after a queued motion so trailing logs
                # (e.g. `print('done')` after `move_chain` before `finish()` or end-of-cell)
                # never fire before speculative truncation decides whether that stage ran!
                assert isinstance(stmt, ast.Expr)
                out.append(self._wrap_deferred_print(stmt))
                continue

            if is_hard_bar:
                # Do NOT flush buffered ops before raise/assert/return/break/continue:
                # an aborting statement (e.g. `raise RuntimeError(...)`) must discard
                # unexecuted buffered motions rather than dispatching them!
                no_flush_ctrl = isinstance(
                    raw_stmt,
                    (ast.Raise, ast.Assert, ast.Return, ast.Break, ast.Continue),
                )
                if seen_motion and self.barrier_fn and not no_flush_ctrl:
                    b_call = ast.copy_location(
                        ast.Expr(
                            value=ast.Call(
                                func=ast.Name(id=self.barrier_fn, ctx=ast.Load()),
                                args=[],
                                keywords=[],
                            )
                        ),
                        stmt,
                    )
                    out.append(b_call)
                seen_motion = False
            elif seen_motion and self.barrier_fn and is_impure and not has_nested_fusable:
                b_call = ast.copy_location(
                    ast.Expr(
                        value=ast.Call(
                            func=ast.Name(id=self.barrier_fn, ctx=ast.Load()),
                            args=[],
                            keywords=[],
                        )
                    ),
                    stmt,
                )
                out.append(b_call)
                seen_motion = False
            elif has_nested_fusable:
                seen_motion = True
            out.append(stmt)
        return out

    def visit_Module(self, node: ast.Module) -> ast.Module:
        node.body = self._rewrite_body(node.body)
        return node

    def visit_For(self, node: ast.For) -> ast.For:
        node.body = self._rewrite_body(node.body)
        node.orelse = self._rewrite_body(node.orelse)
        return node

    def visit_AsyncFor(self, node: ast.AsyncFor) -> ast.AsyncFor:
        node.body = self._rewrite_body(node.body)
        node.orelse = self._rewrite_body(node.orelse)
        return node

    def visit_While(self, node: ast.While) -> ast.While:
        node.body = self._rewrite_body(node.body)
        node.orelse = self._rewrite_body(node.orelse)
        return node

    def visit_If(self, node: ast.If) -> ast.If:
        node.body = self._rewrite_body(node.body)
        node.orelse = self._rewrite_body(node.orelse)
        return node

    def visit_With(self, node: ast.With) -> ast.With:
        node.body = self._rewrite_body(node.body)
        return node

    def visit_AsyncWith(self, node: ast.AsyncWith) -> ast.AsyncWith:
        node.body = self._rewrite_body(node.body)
        return node

    def visit_Try(self, node: ast.Try) -> ast.Try:
        node.body = self._rewrite_body(node.body)
        for handler in node.handlers:
            handler.body = self._rewrite_body(handler.body)
        node.orelse = self._rewrite_body(node.orelse)
        node.finalbody = self._rewrite_body(node.finalbody)
        return node

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.FunctionDef:
        node.body = self._rewrite_body(node.body)
        return node

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AsyncFunctionDef:
        node.body = self._rewrite_body(node.body)
        return node


def _stmt_has_impure_call(
    stmt: ast.stmt,
    target_objects: tuple[str, ...],
    fusable_methods: frozenset[str],
) -> bool:
    """True if statement invokes an unknown free function (e.g. perception `detect(img)`)."""
    for node in ast.walk(stmt):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        if isinstance(fn, ast.Name):
            if fn.id not in _PURE_BUILTIN_CALLS:
                return True
        elif isinstance(fn, ast.Attribute):
            if isinstance(fn.value, ast.Name) and fn.value.id in target_objects:
                if fn.attr not in fusable_methods:
                    return True
            # Allow common pure array/container/math helpers (e.g. np.array, p.tolist)
            elif isinstance(fn.value, ast.Name) and fn.value.id in ("np", "numpy", "math"):
                continue
            elif fn.attr in (
                "get", "keys", "values", "items", "copy", "reshape", "tolist",
                "round", "astype", "clip", "strip", "lower", "upper", "format",
                "append", "extend",
            ):
                continue
            else:
                return True
    return False


def instrument_cell_ast(
    code: str,
    *,
    target_objects: tuple[str, ...] = DEFAULT_TARGET_OBJECTS,
    fusable_methods: frozenset[str] = DEFAULT_FUSABLE_METHODS,
    defer_print_fn: str = "__rc_defer_print__",
    stage_ctx_fn: str = "__rc_stage__",
    barrier_fn: str | None = None,
) -> str:
    """Instrument fusable motion calls with source spans and defer pure inter-motion prints.

    When `barrier_fn` is set, emits `barrier_fn()` right before any perception/control-flow
    barrier that follows a queued motion so prior actions commit before reading new state.
    """
    if not code:
        return code
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code
    tx = _CompilerFrontendTransformer(
        source_lines=code.splitlines(),
        target_objects=target_objects,
        fusable_methods=fusable_methods,
        defer_print_fn=defer_print_fn,
        stage_ctx_fn=stage_ctx_fn,
        barrier_fn=barrier_fn,
    )
    new_tree = tx.visit(tree)
    ast.fix_missing_locations(new_tree)
    try:
        return ast.unparse(new_tree)
    except Exception:
        return code
