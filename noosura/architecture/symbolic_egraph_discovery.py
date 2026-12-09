"""Symbolic law discovery: E-graph saturation, Z3/SymPy Lyapunov proofs, AST security audit, PhysicsIR and Warp compiler."""
from __future__ import annotations

import ast
import gc
import hashlib
import importlib
import importlib.util
import itertools
import json
import math
import os
import shutil
import sys
import tempfile
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import reduce
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
import torch
from torch import nn

Expr = Tuple[Any, ...]
FUNCS: Tuple[str, ...] = ("sin", "cos", "tanh", "exp", "sqrt", "log")
_MAX_EXP = 16
_BANNED = frozenset({"eval", "exec", "open", "compile", "getattr", "setattr", "globals", "locals", "vars", "input",
                     "breakpoint", "os", "sys", "subprocess", "importlib", "builtins", "__import__"})
_OPT: Dict[str, Any] = {}
_WARP_KERNELS: Dict[str, Any] = {}
_WARP_DIRS: List[str] = []


class SymbolicError(Exception):
    """Base error for the symbolic discovery stack."""


class SecurityViolation(SymbolicError):
    """Raised when an expression or kernel fails the AST whitelist audit."""


class LawRejectedError(SymbolicError):
    """Raised when a discovered law cannot be certified stable."""


def _optional(name: str) -> Any:
    if name not in _OPT:
        try:
            _OPT[name] = importlib.import_module(name)
        except Exception:
            _OPT[name] = None
    return _OPT[name]


def symbolic_backends() -> Dict[str, bool]:
    return {"z3": _optional("z3") is not None, "sympy": _optional("sympy") is not None,
            "warp": _optional("warp") is not None, "cuda": bool(torch.cuda.is_available())}


def release_memory(clear_warp: bool = False) -> None:
    if clear_warp:
        _WARP_KERNELS.clear()
        for d in _WARP_DIRS:
            shutil.rmtree(d, ignore_errors=True)
        _WARP_DIRS.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@dataclass(frozen=True)
class SymbolicConfig:
    seed: int = 0
    max_degree: int = 2
    use_trig: bool = False
    threshold: float = 0.05
    ridge: float = 1e-10
    stlsq_iters: int = 12
    saturation_iters: int = 6
    max_enodes: int = 4000
    verify_tol: float = 1e-8
    domain_radius: float = 1.0
    z3_timeout_ms: int = 20000
    sample_count: int = 2048
    max_pde_rows: int = 20000
    require_stable: bool = False
    force_fallback: bool = False

    @classmethod
    def tiny_local(cls, **kw: Any) -> "SymbolicConfig":
        base = dict(saturation_iters=4, max_enodes=1500, z3_timeout_ms=5000, sample_count=512)
        base.update(kw)
        return cls(**base)


# ----------------------------------------------------------------------------------------------
# Expression algebra: ("n", Fraction) | ("v", name) | ("+", ...) | ("*", ...) | ("^", e, int) | ("f", name, e)
# ----------------------------------------------------------------------------------------------
def _to_fraction(x: Any) -> Fraction:
    if isinstance(x, Fraction):
        return x
    if isinstance(x, (int, np.integer)) and not isinstance(x, bool):
        return Fraction(int(x))
    return Fraction(repr(float(x)))


def const(x: Any) -> Expr:
    return ("n", _to_fraction(x))


ZERO: Expr = ("n", Fraction(0))
ONE: Expr = ("n", Fraction(1))


def var(name: str) -> Expr:
    return ("v", name)


def normalize(e: Expr) -> Expr:
    op = e[0]
    if op in ("n", "v"):
        return e
    if op == "+":
        terms: List[Expr] = []
        c = Fraction(0)
        for t in map(normalize, e[1:]):
            for u in (t[1:] if t[0] == "+" else (t,)):
                if u[0] == "n":
                    c += u[1]
                else:
                    terms.append(u)
        if c != 0:
            terms.insert(0, ("n", c))
        return ZERO if not terms else terms[0] if len(terms) == 1 else ("+",) + tuple(terms)
    if op == "*":
        facs: List[Expr] = []
        c = Fraction(1)
        for t in map(normalize, e[1:]):
            for u in (t[1:] if t[0] == "*" else (t,)):
                if u[0] == "n":
                    c *= u[1]
                else:
                    facs.append(u)
        if c == 0:
            return ZERO
        if c != 1:
            facs.insert(0, ("n", c))
        return ONE if not facs else facs[0] if len(facs) == 1 else ("*",) + tuple(facs)
    if op == "^":
        b, k = normalize(e[1]), int(e[2])
        if k == 0:
            return ONE
        if k == 1:
            return b
        if b[0] == "n" and (b[1] != 0 or k > 0) and abs(k) <= _MAX_EXP:
            return ("n", b[1] ** k)
        if b[0] == "^":
            return normalize(("^", b[1], b[2] * k))
        return ("^", b, k)
    a = normalize(e[2])
    if a[0] == "n" and a[1] == 0 and e[1] in ("sin", "tanh", "cos", "exp"):
        return const(0 if e[1] in ("sin", "tanh") else 1)
    return ("f", e[1], a)


def add(*t: Expr) -> Expr:
    return normalize(("+",) + t)


def mul(*t: Expr) -> Expr:
    return normalize(("*",) + t)


def neg(a: Expr) -> Expr:
    return mul(const(-1), a)


def sub(a: Expr, b: Expr) -> Expr:
    return add(a, neg(b))


def pw(a: Expr, k: int) -> Expr:
    return normalize(("^", a, int(k)))


def fn(name: str, a: Expr) -> Expr:
    return normalize(("f", name, a))


def free_vars(e: Expr) -> Set[str]:
    if e[0] == "v":
        return {e[1]}
    if e[0] == "n":
        return set()
    kids = e[1:] if e[0] in ("+", "*") else (e[1],) if e[0] == "^" else (e[2],)
    out: Set[str] = set()
    for c in kids:
        out |= free_vars(c)
    return out


def expr_cost(e: Expr) -> float:
    op = e[0]
    if op in ("n", "v"):
        return 1.0
    if op in ("+", "*"):
        return (1.0 if op == "+" else 2.0) * (len(e) - 2) + sum(expr_cost(t) for t in e[1:])
    return 3.0 + expr_cost(e[1]) if op == "^" else 5.0 + expr_cost(e[2])


def to_source(e: Expr) -> str:
    op = e[0]
    if op == "n":
        v = e[1]
        s = str(v.numerator) if v.denominator == 1 else f"{v.numerator}/{v.denominator}"
        return f"({s})" if (v < 0 or v.denominator != 1) else s
    if op == "v":
        return e[1]
    if op in ("+", "*"):
        return "(" + (" + " if op == "+" else "*").join(map(to_source, e[1:])) + ")"
    if op == "^":
        return f"({to_source(e[1])}**{e[2]})" if e[2] >= 0 else f"({to_source(e[1])}**({e[2]}))"
    return f"{e[1]}({to_source(e[2])})"


def _fn_scalar(name: str, a: float) -> float:
    try:
        return float(getattr(math, name)(a))
    except (ValueError, OverflowError):
        return float("nan")


def _ev(e: Expr, env: Mapping[str, Any], lib: Any, memo: Dict[Expr, Any]) -> Any:
    hit = memo.get(e)
    if hit is not None:
        return hit
    op = e[0]
    if op == "n":
        r: Any = float(e[1])
    elif op == "v":
        r = env[e[1]]
    elif op in ("+", "*"):
        vals = [_ev(t, env, lib, memo) for t in e[1:]]
        r = reduce((lambda a, b: a + b) if op == "+" else (lambda a, b: a * b), vals)
    elif op == "^":
        a = _ev(e[1], env, lib, memo)
        if isinstance(a, float):
            try:
                r = a ** e[2]
            except (ZeroDivisionError, OverflowError):
                r = float("inf")
        else:
            r = a ** e[2]
    else:
        a = _ev(e[2], env, lib, memo)
        r = _fn_scalar(e[1], a) if isinstance(a, (int, float)) else getattr(lib, e[1])(a)
    memo[e] = r
    return r


def evaluate(e: Expr, env: Mapping[str, Any], lib: Any = np) -> Any:
    with np.errstate(all="ignore"):
        return _ev(e, env, lib, {})


def differentiate(e: Expr, x: str) -> Expr:
    op = e[0]
    if op == "n":
        return ZERO
    if op == "v":
        return ONE if e[1] == x else ZERO
    if op == "+":
        return add(*[differentiate(t, x) for t in e[1:]])
    if op == "*":
        kids, terms = e[1:], []
        for i, t in enumerate(kids):
            d = differentiate(t, x)
            if d != ZERO:
                terms.append(mul(d, *kids[:i], *kids[i + 1:]))
        return add(*terms)
    if op == "^":
        d = differentiate(e[1], x)
        return ZERO if d == ZERO else mul(const(e[2]), pw(e[1], e[2] - 1), d)
    a = e[2]
    d = differentiate(a, x)
    if d == ZERO:
        return ZERO
    inner = {"sin": lambda: fn("cos", a), "cos": lambda: neg(fn("sin", a)),
             "tanh": lambda: sub(ONE, pw(fn("tanh", a), 2)), "exp": lambda: e,
             "sqrt": lambda: mul(const(Fraction(1, 2)), pw(e, -1)), "log": lambda: pw(a, -1)}[e[1]]()
    return mul(inner, d)


def max_equivalence_error(a: Expr, b: Expr, rng: np.random.Generator, n: int = 256, span: float = 1.5) -> float:
    names = sorted(free_vars(a) | free_vars(b))
    env = {k: rng.uniform(-span, span, n) for k in names}
    va = np.broadcast_to(np.asarray(evaluate(a, env), dtype=np.float64), (n,))
    vb = np.broadcast_to(np.asarray(evaluate(b, env), dtype=np.float64), (n,))
    ok = np.isfinite(va) & np.isfinite(vb)
    if not ok.any():
        return 0.0
    return float(np.max(np.abs(va[ok] - vb[ok]) / (1.0 + np.abs(va[ok]))))


def to_sympy(e: Expr, syms: Mapping[str, Any]) -> Any:
    sp = _optional("sympy")
    op = e[0]
    if op == "n":
        return sp.Rational(e[1].numerator, e[1].denominator)
    if op == "v":
        return syms[e[1]]
    if op == "+":
        return sp.Add(*[to_sympy(t, syms) for t in e[1:]])
    if op == "*":
        return sp.Mul(*[to_sympy(t, syms) for t in e[1:]])
    if op == "^":
        return to_sympy(e[1], syms) ** e[2]
    return getattr(sp, e[1])(to_sympy(e[2], syms))


# ----------------------------------------------------------------------------------------------
# AST security audit (whitelist only) and safe parser
# ----------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class AuditReport:
    ok: bool
    violations: Tuple[str, ...]
    nodes: int
    depth: int
    names: Tuple[str, ...]
    functions: Tuple[str, ...]


_SAFE_NODES = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Call, ast.Name, ast.Constant, ast.Load,
               ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.USub, ast.UAdd)


def _exp_literal(n: ast.AST) -> Optional[float]:
    sign = 1.0
    if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
        sign = -1.0 if isinstance(n.op, ast.USub) else 1.0
        n = n.operand
    if isinstance(n, ast.Constant) and type(n.value) in (int, float) and math.isfinite(n.value):
        return sign * float(n.value)
    return None


class ASTSecurityAuditor:
    """Whitelist-only audit: arithmetic, numeric literals, and math calls; no eval/exec/IO/attributes."""

    def __init__(self, max_nodes: int = 4096, max_depth: int = 96, functions: Sequence[str] = FUNCS) -> None:
        self.max_nodes, self.max_depth, self.functions = max_nodes, max_depth, frozenset(functions)

    def audit(self, source: str, allowed_names: Optional[Set[str]] = None) -> AuditReport:
        try:
            tree = ast.parse(source.strip(), mode="eval")
        except (SyntaxError, ValueError, RecursionError, MemoryError) as exc:
            return AuditReport(False, (f"unparseable: {type(exc).__name__}",), 0, 0, (), ())
        viol: List[str] = []
        names: Set[str] = set()
        funcs: Set[str] = set()
        stat = [0, 0]

        def walk(n: ast.AST, d: int) -> None:
            stat[0] += 1
            stat[1] = max(stat[1], d)
            if len(viol) >= 8:
                return
            if stat[0] > self.max_nodes or d > self.max_depth:
                viol.append("expression too large")
                return
            if not isinstance(n, _SAFE_NODES):
                viol.append(f"forbidden node {type(n).__name__}")
                return
            if isinstance(n, ast.Constant):
                v = n.value
                if type(v) not in (int, float) or not math.isfinite(v) or abs(v) > 1e12:
                    viol.append(f"forbidden literal {type(v).__name__}")
            elif isinstance(n, ast.Name):
                if n.id.startswith("_") or n.id in _BANNED:
                    viol.append(f"forbidden name {n.id}")
                elif allowed_names is not None and n.id not in allowed_names:
                    viol.append(f"unknown symbol {n.id}")
                else:
                    names.add(n.id)
            elif isinstance(n, ast.Call):
                if not (isinstance(n.func, ast.Name) and n.func.id in self.functions) or n.keywords or len(n.args) != 1:
                    viol.append("call outside whitelist")
                    return
                funcs.add(n.func.id)
                walk(n.args[0], d + 1)
                return
            elif isinstance(n, ast.BinOp) and isinstance(n.op, ast.Pow):
                k = _exp_literal(n.right)
                if k is None or k != int(k) or abs(k) > _MAX_EXP:
                    viol.append("exponent must be an integer literal")
                    return
                walk(n.left, d + 1)
                return
            for c in ast.iter_child_nodes(n):
                walk(c, d + 1)

        walk(tree, 0)
        return AuditReport(not viol, tuple(viol), stat[0], stat[1], tuple(sorted(names)), tuple(sorted(funcs)))


def audit_expr(e: Expr, variables: Optional[Set[str]] = None, max_depth: int = 96) -> AuditReport:
    viol: List[str] = []
    names: Set[str] = set()
    funcs: Set[str] = set()
    stat = [0, 0]

    def walk(x: Any, d: int) -> None:
        stat[0] += 1
        stat[1] = max(stat[1], d)
        if len(viol) >= 8:
            return
        if d > max_depth or not isinstance(x, tuple) or not x:
            viol.append("malformed or too deep")
            return
        op = x[0]
        if op == "n":
            if not isinstance(x[1], Fraction):
                viol.append("non-rational literal")
        elif op == "v":
            if x[1].startswith("_") or x[1] in _BANNED or (variables is not None and x[1] not in variables):
                viol.append(f"forbidden symbol {x[1]}")
            names.add(x[1])
        elif op in ("+", "*") and len(x) >= 3:
            for c in x[1:]:
                walk(c, d + 1)
        elif op == "^" and len(x) == 3 and isinstance(x[2], int) and abs(x[2]) <= _MAX_EXP:
            walk(x[1], d + 1)
        elif op == "f" and len(x) == 3 and x[1] in FUNCS:
            funcs.add(x[1])
            walk(x[2], d + 1)
        else:
            viol.append(f"forbidden operator {op!r}")

    walk(e, 0)
    return AuditReport(not viol, tuple(viol), stat[0], stat[1], tuple(sorted(names)), tuple(sorted(funcs)))


_KERNEL_NODES = (ast.Module, ast.Import, ast.alias, ast.FunctionDef, ast.arguments, ast.arg, ast.Assign, ast.BinOp,
                 ast.UnaryOp, ast.Call, ast.Name, ast.Constant, ast.Attribute, ast.Subscript, ast.keyword, ast.Load,
                 ast.Store, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.USub)
_KERNEL_ATTRS = frozenset({"kernel", "array", "float32", "tid", "sin", "cos", "tanh", "exp", "sqrt", "log"})


def audit_kernel_source(src: str) -> AuditReport:
    try:
        tree = ast.parse(src)
    except (SyntaxError, ValueError, RecursionError, MemoryError) as exc:
        return AuditReport(False, (f"unparseable: {type(exc).__name__}",), 0, 0, (), ())
    viol: List[str] = []
    count = 0
    for n in ast.walk(tree):
        count += 1
        if not isinstance(n, _KERNEL_NODES):
            viol.append(f"forbidden node {type(n).__name__}")
        elif isinstance(n, ast.Import) and [(a.name, a.asname) for a in n.names] != [("warp", "wp")]:
            viol.append("only `import warp as wp` is allowed")
        elif isinstance(n, ast.Attribute) and not (isinstance(n.value, ast.Name) and n.value.id == "wp" and n.attr in _KERNEL_ATTRS):
            viol.append("attribute outside wp whitelist")
        elif isinstance(n, ast.Name) and (n.id.startswith("_") or n.id in _BANNED):
            viol.append(f"forbidden name {n.id}")
        elif isinstance(n, ast.Constant) and (type(n.value) not in (int, float) or not math.isfinite(n.value)):
            viol.append("forbidden literal")
        elif isinstance(n, ast.Call) and not isinstance(n.func, ast.Attribute):
            viol.append("call outside wp namespace")
        elif isinstance(n, ast.keyword) and n.arg != "dtype":
            viol.append("unexpected keyword")
    return AuditReport(not viol, tuple(viol[:8]), count, 0, (), ())


def _from_ast(n: ast.AST) -> Expr:
    if isinstance(n, ast.Constant):
        return const(n.value)
    if isinstance(n, ast.Name):
        return var(n.id)
    if isinstance(n, ast.UnaryOp):
        a = _from_ast(n.operand)
        return a if isinstance(n.op, ast.UAdd) else neg(a)
    if isinstance(n, ast.Call):
        return fn(n.func.id, _from_ast(n.args[0]))  # type: ignore[attr-defined]
    a, b = _from_ast(n.left), _from_ast(n.right)  # type: ignore[attr-defined]
    op = n.op  # type: ignore[attr-defined]
    if isinstance(op, ast.Add):
        return add(a, b)
    if isinstance(op, ast.Sub):
        return sub(a, b)
    if isinstance(op, ast.Mult):
        return mul(a, b)
    if isinstance(op, ast.Div):
        if b[0] == "n":
            if b[1] == 0:
                raise SymbolicError("division by zero literal")
            return mul(a, const(1 / b[1]))
        return mul(a, pw(b, -1))
    return pw(a, int(_exp_literal(n.right)))  # type: ignore[attr-defined,arg-type]


def parse_expression(src: str, variables: Optional[Set[str]] = None, auditor: Optional[ASTSecurityAuditor] = None) -> Expr:
    rep = (auditor or ASTSecurityAuditor()).audit(src, set(variables) if variables is not None else None)
    if not rep.ok:
        raise SecurityViolation("; ".join(rep.violations))
    return normalize(_from_ast(ast.parse(src.strip(), mode="eval").body))


# ----------------------------------------------------------------------------------------------
# E-graph equality saturation with numerically verified rewrite rules
# ----------------------------------------------------------------------------------------------
_S, _P = "+", "*"
RULES: Tuple[Tuple[str, Any, Any], ...] = (
    ("add-comm", (_S, "?a", "?b"), (_S, "?b", "?a")),
    ("mul-comm", (_P, "?a", "?b"), (_P, "?b", "?a")),
    ("add-assoc", (_S, (_S, "?a", "?b"), "?c"), (_S, "?a", (_S, "?b", "?c"))),
    ("add-assoc-r", (_S, "?a", (_S, "?b", "?c")), (_S, (_S, "?a", "?b"), "?c")),
    ("mul-assoc", (_P, (_P, "?a", "?b"), "?c"), (_P, "?a", (_P, "?b", "?c"))),
    ("mul-assoc-r", (_P, "?a", (_P, "?b", "?c")), (_P, (_P, "?a", "?b"), "?c")),
    ("distrib", (_P, "?a", (_S, "?b", "?c")), (_S, (_P, "?a", "?b"), (_P, "?a", "?c"))),
    ("factor", (_S, (_P, "?a", "?b"), (_P, "?a", "?c")), (_P, "?a", (_S, "?b", "?c"))),
    ("add-zero", (_S, "?a", 0), "?a"),
    ("mul-one", (_P, "?a", 1), "?a"),
    ("mul-zero", (_P, "?a", 0), 0),
    ("add-self", (_S, "?a", "?a"), (_P, 2, "?a")),
    ("mul-self", (_P, "?a", "?a"), ("^", "?a", 2)),
    ("pow-one", ("^", "?a", 1), "?a"),
    ("pow-zero", ("^", "?a", 0), 1),
    ("pow-expand", ("^", "?a", 2), (_P, "?a", "?a")),
    ("pow-mul", (_P, ("^", "?a", 2), "?a"), ("^", "?a", 3)),
    ("sub-self", (_S, "?a", (_P, -1, "?a")), 0),
    ("neg-neg", (_P, -1, (_P, -1, "?a")), "?a"),
    ("sq-neg", ("^", (_P, -1, "?a"), 2), ("^", "?a", 2)),
    ("trig-pythag", (_S, ("^", ("sin", "?a"), 2), ("^", ("cos", "?a"), 2)), 1),
    ("sin-neg", ("sin", (_P, -1, "?a")), (_P, -1, ("sin", "?a"))),
    ("tanh-neg", ("tanh", (_P, -1, "?a")), (_P, -1, ("tanh", "?a"))),
    ("cos-neg", ("cos", (_P, -1, "?a")), ("cos", "?a")),
    ("sin-zero", ("sin", 0), 0),
    ("cos-zero", ("cos", 0), 1),
    ("tanh-zero", ("tanh", 0), 0),
    ("exp-zero", ("exp", 0), 1),
    ("exp-merge", (_P, ("exp", "?a"), ("exp", "?b")), ("exp", (_S, "?a", "?b"))),
    ("sqrt-sq", ("^", ("sqrt", "?a"), 2), "?a"),
)


def _pat_vars(p: Any) -> Set[str]:
    if isinstance(p, str):
        return {p}
    return set().union(*[_pat_vars(x) for x in p[1:]]) if isinstance(p, tuple) else set()


def _peval(p: Any, env: Mapping[str, float]) -> float:
    if isinstance(p, str):
        return env[p]
    if not isinstance(p, tuple):
        return float(p)
    a = [_peval(x, env) for x in p[1:]]
    if p[0] == "+":
        return a[0] + a[1]
    if p[0] == "*":
        return a[0] * a[1]
    if p[0] == "^":
        return a[0] ** int(a[1])
    return float(getattr(math, p[0])(a[0]))


def verify_rewrite_rules(rules: Sequence[Tuple[str, Any, Any]], seed: int = 0, trials: int = 32,
                         tol: float = 1e-9) -> Tuple[Tuple[Tuple[str, Any, Any], ...], Tuple[str, ...]]:
    rng = np.random.default_rng(seed)
    good, bad = [], []
    for rule in rules:
        name, lhs, rhs = rule
        vs = sorted(_pat_vars(lhs))
        try:
            ok = _pat_vars(rhs) <= set(vs)
            for _ in range(trials):
                env = {v: float(rng.uniform(0.3, 1.4)) for v in vs}
                l, r = _peval(lhs, env), _peval(rhs, env)
                ok = ok and abs(l - r) <= tol * (1.0 + abs(l))
        except (ValueError, OverflowError, ZeroDivisionError):
            ok = False
        (good if ok else bad).append(rule if ok else name)
    return tuple(good), tuple(bad)  # type: ignore[arg-type]


class EGraph:
    """Union-find e-graph with congruence rebuild, constant-folding analysis and cost-based extraction."""

    def __init__(self) -> None:
        self.parent: List[int] = []
        self.classes: Dict[int, Set[tuple]] = {}
        self.memo: Dict[tuple, int] = {}
        self.const: Dict[int, Fraction] = {}
        self.added = 0

    def find(self, i: int) -> int:
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def _canon(self, n: tuple) -> tuple:
        return n if n[0] in ("n", "v") else (n[0], tuple(self.find(c) for c in n[1]))

    def size(self) -> int:
        return sum(len(s) for s in self.classes.values())

    def add(self, node: tuple) -> int:
        node = self._canon(node)
        hit = self.memo.get(node)
        if hit is not None:
            return self.find(hit)
        cid = len(self.parent)
        self.parent.append(cid)
        self.classes[cid] = {node}
        self.memo[node] = cid
        self.added += 1
        if node[0] == "n":
            self.const[cid] = node[1][0]
        return cid

    def merge(self, a: int, b: int) -> bool:
        a, b = self.find(a), self.find(b)
        if a == b:
            return False
        if len(self.classes[a]) < len(self.classes[b]):
            a, b = b, a
        self.parent[b] = a
        self.classes[a] |= self.classes.pop(b)
        cb = self.const.pop(b, None)
        if cb is not None:
            if self.const.get(a, cb) != cb:
                raise SymbolicError("unsound rewrite merged distinct constants")
            self.const[a] = cb
        return True

    def rebuild(self) -> None:
        while True:
            memo: Dict[tuple, int] = {}
            merges: List[Tuple[int, int]] = []
            for root, nodes in list(self.classes.items()):
                canon = {self._canon(n) for n in nodes}
                self.classes[root] = canon
                for n in canon:
                    o = memo.setdefault(n, root)
                    if o != root:
                        merges.append((o, root))
            self.memo = memo
            if not merges:
                return
            for a, b in merges:
                self.merge(a, b)

    def add_expr(self, e: Expr) -> int:
        op = e[0]
        if op in ("n", "v"):
            return self.add((op, (e[1],)))
        if op in ("+", "*"):
            return reduce(lambda a, b: self.add((op, (a, b))), [self.add_expr(t) for t in e[1:]])
        if op == "^":
            return self.add(("^", (self.add_expr(e[1]), self.add(("n", (Fraction(e[2]),))))))
        return self.add((e[1], (self.add_expr(e[2]),)))

    def match(self, pat: Any, cid: int, env: Dict[str, int]) -> Iterator[Dict[str, int]]:
        cid = self.find(cid)
        if isinstance(pat, str):
            if pat not in env:
                yield {**env, pat: cid}
            elif self.find(env[pat]) == cid:
                yield env
        elif not isinstance(pat, tuple):
            if self.const.get(cid) == pat:
                yield env
        else:
            for node in list(self.classes.get(cid, ())):
                if node[0] == pat[0] and node[0] not in ("n", "v") and len(node[1]) == len(pat) - 1:
                    yield from self._kids(pat[1:], node[1], env)

    def _kids(self, pats: tuple, kids: tuple, env: Dict[str, int]) -> Iterator[Dict[str, int]]:
        if not pats:
            yield env
            return
        for e2 in self.match(pats[0], kids[0], env):
            yield from self._kids(pats[1:], kids[1:], e2)

    def inst(self, pat: Any, env: Dict[str, int]) -> int:
        if isinstance(pat, str):
            return env[pat]
        if not isinstance(pat, tuple):
            return self.add(("n", (Fraction(pat),)))
        return self.add((pat[0], tuple(self.inst(p, env) for p in pat[1:])))

    def _fold(self, n: tuple) -> Optional[Fraction]:
        if n[0] in ("n", "v") or n[0] in FUNCS:
            return None
        vals = [self.const.get(self.find(c)) for c in n[1]]
        if any(v is None for v in vals):
            return None
        if n[0] == "+":
            r = vals[0] + vals[1]
        elif n[0] == "*":
            r = vals[0] * vals[1]
        else:
            b, k = vals
            if k.denominator != 1 or abs(k) > _MAX_EXP or (b == 0 and k < 0):
                return None
            r = b ** int(k)
        return r if max(r.numerator.bit_length(), r.denominator.bit_length()) < 256 else None

    def fold_constants(self) -> None:
        changed = True
        while changed:
            changed = False
            for cid in list(self.classes):
                cid = self.find(cid)
                if cid in self.const or cid not in self.classes:
                    continue
                for n in list(self.classes[cid]):
                    val = self._fold(n)
                    if val is not None:
                        self.merge(cid, self.add(("n", (val,))))
                        changed = True
                        break
            if changed:
                self.rebuild()

    def saturate(self, rules: Sequence[Tuple[str, Any, Any]], iters: int, max_nodes: int, max_matches: int = 1500) -> Tuple[int, bool]:
        for it in range(iters):
            before = (self.size(), len(self.classes))
            byop: Dict[str, Set[int]] = {}
            for cid, nodes in self.classes.items():
                for n in nodes:
                    byop.setdefault(n[0], set()).add(cid)
            found: List[Tuple[int, Any, Dict[str, int]]] = []
            for _, lhs, rhs in rules:
                cnt = 0
                for cid in sorted(byop.get(lhs[0], ())):
                    for env in self.match(lhs, cid, {}):
                        found.append((cid, rhs, env))
                        cnt += 1
                    if cnt >= max_matches:
                        break
            for cid, rhs, env in found:
                if self.added > max_nodes:
                    break
                self.merge(cid, self.inst(rhs, env))
            self.rebuild()
            self.fold_constants()
            if (self.size(), len(self.classes)) == before:
                return it + 1, True
            if self.added > max_nodes:
                return it + 1, False
        return iters, False

    def extract(self, root: int) -> Expr:
        w = {"+": 1.0, "*": 2.0}
        best: Dict[int, Tuple[float, tuple]] = {}
        for _ in range(len(self.classes) + 2):
            changed = False
            for cid, nodes in self.classes.items():
                for n in nodes:
                    if n[0] in ("n", "v"):
                        c = 1.0
                    else:
                        ks = [best.get(self.find(k)) for k in n[1]]
                        if ks[0] is None or (n[0] != "^" and any(k is None for k in ks)):
                            continue
                        if n[0] == "^":
                            if self.find(n[1][1]) not in self.const:
                                continue
                            c = 3.0 + ks[0][0]
                        else:
                            c = w.get(n[0], 5.0) + sum(k[0] for k in ks)
                    if c < best.get(cid, (math.inf, ()))[0] - 1e-12:
                        best[cid] = (c, n)
                        changed = True
            if not changed:
                break

        def build(cid: int) -> Expr:
            n = best[self.find(cid)][1]
            op = n[0]
            if op in ("n", "v"):
                return (op, n[1][0])
            if op == "^":
                return ("^", build(n[1][0]), int(self.const[self.find(n[1][1])]))
            if op in ("+", "*"):
                return normalize((op, build(n[1][0]), build(n[1][1])))
            return ("f", op, build(n[1][0]))

        return normalize(build(self.find(root)))


@dataclass(frozen=True)
class SimplifyResult:
    expr: Expr
    original_cost: float
    cost: float
    iterations: int
    enodes: int
    saturated: bool
    max_error: float
    accepted: bool


class EGraphSimplifier:
    """Deterministic equality-saturation simplifier guarded by a numeric equivalence certificate."""

    def __init__(self, config: Optional[SymbolicConfig] = None, rules: Optional[Sequence[Tuple[str, Any, Any]]] = None) -> None:
        self.config = config or SymbolicConfig()
        self.rules, self.rejected_rules = verify_rewrite_rules(rules or RULES, self.config.seed)
        self._rng = np.random.default_rng(self.config.seed)

    def simplify(self, e: Expr) -> SimplifyResult:
        e = normalize(e)
        g = EGraph()
        root = g.add_expr(e)
        try:
            iters, sat = g.saturate(self.rules, self.config.saturation_iters, self.config.max_enodes)
            out = g.extract(root)
        except SymbolicError:
            return SimplifyResult(e, expr_cost(e), expr_cost(e), 0, g.size(), False, 0.0, False)
        err = max_equivalence_error(e, out, self._rng)
        c0, c1 = expr_cost(e), expr_cost(out)
        ok = err <= self.config.verify_tol and c1 <= c0
        return SimplifyResult(out if ok else e, c0, c1 if ok else c0, iters, g.size(), sat, err, ok)

    def equivalent(self, a: Expr, b: Expr) -> bool:
        g = EGraph()
        ra, rb = g.add_expr(normalize(a)), g.add_expr(normalize(b))
        g.saturate(self.rules, self.config.saturation_iters, self.config.max_enodes)
        return g.find(ra) == g.find(rb)


# ----------------------------------------------------------------------------------------------
# Z3 / SymPy Lyapunov proof (dV/dt <= 0) with explicit counterexamples
# ----------------------------------------------------------------------------------------------
def _z3_float(v: Any) -> float:
    try:
        return float(v.as_fraction())
    except Exception:
        try:
            return float(v.as_decimal(20).rstrip("?"))
        except Exception:
            return float("nan")


class _Z3Encoder:
    """Exact polynomial encoding; transcendental functions use sound interval/inequality abstractions."""

    def __init__(self, z3: Any, names: Sequence[str]) -> None:
        self.z3, self.memo, self.side, self.trig, self.k, self.abstracted = z3, {}, [], {}, 0, False
        self.v = {n: z3.Real(n) for n in names}

    def enc(self, e: Expr) -> Any:
        r = self.memo.get(e)
        if r is not None:
            return r
        z, op = self.z3, e[0]
        if op == "n":
            r = z.RealVal(str(e[1]))
        elif op == "v":
            r = self.v[e[1]]
        elif op in ("+", "*"):
            r = reduce((lambda a, b: a + b) if op == "+" else (lambda a, b: a * b), [self.enc(t) for t in e[1:]])
        elif op == "^":
            b, k = self.enc(e[1]), e[2]
            if k >= 0:
                r = b ** k
            else:
                d = b ** (-k)
                self.side.append(d != 0)
                r = z.RealVal(1) / d
        else:
            r = self._func(e[1], e[2])
        self.memo[e] = r
        return r

    def _func(self, name: str, arg: Expr) -> Any:
        z, a = self.z3, self.enc(arg)
        self.abstracted = True
        self.k += 1
        t = z.Real(f"aux{self.k}_{name}")
        half = z.RealVal("1/2")
        if name == "sin":
            self.side += [t >= -1, t <= 1, t * t <= a * a]
            self.trig.setdefault(arg, {})["sin"] = t
        elif name == "cos":
            self.side += [t >= -1, t <= 1, t >= 1 - a * a * half]
            self.trig.setdefault(arg, {})["cos"] = t
        elif name == "tanh":
            self.side += [t * a >= 0, t * t <= a * a, t > -1, t < 1]
        elif name == "exp":
            self.side += [t > 0, t >= 1 + a]
        elif name == "sqrt":
            self.side += [a >= 0, t >= 0, t * t == a]
        else:
            self.side += [a > 0, t <= a - 1]
        return t

    def finalize(self) -> List[Any]:
        out = list(self.side)
        for d in self.trig.values():
            if "sin" in d and "cos" in d:
                out.append(d["sin"] ** 2 + d["cos"] ** 2 == 1)
        return out


@dataclass(frozen=True)
class LyapunovCertificate:
    status: str
    method: str
    backend: str
    candidate: Expr
    dvdt: Expr
    counterexample: Optional[Dict[str, float]]
    dvdt_at_counterexample: float
    max_dvdt_sampled: float
    positive_definite: Optional[bool]
    crosscheck_error: float
    message: str

    @property
    def ok(self) -> bool:
        return self.status == "proved"

    def to_dict(self) -> Dict[str, Any]:
        return {"status": self.status, "method": self.method, "backend": self.backend, "candidate": to_source(self.candidate),
                "dvdt": to_source(self.dvdt), "counterexample": self.counterexample,
                "dvdt_at_counterexample": self.dvdt_at_counterexample, "max_dvdt_sampled": self.max_dvdt_sampled,
                "positive_definite": self.positive_definite, "crosscheck_error": self.crosscheck_error, "message": self.message}


class LyapunovProver:
    """Proves dV/dt <= 0 on a box via numeric falsification, SymPy quadratic forms, and Z3 nlsat."""

    def __init__(self, config: Optional[SymbolicConfig] = None) -> None:
        self.config = config or SymbolicConfig()
        self.rng = np.random.default_rng(self.config.seed)

    @staticmethod
    def derivative(V: Expr, dyn: Mapping[str, Expr]) -> Expr:
        return normalize(("+",) + tuple(mul(differentiate(V, n), f) for n, f in dyn.items()))

    def _points(self, names: Sequence[str], bounds: Mapping[str, Tuple[float, float]], n: int) -> np.ndarray:
        lo = np.array([bounds[k][0] for k in names], dtype=np.float64)
        hi = np.array([bounds[k][1] for k in names], dtype=np.float64)
        X = lo + (hi - lo) * self.rng.random((n, len(names)))
        if len(names) <= 6:
            X = np.vstack([X, lo + (hi - lo) * np.array(list(itertools.product((0.0, 1.0), repeat=len(names))))])
        return X

    def _vals(self, e: Expr, X: np.ndarray, names: Sequence[str]) -> np.ndarray:
        v = np.broadcast_to(np.asarray(evaluate(e, {n: X[:, i] for i, n in enumerate(names)}), dtype=np.float64), (len(X),))
        return np.nan_to_num(v, nan=-np.inf, posinf=-np.inf, neginf=-np.inf)

    def _falsify(self, dv: Expr, names: Sequence[str], bounds: Mapping[str, Tuple[float, float]]) -> Tuple[float, np.ndarray]:
        lo = np.array([bounds[k][0] for k in names])
        hi = np.array([bounds[k][1] for k in names])
        X = self._points(names, bounds, self.config.sample_count)
        vals = self._vals(dv, X, names)
        idx = np.argsort(-vals)[:8]
        P, pv, step = X[idx].copy(), vals[idx].copy(), 0.2 * (hi - lo)
        for _ in range(60):
            C = np.clip(P + step * self.rng.standard_normal(P.shape), lo, hi)
            cv = self._vals(dv, C, names)
            better = cv > pv
            P[better], pv[better] = C[better], cv[better]
            step = step * 0.9
        j = int(np.argmax(pv))
        return float(pv[j]), P[j]

    def _sympy_quadratic(self, dv: Expr, names: Sequence[str], bounds: Mapping[str, Tuple[float, float]]) -> Optional[Tuple[str, Optional[Dict[str, float]]]]:
        sp = _optional("sympy")
        if sp is None:
            return None
        try:
            syms = {n: sp.Symbol(n, real=True) for n in names}
            poly = sp.Poly(sp.expand(to_sympy(dv, syms)), *[syms[n] for n in names])
            if poly.is_zero:
                return "proved", None
            if any(sum(m) != 2 for m in poly.monoms()):
                return None
            D = len(names)
            Q = np.zeros((D, D))
            for m, c in poly.terms():
                i, j = [a for a, k in enumerate(m) for _ in range(k)]
                if i == j:
                    Q[i, i] += float(c)
                else:
                    Q[i, j] += float(c) / 2
                    Q[j, i] += float(c) / 2
            w, U = np.linalg.eigh(Q)
            if w[-1] <= 1e-10 * max(1.0, float(np.abs(w).max())):
                return "proved", None
            s = 0.5 * min(max(abs(b[0]), abs(b[1])) for b in bounds.values())
            pt = {n: float(s * U[i, -1]) for i, n in enumerate(names)}
            return ("disproved", pt) if float(evaluate(dv, pt)) > 1e-12 else None
        except Exception:
            return None

    def _z3_refute(self, target: Expr, strict: bool, names: Sequence[str], bounds: Mapping[str, Tuple[float, float]],
                   inner: float = 0.0) -> Tuple[str, Optional[Dict[str, float]], bool]:
        z3 = _optional("z3")
        try:
            enc = _Z3Encoder(z3, names)
            t = enc.enc(target)
            s = z3.Solver()
            s.set("timeout", int(self.config.z3_timeout_ms))
            for n in names:
                lo, hi = bounds[n]
                s.add(enc.v[n] >= z3.RealVal(str(_to_fraction(lo))), enc.v[n] <= z3.RealVal(str(_to_fraction(hi))))
            if inner > 0:
                s.add(sum(enc.v[n] * enc.v[n] for n in names) >= z3.RealVal(str(_to_fraction(inner * inner))))
            s.add(t > 0 if strict else t >= 0)
            side = enc.finalize()
            if side:
                s.add(*side)
            r = s.check()
            if r == z3.unsat:
                return "proved", None, enc.abstracted
            if r == z3.sat:
                m = s.model()
                return "sat", {n: _z3_float(m.eval(enc.v[n], model_completion=True)) for n in names}, enc.abstracted
            return "unknown", None, enc.abstracted
        except Exception:
            return "error", None, True

    def _positive_definite(self, V: Expr, names: Sequence[str], bounds: Mapping[str, Tuple[float, float]]) -> Optional[bool]:
        R = max(max(abs(lo), abs(hi)) for lo, hi in bounds.values())
        r = 0.05 * R
        if abs(float(evaluate(V, {n: 0.0 for n in names}))) > 1e-12:
            return False
        X = self._points(names, bounds, self.config.sample_count)
        vals = np.broadcast_to(np.asarray(evaluate(V, {n: X[:, i] for i, n in enumerate(names)}), dtype=np.float64), (len(X),))
        vals = vals[(X ** 2).sum(1) >= r * r]
        if vals.size and float(np.min(vals)) <= 0:
            return False
        if _optional("z3") is None or self.config.force_fallback:
            return None
        return True if self._z3_refute(neg(V), False, names, bounds, r)[0] == "proved" else None

    def _crosscheck(self, V: Expr, dyn: Mapping[str, Expr], dv: Expr, names: Sequence[str]) -> float:
        sp = _optional("sympy")
        if sp is None:
            return float("nan")
        try:
            syms = {n: sp.Symbol(n, real=True) for n in names}
            Vs = to_sympy(V, syms)
            expr = sum((sp.diff(Vs, syms[n]) * to_sympy(dyn[n], syms) for n in names), sp.Integer(0))
            errs = []
            for _ in range(6):
                pt = {n: float(self.rng.uniform(-0.9, 0.9)) for n in names}
                ref, val = float(expr.subs({syms[n]: x for n, x in pt.items()})), float(evaluate(dv, pt))
                if math.isfinite(ref) and math.isfinite(val):
                    errs.append(abs(ref - val) / (1.0 + abs(ref)))
            return max(errs) if errs else 0.0
        except Exception:
            return float("nan")

    def prove(self, dyn: Mapping[str, Expr], V: Expr, *, bounds: Optional[Mapping[str, Tuple[float, float]]] = None,
              radius: Optional[float] = None) -> LyapunovCertificate:
        cfg, names, tol = self.config, tuple(dyn), 1e-9
        R = float(radius or cfg.domain_radius)
        bounds = dict(bounds) if bounds else {n: (-R, R) for n in names}
        used = set(free_vars(V))
        for f in dyn.values():
            used |= free_vars(f)
        if used - set(names):
            raise SymbolicError(f"unbound state variables: {sorted(used - set(names))}")
        dv = self.derivative(V, dyn)
        peak, pt = self._falsify(dv, names, bounds)
        pd, cross = self._positive_definite(V, names, bounds), self._crosscheck(V, dyn, dv, names)

        def mk(status: str, method: str, backend: str, cx: Optional[Dict[str, float]], msg: str) -> LyapunovCertificate:
            val = float(evaluate(dv, cx)) if cx is not None else float("nan")
            return LyapunovCertificate(status, method, backend, V, dv, cx, val, peak, pd, cross, msg)

        if peak > tol:
            cx = {n: float(x) for n, x in zip(names, pt)}
            return mk("disproved", "numeric-falsifier", "numpy", cx, f"dV/dt = {peak:.6e} > 0 at {cx}")
        q = self._sympy_quadratic(dv, names, bounds)
        if q is not None:
            if q[0] == "proved":
                return mk("proved", "sympy-quadratic-form", "sympy", None, "dV/dt is a negative-semidefinite quadratic form")
            return mk("disproved", "sympy-quadratic-form", "sympy", q[1], f"positive eigen-direction violates dV/dt <= 0 at {q[1]}")
        if _optional("z3") is not None and not cfg.force_fallback:
            st, cx, abstracted = self._z3_refute(dv, True, names, bounds)
            if st == "proved":
                return mk("proved", "z3-unsat", "z3", None, "dV/dt > 0 is unsatisfiable on the domain box")
            if st == "sat" and cx is not None and (not abstracted or float(evaluate(dv, cx)) > tol):
                return mk("disproved", "z3-sat", "z3", cx, f"z3 counterexample {cx}")
            return mk("unknown", f"z3-{st}", "z3", None, "SMT inconclusive (timeout or abstraction-spurious model)")
        return mk("unknown", "sampling-only", "numpy", None, f"no SMT backend; sampled max dV/dt = {peak:.3e}")

    def candidates(self, dyn: Mapping[str, Expr], names: Sequence[str]) -> List[Tuple[str, Expr]]:
        out = [("energy", mul(const(Fraction(1, 2)), add(*[pw(var(n), 2) for n in names])))]
        try:
            zero = {n: 0.0 for n in names}
            A = np.array([[float(evaluate(differentiate(dyn[j], i), zero)) for i in names] for j in names])
            D = len(names)
            if np.isfinite(A).all() and np.linalg.eigvals(A).real.max() < 0:
                M = np.kron(A.T, np.eye(D)) + np.kron(np.eye(D), A.T)
                P = np.linalg.solve(M, -np.eye(D).ravel()).reshape(D, D)
                P = 0.5 * (P + P.T)
                if np.linalg.eigvalsh(P).min() > 0:
                    terms = [mul(const(Fraction(float(P[i, j])).limit_denominator(10000)), var(names[i]), var(names[j]))
                             for i in range(D) for j in range(D)]
                    out.append(("linearised-lyapunov", add(*terms)))
        except (np.linalg.LinAlgError, KeyError, ValueError):
            pass
        return out

    def prove_best(self, dyn: Mapping[str, Expr], V: Optional[Expr] = None, **kw: Any) -> LyapunovCertificate:
        cands = [("user", V)] if V is not None else self.candidates(dyn, tuple(dyn))
        best: Optional[Tuple[int, LyapunovCertificate]] = None
        for _, v in cands:
            c = self.prove(dyn, v, **kw)  # type: ignore[arg-type]
            rank = {"proved": 0, "unknown": 1, "disproved": 2}[c.status]
            if best is None or rank < best[0]:
                best = (rank, c)
            if rank == 0:
                break
        return best[1]  # type: ignore[index]


# ----------------------------------------------------------------------------------------------
# PhysicsIR, Warp emission, vectorised torch fallback
# ----------------------------------------------------------------------------------------------
def _warp_expr(e: Expr, idx: Mapping[str, int]) -> str:
    op = e[0]
    if op == "n":
        s = repr(float(e[1]))
        return f"({s})" if s.startswith("-") else s
    if op == "v":
        return f"v{idx[e[1]]}"
    if op in ("+", "*"):
        return "(" + (" + " if op == "+" else " * ").join(_warp_expr(t, idx) for t in e[1:]) + ")"
    if op == "^":
        b = _warp_expr(e[1], idx)
        p = "(" + " * ".join([b] * abs(e[2])) + ")"
        return p if e[2] > 0 else f"(1.0 / {p})"
    return f"wp.{e[1]}({_warp_expr(e[2], idx)})"


@dataclass(frozen=True)
class PhysicsIR:
    inputs: Tuple[str, ...]
    outputs: Tuple[str, ...]
    equations: Tuple[Expr, ...]
    kind: str = "ode"
    certificate: Optional[LyapunovCertificate] = None
    simplification_error: float = 0.0

    @property
    def stable(self) -> bool:
        return self.certificate is not None and self.certificate.ok

    def sources(self) -> Dict[str, str]:
        return {o: to_source(e) for o, e in zip(self.outputs, self.equations)}

    @property
    def digest(self) -> str:
        blob = json.dumps([self.kind, self.inputs, self.outputs, [to_source(e) for e in self.equations]], sort_keys=True)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != len(self.inputs):
            raise ValueError(f"expected last dim {len(self.inputs)}, got {x.shape[-1]}")
        dt0 = x.dtype
        xf = x if x.is_floating_point() and dt0 not in (torch.float16, torch.bfloat16) else x.float()
        shape = xf.shape[:-1]
        env = {n: xf[..., i] for i, n in enumerate(self.inputs)}
        outs = []
        for e in self.equations:
            r = evaluate(e, env, torch)
            outs.append(r if torch.is_tensor(r) else torch.full(shape, float(r), dtype=xf.dtype, device=xf.device))
        y = torch.stack([o.expand(shape) for o in outs], dim=-1)
        return y.to(dt0) if dt0.is_floating_point else y

    def rk4_step(self, x: torch.Tensor, dt: float) -> torch.Tensor:
        if len(self.inputs) != len(self.outputs):
            raise ValueError("rk4_step needs square dynamics")
        k1 = self.forward(x)
        k2 = self.forward(x + 0.5 * dt * k1)
        k3 = self.forward(x + 0.5 * dt * k2)
        k4 = self.forward(x + dt * k3)
        return x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    def warp_source(self) -> str:
        idx = {n: i for i, n in enumerate(self.inputs)}
        args = [f"x{i}: wp.array(dtype=wp.float32)" for i in range(len(self.inputs))]
        args += [f"y{j}: wp.array(dtype=wp.float32)" for j in range(len(self.outputs))]
        lines = ["import warp as wp", "", "", "@wp.kernel", f"def law_kernel({', '.join(args)}):", "    i = wp.tid()"]
        lines += [f"    v{i} = x{i}[i]" for i in range(len(self.inputs))]
        lines += [f"    y{j}[i] = {_warp_expr(e, idx)}" for j, e in enumerate(self.equations)]
        return "\n".join(lines) + "\n"

    def export(self, path: Optional[str] = None) -> Dict[str, Any]:
        doc = {"kind": self.kind, "inputs": list(self.inputs), "outputs": list(self.outputs), "equations": self.sources(),
               "digest": self.digest, "stable": self.stable,
               "certificate": self.certificate.to_dict() if self.certificate is not None else None}
        if path is not None:
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(doc, fh, indent=1, sort_keys=True)
        release_memory()
        return doc


def compile_warp_kernel(ir: PhysicsIR) -> Any:
    """Audit and import the generated @wp.kernel; returns None when Warp is unavailable."""
    wp = _optional("warp")
    if wp is None:
        return None
    src = ir.warp_source()
    rep = audit_kernel_source(src)
    if not rep.ok:
        raise SecurityViolation("; ".join(rep.violations))
    key = ir.digest
    if key in _WARP_KERNELS:
        return _WARP_KERNELS[key]
    try:
        d = tempfile.mkdtemp(prefix="noosura_wp_")
        _WARP_DIRS.append(d)
        path = os.path.join(d, f"law_{key[:16]}.py")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(src)
        name = f"noosura_law_{key[:16]}"
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
        sys.modules[name] = mod
        spec.loader.exec_module(mod)  # type: ignore[union-attr]
        _WARP_KERNELS[key] = mod.law_kernel
        return mod.law_kernel
    except Exception:
        return None


class CompiledLaw(nn.Module):
    """Executable PhysicsIR: Warp kernel on CUDA inference, identical vectorised torch interpreter elsewhere."""

    def __init__(self, ir: PhysicsIR, *, use_warp: Optional[bool] = None, force_fallback: bool = False) -> None:
        super().__init__()
        self.ir, self.backend, self._kernel = ir, "torch", None
        if not force_fallback and use_warp is not False and torch.cuda.is_available():
            self._kernel = compile_warp_kernel(ir)
            self.backend = "warp" if self._kernel is not None else "torch"

    def _forward_warp(self, x: torch.Tensor) -> torch.Tensor:
        wp = _optional("warp")
        nin, nout, shape = len(self.ir.inputs), len(self.ir.outputs), x.shape[:-1]
        xf = x.detach().to(torch.float32).reshape(-1, nin)
        if xf.shape[0] == 0:
            return torch.zeros(*shape, nout, dtype=x.dtype, device=x.device)
        cols = [xf[:, i].contiguous() for i in range(nin)]
        outs = [torch.empty_like(cols[0]) for _ in range(nout)]
        wp.launch(self._kernel, dim=cols[0].numel(), inputs=[wp.from_torch(t) for t in cols + outs],
                  device=wp.device_from_torch(x.device))
        return torch.stack(outs, dim=-1).reshape(*shape, nout).to(x.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._kernel is not None and x.is_cuda and not (torch.is_grad_enabled() and x.requires_grad):
            try:
                return self._forward_warp(x)
            except Exception:
                self._kernel, self.backend = None, "torch"
        return self.ir.forward(x)


def compile_physics_ir(ir: PhysicsIR, **kw: Any) -> CompiledLaw:
    return CompiledLaw(ir, **kw)


# ----------------------------------------------------------------------------------------------
# Sparse symbolic regression (ODE / PDE)
# ----------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class DiscoveredLaw:
    kind: str
    inputs: Tuple[str, ...]
    outputs: Tuple[str, ...]
    equations: Tuple[Expr, ...]
    coefficients: np.ndarray
    library: Tuple[Expr, ...]
    r2: Tuple[float, ...]
    residual_rms: float

    @property
    def nonzeros(self) -> int:
        return int(np.count_nonzero(self.coefficients))

    def as_dynamics(self) -> Dict[str, Expr]:
        return dict(zip(self.inputs, self.equations))


def _as_np(x: Any) -> np.ndarray:
    return (x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)).astype(np.float64)


def build_library(names: Sequence[str], degree: int, trig: bool = False) -> Tuple[Expr, ...]:
    lib: List[Expr] = [ONE]
    for k in range(1, degree + 1):
        for combo in itertools.combinations_with_replacement(range(len(names)), k):
            cnt: Dict[int, int] = {}
            for i in combo:
                cnt[i] = cnt.get(i, 0) + 1
            lib.append(mul(*[pw(var(names[i]), c) for i, c in sorted(cnt.items())]))
    if trig:
        for n in names:
            lib += [fn("sin", var(n)), fn("cos", var(n))]
    return tuple(lib)


def time_derivative(X: np.ndarray, dt: float) -> np.ndarray:
    d = np.gradient(X, dt, axis=0, edge_order=2)
    d[2:-2] = (-X[4:] + 8.0 * X[3:-1] - 8.0 * X[1:-3] + X[:-4]) / (12.0 * dt)
    return d


def stlsq(Theta: np.ndarray, Y: np.ndarray, threshold: float, iters: int, ridge: float) -> np.ndarray:
    scale = np.linalg.norm(Theta, axis=0)
    scale[scale == 0] = 1.0
    A = Theta / scale
    L, K = Theta.shape[1], Y.shape[1]
    Xi = np.zeros((L, K))
    mask = np.ones((L, K), dtype=bool)

    def fit() -> None:
        for j in range(K):
            act = np.flatnonzero(mask[:, j])
            Xi[:, j] = 0.0
            if act.size:
                G = A[:, act]
                Xi[act, j] = np.linalg.solve(G.T @ G + ridge * np.eye(act.size), G.T @ Y[:, j]) / scale[act]

    for _ in range(iters + 1):
        fit()
        new = np.abs(Xi) >= threshold
        if (new == mask).all():
            break
        mask = new
    fit()
    return Xi


def _snap(c: float) -> Fraction:
    f = Fraction(c).limit_denominator(64)
    return f if abs(float(f) - c) <= 2e-3 * max(abs(c), 1e-9) else Fraction(round(c, 6)).limit_denominator(10 ** 6)


def _regress(kind: str, inputs: Tuple[str, ...], outputs: Tuple[str, ...], env: Dict[str, np.ndarray], Y: np.ndarray,
             cfg: SymbolicConfig) -> DiscoveredLaw:
    lib = build_library(inputs, cfg.max_degree, cfg.use_trig)
    n = Y.shape[0]
    Theta = np.stack([np.broadcast_to(np.asarray(evaluate(t, env), dtype=np.float64), (n,)) for t in lib], axis=1)
    Xi = stlsq(Theta, Y, cfg.threshold, cfg.stlsq_iters, cfg.ridge)
    Xi = np.vectorize(lambda c: float(_snap(c)) if c != 0.0 else 0.0)(Xi)
    pred = Theta @ Xi
    r2 = tuple(float(1.0 - np.sum((Y[:, j] - pred[:, j]) ** 2) / s) if (s := np.sum((Y[:, j] - Y[:, j].mean()) ** 2)) > 0 else 1.0
               for j in range(Y.shape[1]))
    eqs = tuple(add(*[mul(const(_snap(Xi[l, j])), lib[l]) for l in range(len(lib)) if Xi[l, j] != 0.0]) for j in range(Y.shape[1]))
    return DiscoveredLaw(kind, inputs, outputs, eqs, Xi, lib, r2, float(np.sqrt(np.mean((Y - pred) ** 2))))


def discover_ode(X: Any, dt: float, names: Optional[Sequence[str]] = None, config: Optional[SymbolicConfig] = None) -> DiscoveredLaw:
    cfg, X = config or SymbolicConfig(), _as_np(X)
    if X.ndim != 2 or X.shape[0] < 9:
        raise ValueError("trajectory must be [T>=9, D]")
    names = tuple(names) if names else tuple(f"x{i}" for i in range(X.shape[1]))
    dX, Xc = time_derivative(X, dt)[2:-2], X[2:-2]
    env = {n: Xc[:, i] for i, n in enumerate(names)}
    return _regress("ode", names, tuple(f"d{n}_dt" for n in names), env, dX, cfg)


def discover_pde(U: Any, dx: float, dt: float, config: Optional[SymbolicConfig] = None, *, periodic: bool = True,
                 order: int = 2) -> DiscoveredLaw:
    cfg, U = config or SymbolicConfig(), _as_np(U)
    if U.ndim != 2 or U.shape[0] < 9 or U.shape[1] < 9:
        raise ValueError("field must be [T>=9, N>=9]")
    p1, m1, p2, m2 = np.roll(U, -1, 1), np.roll(U, 1, 1), np.roll(U, -2, 1), np.roll(U, 2, 1)
    fields = {"u": U, "u_x": (p1 - m1) / (2 * dx), "u_xx": (p1 - 2 * U + m1) / dx ** 2}
    if order >= 3:
        fields["u_xxx"] = (p2 - 2 * p1 + 2 * m1 - m2) / (2 * dx ** 3)
    sl = (slice(2, -2), slice(None) if periodic else slice(2, -2))
    ut = time_derivative(U, dt)[sl].ravel()
    cols = {k: v[sl].ravel() for k, v in fields.items()}
    if ut.size > cfg.max_pde_rows:
        keep = np.sort(np.random.default_rng(cfg.seed).choice(ut.size, cfg.max_pde_rows, replace=False))
        ut, cols = ut[keep], {k: v[keep] for k, v in cols.items()}
    return _regress("pde", tuple(cols), ("u_t",), cols, ut[:, None], cfg)


@dataclass(frozen=True)
class DiscoveryReport:
    law: DiscoveredLaw
    ir: Optional[PhysicsIR]
    simplifications: Tuple[SimplifyResult, ...]
    audits: Tuple[AuditReport, ...]
    certificate: Optional[LyapunovCertificate]
    accepted: bool
    message: str


class SymbolicLawDiscoveryEngine:
    """Discover -> e-graph simplify -> AST audit -> Lyapunov proof -> PhysicsIR / Warp compile -> GC."""

    def __init__(self, config: Optional[SymbolicConfig] = None, **overrides: Any) -> None:
        base = config or SymbolicConfig()
        self.config = replace(base, **overrides) if overrides else base
        self.auditor = ASTSecurityAuditor()
        self.simplifier = EGraphSimplifier(self.config)
        self.prover = LyapunovProver(self.config)
        self._rng = np.random.default_rng(self.config.seed)

    def parse(self, src: str, variables: Optional[Set[str]] = None) -> Expr:
        return parse_expression(src, variables, self.auditor)

    def simplify(self, e: Expr) -> SimplifyResult:
        return self.simplifier.simplify(e)

    def audit(self, src: str, variables: Optional[Set[str]] = None) -> AuditReport:
        return self.auditor.audit(src, variables)

    def prove_lyapunov(self, dynamics: Mapping[str, Any], V: Any = None, **kw: Any) -> LyapunovCertificate:
        names = set(dynamics)
        dyn = {k: (self.parse(v, names) if isinstance(v, str) else v) for k, v in dynamics.items()}
        Vx = self.parse(V, names) if isinstance(V, str) else V
        return self.prover.prove_best(dyn, Vx, **kw)

    def compile(self, ir: PhysicsIR, **kw: Any) -> CompiledLaw:
        return CompiledLaw(ir, force_fallback=self.config.force_fallback, **kw)

    def _finalize(self, law: DiscoveredLaw, V: Any = None, bounds: Any = None, prove: bool = True) -> DiscoveryReport:
        simp = tuple(self.simplifier.simplify(e) for e in law.equations)
        eqs = tuple(s.expr for s in simp)
        names = set(law.inputs)
        audits: List[AuditReport] = []
        for e in eqs:
            src = to_source(e)
            rep = self.auditor.audit(src, names)
            if rep.ok and max_equivalence_error(parse_expression(src, names, self.auditor), e, self._rng) > self.config.verify_tol:
                rep = AuditReport(False, ("source round-trip mismatch",), rep.nodes, rep.depth, rep.names, rep.functions)
            audits.append(rep)
        accepted = all(a.ok for a in audits)
        cert: Optional[LyapunovCertificate] = None
        if accepted and prove and law.kind == "ode":
            Vx = self.parse(V, names) if isinstance(V, str) else V
            cert = self.prover.prove_best(dict(zip(law.inputs, eqs)), Vx, bounds=bounds)
            if self.config.require_stable and not cert.ok:
                release_memory()
                raise LawRejectedError(f"law not certified stable ({cert.status}): {cert.message}")
        ir = PhysicsIR(law.inputs, law.outputs, eqs, law.kind, cert, max(s.max_error for s in simp)) if accepted else None
        msg = "accepted" if accepted else "rejected by AST audit: " + "; ".join(v for a in audits for v in a.violations)
        release_memory()
        return DiscoveryReport(law, ir, simp, tuple(audits), cert, accepted, msg)

    def discover(self, X: Any, dt: float, names: Optional[Sequence[str]] = None, *, lyapunov: Any = None,
                 bounds: Optional[Mapping[str, Tuple[float, float]]] = None) -> DiscoveryReport:
        return self._finalize(discover_ode(X, dt, names, self.config), lyapunov, bounds)

    def discover_pde(self, U: Any, dx: float, dt: float, *, periodic: bool = True, order: int = 2) -> DiscoveryReport:
        return self._finalize(discover_pde(U, dx, dt, self.config, periodic=periodic, order=order), prove=False)

    def release(self) -> None:
        release_memory(clear_warp=True)

    def self_test(self, seed: int = 0) -> Dict[str, float]:
        rng = np.random.default_rng(seed)
        dt, T = 0.01, 600
        f = lambda s: np.array([s[1], -s[0] - 0.5 * s[1]])
        X = np.zeros((T, 2))
        X[0] = (1.0, 0.0)
        for i in range(T - 1):
            s = X[i]
            k1 = f(s)
            k2 = f(s + 0.5 * dt * k1)
            k3 = f(s + 0.5 * dt * k2)
            k4 = f(s + dt * k3)
            X[i + 1] = s + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        rep = self.discover(X, dt, ("x", "y"))
        out: Dict[str, float] = {"accepted": float(rep.accepted)}
        pts = rng.uniform(-1, 1, (64, 2))
        truth = np.stack([pts[:, 1], -pts[:, 0] - 0.5 * pts[:, 1]], axis=1)
        if rep.ir is not None:
            pred = rep.ir.forward(torch.from_numpy(pts)).numpy()
            out["ode_rhs_error"] = float(np.abs(pred - truth).max())
            out["torch_numpy_gap"] = float(np.abs(pred[:, 0] - np.asarray(evaluate(rep.ir.equations[0], {"x": pts[:, 0], "y": pts[:, 1]}), dtype=np.float64)).max())
            out["ode_proved_stable"] = float(rep.ir.stable)
            law = self.compile(rep.ir)
            out["rk4_finite"] = float(torch.isfinite(rep.ir.rk4_step(torch.from_numpy(pts), dt)).all())
            out["compiled_gap"] = float((law(torch.from_numpy(pts)) - torch.from_numpy(pred)).abs().max())
        bad = self.prover.prove({"x": self.parse("x - x**3")}, self.parse("x**2/2"))
        out["unstable_disproved"] = float(bad.status == "disproved" and bad.counterexample is not None)
        x, y = var("x"), var("y")
        out["egraph_equivalence"] = float(self.simplifier.equivalent(add(pw(fn("sin", x), 2), pw(fn("cos", x), 2), y), add(ONE, y)))
        out["audit_rejects_exec"] = float(not self.auditor.audit("__import__('os').system('echo')").ok)
        out["audit_rejects_attr"] = float(not self.auditor.audit("x.__class__").ok)
        xs = np.linspace(0.0, 2 * np.pi, 64, endpoint=False)
        t = np.arange(200)[:, None] * 0.01
        U = np.exp(-0.1 * t) * np.sin(xs) + 0.5 * np.exp(-0.4 * t) * np.sin(2 * xs) + 0.3 * np.exp(-0.9 * t) * np.cos(3 * xs)
        pde = self.discover_pde(U, float(xs[1] - xs[0]), 0.01)
        coef = float(evaluate(pde.law.equations[0], {"u": 0.0, "u_x": 0.0, "u_xx": 1.0}))
        out["pde_coeff_error"] = abs(coef - 0.1)
        release_memory()
        return out


def discover_laws(X: Any, dt: float, names: Optional[Sequence[str]] = None, **overrides: Any) -> DiscoveryReport:
    return SymbolicLawDiscoveryEngine(**overrides).discover(X, dt, names)


__all__ = [
    "Expr", "FUNCS", "RULES", "SymbolicConfig", "SymbolicError", "SecurityViolation", "LawRejectedError", "symbolic_backends",
    "release_memory", "const", "var", "add", "mul", "neg", "sub", "pw", "fn", "normalize", "free_vars", "expr_cost", "to_source",
    "evaluate", "differentiate", "max_equivalence_error", "to_sympy", "AuditReport", "ASTSecurityAuditor", "audit_expr",
    "audit_kernel_source", "parse_expression", "verify_rewrite_rules", "EGraph", "SimplifyResult", "EGraphSimplifier",
    "LyapunovCertificate", "LyapunovProver", "PhysicsIR", "compile_warp_kernel", "CompiledLaw", "compile_physics_ir",
    "DiscoveredLaw", "build_library", "time_derivative", "stlsq", "discover_ode", "discover_pde", "DiscoveryReport",
    "SymbolicLawDiscoveryEngine", "discover_laws",
]
