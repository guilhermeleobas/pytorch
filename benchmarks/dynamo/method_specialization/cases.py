"""The bytecode cases of the method specialization benchmarks, as an asv-style
benchmark: time_bytecode(case, cache) with params, which asv, pyperf/benchx
and run.py (torch.utils.benchmark) can all run.

Each case is a function whose body repeats one line N times: Dynamo traces
that bytecode N times in one frame. The tensor op is last, so the FX graph is
empty while the repeated lines are traced. Operands are locals or arguments:
CPython folds an expression of literals. A case is named OPCODE(operands):
"input" marks a graph input (a VT with a source); the others are locals.
"""

import dataclasses
import functools
import itertools
import math
import operator
import types
from collections import namedtuple
from collections.abc import Callable
from typing import Any

import torch


N = 500


# User-defined classes for the attribute cases. A class statement in a case
# would go through LOAD_BUILD_CLASS, so they are defined here.
class Obj:
    cls_attr = 7

    def __init__(self):
        self.a = 1

    def m(self):
        return 1

    @property
    def p(self):
        return 1

    def __getitem__(self, i):
        return i

    def __setitem__(self, i, v):
        pass

    def __len__(self):
        return 3

    def __add__(self, other):
        return 1


class Slots:
    __slots__ = ("a",)

    def __init__(self):
        self.a = 1


class Fallback:
    def __getattr__(self, name):
        return 1


class Ops:
    """Operator and protocol dunders, one for each udov operation case."""

    def __init__(self):
        self.a = 1
        self.child = Obj()

    def __sub__(self, other):
        return 1

    def __radd__(self, other):
        return 1

    def __iadd__(self, other):
        return self

    def __eq__(self, other):
        return True

    def __lt__(self, other):
        return False

    def __hash__(self):
        return 1

    def __contains__(self, item):
        return True

    def __neg__(self):
        return 1

    def __bool__(self):
        return True

    def __call__(self, a):
        return a

    def __iter__(self):
        return iter((1, 2))

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    @classmethod
    def cm(cls):
        return 1

    @staticmethod
    def sm():
        return 1


class Child(Obj):
    def m(self):
        return super().m()


class Plain:
    """A class whose attributes the setattr cases may change."""

    a = 1


Point = namedtuple("Point", "x y")


@dataclasses.dataclass
class DC:
    a: int = 1


def g(a):
    return a


MODULES = {"itertools": itertools, "functools": functools, "operator": operator}


@dataclasses.dataclass
class Case:
    name: str
    line: str
    prologue: str = ""
    # Arguments after x: (name, value).
    args: tuple[tuple[str, Any], ...] = ()
    # Each repeat k reads its own argument {name}{k}: the input is touched
    # for the first time at each line.
    fresh: tuple[str, Any] | None = None
    n: int = N
    # Names the generated function reads as globals (classes, modules).
    globals: dict[str, Any] = dataclasses.field(default_factory=dict)

    def source(self) -> str:
        params = ["x", *(a for a, _ in self.args)]
        if self.fresh:
            params += [f"{self.fresh[0]}{k}" for k in range(self.n)]
        body = [f"    {s.strip()}" for s in self.prologue.split(";") if s.strip()]
        body += [f"    {self.line.replace('{k}', str(k))}" for k in range(self.n)]
        return (
            f"def f({', '.join(params)}):\n" + "\n".join(body) + "\n    return x + 1\n"
        )

    def inputs(self, x: torch.Tensor) -> list[Any]:
        vals = [x, *(v for _, v in self.args)]
        if self.fresh:
            vals += [self.fresh[1]] * self.n
        return vals

    def code(self) -> types.CodeType:
        ns: dict[str, Any] = {}
        exec(compile(self.source(), f"<{self.name}>", "exec"), ns)
        return ns["f"].__code__


CASES = [
    Case("floor", "a", "a = 1"),
    # floor at a second size: run.py gets the fixed cost of a compile from the two.
    Case("floor small", "a", "a = 1", n=20),
    Case("BINARY_SUBSCR(tuple, int)", "y = t[1]", "t = (1, 2, 3)"),
    Case("BINARY_SUBSCR(tuple input, int)", "y = t[1]", args=(("t", (1, 2, 3)),)),
    Case("BINARY_SUBSCR(new tuple input, int)", "y = t{k}[1]", fresh=("t", (1, 2, 3))),
    Case(
        "BINARY_SUBSCR(tuple, int input)", "y = t[i]", "t = (1, 2, 3)", args=(("i", 1),)
    ),
    Case("BINARY_SUBSCR(list, int)", "y = l[-1]", "l = [1, 2, 3]"),
    Case("BINARY_SUBSCR(dict, str)", 'y = d["b"]', 'd = {"a": 1, "b": 2}'),
    Case(
        "BINARY_SUBSCR(dict input, str)", 'y = d["b"]', args=(("d", {"a": 1, "b": 2}),)
    ),
    Case("BINARY_OP(add, int, int)", "y = a + b", "a = 3; b = 4"),
    Case("BINARY_OP(add, int, float)", "y = a + b", "a = 3; b = 4.5"),
    Case("BINARY_OP(add, tuple, tuple)", "y = a + b", "a = (1, 2); b = (3,)"),
    Case("BINARY_OP(add, list, list)", "y = a + b", "a = [1, 2]; b = [3]"),
    Case("CONTAINS_OP(int, list)", "y = v in l", "l = [1, 2, 3]; v = 2"),
    Case("CONTAINS_OP(str, dict)", "y = k in d", 'd = {"a": 1}; k = "a"'),
    Case("CALL(len, tuple)", "y = len(t)", "t = (1, 2, 3)"),
    Case("STORE_SUBSCR(list, int, int)", "l[1] = v", "l = [1, 2, 3]; v = 5"),
    Case("STORE_SUBSCR(dict, str, int)", "d[k] = v", 'd = {"a": 1}; k = "a"; v = 2'),
    Case("COMPARE_OP(==, tuple, tuple)", "y = a == b", "a = (1, 2); b = (1, 2)"),
    Case("COMPARE_OP(<, int, int)", "y = a < b", "a = 3; b = 4"),
    Case("CALL(list.append, int)", "l.append(v)", "l = []; v = 3"),
    Case("CALL(dict.get, str)", "y = d.get(k)", 'd = {"a": 1}; k = "a"'),
    Case("FOR_ITER(list)", "for v in l: pass", "l = [0, 1]"),
    Case("UNPACK_SEQUENCE(tuple)", "a, b = t", "t = (1, 2)"),
    Case("BUILD_TUPLE(int, int)", "t = (a, b)", "a = 1; b = 2"),
    Case("BINARY_SUBSCR(torch.Size, int)", "y = x.shape[0]", n=100),
    Case("BINARY_OP(add, Tensor, int)", "y = x + 1", n=100),
    # User-defined objects ("udov"): attributes, methods and protocol slots.
    Case("LOAD_ATTR(udov input, instance attr)", "y = o.a", args=(("o", Obj()),)),
    Case("LOAD_ATTR(udov, instance attr)", "y = o.a", "o = C()", args=(("C", Obj),)),
    Case("LOAD_ATTR(udov input, class attr)", "y = o.cls_attr", args=(("o", Obj()),)),
    Case("LOAD_ATTR(udov input, property)", "y = o.p", args=(("o", Obj()),), n=100),
    Case("LOAD_ATTR(udov input, method)", "y = o.m", args=(("o", Obj()),)),
    Case("LOAD_ATTR(udov input, slot)", "y = o.a", args=(("o", Slots()),)),
    Case(
        "LOAD_ATTR(udov input, __getattr__)",
        "y = o.missing",
        args=(("o", Fallback()),),
        n=100,
    ),
    Case("STORE_ATTR(udov input, int)", "o.a = v", "v = 5", args=(("o", Obj()),)),
    Case("DELETE_ATTR(udov)", "o.a = v; del o.a", "o = C(); v = 5", args=(("C", Obj),)),
    Case("CALL(udov method)", "y = o.m()", args=(("o", Obj()),), n=100),
    Case("BINARY_SUBSCR(udov input, int)", "y = o[1]", args=(("o", Obj()),), n=100),
    Case(
        "STORE_SUBSCR(udov input, int, int)",
        "o[1] = v",
        "v = 5",
        args=(("o", Obj()),),
        n=100,
    ),
    Case("CALL(len, udov input)", "y = len(o)", args=(("o", Obj()),), n=100),
    Case("COMPARE_OP(==, udov input, udov input)", "y = o == o", args=(("o", Obj()),)),
    Case(
        "BINARY_OP(add, udov input, int)",
        "y = o + a",
        "a = 1",
        args=(("o", Obj()),),
        n=100,
    ),
    Case("LOAD_ATTR(namedtuple input)", "y = p.x", args=(("p", Point(1, 2)),)),
    Case(
        "BINARY_SUBSCR(namedtuple input, int)", "y = p[0]", args=(("p", Point(1, 2)),)
    ),
    Case("LOAD_ATTR(dataclass input)", "y = d.a", args=(("d", DC()),)),
    Case(
        "CALL(isinstance, udov input, class)",
        "y = isinstance(o, C)",
        args=(("o", Obj()), ("C", Obj)),
    ),
    Case("CALL(getattr, udov input, str)", 'y = getattr(o, "a")', args=(("o", Obj()),)),
    Case("CALL(hasattr, udov input, str)", 'y = hasattr(o, "a")', args=(("o", Obj()),)),
    Case(
        "CALL(setattr, udov input, str, int)",
        'setattr(o, "a", v)',
        "v = 5",
        args=(("o", Obj()),),
    ),
    Case(
        "CALL(getattr, udov, str)", 'y = getattr(o, "a")', "o = C()", args=(("C", Obj),)
    ),
    Case(
        "CALL(getattr, udov input, str variable)",
        "y = getattr(o, k)",
        'k = "a"',
        args=(("o", Obj()),),
    ),
    Case(
        "CALL(getattr, udov input, str, default)",
        'y = getattr(o, "zz", 0)',
        args=(("o", Obj()),),
    ),
    Case(
        "CALL(getattr, udov input, class attr)",
        'y = getattr(o, "cls_attr")',
        args=(("o", Obj()),),
    ),
    Case(
        "CALL(getattr, udov input, method)", 'y = getattr(o, "m")', args=(("o", Obj()),)
    ),
    Case(
        "CALL(getattr, udov input, property)",
        'y = getattr(o, "p")',
        args=(("o", Obj()),),
        n=100,
    ),
    Case(
        "CALL(getattr, udov input, slot)", 'y = getattr(o, "a")', args=(("o", Slots()),)
    ),
    Case(
        "CALL(getattr, udov input, __getattr__)",
        'y = getattr(o, "missing")',
        args=(("o", Fallback()),),
        n=100,
    ),
    Case(
        "CALL(getattr, class input, str)",
        'y = getattr(C, "cls_attr")',
        args=(("C", Obj),),
    ),
    Case(
        "CALL(getattr, module, str)", 'y = getattr(math, "pi")', globals={"math": math}
    ),
    Case("CALL(getattr, list, str)", 'y = getattr(l, "append")', "l = [1, 2]"),
    Case(
        "CALL(getattr, namedtuple input, str)",
        'y = getattr(p, "x")',
        args=(("p", Point(1, 2)),),
    ),
    Case("CALL(getattr, Tensor input, str)", 'y = getattr(x, "dtype")'),
    Case(
        "CALL(hasattr, udov, str)", 'y = hasattr(o, "a")', "o = C()", args=(("C", Obj),)
    ),
    Case(
        "CALL(hasattr, udov input, missing)",
        'y = hasattr(o, "zz")',
        args=(("o", Obj()),),
    ),
    Case(
        "CALL(hasattr, udov input, __getattr__)",
        'y = hasattr(o, "missing")',
        args=(("o", Fallback()),),
        n=100,
    ),
    Case(
        "CALL(hasattr, class input, str)",
        'y = hasattr(C, "cls_attr")',
        args=(("C", Obj),),
    ),
    Case(
        "CALL(hasattr, module, str)", 'y = hasattr(math, "pi")', globals={"math": math}
    ),
    Case("CALL(hasattr, list, str)", 'y = hasattr(l, "append")', "l = [1, 2]"),
    Case("CALL(hasattr, Tensor input, str)", 'y = hasattr(x, "dtype")'),
    Case(
        "CALL(setattr, udov, str, int)",
        'setattr(o, "a", v)',
        "o = C(); v = 5",
        args=(("C", Obj),),
    ),
    Case(
        "CALL(setattr, udov, new attr)",
        'setattr(o, "b", v)',
        "o = C(); v = 5",
        args=(("C", Obj),),
    ),
    Case(
        "CALL(setattr, udov input, new attr)",
        'setattr(o, "b", v)',
        "v = 5",
        args=(("o", Obj()),),
    ),
    Case(
        "CALL(setattr, udov input, slot)",
        'setattr(o, "a", v)',
        "v = 5",
        args=(("o", Slots()),),
    ),
    Case(
        "CALL(setattr, dataclass input, str)",
        'setattr(d, "a", v)',
        "v = 5",
        args=(("d", DC()),),
    ),
    Case(
        "CALL(setattr, class input, str)",
        'setattr(C, "a", v)',
        "v = 5",
        args=(("C", Plain),),
    ),
    Case(
        "LOAD_ATTR(udov input, inherited attr)",
        "y = o.cls_attr",
        args=(("o", Child()),),
    ),
    Case("LOAD_ATTR(udov input, nested attr)", "y = o.child.a", args=(("o", Ops()),)),
    Case("STORE_ATTR(udov, new attr)", "o.b = v", "o = C(); v = 5", args=(("C", Obj),)),
    Case("CALL(udov class)", "y = C()", args=(("C", Obj),), n=100),
    Case(
        "CALL(udov input, __call__)", "y = o(a)", "a = 1", args=(("o", Ops()),), n=100
    ),
    Case("CALL(udov classmethod)", "y = o.cm()", args=(("o", Ops()),), n=100),
    Case("CALL(udov staticmethod)", "y = o.sm()", args=(("o", Ops()),), n=100),
    Case("CALL(udov method, super)", "y = o.m()", args=(("o", Child()),), n=100),
    Case("CALL(hash, udov input)", "y = hash(o)", args=(("o", Ops()),), n=100),
    Case(
        "BINARY_OP(sub, udov input, int)",
        "y = o - a",
        "a = 1",
        args=(("o", Ops()),),
        n=100,
    ),
    Case(
        "BINARY_OP(add, int, udov input)",
        "y = a + o",
        "a = 1",
        args=(("o", Ops()),),
        n=100,
    ),
    Case(
        "BINARY_OP(iadd, udov input, int)",
        "o += a",
        "a = 1",
        args=(("o", Ops()),),
        n=100,
    ),
    Case(
        "COMPARE_OP(==, udov input, udov input) __eq__",
        "y = o == o",
        args=(("o", Ops()),),
        n=100,
    ),
    Case(
        "COMPARE_OP(<, udov input, udov input)",
        "y = o < o",
        args=(("o", Ops()),),
        n=100,
    ),
    Case("IS_OP(udov input, udov input)", "y = o is o", args=(("o", Ops()),)),
    Case(
        "CONTAINS_OP(int, udov input)",
        "y = a in o",
        "a = 1",
        args=(("o", Ops()),),
        n=100,
    ),
    Case(
        "CONTAINS_OP(udov input, list)",
        "y = o in l",
        "l = [1, 2]",
        args=(("o", Obj()),),
        n=100,
    ),
    Case(
        "BINARY_SUBSCR(dict, udov input)",
        "y = d[o]",
        "d = {o: 1}",
        args=(("o", Obj()),),
        n=100,
    ),
    Case("UNARY_NEGATIVE(udov input)", "y = -o", args=(("o", Ops()),), n=100),
    Case("UNARY_NOT(udov input)", "y = not o", args=(("o", Ops()),), n=100),
    Case("UNPACK_SEQUENCE(udov input)", "a, b = o", args=(("o", Ops()),), n=100),
    Case("FOR_ITER(udov input)", "for i in o: pass", args=(("o", Ops()),), n=100),
    Case("BEFORE_WITH(udov input)", "with o: pass", args=(("o", Ops()),), n=20),
    # Calls, globals and modules.
    Case("CALL(function, int)", "y = g(a)", "a = 1", globals={"g": g}, n=100),
    Case("CALL(max, int, int)", "y = max(a, b)", "a = 3; b = 4"),
    Case("CALL(abs, int)", "y = abs(a)", "a = -3"),
    Case("CALL(len, list)", "y = len(l)", "l = [1, 2, 3]"),
    Case("CALL(len, dict)", "y = len(d)", 'd = {"a": 1}'),
    Case("LOAD_GLOBAL(int)", "y = G", globals={"G": 3}),
    Case("LOAD_ATTR(module, float)", "y = math.pi", globals={"math": math}),
    Case("LOAD_ATTR(module, dtype)", "y = torch.float32", globals={"torch": torch}),
    # Other operators on constants.
    Case("BINARY_OP(sub, int, int)", "y = a - b", "a = 7; b = 2"),
    Case("BINARY_OP(mul, int, int)", "y = a * b", "a = 7; b = 2"),
    Case("BINARY_OP(floordiv, int, int)", "y = a // b", "a = 7; b = 2"),
    Case("BINARY_OP(mod, int, int)", "y = a % b", "a = 7; b = 2"),
    Case("BINARY_OP(and, int, int)", "y = a & b", "a = 7; b = 2"),
    Case("BINARY_OP(lshift, int, int)", "y = a << b", "a = 7; b = 2"),
    Case("BINARY_OP(pow, int, int)", "y = a ** b", "a = 7; b = 2"),
    Case("BINARY_OP(iadd, int, int)", "a += b", "a = 0; b = 1"),
    Case("BINARY_OP(iadd, list, list)", "l += b", "l = []; b = [1]"),
    Case("BINARY_OP(mul, tuple, int)", "y = t * a", "t = (1, 2); a = 2"),
    Case("UNARY_NEGATIVE(int)", "y = -a", "a = 3"),
    Case("UNARY_NEGATIVE(float)", "y = -a", "a = 3.5"),
    Case("UNARY_NOT(int)", "y = not a", "a = 3"),
    Case("COMPARE_OP(==, str, str)", "y = a == b", 'a = "x"; b = "y"'),
    Case("COMPARE_OP(<, float, float)", "y = a < b", "a = 1.5; b = 2.5"),
    Case("IS_OP(int, None)", "y = a is None", "a = 1"),
    # str
    Case("BINARY_OP(add, str, str)", "y = a + b", 'a = "x"; b = "y"'),
    Case("BINARY_OP(mod, str, int)", "y = s % a", 's = "%d"; a = 1'),
    Case("CONTAINS_OP(str, str)", "y = a in b", 'a = "b"; b = "abc"'),
    Case("BINARY_SUBSCR(str, int)", "y = s[1]", 's = "abc"'),
    Case("BUILD_STRING(int, int)", 'y = f"{a}-{b}"', "a = 1; b = 2"),
    # set
    Case("CONTAINS_OP(int, set)", "y = v in s", "s = {1, 2, 3}; v = 2"),
    Case(
        "CONTAINS_OP(int, set input)", "y = v in s", "v = 2", args=(("s", {1, 2, 3}),)
    ),
    Case("CALL(set.add, int)", "s.add(v)", "s = set(); v = 1"),
    Case("BINARY_OP(or, set, set)", "y = s | u", "s = {1, 2}; u = {2, 3}"),
    Case("BINARY_OP(and, set, set)", "y = s & u", "s = {1, 2}; u = {2, 3}"),
    Case("CALL(set.issubset, set)", "y = s.issubset(u)", "s = {1, 2}; u = {1, 2, 3}"),
    # Slices, builds and iteration.
    Case("BINARY_SLICE(tuple)", "y = t[0:2]", "t = (1, 2, 3)"),
    Case("BINARY_SLICE(list)", "y = l[0:2]", "l = [1, 2, 3]"),
    Case("BUILD_LIST(int, int)", "y = [a, b]", "a = 1; b = 2"),
    Case("BUILD_MAP(int, int)", "y = {a: b}", "a = 1; b = 2"),
    Case("BUILD_SET(int, int)", "y = {a, b}", "a = 1; b = 2"),
    Case("LIST_APPEND(tuple)", "y = [v for v in t]", "t = (1, 2)", n=100),
    Case("FOR_ITER(range)", "for v in r: pass", "r = range(2)"),
    Case("FOR_ITER(tuple)", "for v in r: pass", "r = (0, 1)"),
    Case("LOAD_ATTR(Tensor, dtype)", "y = x.dtype"),
    Case("LOAD_ATTR(Tensor, ndim)", "y = x.ndim"),
    # Polyfills: calls Dynamo traces through torch/_dynamo/polyfills.
    Case(
        "CALL(itertools.pairwise, list) [polyfill]",
        "y = list(itertools.pairwise(l))",
        "l = [1, 2, 3]",
        globals=MODULES,
        n=20,
    ),
    Case(
        "CALL(itertools.accumulate, list) [polyfill]",
        "y = list(itertools.accumulate(l))",
        "l = [1, 2, 3]",
        globals=MODULES,
        n=20,
    ),
    Case(
        "CALL(itertools.islice, list) [polyfill]",
        "y = list(itertools.islice(l, 2))",
        "l = [1, 2, 3]",
        globals=MODULES,
        n=20,
    ),
    Case(
        "CALL(itertools.combinations, list) [polyfill]",
        "y = list(itertools.combinations(l, 2))",
        "l = [1, 2, 3]",
        globals=MODULES,
        n=20,
    ),
    Case(
        "CALL(itertools.permutations, list) [polyfill]",
        "y = list(itertools.permutations(l, 2))",
        "l = [1, 2, 3]",
        globals=MODULES,
        n=20,
    ),
    Case(
        "CALL(itertools.starmap, list) [polyfill]",
        "y = list(itertools.starmap(operator.add, p))",
        "p = [(1, 2), (3, 4)]",
        globals=MODULES,
        n=20,
    ),
    Case(
        "CALL(itertools.takewhile, list) [polyfill]",
        "y = list(itertools.takewhile(bool, l))",
        "l = [1, 2, 3]",
        globals=MODULES,
        n=20,
    ),
    Case(
        "CALL(itertools.compress, list) [polyfill]",
        "y = list(itertools.compress(l, m))",
        "l = [1, 2, 3]; m = [1, 0, 1]",
        globals=MODULES,
        n=20,
    ),
    Case("CALL(sum, list) [polyfill]", "y = sum(l)", "l = [1, 2, 3]", n=20),
    Case("CALL(any, list) [polyfill]", "y = any(l)", "l = [0, 1, 2]", n=20),
    Case("CALL(all, list) [polyfill]", "y = all(l)", "l = [1, 2, 3]", n=20),
    Case(
        "CALL(enumerate, tuple) [polyfill]",
        "y = list(enumerate(t))",
        "t = (1, 2, 3)",
        n=20,
    ),
    Case(
        "CALL(functools.reduce, list) [polyfill]",
        "y = functools.reduce(operator.add, l)",
        "l = [1, 2, 3]",
        globals=MODULES,
        n=20,
    ),
    Case(
        "CALL(list.index, int) [polyfill]",
        "y = l.index(v)",
        "l = [1, 2, 3]; v = 2",
        n=20,
    ),
    Case(
        "COMPARE_OP(<, list, list) [polyfill]",
        "y = a < b",
        "a = [1, 2]; b = [1, 3]",
        n=20,
    ),
    Case(
        "COMPARE_OP(==, dict, dict) [polyfill]",
        "y = d == e",
        'd = {"a": 1}; e = {"a": 1}',
        n=20,
    ),
    Case(
        "CALL(dict.fromkeys, tuple) [polyfill]",
        "y = dict.fromkeys(t)",
        "t = (1, 2, 3)",
        n=20,
    ),
    Case(
        "BINARY_OP(or, dict_keys, dict_keys) [polyfill]",
        "y = d.keys() | e.keys()",
        'd = {"a": 1}; e = {"b": 2}',
        n=20,
    ),
]

BY_NAME = {c.name: c for c in CASES}


def compile_once(
    case: Case, code: types.CodeType, x: torch.Tensor
) -> Callable[[], Any]:
    """A function that traces case once. code.replace() gives a new code
    object each call, so Dynamo traces again without torch._dynamo.reset(),
    which would clear the IR cache."""

    def run() -> Any:
        fn = types.FunctionType(
            code.replace(), {"__builtins__": __builtins__, **case.globals}
        )
        return torch.compile(fn, backend="eager", fullgraph=True, dynamic=False)(
            *case.inputs(x)
        )

    return run


@functools.cache
def _runner(name: str) -> Callable[[], Any]:
    case = BY_NAME[name]
    return compile_once(case, case.code(), torch.ones(3))


def setup(case: str, cache: str) -> None:
    # The first compile records the IR graphs: the timed ones replay them.
    time_bytecode(case, cache)


def time_bytecode(case: str, cache: str) -> None:
    """One compile of case, with the method specialization off or on."""
    with torch._dynamo.config.patch(enable_method_specialization=cache == "on"):
        _runner(case)()


time_bytecode.params = [[c.name for c in CASES], ["off", "on"]]  # type: ignore[attr-defined]
time_bytecode.param_names = ["case", "cache"]  # type: ignore[attr-defined]
