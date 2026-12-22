"""For one bytecode instruction and its operand types, trace the call tree of
torch/_dynamo frames that run while Dynamo steps that instruction, and mark
each frame by IR coverage:

  green  - runs inside an @m_cached recording whose graph was stored: a later
           call with the same key types replays the graph instead
  orange - runs inside a recording that was not stored (bypass: the reason is
           kept)
  red    - runs outside any recording: Dynamo runs it on every trace
  grey   - inside an @m_cached call that did not record (key not supported,
           skip after bypasses, kwargs)

Writes the trees of all cases as JSON to OUT, for coverage_view.py.
Usage: TORCH_DYNAMO_ENABLE_METHOD_SPECIALIZATION=1 python coverage_trace.py OUT
"""

import json
import sys
import textwrap

import torch
import torch._dynamo
from torch._dynamo.ir import builder as ir_builder, cache
from torch._dynamo.symbolic_convert import InstructionTranslatorBase


# (name, target opnames, source of f(x, *args), args). The target is the
# instruction with one of the opnames on the line marked "# <<".
CASES = [
    (
        "t[i]  tuple local, int",
        ("BINARY_SUBSCR",),
        """
        def f(x):
            t = (1, 2, 3)
            y = t[1]  # <<
            return x + y
    """,
        (),
    ),
    (
        "t[i]  tuple input, int",
        ("BINARY_SUBSCR",),
        """
        def f(x, t):
            y = t[1]  # <<
            return x + y
    """,
        ((1, 2, 3),),
    ),
    (
        "l[i]  list local, int",
        ("BINARY_SUBSCR",),
        """
        def f(x):
            l = [1, 2, 3]
            y = l[-1]  # <<
            return x + y
    """,
        (),
    ),
    (
        "l[i]  list input, int",
        ("BINARY_SUBSCR",),
        """
        def f(x, l):
            y = l[-1]  # <<
            return x + y
    """,
        ([1, 2, 3],),
    ),
    (
        "d[k]  dict local, str",
        ("BINARY_SUBSCR",),
        """
        def f(x):
            d = {"a": 1, "b": 2}
            y = d["b"]  # <<
            return x + y
    """,
        (),
    ),
    (
        "d[k]  dict input, str",
        ("BINARY_SUBSCR",),
        """
        def f(x, d):
            y = d["b"]  # <<
            return x + y
    """,
        ({"a": 1, "b": 2},),
    ),
    (
        "a + b  int, int",
        ("BINARY_OP",),
        """
        def f(x):
            a, b = 3, 4
            y = a + b  # <<
            return x + y
    """,
        (),
    ),
    (
        "a + b  int, float",
        ("BINARY_OP",),
        """
        def f(x):
            a, b = 3, 4.5
            y = a + b  # <<
            return x + y
    """,
        (),
    ),
    (
        "a + b  tuple, tuple",
        ("BINARY_OP",),
        """
        def f(x):
            a, b = (1, 2), (3,)
            y = a + b  # <<
            return x + len(y)
    """,
        (),
    ),
    (
        "a + b  list, list",
        ("BINARY_OP",),
        """
        def f(x):
            a, b = [1, 2], [3]
            y = a + b  # <<
            return x + len(y)
    """,
        (),
    ),
    (
        "a < b  int, int",
        ("COMPARE_OP",),
        """
        def f(x):
            a, b = 3, 4
            y = a < b  # <<
            return x + y
    """,
        (),
    ),
    (
        "a == b  tuple, tuple",
        ("COMPARE_OP",),
        """
        def f(x):
            a, b = (1, 2), (1, 2)
            y = a == b  # <<
            return x + y
    """,
        (),
    ),
    (
        "v in l  int, list",
        ("CONTAINS_OP",),
        """
        def f(x):
            l = [1, 2, 3]
            y = 2 in l  # <<
            return x + y
    """,
        (),
    ),
    (
        "k in d  str, dict",
        ("CONTAINS_OP",),
        """
        def f(x):
            d = {"a": 1}
            y = "a" in d  # <<
            return x + y
    """,
        (),
    ),
    (
        "len(t)  tuple",
        ("CALL",),
        """
        def f(x):
            t = (1, 2, 3)
            y = len(t)  # <<
            return x + y
    """,
        (),
    ),
    (
        "l.append(v)  list, int",
        ("CALL",),
        """
        def f(x):
            l = [1, 2]
            l.append(3)  # <<
            return x + len(l)
    """,
        (),
    ),
    (
        "a < b  int input, int input",
        ("COMPARE_OP",),
        """
        def f(x, a, b):
            y = a < b  # <<
            return x + y
    """,
        (3, 4),
    ),
    (
        "t[i]  tuple local, int input",
        ("BINARY_SUBSCR",),
        """
        def f(x, i):
            t = (1, 2, 3)
            y = t[i]  # <<
            return x + y
    """,
        (1,),
    ),
    (
        "x.shape[0]  torch.Size, int",
        ("BINARY_SUBSCR",),
        """
        def f(x):
            y = x.shape[0]  # <<
            return x + y
    """,
        (),
    ),
    (
        "l.pop()  list local",
        ("CALL",),
        """
        def f(x):
            l = [1, 2, 3]
            y = l.pop()  # <<
            return x + y
    """,
        (),
    ),
    (
        "d.get(k)  dict local, str",
        ("CALL",),
        """
        def f(x):
            d = {"a": 1}
            y = d.get("a")  # <<
            return x + y
    """,
        (),
    ),
    (
        "for v in l  list local (FOR_ITER)",
        ("FOR_ITER",),
        """
        def f(x):
            l = [1, 2, 3]
            s = 0
            for v in l:  # <<
                s += v
            return x + s
    """,
        (),
    ),
    (
        "a, b = t  tuple local (UNPACK_SEQUENCE)",
        ("UNPACK_SEQUENCE",),
        """
        def f(x):
            t = (1, 2)
            a, b = t  # <<
            return x + a + b
    """,
        (),
    ),
    (
        "(a, b)  ints (BUILD_TUPLE)",
        ("BUILD_TUPLE",),
        """
        def f(x):
            a = 1
            b = 2
            t = (a, b)  # <<
            return x + len(t)
    """,
        (),
    ),
    (
        "l[i] = v  list local, int",
        ("STORE_SUBSCR",),
        """
        def f(x):
            l = [1, 2, 3]
            l[1] = 5  # <<
            return x + l[1]
    """,
        (),
    ),
    (
        "d[k] = v  dict local, str",
        ("STORE_SUBSCR",),
        """
        def f(x):
            d = {"a": 1}
            d["b"] = 2  # <<
            return x + len(d)
    """,
        (),
    ),
    (
        "d[k] = v  dict input, str",
        ("STORE_SUBSCR",),
        """
        def f(x, d):
            d["b"] = 2  # <<
            return x + len(d)
    """,
        ({"a": 1},),
    ),
    (
        "m.weight  nn.Module input (LOAD_ATTR)",
        ("LOAD_ATTR",),
        """
        def f(x, m):
            w = m.weight  # <<
            return x + w.sum()
    """,
        (torch.nn.Linear(2, 2),),
    ),
    (
        "x + 1  tensor, int",
        ("BINARY_OP",),
        """
        def f(x):
            y = x + 1  # <<
            return y
    """,
        (),
    ),
]


class Frame:
    __slots__ = ("name", "where", "children", "outcome", "info", "cached")

    def __init__(self, name, where):
        self.name = name
        self.where = where
        self.children = []
        self.outcome = None  # for an m_cached wrapper frame
        self.info = {}
        self.cached = False

    def to_json(self):
        return {
            "name": self.name,
            "where": self.where,
            "outcome": self.outcome,
            "info": self.info,
            "children": [c.to_json() for c in self.children],
        }


def _short(path):
    i = path.find("torch/_dynamo/")
    return path[i + len("torch/_dynamo/") :] if i >= 0 else path


class Tracer:
    """sys.setprofile hook: a tree of torch/_dynamo frames, with the outcome of
    each m_cached wrapper call (from the wrapper frame's locals on return)."""

    def __init__(self):
        self.root = Frame("<instruction>", "")
        self.open = {}  # frame -> Frame
        self.wrappers = []  # open m_cached wrapper Frames, innermost last

    def parent(self, frame):
        f = frame.f_back
        while f is not None:
            node = self.open.get(f)
            if node is not None:
                return node
            f = f.f_back
        return self.root

    def __call__(self, frame, event, arg):
        if event == "call":
            path = frame.f_code.co_filename
            if "torch/_dynamo/" not in path:
                return
            node = Frame(
                frame.f_code.co_qualname,
                f"{_short(path)}:{frame.f_code.co_firstlineno}",
            )
            self.parent(frame).children.append(node)
            self.open[frame] = node
            if path.endswith("ir/cache.py") and frame.f_code.co_name == "wrapper":
                node.cached = True
                self.wrappers.append(node)
        elif event == "return":
            node = self.open.pop(frame, None)
            if node is None or not node.cached:
                return
            self.wrappers.pop()
            loc = frame.f_locals
            fn = loc.get("fn")
            node.name = f"@m_cached {getattr(fn, '__qualname__', '?')}"
            key = loc.get("key")
            if key is not None:
                node.info["key"] = ", ".join(
                    getattr(k, "__name__", repr(k)) for k in key
                )
            if "effects" not in loc:
                node.outcome = "grey"
                node.info["why"] = "no recording (key not supported, skip, or kwargs)"
            elif loc.get("stored"):
                node.outcome = "green"
                node.info["graph"] = str(loc["graph"])
            else:
                node.outcome = "orange"
                node.info.setdefault(
                    "why", "recording not stored (effects or no C++ lowering)"
                )
                if loc.get("graph") is not None and getattr(
                    loc["graph"], "nodes", None
                ):
                    node.info["graph"] = str(loc["graph"])

    def record_error(self, e):
        if self.wrappers:
            self.wrappers[-1].info["why"] = f"{type(e).__name__}: {str(e)[:200]}"


ACTIVE = None
_orig_record = ir_builder.record


def _record(*a, **k):
    try:
        return _orig_record(*a, **k)
    except BaseException as e:
        if ACTIVE is not None:
            ACTIVE.record_error(e)
        raise


cache.builder.record = _record


def run_case(name, opnames, src, args):
    global ACTIVE
    src = textwrap.dedent(src)
    line = next(i + 1 for i, l in enumerate(src.splitlines()) if "# <<" in l)
    ns = {}
    exec(compile(src, f"<case {name}>", "exec"), ns)
    f = ns["f"]
    code = f.__code__
    hits = []
    orig_step = InstructionTranslatorBase.step

    def step(self):
        ip = self.instruction_pointer
        inst = None if ip is None else self.instructions[ip]
        target = (
            inst is not None
            and self.f_code is code
            and inst.opname in opnames
            and getattr(inst.positions, "lineno", None) == line
            and not hits
        )
        if not target:
            return orig_step(self)
        global ACTIVE
        ACTIVE = tracer = Tracer()
        tracer.root.name = (
            f"{inst.opname} {inst.argval!r}" if inst.argval is not None else inst.opname
        )
        sys.setprofile(tracer)
        try:
            return orig_step(self)
        finally:
            sys.setprofile(None)
            ACTIVE = None
            hits.append(tracer)

    InstructionTranslatorBase.step = step
    try:
        torch._dynamo.reset()
        cache.clear_all()
        torch.compile(f, backend="eager")(torch.ones(2), *args)
    finally:
        InstructionTranslatorBase.step = orig_step
    if not hits:
        return {"name": name, "error": "instruction not reached"}
    return {"name": name, "src": src, "tree": hits[0].root.to_json()}


def main():
    out = []
    for name, opnames, src, args in CASES:
        try:
            out.append(run_case(name, opnames, src, args))
        except Exception as e:
            out.append({"name": name, "error": f"{type(e).__name__}: {e}"})
        print("done", name, flush=True)
    with open(sys.argv[1], "w") as fh:
        json.dump(out, fh)


if __name__ == "__main__":
    main()
