# Owner(s): ["module: dynamo"]
"""Slots recorded as graphs (torch/_dynamo/rrjit)."""

import inspect
import unittest

import torch
import torch._dynamo.test_case
from torch._dynamo import config
from torch._dynamo.comptime import comptime
from torch._dynamo.exc import ObservedException
from torch._dynamo.rrjit import cache, path, trace
from torch._dynamo.rrjit.ir import GuardFailure, LateGuardFailure
from torch._dynamo.utils import counters
from torch._dynamo.variables import object_protocol as op
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
)


INTS = (0, 1, -1, 2, 7, 2**70)
TUPLES = ((), (1,), (4, 5, 6, 7), (1, 2, 3))
OTHERS = {
    int: INTS,
    float: (0.0, 2.5, -1.5),
    bool: (True, False),
    str: ("", "ab"),
    tuple: TUPLES,
}
BINARY = {
    "nb_add": "+",
    "nb_subtract": "-",
    "nb_multiply": "*",
    "nb_floor_divide": "//",
    "nb_true_divide": "/",
    "nb_remainder": "%",
    "nb_and": "&",
    "nb_xor": "^",
    "nb_lshift": "<<",
}


MISS = object()


def in_dynamo(values, fn):
    """fn(tx, vts), where vts are the VariableTrackers of values as constants."""
    names = [f"a{i}" for i in range(len(values))]
    body = "".join(f"    {n} = {v!r}\n" for n, v in zip(names, values))
    out = []

    def callback(ctx):
        tx = ctx._ComptimeContext__tx
        out.append(fn(tx, [tx.symbolic_locals[n] for n in names]))

    namespace = {"comptime": comptime, "callback": callback}
    exec(f"def f():\n{body}    comptime(lambda ctx: callback(ctx))\n", namespace)
    torch._dynamo.reset()
    torch.compile(namespace["f"], backend="eager", fullgraph=True)()
    return out[0]


def record(slot, values, extra=()):
    fn = inspect.unwrap(slot)

    def build(tx, vts):
        args = (tx, *vts, *extra)
        frame, _, error = path.run(fn, args, cache._rules().skip)
        try:
            return trace.trace(
                cache._rules(), fn, frame, args, len(vts), error is not None, set()
            )
        except trace.CannotTrace as e:
            return e

    out = in_dynamo(values, build)
    if isinstance(out, trace.CannotTrace):
        raise out
    return out


def outcome(fn):
    try:
        out = fn()
    except (GuardFailure, LateGuardFailure):
        return MISS
    except ObservedException as e:
        return type(e).__name__
    return type(out).__name__, out.debug_repr()


@unittest.skipIf(not cache.SUPPORTED, "slot graphs need Python 3.13")
class SlotGraphTests(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def check(self, slot, values, extra=()):
        """A graph recorded on values gives what the slot gives on other values of
        the same types, or it does not apply. Gives the graph."""
        graph = record(slot, values, extra)
        replay = graph.ir.compile()
        self.assertIsNot(
            in_dynamo(
                values, lambda tx, vts: outcome(lambda: replay(tx, *vts, *extra))
            ),
            MISS,
        )
        for i, value in enumerate(values):
            for other in OTHERS[type(value)]:
                new = (*values[:i], other, *values[i + 1 :])
                want = in_dynamo(
                    new,
                    lambda tx, vts: outcome(
                        lambda: inspect.unwrap(slot)(tx, *vts, *extra)
                    ),
                )
                got = in_dynamo(
                    new, lambda tx, vts: outcome(lambda: replay(tx, *vts, *extra))
                )
                if got is not MISS:
                    self.assertEqual(got, want, f"{new}\n{graph}")
        return graph

    def test_int_add(self):
        graph = self.check(op.binary_op, (3, 4), ("nb_add", "+"))
        self.assertExpectedInline(
            str(graph),
            """\
v0 = input(tx)
v1 = input(a0)
v2 = input(a1)
v3 = input(a2)
v4 = input(a3)
v5 = unbox(v1)
v6 = unbox(v2)
v7 = call(int.__add__, v5, v6) in try
v8 = box(v7)
     guard_type(v7, int)
     output(v8)""",
        )

    @parametrize("slot", list(BINARY))
    @parametrize("values", [(7, 2), (7.5, 2.0), (False, True), (3, 2.5)])
    def test_binary_op(self, slot, values):
        self.check(op.binary_op, values, (slot, BINARY[slot]))

    @parametrize("name", ["__lt__", "__le__", "__eq__", "__ne__", "__gt__", "__ge__"])
    @parametrize("values", [(1, 2), (1.5, 2.5), ("a", "b")])
    def test_richcompare(self, name, values):
        if type(values[0]) is not str or name in ("__eq__", "__ne__"):
            self.check(op.generic_richcompare, values, (name,))

    @parametrize("name", ["negative", "positive", "absolute", "invert", "int", "float"])
    @parametrize("value", [-3, True])
    def test_unary(self, name, value):
        self.check(getattr(op, f"pynumber_{name}"), (value,))

    @parametrize("index", [0, 1, -1])
    def test_getitem(self, index):
        self.check(op.generic_getitem, ((1, 2, 3), index))

    def test_size(self):
        self.check(op.generic_size, ((1, 2),))

    def test_sequence_index_guard(self):
        # PySequence_GetItem adds the length to a negative index: another path.
        graph = record(op.pysequence_getitem, ((1, 2, 3), 1))
        replay = graph.ir.compile()
        self.assertIs(
            in_dynamo(
                ((1, 2, 3), -1), lambda tx, vts: outcome(lambda: replay(tx, *vts))
            ),
            MISS,
        )

    def test_one_graph_for_each_instruction(self):
        def fn(x):
            for i in range(4):
                a, b = i + 7, i - 7
            return x, a, b, a - b, a < b

        x = torch.ones(1)
        with config.patch(enable_method_specialization=True):
            got = torch.compile(fn, backend="eager", fullgraph=True)(x)
        self.assertEqual(got, fn(x))
        self.assertGreater(counters["slot_graph"]["hit"], 0)

    def test_list_writes(self):
        def fn(x, lst):
            for i in range(6):
                lst[i % 3] = lst[(i + 1) % 3] + i
            return x + lst[0] + len(lst)

        x = torch.ones(1)
        a, b = [1, 2, 3], [1, 2, 3]
        with config.patch(enable_method_specialization=True):
            got = torch.compile(fn, backend="eager", fullgraph=True)(x, a)
        self.assertEqual(got, fn(x, b))
        self.assertEqual(a, b)

    def test_exception_in_replay(self):
        # The slot catches the ZeroDivisionError, and the graph does not have that.
        def fn(x):
            out = []
            for d in (1, 2, 0, 3):
                try:
                    out.append(6 // d)
                except ZeroDivisionError as e:
                    out.append(str(e))
            return x, out

        x = torch.ones(1)
        with config.patch(enable_method_specialization=True):
            got = torch.compile(fn, backend="eager", fullgraph=True)(x)
        self.assertEqual(got, fn(x))

    def test_caught_exception(self):
        # The function that catches it is one call of the graph.
        self.check(op.binary_op, (3, 0), ("nb_floor_divide", "//"))

    def test_unknown_is_an_error(self):
        flag = {"on": True}

        def loop(tx, a):
            for x in a.items:
                a = x
            return a

        def write_then_if(tx, a):
            flag["on"] = False
            return a if a.value else None

        for slot, value, message in (
            (loop, (1, 2), "loop over a value"),
            (write_then_if, 1, "write"),
        ):
            with self.assertRaisesRegex(trace.CannotTrace, message):
                record(slot, (value,))

    def check_compiled(self, fn, *args):
        """fn with new graphs and then with the graphs of the first time. Gives the
        counters of both."""
        x = torch.ones(1)
        expected = fn(x, *args)
        cache.clear_all()
        out = []
        for _ in range(2):
            torch._dynamo.reset()
            counters.clear()
            with config.patch(enable_method_specialization=True):
                got = torch.compile(fn, backend="eager", fullgraph=True)(x, *args)
            self.assertEqual(got, expected)
            out.append(counters["slot_graph"].copy())
        return out

    def test_paths_of_one_key(self):
        def fn(x):
            t = (1, 2, 3)
            return x, t == t, t == (1, 2, 4), t == (1, 2), t * 0, t * 2

        _, second = self.check_compiled(fn)
        self.assertEqual(set(second), {"hit"})

    def test_same_object_is_not_a_constant(self):
        def fn(x):
            d = {1: 2}
            return x, d == d, d == {1: 9}, {1: d} == {1: d}, {1: d} == {1: {1: 9}}

        _, second = self.check_compiled(fn)
        self.assertEqual(set(second), {"hit"})

    def test_guard_after_write(self):
        # The result of user code has another type after it wrote to log.
        class Item:
            def __init__(self, value):
                self.value = value

            def __add__(self, other):
                log.append(self.value)
                return self.value

        log = []

        def fn(x, a, b):
            log.clear()
            return x, a + a, b + b, a + a, len(log)

        first, second = self.check_compiled(fn, Item(1), Item("a"))
        self.assertGreater(first["restarted"], 0)
        self.assertEqual(set(second), {"hit"})

    def test_method_changes(self):
        class Item:
            def __len__(self):
                return 3

        def fn(x, a):
            return x + len(a)

        x, a = torch.ones(1), Item()
        with config.patch(enable_method_specialization=True):
            compiled = torch.compile(fn, backend="eager", fullgraph=True)
            self.assertEqual(compiled(x, a), fn(x, a))
            Item.__len__ = lambda self: 5
            self.assertEqual(compiled(x, a), fn(x, a))

    def test_user_class_in_key(self):
        class Two:
            def __len__(self):
                return 2

        class Three:
            def __len__(self):
                return 3

        def fn(x, a, b):
            return x + 10 * len(a) + len(b)

        x = torch.ones(1)
        with config.patch(enable_method_specialization=True):
            compiled = torch.compile(fn, backend="eager", fullgraph=True)
            for args in ((Two(), Three()), (Three(), Two())):
                self.assertEqual(compiled(x, *args), fn(x, *args))

    def test_base_class_changes(self):
        class Base:
            def __len__(self):
                return 3

        class Item(Base):
            pass

        def fn(x, a):
            return x + len(a)

        x, a = torch.ones(1), Item()
        with config.patch(enable_method_specialization=True):
            for size in (3, 5):
                Base.__len__ = lambda self, size=size: size
                torch._dynamo.reset_code(fn.__code__)
                compiled = torch.compile(fn, backend="eager", fullgraph=True)
                self.assertEqual(compiled(x, a), fn(x, a))


instantiate_parametrized_tests(SlotGraphTests)

if __name__ == "__main__":
    run_tests()
