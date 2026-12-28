# Owner(s): ["module: dynamo"]
"""The IR of rrjit and the cache of its programs, on small slots."""

import unittest

import torch._dynamo
import torch._dynamo.test_case
from torch._dynamo import config
from torch._dynamo.rrjit import cache, ir
from torch._dynamo.utils import counters
from torch._dynamo.variables import ConstantVariable, TupleVariable
from torch.testing._internal.common_utils import HardwareClassification, run_tests


const = ConstantVariable.create


def tup(*values):
    return TupleVariable([const(v) for v in values])


class FakeTx:
    """The part of a tx that the cache uses."""

    rrjit_graphs = True


@cache.slot_cached
def getitem(tx, t, i):
    return t.items[i.value]


@cache.slot_cached
def first_plus_one(tx, t):
    return const(getitem(tx, t, const(0)).value + 1)


@cache.slot_cached
def add(tx, a, b):
    return const(a.value + b.value)


@cache.slot_cached
def floordiv(tx, a, b):
    return const(a.value // b.value)


@cache.slot_cached
def sign(tx, a):
    return const("negative" if a.value < 0 else "positive")


@cache.slot_cached
def nothing(tx, a):
    return None


@cache.slot_cached
def key_error(tx, a):
    raise KeyError("k")


def leaf(a):
    return const(int.__add__(a.value, 1))


@cache.slot_cached
def calls_leaf(tx, a):
    return leaf(a)


@unittest.skipIf(not cache.SUPPORTED, "slot graphs need Python 3.13")
@config.patch(enable_method_specialization=True)
class CacheTests(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def setUp(self):
        super().setUp()
        cache.clear_all()
        cache.is_enabled()
        counters.clear()
        self.tx = FakeTx()

    def test_instructions(self):
        # A new slot or type adds a function to call, not an instruction.
        nodes = {
            name
            for name, cls in vars(ir).items()
            if isinstance(cls, type)
            and issubclass(cls, ir.Node)
            and cls.__module__ == ir.__name__
        }
        guards = {f"Guard{k}" for k in ("True", "False", "Is", "IsNot", "Type")}
        others = {
            "Input",
            "Const",
            "Unbox",
            "Box",
            "Call",
            "BuildSequence",
            "Output",
            "Raised",
        }
        self.assertEqual(nodes - {"Node", "Guard"}, guards | others)

    def test_hit_does_not_call_fn(self):
        t = tup(10, 20, 30)
        self.assertIs(getitem(self.tx, t, const(1)), t.items[1])
        for i in (-1, 0, 2):
            self.assertIs(getitem(self.tx, t, const(i)), t.items[i])
        t5 = tup(1, 2, 3, 4, 5)
        self.assertIs(getitem(self.tx, t5, const(-1)), t5.items[-1])
        self.assertEqual(counters["slot_graph"], {"recorded": 1, "hit": 4})

    def test_add(self):
        for a, b in ((3, 4), (5, 6), (7, 8)):
            self.assertEqual(add(self.tx, const(a), const(b)).value, a + b)
        self.assertEqual(counters["slot_graph"], {"recorded": 1, "hit": 2})

    def test_raising_call(self):
        self.assertEqual(floordiv(self.tx, const(7), const(2)).value, 3)
        with self.assertRaises(ZeroDivisionError):
            floordiv(self.tx, const(7), const(0))
        t = tup(10, 20, 30)
        getitem(self.tx, t, const(1))
        with self.assertRaisesRegex(IndexError, "out of range"):
            getitem(self.tx, t, const(7))

    def test_guard_failure_records_the_other_path(self):
        want = {5: "positive", -5: "negative", 7: "positive", -7: "negative"}
        for value, name in want.items():
            self.assertEqual(sign(self.tx, const(value)).value, name)
        self.assertEqual(counters["slot_graph"], {"recorded": 2, "hit": 2})

    def test_nested_slot(self):
        # The inner slot is a part of the graph, also when it has its own graph.
        for warm in (False, True):
            cache.clear_all()
            counters.clear()
            t = tup(10, 20, 30)
            if warm:
                getitem(self.tx, t, const(2))
            self.assertEqual(first_plus_one(self.tx, t).value, 11)
            self.assertEqual(first_plus_one(self.tx, tup(1)).value, 2)
            self.assertEqual(counters["slot_graph"], {"recorded": 1 + warm, "hit": 1})

    def test_leaf_is_one_call(self):
        self.assertEqual(calls_leaf(self.tx, const(4)).value, 5)
        (program,) = calls_leaf.cache.values()
        self.assertEqual(program(self.tx, const(6)).value, 7)

    def test_none_result(self):
        for value in (5, 6):
            self.assertIsNone(nothing(self.tx, const(value)))
        self.assertEqual(counters["slot_graph"], {"recorded": 1, "hit": 1})

    def test_exception_has_no_graph(self):
        for _ in range(2):
            with self.assertRaises(KeyError):
                key_error(self.tx, const(5))
        self.assertNotIn("hit", counters["slot_graph"])

    def test_flag_off(self):
        self.tx.rrjit_graphs = False
        self.assertEqual(floordiv(self.tx, const(7), const(2)).value, 3)
        self.assertEqual(floordiv.cache, {})
        self.assertEqual(counters["slot_graph"], {})

    def test_fx_node_compiles(self):
        def fn(x):
            return abs(x), x > 0

        x = torch.tensor([-1.0, 2.0])
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(x), fn(x))
        self.assertNotIn("hit", counters["slot_graph"])

    def test_clear_all(self):
        # The graphs do not depend on a compile, so reset() keeps them.
        getitem(self.tx, tup(1, 2), const(1))
        torch._dynamo.reset()
        self.assertEqual(len(getitem.cache), 1)
        cache.clear_all()
        self.assertEqual(getitem.cache, {})


if __name__ == "__main__":
    run_tests()
