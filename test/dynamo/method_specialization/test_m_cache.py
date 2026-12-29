# Owner(s): ["module: dynamo"]
import operator
from types import FunctionType, SimpleNamespace
from unittest.mock import patch

import torch._dynamo
import torch._dynamo.test_case
from torch._dynamo import config
from torch._dynamo.exc import MethodSpecializationError
from torch._dynamo.ir import builder, cache, ir
from torch._dynamo.utils import counters
from torch._dynamo.variables.constant import ConstantVariable
from torch._dynamo.variables.lazy import LazyVariableTracker
from torch._dynamo.variables.lists import ListVariable
from torch.testing._internal.common_utils import HardwareClassification


const = ConstantVariable.create


class FakeTx:
    """The part of a tx that record() uses."""

    def __init__(self):
        self.ir_builder = builder.IRBuilder()


def _item(tx, t, i):
    return t.items[i]


def _getitem(tx, t, i):
    return ir.call(tx, _item, [tx, t, ir.unbox(i)])


def _first_plus_one(tx, t):
    item = getitem(tx, t, tx.ir_builder.register_const(const(0)))
    one = tx.ir_builder.register_const(const(1))
    return ir.call(tx, int.__add__, [ir.unbox(item), ir.unbox(one)])


getitem = cache.m_cached(_getitem)
first_plus_one = cache.m_cached(_first_plus_one)


@cache.m_cached
def fresh(tx, a):
    ir.call(tx, int.__neg__, [ir.unbox(a)])
    return const(1)


@config.patch(enable_method_specialization=True)
class IRCacheTests(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def setUp(self):
        super().setUp()
        cache.clear_all()
        self.tx = FakeTx()
        self.t = const((10, 20, 30))

    def test_hit_does_not_call_fn(self):
        self.assertIs(getitem(self.tx, self.t, const(1)), self.t.items[1])
        for i in (-1, 0, 2):
            self.assertIs(getitem(self.tx, self.t, const(i)), self.t.items[i])
        t5 = const((1, 2, 3, 4, 5))
        self.assertIs(getitem(self.tx, t5, const(-1)), t5.items[-1])
        self.assertEqual(counters["m_cache"], {"m_cache_miss": 1, "m_cache_hit": 4})

    def test_raise_runs_fn(self):
        getitem(self.tx, self.t, const(1))
        with self.assertRaisesRegex(IndexError, "tuple index out of range"):
            getitem(self.tx, self.t, const(7))
        self.assertEqual(
            counters["m_cache"], {"m_cache_miss": 1, "m_cache_replay_error": 1}
        )

    def test_nested_splice(self):
        for warm in (False, True):
            cache.clear_all()
            counters.clear()
            if warm:
                getitem(self.tx, self.t, const(2))
            out = first_plus_one(self.tx, self.t)
            self.assertEqual(out.value, 11)
            hits = {"m_cache_hit": 1} if warm else {}
            self.assertEqual(counters["m_cache"], {"m_cache_miss": 2, **hits})
            ((graph,),) = first_plus_one.cache.values()
            self.assertExpectedInline(
                str(graph),
                """\
v0 = input(stack[0])
v1 = const(0)
v2 = call(_item, tx, v0, v1)
     guard_is_not(v2, None)
v3 = const(1)
     guard_type(v2, int)
v4 = unbox(v2)
v5 = call(int.__add__, v4, v3)
     output(v5)""",
            )

    def test_result_goes_to_next_graph_unrealized(self):
        first_plus_one(self.tx, self.t)
        getitem(self.tx, self.t, const(1))
        t = const((1, 20, 30))
        i = first_plus_one(self.tx, t)
        self.assertIs(type(i), LazyVariableTracker)
        self.assertIs(getitem(self.tx, t, i), t.items[2])
        self.assertEqual(counters["lazy_result"], {"created": 1})
        self.assertIsInstance(i, ConstantVariable)
        self.assertIs(i.realize(), i.realize())
        self.assertEqual(i.as_python_constant(), 2)
        self.assertEqual(counters["lazy_result"], {"created": 1, "realized": 1})
        self.assertIs(getitem(self.tx, t, i), t.items[2])
        self.assertEqual(counters["m_cache"]["m_cache_miss"], 2)

    def test_record_on_unrealized_result(self):
        first_plus_one(self.tx, self.t)
        i = first_plus_one(self.tx, const((1, 20, 30)))
        getitem.cache.clear()
        self.assertIs(getitem(self.tx, self.t, i), self.t.items[2])
        self.assertIs(getitem(self.tx, self.t, const(1)), self.t.items[1])
        self.assertEqual(counters["m_cache"], {"m_cache_miss": 3, "m_cache_hit": 2})

    def test_gap_output_not_a_node(self):
        for _ in range(cache._BYPASS_LIMIT + 1):
            with self.assertRaises(MethodSpecializationError) as cm:
                fresh(self.tx, const(5))
            self.assertExpectedInline(
                str(cm.exception),
                """\
fresh (IntConstantVariable): the output IntConstantVariable has no node
v0 = input(stack[0])
v1 = unbox(v0)
v2 = call(int.__neg__, v1)
     output(IntConstantVariable)""",
            )

    def test_gap_names_the_inner_function(self):
        @cache.m_cached
        def outer(tx, a):
            return fresh(tx, a)

        with self.assertRaisesRegex(MethodSpecializationError, r"^fresh \("):
            outer(self.tx, const(5))
        self.assertFalse(self.tx.ir_builder.enabled)

    def test_gap_missing_nodes(self):
        @cache.m_cached
        def missing(tx, a):
            tx.ir_builder.raise_missing("a test")
            return a

        with self.assertRaisesRegex(MethodSpecializationError, "no nodes for a test"):
            missing(self.tx, const(5))

    def test_exceptions_and_fx_nodes_are_bypassed(self):
        @cache.m_cached
        def key_error(tx, a):
            raise KeyError("k")

        @cache.m_cached
        def adds_fx_node(tx, a):
            tx.output.graph.nodes.append(None)
            return const(1)

        self.tx.output = SimpleNamespace(graph=SimpleNamespace(nodes=[]))
        with self.assertRaises(KeyError):
            key_error(self.tx, const(5))
        adds_fx_node(self.tx, const(5))
        self.assertEqual(counters["m_cache"], {"m_cache_bypass": 2})

    def test_fx_node_stops_the_recording(self):
        ran = []

        @cache.m_cached
        def inner(tx, a):
            ran.append("inner")
            tx.ir_builder.stop()
            tx.ir_builder.raise_missing("a test")
            return const(1)

        @cache.m_cached
        def outer(tx, a):
            ran.append("outer")
            out = inner(tx, a)
            tx.ir_builder.raise_missing("a test")
            return out

        self.assertEqual(outer(self.tx, const(5)).value, 1)
        self.assertEqual(ran, ["outer", "inner"])
        self.assertEqual(counters["m_cache"], {"m_cache_bypass": 2})

    def test_fx_node_compiles(self):
        def fn(x):
            return abs(x), x > 0

        x = torch.tensor([-1.0, 2.0])
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(x), fn(x))
        self.assertEqual(counters["m_cache"], {"m_cache_bypass": 2})

    def test_none_is_bypassed(self):
        @cache.m_cached
        def nothing(tx, a):
            ir.call(tx, int.__neg__, [ir.unbox(a)])

        self.assertIsNone(nothing(self.tx, const(5)))
        self.assertEqual(counters["m_cache"], {"m_cache_bypass": 1})

    def test_complete_graphs_are_stored(self):
        first_plus_one(self.tx, self.t)
        self.assertEqual(counters["m_cache"], {"m_cache_miss": 2})

    # A slot with no ir.call.
    @patch.object(ListVariable, "tp_richcompare_impl", lambda *args: const(True))
    def test_gap_leaves_compile(self):
        def fn(x, y):
            return x + (y == [1])

        with self.assertRaisesRegex(MethodSpecializationError, "generic_richcompare"):
            torch.compile(fn, backend="eager")(torch.ones(1), [1])
        with config.patch(enable_method_specialization=False):
            torch.compile(fn, backend="eager")(torch.ones(1), [1])

    def test_dict_and_list_compare(self):
        # One IR cache for all of the pairs: the graph of one pair must not be
        # used for a pair that takes another path.
        nan = float("nan")
        d, l = {1: 2}, [5]
        pairs = [
            # The same object on both sides, then two objects.
            ({1: d}, {1: d}),
            ({1: d}, {1: {1: 9}}),
            ([l], [l]),
            ([l], [[6]]),
            ({1: 2}, {}),
            ({}, {}),
            ({1: 2}, {1: 2}),
            ({1: 2}, {1: 3}),
            ({1: 2}, {3: 2}),
            ({1: 2, 3: 4}, {3: 4, 1: 2}),
            ({1: nan}, {1: nan}),
            ({1: nan}, {1: float("nan")}),
            ({1: {2: 3}}, {1: {2: 4}}),
        ]

        def fn(x, a, b):
            keys = isinstance(a, dict) and (a.keys() == b.keys(), a.keys() != b.keys())
            return x + 1, a == b, a != b, keys

        for i, (a, b) in enumerate(pairs):
            # A new name: an int that changes between calls becomes symbolic.
            code = fn.__code__.replace(co_name=f"fn_{i}")
            f = FunctionType(code, globals())
            opt_f = torch.compile(f, backend="eager", fullgraph=True)
            x = torch.ones(1)
            self.assertEqual(opt_f(x, a, b), f(x, a, b))

    def test_compare(self):
        for op in ("lt", "gt", "eq"):
            fn = getattr(ir, op)
            compare = cache.m_cached(lambda tx, a, b, fn=fn: fn(tx, a, b))
            is_op_zero = cache.m_cached(lambda tx, a, fn=fn: fn(tx, a, 0))
            for a in (-1, 0, 1):
                expected = getattr(operator, op)(a, 0)
                self.assertIs(compare(self.tx, const(a), const(0)).value, expected)
                self.assertIs(is_op_zero(self.tx, const(a)).value, expected)
        self.assertEqual(counters["m_cache"], {"m_cache_miss": 6, "m_cache_hit": 12})

    def test_is_false(self):
        @cache.m_cached
        def sign(tx, a):
            return ir.const(tx, "neg" if ir.is_false(tx, ir.gt(tx, a, 0)) else "pos")

        for a, expected in ((1, "pos"), (2, "pos"), (-1, "neg"), (-2, "neg")):
            self.assertEqual(sign(self.tx, const(a)).value, expected)

    def test_call_native(self):
        @cache.m_cached
        def fn(tx, a, b):
            total = ir.call_native(tx, int.__add__, [a, b])
            text = ir.call_native(tx, str, [total])
            return ir.call_native(tx, int, [text], {"base": ir.const(tx, 16)})

        for a, b in ((1, 2), (5, 5), (-3, 20)):
            self.assertEqual(fn(self.tx, const(a), const(b)).value, int(str(a + b), 16))
        self.assertEqual(counters["m_cache"], {"m_cache_miss": 1, "m_cache_hit": 2})

    def test_opaque(self):
        @ir.opaque
        def total(tx, t):
            out = const(0)
            for item in t.items:
                out = ir.call(tx, int.__add__, [ir.unbox(out), ir.unbox(item)])
            return out

        @ir.opaque
        def slot_total(self, tx):
            return total(tx, self)

        for fn in (lambda tx, t: total(tx, t), lambda tx, t: slot_total(t, tx)):
            cached = cache.m_cached(fn)
            for t in ((1,), (1, 2, 3), ()):
                self.assertEqual(cached(self.tx, const(t)).value, sum(t))
        self.assertEqual(counters["m_cache"], {"m_cache_miss": 2, "m_cache_hit": 4})

    def test_clear_all(self):
        getitem(self.tx, self.t, const(1))
        torch._dynamo.reset()
        self.assertEqual(getitem.cache, {})


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
