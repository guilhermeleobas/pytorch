# Owner(s): ["module: dynamo"]
import torch._dynamo
import torch._dynamo.test_case
from torch._dynamo import config
from torch._dynamo.ir import builder, cache, ir
from torch._dynamo.utils import counters
from torch._dynamo.variables.constant import ConstantVariable
from torch._dynamo.variables.lazy import LazyVariableTracker
from torch.testing._internal.common_utils import HardwareClassification


const = ConstantVariable.create


class FakeTx:
    """The part of a tx that record() uses."""

    def __init__(self):
        self.ir_builder = builder.IRBuilder(self)


def _item(tx, t, i):
    return t.items[i]


def _getitem(tx, t, i):
    return ir.call(tx, _item, t, ir.unbox(i))


def _first_plus_one(tx, t):
    item = getitem(tx, t, tx.ir_builder.literal(const(0)))
    one = tx.ir_builder.literal(const(1))
    return ir.call(tx, int.__add__, ir.unbox(item), ir.unbox(one))


getitem = cache.m_cached(_getitem)
first_plus_one = cache.m_cached(_first_plus_one)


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

    def test_output_not_a_node_is_bypassed(self):
        @cache.m_cached
        def fresh(tx, a):
            return const(1)

        fresh(self.tx, const(5))
        fresh(self.tx, const(5))
        self.assertEqual(fresh.cache, {})
        self.assertEqual(counters["m_cache"], {"m_cache_bypass": 2})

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
v2 = call(_item, v0, v1)
     guard_is_not(v2, None)
v3 = call(python_type, v2)
     guard_is(v3, int)
v4 = unbox(v2)
v5 = const(1)
v6 = call(int.__add__, v4, v5)
     output(v6)""",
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

    def test_clear_all(self):
        getitem(self.tx, self.t, const(1))
        torch._dynamo.reset()
        self.assertEqual(getitem.cache, {})


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
