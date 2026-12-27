# Owner(s): ["module: dynamo"]
import os
import subprocess
import sys
from types import SimpleNamespace

import torch._dynamo
import torch._dynamo.test_case
from torch._dynamo import config
from torch._dynamo.exc import MethodSpecializationError
from torch._dynamo.ir import builder, cache, ir
from torch._dynamo.ir.node import FX_NODE
from torch._dynamo.utils import counters
from torch._dynamo.variables.constant import ConstantVariable
from torch._dynamo.variables.lazy import LazyVariableTracker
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
    item = getitem(tx, t, tx.ir_builder.literal(const(0)))
    one = tx.ir_builder.literal(const(1))
    return ir.call(tx, int.__add__, [ir.unbox(item), ir.unbox(one)])


getitem = cache.m_cached(_getitem)
first_plus_one = cache.m_cached(_first_plus_one)


@cache.m_cached
def fresh(tx, a):
    ir.call(tx, int.__neg__, [ir.unbox(a)])
    return const(1)


strict = config.patch(method_specialization_mode="strict")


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
v2 = call(_item, tx, v0, v1)
     guard_is_not(v2, None)
     guard_type(v2, int)
v3 = unbox(v2)
v4 = const(1)
v5 = call(int.__add__, v3, v4)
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

    @strict
    def test_strict_output_not_a_node(self):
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

    @strict
    def test_strict_names_the_inner_function(self):
        @cache.m_cached
        def outer(tx, a):
            return fresh(tx, a)

        with self.assertRaisesRegex(MethodSpecializationError, r"^fresh \("):
            outer(self.tx, const(5))
        self.assertFalse(self.tx.ir_builder.enabled)

    @strict
    def test_strict_missing_nodes(self):
        @cache.m_cached
        def missing(tx, a):
            tx.ir_builder.raise_missing("a test")
            return a

        with self.assertRaisesRegex(MethodSpecializationError, "no nodes for a test"):
            missing(self.tx, const(5))

    @strict
    def test_strict_stopped_after_a_write(self):
        @cache.m_cached
        def write(tx, a):
            tx.ir_builder.wrote = True
            tx.ir_builder.raise_missing("a test")
            return a

        with self.assertRaisesRegex(MethodSpecializationError, r"\): a test\n"):
            write(self.tx, const(5))

    @strict
    def test_strict_ignores_exceptions_and_fx_nodes(self):
        @cache.m_cached
        def key_error(tx, a):
            raise KeyError("k")

        @cache.m_cached
        def adds_fx_node(tx, a):
            tx.output.graph.nodes.append(None)
            return const(1)

        @cache.m_cached
        def stops_before_fx_node(tx, a):
            tx.ir_builder.raise_missing(FX_NODE)
            return a

        self.tx.output = SimpleNamespace(graph=SimpleNamespace(nodes=[]))
        with self.assertRaises(KeyError):
            key_error(self.tx, const(5))
        adds_fx_node(self.tx, const(5))
        stops_before_fx_node(self.tx, const(5))
        self.assertEqual(counters["m_cache"], {"m_cache_bypass": 3})

    @strict
    def test_strict_stores_complete_graphs(self):
        first_plus_one(self.tx, self.t)
        self.assertEqual(counters["m_cache"], {"m_cache_miss": 2})

    @strict
    def test_strict_error_leaves_compile(self):
        def fn(x, d):
            return x + (d.keys() == {"a": 1}.keys())

        with self.assertRaisesRegex(MethodSpecializationError, "generic_richcompare"):
            torch.compile(fn, backend="eager")(torch.ones(1), {"a": 1})
        with config.patch(enable_method_specialization=False):
            torch.compile(fn, backend="eager")(torch.ones(1), {"a": 1})

    @config.patch(method_specialization_mode="report")
    def test_report(self):
        with self.assertLogs(cache.log, "WARNING") as logs:
            for _ in range(2):
                self.assertEqual(fresh(self.tx, const(5)).value, 1)
        gap = "fresh (IntConstantVariable): the output IntConstantVariable has no node"
        self.assertEqual(counters["m_cache_missing"], {gap: 2})
        self.assertEqual(len(logs.records), 2)
        self.assertIn(gap, logs.output[0])

    def test_mode_env_var(self):
        def run(mode):
            env = {**os.environ, "TORCH_DYNAMO_METHOD_SPECIALIZATION_MODE": mode}
            code = (
                "import torch._dynamo.config as c; print(c.method_specialization_mode)"
            )
            cmd = [sys.executable, "-c", code]
            return subprocess.run(cmd, env=env, capture_output=True, text=True)

        self.assertEqual(run("strict").stdout.strip(), "strict")
        self.assertIn("ValueError: TORCH_DYNAMO_METHOD", run("stric").stderr)

    def test_clear_all(self):
        getitem(self.tx, self.t, const(1))
        torch._dynamo.reset()
        self.assertEqual(getitem.cache, {})


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
