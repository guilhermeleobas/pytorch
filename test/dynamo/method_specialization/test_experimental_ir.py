# Owner(s): ["module: dynamo"]
"""The loops of ir.experimental: one recorded graph for each length."""

import math
import operator
import random
from unittest import mock

import torch
import torch._dynamo.test_case
from torch._dynamo.ir import builder, cache, ir, leaves
from torch._dynamo.ir.recordgraph import RecordGraph
from torch._dynamo.utils import counters
from torch._dynamo.variables import ConstantVariable, TupleVariable
from torch.testing._internal.common_utils import HardwareClassification


const = ConstantVariable.create


class FakeTx:
    def __init__(self, cache_enabled=True):
        self.ir_builder = builder.IRBuilder()
        self.ir_builder.cache_enabled = cache_enabled
        self.output = mock.Mock()
        self.output.graph.nodes = []


def tup(values):
    return TupleVariable([const(v) for v in values])


calls = []


def same(a, b):
    calls.append((a, b))
    return a == b


@cache.m_cached
def index_step(tx, i, x, item):
    equal = ir.call_native(tx, same, [x, item])
    if ir.is_true(tx, equal):
        return ir.experimental.stop(tx, i)
    return ir.call_native(tx, operator.add, [i, 1])


@cache.m_cached
def contains_step(tx, found, x, item):
    equal = ir.call_native(tx, same, [x, item])
    return ir.experimental.stop(tx, equal, when=equal)


def contains(tx, items, item):
    return ir.experimental.scan(tx, contains_step, ir.const(tx, False), items, item)


def index(tx, items, item):
    """The index of item, or the number of items."""
    return ir.experimental.scan(tx, index_step, ir.const(tx, 0), items, item)


@cache.m_cached
def add(tx, carry, x):
    return ir.call_native(tx, operator.add, [carry, x])


def total(tx, items):
    return ir.experimental.scan(tx, add, ir.const(tx, 0), items)


@cache.m_cached
def total_step(tx, carry, x):
    return ir.call_native(tx, operator.add, [carry, total(tx, x)])


def nested_total(tx, items):
    return ir.experimental.scan(tx, total_step, ir.const(tx, 0), items)


@cache.m_cached
def is_equal(tx, x, item):
    return ir.call_native(tx, same, [x, item])


def find(tx, items, item):
    return ir.experimental.find(tx, is_equal, items, item)


def accumulated(tx, items):
    return ir.experimental.accumulate(tx, add, ir.const(tx, 0), items)


@cache.m_cached
def times(tx, x, n):
    return ir.call_native(tx, operator.mul, [x, n])


def mapped(tx, items, n):
    return ir.experimental.map(tx, times, items, n)


@cache.m_cached
def gcd_step(tx, carry):
    a, b = (ir.call_native(tx, tuple.__getitem__, [carry, i]) for i in (0, 1))
    r = ir.call_native(tx, operator.mod, [a, b])
    out = ir.call(tx, leaves.tuple_from_items, [b, r])
    return ir.experimental.stop(tx, out, when=ir.eq(tx, r, 0))


def gcd(tx, pair):
    return ir.experimental.while_loop(tx, gcd_step, pair)


# A recording reads the flag to use the graphs of a body.
@torch._dynamo.config.patch(enable_method_specialization=True)
class ScanTests(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def setUp(self):
        super().setUp()
        cache.clear_all()
        calls.clear()
        counters.clear()

    def record(self, body, *inputs):
        graph = RecordGraph()
        tx = FakeTx()
        out = builder.record(tx, list(inputs), lambda: body(tx, *inputs), graph)
        return graph, out

    def test_format(self):
        graph, out = self.record(index, tup((1, 2)), const(2))
        self.assertEqual(out.as_python_constant(), 1)
        self.assertExpectedInline(
            str(graph),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
v2 = const(0)
v3 = box(v2)
v4 = unbox(v0)
v5 = scan(index_step, v1, init=v3, xs=v4) {
  (IntConstantVariable, IntConstantVariable, IntConstantVariable):
    v0 = input(stack[0])
    v1 = input(stack[1])
    v2 = input(stack[2])
    v3 = unbox(v1)
    v4 = unbox(v2)
    v5 = call(same, v3, v4)
         guard_false(v5)
    v6 = unbox(v0)
    v7 = const(1)
    v8 = call(add, v6, v7)
         output(v8)
  (IntConstantVariable, IntConstantVariable, IntConstantVariable):
    v0 = input(stack[0])
    v1 = input(stack[1])
    v2 = input(stack[2])
    v3 = unbox(v1)
    v4 = unbox(v2)
    v5 = call(same, v3, v4)
         guard_true(v5)
    v6 = const(True)
    v7 = call(_Stop, v0, v6)
         output(v7)
}
     output(v5)""",
        )

    def test_any_length(self):
        # The graph of two items replays on none and on a hundred.
        graph, _ = self.record(index, tup((1, 2)), const(2))
        program = graph.compile()
        recorded = counters["m_cache"]["m_cache_miss"]
        for n in (0, 1, 3, 100):
            for item in (n - 1, -5):
                out = program(FakeTx(), tup(range(n)), const(item))
                want = item if item in range(n) else n
                self.assertEqual(out.as_python_constant(), want)
        self.assertEqual(counters["m_cache"]["m_cache_miss"], recorded)

    def test_format_cases(self):
        items = tup((1, 2))
        cases = (
            (find, (items, const(2)), "find(is_equal, v1, xs=v2) {"),
            (accumulated, (items,), "accumulate(add, init=v2, xs=v3) {"),
            (mapped, (items, const(2)), "map(times, v1, xs=v2) {"),
            (gcd, (items,), "while_loop(gcd_step, init=v0) {"),
        )
        for body, inputs, want in cases:
            graph, _ = self.record(body, *inputs)
            self.assertIn(want, str(graph))

    def test_random_cases(self):
        rng = random.Random(0)
        tx = FakeTx()
        find_, sum_, map_, gcd_ = map(cache.m_cached, (find, accumulated, mapped, gcd))
        for _ in range(500):
            values = [rng.choice((0, 1, 2.5, True)) for _ in range(rng.randrange(7))]
            item = rng.choice((0, 1, 2.5, 7))
            want = values.index(item) if item in values else -1
            calls.clear()
            out = find_(tx, tup(values), const(item))
            self.assertEqual(out.as_python_constant(), want)
            # The items after the match are not compared.
            n = len(values) if want < 0 else want + 1
            self.assertEqual(calls, [(v, item) for v in values[:n]])
            self.assertEqual(sum_(tx, tup(values)).as_python_constant(), sum(values))
            out = map_(tx, tup(values), const(3))
            self.assertEqual(out.as_python_constant(), tuple(v * 3 for v in values))
            pair = rng.randrange(1, 99), rng.randrange(1, 99)
            out = gcd_(tx, tup(pair)).as_python_constant()
            self.assertEqual(out, (math.gcd(*pair), 0))
        self.assertGreater(counters["m_cache"]["m_cache_hit"], 6000)

    def test_calls(self):
        items, item = tup((1, 7, 3)), const(7)
        for body, cache_enabled in (
            (index, False),
            (contains, False),
            (contains, True),
        ):
            calls.clear()
            body(FakeTx(cache_enabled), items, item)
            self.assertEqual(calls, [(1, 7), (7, 7)])

    def test_random(self):
        rng = random.Random(0)
        tx = FakeTx()
        nan = float("nan")
        pool = [0, 1, 2, 3, True, False, None, "a", "b", 1.0, 2.5, nan]
        bodies = (index, contains, total, nested_total)
        index_, contains_, total_, nested_ = map(cache.m_cached, bodies)
        for _ in range(2000):
            values = [rng.choice(pool) for _ in range(rng.randrange(7))]
            item = rng.choice(pool)
            found = [i for i, v in enumerate(values) if v == item]
            out = index_(tx, tup(values), const(item))
            want = found[0] if found else len(values)
            self.assertEqual(out.as_python_constant(), want)
            out = contains_(tx, tup(values), const(item))
            self.assertEqual(out.as_python_constant(), bool(found))
            numbers = [v for v in values if type(v) in (int, bool, float)]
            out = total_(tx, tup(numbers))
            self.assertEqual(out.as_python_constant(), sum(numbers))
            rows = TupleVariable([tup(numbers), tup(()), tup(numbers)])
            out = nested_(tx, rows)
            self.assertEqual(out.as_python_constant(), sum(numbers) * 2)
        self.assertGreater(counters["m_cache"]["m_cache_hit"], 6000)

    def test_tuple_contains(self):
        log = []

        class Equal:
            def __init__(self, k):
                self.k = k

            def __eq__(self, other):
                return self.k == 2

        class Logged(Equal):
            def __eq__(self, other):
                log.append(self.k)
                return self.k == 2

        class Plain:
            pass

        def f(x, items, item):
            return x + 1, item in items, item in items[:3], item in items[5:]

        x, nan, plain = torch.ones(2), float("nan"), Plain()
        # An __eq__ that writes to an outer list has no nodes yet.
        for cls, enabled in ((Equal, False), (Equal, True), (Logged, False)):
            items = (1, None, nan, Plain(), plain, cls(0), cls(2), cls(1))
            with torch._dynamo.config.patch(enable_method_specialization=enabled):
                for item in (1, nan, float("nan"), "b", plain, Plain(), 3):
                    # A guard on a NaN is true for each NaN object.
                    torch._dynamo.reset()
                    opt_f = torch.compile(f, backend="eager", fullgraph=True)
                    log.clear()
                    want, want_log = f(x, items, item), list(log)
                    log.clear()
                    self.assertEqual(opt_f(x, items, item), want)
                    self.assertEqual(log, want_log)

    def test_tuple_index_and_count(self):
        class Equal:
            def __init__(self, k):
                self.k = k

            def __eq__(self, other):
                return self.k == 2

        class Plain:
            pass

        def f(x, items, item):
            try:
                index = items.index(item)
            except ValueError as e:
                index = str(e)
            return x + 1, index, items.count(item), items[:3].count(item)

        x, nan, plain = torch.ones(2), float("nan"), Plain()
        items = (1, None, nan, Plain(), plain, True, Equal(0), Equal(2), Equal(1))
        for enabled in (False, True):
            with torch._dynamo.config.patch(enable_method_specialization=enabled):
                for xs in (items, items[:6], items[:3], ()):
                    for item in (1, nan, float("nan"), "b", plain, Plain(), 3):
                        torch._dynamo.reset()
                        opt_f = torch.compile(f, backend="eager", fullgraph=True)
                        self.assertEqual(opt_f(x, xs, item), f(x, xs, item))

    def test_tuple_index_and_count_symbolic(self):
        def f(x):
            sizes = (x.shape[0], 5, x.shape[1])
            return x + 1, sizes.index(3), sizes.count(3), sizes.count(x.shape[0])

        opt_f = torch.compile(f, backend="eager", fullgraph=True, dynamic=True)
        for shape in ((2, 3), (3, 3), (4, 3)):
            x = torch.ones(shape)
            self.assertEqual(opt_f(x), f(x))

    def test_replay_lazy_alias(self):
        # item is the real VT of the last item, which the tuple holds as a lazy VT.
        class Plain:
            pass

        def f(x, items, item):
            for _ in range(20):
                found = item in items
            return x + 1, found

        items = (Plain(), Plain())
        opt_f = torch.compile(f, backend="eager", fullgraph=True)
        self.assertTrue(opt_f(torch.ones(2), items, items[1])[1])
        self.assertLess(counters["m_cache"]["m_cache_replay_error"], 5)


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
