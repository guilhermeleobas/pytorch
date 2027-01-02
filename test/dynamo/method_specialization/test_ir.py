# Owner(s): ["module: dynamo"]
import operator
from unittest import mock

import torch._dynamo.test_case
from torch._dynamo.ir import builder, instruction, ir
from torch._dynamo.ir.node import MissingNodes
from torch._dynamo.ir.recordgraph import RecordGraph
from torch._dynamo.source import AttrSource, LocalSource, TypeSource
from torch._dynamo.testing import replay_values as replay
from torch._dynamo.variables import ConstantVariable, LazyVariableTracker
from torch.testing._internal.common_utils import HardwareClassification


def _raise_plain(exc_type, tx, *, args):
    raise exc_type(*args)


# A FakeTx has no output graph to make an observed exception: a call raises the
# plain exception.
plain_errors = mock.patch.object(ir, "raise_observed_exception", _raise_plain)
const = ConstantVariable.create


class FakeTx:
    """The part of a tx that record() uses."""

    def __init__(self):
        self.ir_builder = builder.IRBuilder()
        self.output = mock.Mock()


def record(body, *inputs):
    """The graph of body(tx, *inputs)."""
    tx, graph = FakeTx(), RecordGraph()
    builder.record(tx, list(inputs), lambda: body(tx, *inputs), graph)
    return graph


def add(tx, a, b):
    return ir.call(tx, int.__add__, [ir.unbox(a), ir.unbox(b)])


def half(tx, x):
    """A leaf: None for an odd x."""
    return const(x // 2) if x % 2 == 0 else None


def sourced(name):
    return const(1, source=LocalSource(name))


def source_name(source):
    """A leaf: the name of source, as a VT."""
    return const(source.name if source is not None else "no source")


class IRTests(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_instructions(self):
        # A new slot or type adds a function to call, not an instruction.
        nodes = {
            name
            for name, cls in vars(instruction).items()
            if isinstance(cls, type)
            and issubclass(cls, instruction.Node)
            and cls.__module__ == instruction.__name__
        }
        guards = {
            "Guard",
            "GuardTrue",
            "GuardFalse",
            "GuardEq",
            "GuardIs",
            "GuardIsNot",
            "GuardType",
        }
        others = {"Input", "Const", "Unbox", "Box", "Call", "Output", "Raise"}
        self.assertEqual(nodes, guards | others)

    def test_call(self):
        self.assertEqual(add(FakeTx(), const(3), const(4)).value, 7)

    def test_replay(self):
        # The graph of 3 + 4 gives 5 + 6 on the inputs 5 and 6.
        graph = record(add, const(3), const(4))
        self.assertExpectedInline(
            str(graph),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
v2 = unbox(v0)
v3 = unbox(v1)
v4 = call(int.__add__, v2, v3)
     output(v4)""",
        )
        self.assertEqual(replay(graph, 5, 6), 11)

    @plain_errors
    def test_raising_call(self):
        def div(tx, a, b):
            return ir.call(tx, operator.floordiv, [ir.unbox(a), ir.unbox(b)])

        graph = record(div, const(1), const(2))
        with self.assertRaises(ZeroDivisionError):
            record(div, const(1), const(0))
        with self.assertRaises(ZeroDivisionError):
            replay(graph, 1, 0)

    def test_leaf_that_finds_nothing(self):
        # The slot goes another way on None: the graph is only for that way.
        def slot(tx, x):
            found = ir.call(tx, half, [tx, ir.unbox(x)], box=False)
            return add(tx, x, x) if found is None else found

        found, nothing = record(slot, const(4)), record(slot, const(5))
        self.assertIn("guard_is_not(v2, None)", str(found))
        self.assertIn("guard_is(v2, None)", str(nothing))
        self.assertEqual(replay(found, 10), 5)
        self.assertEqual(replay(nothing, 7), 14)
        for graph, x in ((found, 7), (nothing, 10)):
            with self.assertRaises(instruction.GuardFailure):
                replay(graph, x)

    def test_leaf_records_no_nodes(self):
        def outer(tx, x):
            return add(tx, const(x), const(1))

        def slot(tx, x):
            return ir.call(tx, outer, [tx, ir.unbox(x)])

        self.assertEqual(str(record(slot, const(4))).count("call("), 1)

    def test_source(self):
        # Each replay makes the source of its own input.
        def slot(tx, x):
            source = ir.source_of(tx, x)
            if source is not None:
                source = ir.make_source(tx, TypeSource, source)
                source = ir.make_source(tx, AttrSource, source, "k")
            return ir.call(tx, source_name, [source])

        def run(graph, x):
            return graph.compile()(FakeTx(), x).value

        graph, no_source = record(slot, sourced("a")), record(slot, const(1))
        self.assertExpectedInline(
            str(graph),
            """\
v0 = input(L['a'])
v1 = call(source_of, v0)
     guard_is_not(v1, None)
v2 = call(make_source, TypeSource, v1)
     guard_is_not(v2, None)
v3 = const('k')
v4 = call(make_source, AttrSource, v2, v3)
     guard_is_not(v4, None)
v5 = call(source_name, v4)
     output(v5)""",
        )
        self.assertEqual(run(graph, sourced("a")), "type(L['a']).k")
        self.assertEqual(run(graph, sourced("b")), "type(L['b']).k")
        self.assertEqual(run(no_source, const(2)), "no source")
        for g, x in ((graph, const(1)), (no_source, sourced("a"))):
            with self.assertRaises(instruction.GuardFailure):
                run(g, x)

    def test_source_of_lazy(self):
        # The source of a lazy VT does not realize it.
        source = LocalSource("a")
        x = LazyVariableTracker.create([1], source)
        self.assertIs(ir.source_of(FakeTx(), x), source)
        self.assertFalse(x.is_realized())

    def test_source_without_node(self):
        # A graph with the source of a would give it to every other input.
        for wrap in (lambda s: s, lambda s: [s], lambda s: {"source": s}):

            def slot(tx, x):
                return ir.call(tx, repr, [wrap(AttrSource(x.source, "k"))])

            with self.assertRaisesRegex(MissingNodes, "Source"):
                record(slot, sourced("a"))
            self.assertIn("k", slot(FakeTx(), sourced("a")).value)


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
