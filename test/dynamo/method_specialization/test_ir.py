# Owner(s): ["module: dynamo"]
import operator
from unittest import mock

import torch._dynamo.test_case
from torch._dynamo.ir import builder, instruction, ir, leaves
from torch._dynamo.ir.node import Node
from torch._dynamo.ir.recordgraph import RecordGraph
from torch._dynamo.testing import replay_values as replay
from torch._dynamo.variables import ConstantVariable, ListVariable, TupleVariable
from torch._dynamo.variables.base import ValueMutationNew
from torch.testing._internal.common_utils import HardwareClassification


def _raise_plain(exc_type, tx, *, args):
    raise exc_type(*args)


# A FakeTx has no output graph to make an observed exception: a call raises the
# plain exception.
plain_errors = mock.patch.object(builder, "raise_observed_exception", _raise_plain)
const = ConstantVariable.create


class FakeTx:
    """The part of a tx that record() uses."""

    def __init__(self):
        self.ir_builder = builder.IRBuilder(self)
        self.output = mock.Mock()


def record(body, *inputs):
    """The graph of body(tx, *inputs)."""
    tx, graph = FakeTx(), RecordGraph()
    builder.record(tx, list(inputs), lambda: body(tx, *inputs), graph)
    return graph


def add(tx, a, b):
    return ir.call(tx, int.__add__, ir.unbox(a), ir.unbox(b))


def half(tx, x):
    """A leaf: None for an odd x."""
    return const(x // 2) if x % 2 == 0 else None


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
            return ir.call(tx, operator.floordiv, ir.unbox(a), ir.unbox(b))

        graph = record(div, const(1), const(2))
        with self.assertRaises(ZeroDivisionError):
            record(div, const(1), const(0))
        with self.assertRaises(ZeroDivisionError):
            replay(graph, 1, 0)

    def test_leaf_that_finds_nothing(self):
        # The slot goes another way on None: the graph is only for that way.
        def slot(tx, x):
            found = ir.call(tx, half, ir.unbox(x))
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
            return ir.call(tx, outer, ir.unbox(x))

        self.assertEqual(str(record(slot, const(4))).count("call("), 1)

    def test_no_nodes_after_a_write(self):
        # The write must not run again: the recording stops, and is not stored.
        def early(tx, x):
            ir.call(tx, leaves.record_write, x)
            ir.call(tx, list.append, ir.unbox(x), x.items[0])
            return const(1)

        x = ListVariable([const(1)], mutation_type=ValueMutationNew())
        with self.assertRaises(builder.MissingNodes):
            # Before the write: it runs again.
            record(early, x)
        self.assertEqual(len(x.items), 1)

        def slot(tx, x, y):
            ir.call(tx, leaves.record_write, x)
            ir.call(tx, list.append, ir.unbox(x), y)
            tx.ir_builder.unsupported("a step")
            return const(1)

        graph = record(slot, x, const(2))
        self.assertEqual(len(x.items), 2)
        self.assertNotIsInstance(graph.nodes[-1].x, Node)

    def test_expect_builtin(self):
        class Tuple(TupleVariable):
            pass

        def slot(tx, t):
            ir.expect_builtin(tx, t)
            return ir.call(tx, len, ir.unbox(t))

        graph = record(slot, TupleVariable([const(1), const(2)]))
        self.assertEqual(replay(graph, (7, 8, 9)), 3)
        # Not a builtin type: its slots can run user code.
        with self.assertRaises(builder.MissingNodes):
            record(slot, Tuple([const(1)]))


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
