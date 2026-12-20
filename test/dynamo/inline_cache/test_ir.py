# Owner(s): ["module: dynamo"]
from unittest import mock

import torch._dynamo.test_case
from torch._dynamo.ir import builder, ir
from torch._dynamo.ir.recordgraph import RecordGraph
from torch._dynamo.testing import replay_values as replay
from torch._dynamo.variables.constant import ConstantVariable
from torch.testing._internal.common_utils import HardwareClassification


def _raise_plain(exc_type, tx, *, args):
    raise exc_type(*args)


# A FakeTx has no output graph to make an observed exception: an op raises the
# plain exception.
plain_errors = mock.patch.object(builder, "raise_observed_exception", _raise_plain)


class FakeTx:
    """The part of a tx that record() uses."""

    def __init__(self):
        self.ir_builder = builder.IRBuilder(self)


def run(fn, *args):
    """fn's result, or the type and message of the exception it raises."""
    try:
        return ("ok", fn(*args))
    except Exception as e:
        return ("err", type(e), str(e))


class IRTests(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_record_rows(self):
        tx = FakeTx()

        def body():
            b, const = tx.ir_builder, ConstantVariable.create
            t = b.call(ir.tuple_new, [const(1), const(2)], {})
            if ir.type_of(b, t) is tuple:
                n = b.call(ir.tuple_len, [t], {})
                b.call(ir.tuple_get, [t, const(n.value - 1)], {})

        graph = RecordGraph()
        builder.record(tx, [], body, graph)
        self.assertExpectedInline(
            str(graph),
            """\
v0 = const(1)
v1 = const(2)
v2 = tuple_new(v0, v1)
     guard_type(v2, tuple)
v3 = tuple_len(v2)
v4 = const(1)
v5 = tuple_get(v2, v4)""",
        )

    @plain_errors
    def test_raising_op_row(self):
        tx = FakeTx()
        graph = RecordGraph()
        with self.assertRaises(IndexError):
            builder.record(
                tx,
                [],
                lambda: tx.ir_builder.call(
                    ir.tuple_get, [(), ConstantVariable.create(0)], {}
                ),
                graph,
            )
        self.assertExpectedInline(
            str(graph),
            """\
v0 = const(0)
     tuple_get((), v0)
     raise IndexError()""",
        )
        with self.assertRaises(IndexError):
            graph.replay()

    def test_replay(self):
        # The graph of 3 + 4 gives 5 + 6 on the inputs 5 and 6.
        tx = FakeTx()
        a, b = ConstantVariable.create(3), ConstantVariable.create(4)
        graph = RecordGraph()
        builder.record(
            tx, [a, b], lambda: tx.ir_builder.call(ir.int_add, [a, b], {}), graph
        )
        self.assertExpectedInline(
            str(graph),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
v2 = unbox(v0)
v3 = unbox(v1)
v4 = int_add(v2, v3)
     output(v4)""",
        )
        self.assertEqual(replay(graph, 5, 6), 11)

    def test_ops_run_outside_recording(self):
        self.assertEqual(ir.int_add.fn(3, 4), 7)
        self.assertEqual(ir.int_add.name, "int_add")

    def test_int_unary_ops(self):
        self.assertIs(ir.int_bool.fn(3), True)
        self.assertEqual(ir.int_int.fn(True), 1)
        self.assertEqual(ir.int_index.fn(3), 3)

    def test_float_unary_ops(self):
        self.assertIs(ir.float_bool.fn(2.5), True)
        self.assertEqual(ir.float_float.fn(2.5), 2.5)


class IROpsTests(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_pynumber_as_ssize_t(self):
        self.assertEqual(ir.pynumber_as_ssize_t.fn(True, IndexError), 1)
        msg = "cannot fit 'int' into an index-sized integer"
        self.assertEqual(run(ir.pynumber_as_ssize_t.fn, 2**70, IndexError), ("err", IndexError, msg))
        self.assertEqual(run(ir.pynumber_as_ssize_t.fn, 2**70, OverflowError), ("err", OverflowError, msg))

if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
