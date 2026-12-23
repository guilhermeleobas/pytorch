# Owner(s): ["module: dynamo"]
"""The Dynamo IR each object_protocol function records on U* VTs.

Each test calls one protocol function on U* VTs and checks the instructions it
records: the guards on the types and values it decided on, and the ops.
"""

import collections
import operator

import torch._dynamo.test_case
from torch._dynamo import variables
from torch._dynamo.testing import replay_values as replay, trace_protocol_ir as trace
from torch._dynamo.utils import counters
from torch._dynamo.variables import ConstantVariable, object_protocol as op
from torch.testing._internal.common_utils import HardwareClassification


class IntIRTests(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_int_add(self):
        rg = trace(op.binary_op, 3, 4, extra=("nb_add", "+"))
        self.assertExpectedInline(
            str(rg),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
v2 = unbox(v0)
v3 = unbox(v1)
v4 = int_add(v2, v3)
     output(v4)""",
        )
        self.assertEqual(replay(rg, 3, 4), 7)

    def test_int_add_float(self):
        # int's nb_add gives NotImplemented for a float (CHECK_BINOP): a guard on the
        # types, not an int_add. Then float's nb_add runs.
        rg = trace(op.binary_op, 3, 4.0, extra=("nb_add", "+"))
        self.assertExpectedInline(
            str(rg),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
v2 = unbox(v0)
v3 = unbox(v1)
v4 = float_add(v2, v3)
     output(v4)""",
        )
        self.assertEqual(replay(rg, 3, 4.0), 7.0)

    def test_int_add_str(self):
        rg = trace(op.binary_op, 3, "a", extra=("nb_add", "+"))
        self.assertExpectedInline(
            str(rg),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
     raise ObservedTypeError()""",
        )
        with self.assertRaises(TypeError):
            replay(rg, 3, "a")

    def test_int_floordiv_zero(self):
        rg = trace(op.binary_op, 3, 0, extra=("nb_floor_divide", "//"))
        self.assertExpectedInline(
            str(rg),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
v2 = unbox(v0)
v3 = unbox(v1)
     int_floordiv(v2, v3)
     raise ObservedZeroDivisionError()""",
        )
        with self.assertRaises(ZeroDivisionError):
            replay(rg, 3, 0)

    def test_int_negative(self):
        rg = trace(op.pynumber_negative, 3)
        self.assertExpectedInline(
            str(rg),
            """\
v0 = input(stack[0])
v1 = unbox(v0)
v2 = int_neg(v1)
     output(v2)""",
        )
        self.assertEqual(replay(rg, 3), -3)

    def test_int_lt(self):
        rg = trace(op.generic_richcompare, 1, 2, extra=("__lt__",))
        self.assertExpectedInline(
            str(rg),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
v2 = unbox(v0)
v3 = unbox(v1)
v4 = int_lt(v2, v3)
     output(v4)""",
        )
        self.assertEqual(replay(rg, 1, 2), True)

    def test_int_sub(self):
        rg = trace(op.binary_op, 7, 2, extra=("nb_subtract", "-"))
        self.assertExpectedInline(
            str(rg),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
v2 = unbox(v0)
v3 = unbox(v1)
v4 = int_sub(v2, v3)
     output(v4)""",
        )
        self.assertEqual(replay(rg, 7, 2), 5)

    def test_int_mul(self):
        rg = trace(op.binary_op, 7, 2, extra=("nb_multiply", "*"))
        self.assertExpectedInline(
            str(rg),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
v2 = unbox(v0)
v3 = unbox(v1)
v4 = int_mul(v2, v3)
     output(v4)""",
        )
        self.assertEqual(replay(rg, 7, 2), 14)

    def test_int_floordiv(self):
        rg = trace(op.binary_op, 7, 2, extra=("nb_floor_divide", "//"))
        self.assertExpectedInline(
            str(rg),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
v2 = unbox(v0)
v3 = unbox(v1)
v4 = int_floordiv(v2, v3)
     output(v4)""",
        )
        self.assertEqual(replay(rg, 7, 2), 3)

    def test_int_truediv(self):
        rg = trace(op.binary_op, 7, 2, extra=("nb_true_divide", "/"))
        self.assertExpectedInline(
            str(rg),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
v2 = unbox(v0)
v3 = unbox(v1)
v4 = int_truediv(v2, v3)
     output(v4)""",
        )
        self.assertEqual(replay(rg, 7, 2), 3.5)

    def test_int_mod(self):
        rg = trace(op.binary_op, 7, 2, extra=("nb_remainder", "%"))
        self.assertExpectedInline(
            str(rg),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
v2 = unbox(v0)
v3 = unbox(v1)
v4 = int_mod(v2, v3)
     output(v4)""",
        )
        self.assertEqual(replay(rg, 7, 2), 1)

    def test_int_divmod(self):
        rg = trace(op.binary_op, 7, 2, extra=("nb_divmod", "divmod()"))
        self.assertExpectedInline(
            str(rg),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
v2 = unbox(v0)
v3 = unbox(v1)
v4 = int_divmod(v2, v3)
     output(v4)""",
        )
        self.assertEqual(replay(rg, 7, 2), (3, 1))

    def test_int_and(self):
        rg = trace(op.binary_op, 6, 3, extra=("nb_and", "&"))
        self.assertExpectedInline(
            str(rg),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
v2 = unbox(v0)
v3 = unbox(v1)
v4 = int_and(v2, v3)
     output(v4)""",
        )
        self.assertEqual(replay(rg, 6, 3), 2)

    def test_int_or(self):
        rg = trace(op.binary_op, 6, 3, extra=("nb_or", "|"))
        self.assertExpectedInline(
            str(rg),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
v2 = unbox(v0)
v3 = unbox(v1)
v4 = int_or(v2, v3)
     output(v4)""",
        )
        self.assertEqual(replay(rg, 6, 3), 7)

    def test_int_xor(self):
        rg = trace(op.binary_op, 6, 3, extra=("nb_xor", "^"))
        self.assertExpectedInline(
            str(rg),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
v2 = unbox(v0)
v3 = unbox(v1)
v4 = int_xor(v2, v3)
     output(v4)""",
        )
        self.assertEqual(replay(rg, 6, 3), 5)

    def test_int_lshift(self):
        rg = trace(op.binary_op, 7, 2, extra=("nb_lshift", "<<"))
        self.assertExpectedInline(
            str(rg),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
v2 = unbox(v0)
v3 = unbox(v1)
v4 = int_lshift(v2, v3)
     output(v4)""",
        )
        self.assertEqual(replay(rg, 7, 2), 28)

    def test_int_rshift(self):
        rg = trace(op.binary_op, 7, 2, extra=("nb_rshift", ">>"))
        self.assertExpectedInline(
            str(rg),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
v2 = unbox(v0)
v3 = unbox(v1)
v4 = int_rshift(v2, v3)
     output(v4)""",
        )
        self.assertEqual(replay(rg, 7, 2), 1)

    def test_int_le(self):
        rg = trace(op.generic_richcompare, 1, 2, extra=("__le__",))
        self.assertExpectedInline(
            str(rg),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
v2 = unbox(v0)
v3 = unbox(v1)
v4 = int_le(v2, v3)
     output(v4)""",
        )
        self.assertEqual(replay(rg, 1, 2), True)

    def test_int_eq(self):
        rg = trace(op.generic_richcompare, 1, 2, extra=("__eq__",))
        self.assertExpectedInline(
            str(rg),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
v2 = unbox(v0)
v3 = unbox(v1)
v4 = int_eq(v2, v3)
     output(v4)""",
        )
        self.assertEqual(replay(rg, 1, 2), False)

    def test_int_ne(self):
        rg = trace(op.generic_richcompare, 1, 2, extra=("__ne__",))
        self.assertExpectedInline(
            str(rg),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
v2 = unbox(v0)
v3 = unbox(v1)
v4 = int_ne(v2, v3)
     output(v4)""",
        )
        self.assertEqual(replay(rg, 1, 2), True)

    def test_int_gt(self):
        rg = trace(op.generic_richcompare, 1, 2, extra=("__gt__",))
        self.assertExpectedInline(
            str(rg),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
v2 = unbox(v0)
v3 = unbox(v1)
v4 = int_gt(v2, v3)
     output(v4)""",
        )
        self.assertEqual(replay(rg, 1, 2), False)

    def test_int_ge(self):
        rg = trace(op.generic_richcompare, 1, 2, extra=("__ge__",))
        self.assertExpectedInline(
            str(rg),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
v2 = unbox(v0)
v3 = unbox(v1)
v4 = int_ge(v2, v3)
     output(v4)""",
        )
        self.assertEqual(replay(rg, 1, 2), False)

    def test_int_positive(self):
        rg = trace(op.pynumber_positive, 3)
        self.assertExpectedInline(
            str(rg),
            """\
v0 = input(stack[0])
v1 = unbox(v0)
v2 = int_pos(v1)
     output(v2)""",
        )
        self.assertEqual(replay(rg, 3), 3)

    def test_int_absolute(self):
        rg = trace(op.pynumber_absolute, -3)
        self.assertExpectedInline(
            str(rg),
            """\
v0 = input(stack[0])
v1 = unbox(v0)
v2 = int_abs(v1)
     output(v2)""",
        )
        self.assertEqual(replay(rg, -3), 3)

    def test_int_invert(self):
        rg = trace(op.pynumber_invert, 3)
        self.assertExpectedInline(
            str(rg),
            """\
v0 = input(stack[0])
v1 = unbox(v0)
v2 = int_invert(v1)
     output(v2)""",
        )
        self.assertEqual(replay(rg, 3), -4)

    def test_int_float(self):
        rg = trace(op.pynumber_float, 3)
        self.assertExpectedInline(
            str(rg),
            """\
v0 = input(stack[0])
v1 = unbox(v0)
v2 = int_float(v1)
     output(v2)""",
        )
        self.assertEqual(replay(rg, 3), 3.0)


class FloatIRTests(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_float_add(self):
        rg = trace(op.binary_op, 7.5, 2.0, extra=("nb_add", "+"))
        self.assertExpectedInline(
            str(rg),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
v2 = unbox(v0)
v3 = unbox(v1)
v4 = float_add(v2, v3)
     output(v4)""",
        )
        self.assertEqual(replay(rg, 7.5, 2.0), 9.5)

    def test_float_sub(self):
        rg = trace(op.binary_op, 7.5, 2.0, extra=("nb_subtract", "-"))
        self.assertExpectedInline(
            str(rg),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
v2 = unbox(v0)
v3 = unbox(v1)
v4 = float_sub(v2, v3)
     output(v4)""",
        )
        self.assertEqual(replay(rg, 7.5, 2.0), 5.5)

    def test_float_mul(self):
        rg = trace(op.binary_op, 7.5, 2.0, extra=("nb_multiply", "*"))
        self.assertExpectedInline(
            str(rg),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
v2 = unbox(v0)
v3 = unbox(v1)
v4 = float_mul(v2, v3)
     output(v4)""",
        )
        self.assertEqual(replay(rg, 7.5, 2.0), 15.0)

    def test_float_floordiv(self):
        rg = trace(op.binary_op, 7.5, 2.0, extra=("nb_floor_divide", "//"))
        self.assertExpectedInline(
            str(rg),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
v2 = unbox(v0)
v3 = unbox(v1)
v4 = float_floordiv(v2, v3)
     output(v4)""",
        )
        self.assertEqual(replay(rg, 7.5, 2.0), 3.0)

    def test_float_truediv(self):
        rg = trace(op.binary_op, 7.5, 2.0, extra=("nb_true_divide", "/"))
        self.assertExpectedInline(
            str(rg),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
v2 = unbox(v0)
v3 = unbox(v1)
v4 = float_truediv(v2, v3)
     output(v4)""",
        )
        self.assertEqual(replay(rg, 7.5, 2.0), 3.75)

    def test_float_mod(self):
        rg = trace(op.binary_op, 7.5, 2.0, extra=("nb_remainder", "%"))
        self.assertExpectedInline(
            str(rg),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
v2 = unbox(v0)
v3 = unbox(v1)
v4 = float_mod(v2, v3)
     output(v4)""",
        )
        self.assertEqual(replay(rg, 7.5, 2.0), 1.5)

    def test_float_divmod(self):
        rg = trace(op.binary_op, 7.5, 2.0, extra=("nb_divmod", "divmod()"))
        self.assertExpectedInline(
            str(rg),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
v2 = unbox(v0)
v3 = unbox(v1)
v4 = float_divmod(v2, v3)
     output(v4)""",
        )
        self.assertEqual(replay(rg, 7.5, 2.0), (3.0, 1.5))

    def test_float_lt(self):
        rg = trace(op.generic_richcompare, 1.5, 2.5, extra=("__lt__",))
        self.assertExpectedInline(
            str(rg),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
v2 = unbox(v0)
v3 = unbox(v1)
v4 = float_lt(v2, v3)
     output(v4)""",
        )
        self.assertEqual(replay(rg, 1.5, 2.5), True)

    def test_float_le(self):
        rg = trace(op.generic_richcompare, 1.5, 2.5, extra=("__le__",))
        self.assertExpectedInline(
            str(rg),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
v2 = unbox(v0)
v3 = unbox(v1)
v4 = float_le(v2, v3)
     output(v4)""",
        )
        self.assertEqual(replay(rg, 1.5, 2.5), True)

    def test_float_eq(self):
        rg = trace(op.generic_richcompare, 1.5, 2.5, extra=("__eq__",))
        self.assertExpectedInline(
            str(rg),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
v2 = unbox(v0)
v3 = unbox(v1)
v4 = float_eq(v2, v3)
     output(v4)""",
        )
        self.assertEqual(replay(rg, 1.5, 2.5), False)

    def test_float_ne(self):
        rg = trace(op.generic_richcompare, 1.5, 2.5, extra=("__ne__",))
        self.assertExpectedInline(
            str(rg),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
v2 = unbox(v0)
v3 = unbox(v1)
v4 = float_ne(v2, v3)
     output(v4)""",
        )
        self.assertEqual(replay(rg, 1.5, 2.5), True)

    def test_float_gt(self):
        rg = trace(op.generic_richcompare, 1.5, 2.5, extra=("__gt__",))
        self.assertExpectedInline(
            str(rg),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
v2 = unbox(v0)
v3 = unbox(v1)
v4 = float_gt(v2, v3)
     output(v4)""",
        )
        self.assertEqual(replay(rg, 1.5, 2.5), False)

    def test_float_ge(self):
        rg = trace(op.generic_richcompare, 1.5, 2.5, extra=("__ge__",))
        self.assertExpectedInline(
            str(rg),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
v2 = unbox(v0)
v3 = unbox(v1)
v4 = float_ge(v2, v3)
     output(v4)""",
        )
        self.assertEqual(replay(rg, 1.5, 2.5), False)

    def test_float_negative(self):
        rg = trace(op.pynumber_negative, 2.5)
        self.assertExpectedInline(
            str(rg),
            """\
v0 = input(stack[0])
v1 = unbox(v0)
v2 = float_neg(v1)
     output(v2)""",
        )
        self.assertEqual(replay(rg, 2.5), -2.5)

    def test_float_positive(self):
        rg = trace(op.pynumber_positive, 2.5)
        self.assertExpectedInline(
            str(rg),
            """\
v0 = input(stack[0])
v1 = unbox(v0)
v2 = float_pos(v1)
     output(v2)""",
        )
        self.assertEqual(replay(rg, 2.5), 2.5)

    def test_float_absolute(self):
        rg = trace(op.pynumber_absolute, -2.5)
        self.assertExpectedInline(
            str(rg),
            """\
v0 = input(stack[0])
v1 = unbox(v0)
v2 = float_abs(v1)
     output(v2)""",
        )
        self.assertEqual(replay(rg, -2.5), 2.5)

    def test_float_int(self):
        rg = trace(op.pynumber_int, 2.5)
        self.assertExpectedInline(
            str(rg),
            """\
v0 = input(stack[0])
v1 = unbox(v0)
v2 = float_int(v1)
     output(v2)""",
        )
        self.assertEqual(replay(rg, 2.5), 2)


class BoolIRTests(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_bool_and(self):
        rg = trace(op.binary_op, True, False, extra=("nb_and", "&"))
        self.assertExpectedInline(
            str(rg),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
v2 = unbox(v0)
v3 = unbox(v1)
v4 = bool_and(v2, v3)
     output(v4)""",
        )
        self.assertEqual(replay(rg, True, False), False)

    def test_bool_or(self):
        rg = trace(op.binary_op, True, False, extra=("nb_or", "|"))
        self.assertExpectedInline(
            str(rg),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
v2 = unbox(v0)
v3 = unbox(v1)
v4 = bool_or(v2, v3)
     output(v4)""",
        )
        self.assertEqual(replay(rg, True, False), True)

    def test_bool_xor(self):
        rg = trace(op.binary_op, True, False, extra=("nb_xor", "^"))
        self.assertExpectedInline(
            str(rg),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
v2 = unbox(v0)
v3 = unbox(v1)
v4 = bool_xor(v2, v3)
     output(v4)""",
        )
        self.assertEqual(replay(rg, True, False), True)

    def test_bool_invert(self):
        rg = trace(op.pynumber_invert, True)
        self.assertExpectedInline(
            str(rg),
            """\
v0 = input(stack[0])
v1 = unbox(v0)
v2 = bool_invert(v1)
     output(v2)""",
        )
        self.assertEqual(replay(rg, True), -2)

    # bool takes its other slots from int, so they record the int ops.
    def test_bool_add(self):
        rg = trace(op.binary_op, True, True, extra=("nb_add", "+"))
        self.assertExpectedInline(
            str(rg),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
v2 = unbox(v0)
v3 = unbox(v1)
v4 = int_add(v2, v3)
     output(v4)""",
        )
        self.assertEqual(replay(rg, True, True), 2)

    def test_bool_lt(self):
        rg = trace(op.generic_richcompare, False, True, extra=("__lt__",))
        self.assertExpectedInline(
            str(rg),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
v2 = unbox(v0)
v3 = unbox(v1)
v4 = int_lt(v2, v3)
     output(v4)""",
        )
        self.assertEqual(replay(rg, False, True), True)

    def test_bool_negative(self):
        rg = trace(op.pynumber_negative, True)
        self.assertExpectedInline(
            str(rg),
            """\
v0 = input(stack[0])
v1 = unbox(v0)
v2 = int_neg(v1)
     output(v2)""",
        )
        self.assertEqual(replay(rg, True), -1)

    def test_bool_float(self):
        rg = trace(op.pynumber_float, True)
        self.assertExpectedInline(
            str(rg),
            """\
v0 = input(stack[0])
v1 = unbox(v0)
v2 = int_float(v1)
     output(v2)""",
        )
        self.assertEqual(replay(rg, True), 1.0)


class TupleIRTests(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_tuple_getitem(self):
        rg = trace(op.generic_getitem, (1, 2, 3), 1)
        self.assertExpectedInline(
            str(rg),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
v2 = unbox(v1)
v3 = const(IndexError)
v4 = pynumber_as_ssize_t(v2, v3)
v5 = unbox(v0)
v6 = tuple_len(v5)
v7 = wrap_index(v4, v6)
v8 = tuple_get(v5, v7)
     output(v8)""",
        )
        self.assertEqual(replay(rg, (1, 2, 3), 1), 2)

    def test_tuple_getitem_negative(self):
        # tuplesubscript adds the length to a negative index before tupleitem.
        rg = trace(op.generic_getitem, (1, 2, 3), -1)
        self.assertExpectedInline(
            str(rg),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
v2 = unbox(v1)
v3 = const(IndexError)
v4 = pynumber_as_ssize_t(v2, v3)
v5 = unbox(v0)
v6 = tuple_len(v5)
v7 = wrap_index(v4, v6)
v8 = tuple_get(v5, v7)
     output(v8)""",
        )
        self.assertEqual(replay(rg, (1, 2, 3), -1), 3)

    def test_tuple_getitem_out_of_range(self):
        rg = trace(op.generic_getitem, (1, 2, 3), 5)
        self.assertExpectedInline(
            str(rg),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
v2 = unbox(v1)
v3 = const(IndexError)
v4 = pynumber_as_ssize_t(v2, v3)
v5 = unbox(v0)
v6 = tuple_len(v5)
v7 = wrap_index(v4, v6)
     tuple_get(v5, v7)
     raise ObservedIndexError()""",
        )
        with self.assertRaises(IndexError):
            replay(rg, (1, 2, 3), 5)

    @torch._dynamo.config.patch(enable_method_specialization=True)
    def test_list_reads_replay(self):
        # One graph per key serves lists of other lengths and indexes; a list
        # read that is not an op (x in lst) stores no graph.
        def fn(x, lst, i):
            n = lst[i] + lst[-1] + len(lst) + len(lst[1:] + lst * 2)
            return x + n + (3 in lst)

        opt = torch.compile(fn, backend="eager", fullgraph=True)
        x = torch.ones(1)
        for lst, i in (([1, 2, 3], 0), ([4, 5, 6, 7, 8], 2), ([9, 3], -1)):
            self.assertEqual(opt(x, lst, i), fn(x, lst, i))
        self.assertGreater(counters["m_cache"]["m_cache_hit"], 0)

    @torch._dynamo.config.patch(enable_method_specialization=True)
    def test_list_writes_replay(self):
        # A stored write graph reports the mutation and changes the list on
        # each replay.
        def fn(x, lst, i):
            for j in range(6):
                lst[j % 3] = lst[(j + 1) % 3] + j
            lst[i] = 7
            lst += [i, i]
            del lst[0]
            lst[1:2] = [5, 6]
            del lst[:1]
            return x + lst[0] + len(lst)

        x = torch.ones(1)
        for lst, i in (([1, 2, 3], 1), ([4, 5, 6, 7], -2)):
            a, b = list(lst), list(lst)
            self.assertEqual(
                torch.compile(fn, backend="eager", fullgraph=True)(x, a, i), fn(x, b, i)
            )
            self.assertEqual(a, b)
        self.assertGreater(counters["m_cache"]["m_cache_hit"], 0)

    @torch._dynamo.config.patch(enable_method_specialization=True)
    def test_ordered_dict_and_list_iadd(self):
        # The list += is a write: it runs every time.
        def fn(x):
            out = [x + 1]
            d = collections.OrderedDict(k=1)
            for s in ("a", "b", "c"):
                out += [s, s]
                out += [d["k"]]
            return out

        x = torch.ones(1)
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(x), fn(x))

    def test_unbox(self):
        one = ConstantVariable.create(1)
        self.assertEqual(one.unbox(), 1)
        for vt in (
            variables.ListVariable([one]),
            variables.TupleVariable([one]),
        ):
            self.assertIs(vt.unbox(), vt.items)
        self.assertEqual(variables.SliceVariable([one]).unbox(), slice(None, 1, None))
        with self.assertRaises(NotImplementedError):
            variables.UserDefinedObjectVariable(object()).unbox()

    @torch._dynamo.config.patch(enable_method_specialization=True)
    def test_tuple_getitem_overflow_is_observed(self):
        # The op raises a plain IndexError: user code must be able to catch it.
        t = (1, 2, 3)

        def fn(x):
            try:
                return x + t[2**70]
            except IndexError as e:
                return x - 1, str(e)

        x = torch.ones(1)
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(x), fn(x))

    def test_tuple_size(self):
        rg = trace(op.generic_size, (1, 2))
        self.assertExpectedInline(
            str(rg),
            """\
v0 = input(stack[0])
v1 = unbox(v0)
v2 = tuple_len(v1)
     output(v2)""",
        )
        self.assertEqual(replay(rg, (1, 2)), 2)

    def test_tuple_add(self):
        rg = trace(op.pynumber_add, (1,), (2,))
        self.assertExpectedInline(
            str(rg),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
v2 = unbox(v0)
v3 = unbox(v1)
v4 = tuple_concat(v2, v3)
     output(v4)""",
        )
        self.assertEqual(replay(rg, (1,), (2,)), (1, 2))

    def test_tuple_multiply(self):
        # int's nb_multiply gives NotImplemented for a tuple (CHECK_BINOP): a guard
        # on the types, not an int_mul. The count is v1, not a const.
        rg = trace(op.pynumber_multiply, (1, 2), 2)
        self.assertExpectedInline(
            str(rg),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
v2 = const(OverflowError)
v3 = unbox(v1)
v4 = pynumber_as_ssize_t(v3, v2)
v5 = unbox(v0)
v6 = tuple_repeat(v5, v4)
     output(v6)""",
        )
        self.assertEqual(replay(rg, (1, 2), 2), (1, 2, 1, 2))

    def test_tuple_setitem(self):
        rg = trace(op.generic_setitem, (1, 2), 0, 5)
        self.assertExpectedInline(
            str(rg),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
v2 = input(stack[2])
     raise ObservedTypeError()""",
        )
        with self.assertRaises(TypeError):
            replay(rg, (1, 2), 0, 5)


class CachedIRTests(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_m_cached_stores_a_graph(self):
        # (protocol function, Python operation, values to record, values to replay)
        # Only tuples and constants: the other types have no IR ops yet.
        cases = [
            (op.generic_getitem, operator.getitem, ((1, 2, 3), 1), ((4, 5, 6, 7), -1)),
            (op.generic_size, len, ((1, 2),), ((1, 2, 3),)),
            (op.pymapping_size, len, ((1, 2),), ((),)),
            (op.pynumber_inplace_add, operator.iadd, (1, 2), (5, -7)),
            (op.pynumber_inplace_add, operator.iadd, ((1,), (2,)), ((3, 4), (5,))),
            (op.pynumber_inplace_multiply, operator.imul, (3, 4), (5, -6)),
            (op.pynumber_inplace_multiply, operator.imul, ((1, 2), 2), ((3,), 3)),
            (op.pynumber_add, operator.add, (1, 2), (5, -7)),
            (op.pynumber_add, operator.add, (1.5, 2), (0.25, 3)),
            (op.pynumber_add, operator.add, ((1,), (2,)), ((3, 4), (5,))),
            (op.pynumber_multiply, operator.mul, (3, 4), (5, -6)),
            (op.pynumber_multiply, operator.mul, ((1, 2), 2), ((3,), 3)),
            (op.pynumber_multiply, operator.mul, (2, (1, 2)), (0, (3,))),
            (op.pynumber_negative, operator.neg, (2,), (-7,)),
            (op.pynumber_positive, operator.pos, (2.5,), (-1.5,)),
            (op.pynumber_absolute, abs, (-2,), (3,)),
            (op.pynumber_invert, operator.invert, (True,), (False,)),
            (op.pynumber_int, int, (2.5,), (-3.75,)),
            (op.pynumber_float, float, (2,), (-7,)),
        ]
        for fn, python, values, other in cases:
            with self.subTest(fn=fn.__name__, values=values):
                trace(fn, *values)
                ((graph,),) = fn.cache.values()
                for args in (values, other):
                    self.assertEqual(replay(graph, *args), python(*args))

    def test_m_cached_tuple_slice(self):
        # A slice VT is not supported (no unbox): no graph is stored.
        trace(op.generic_getitem, (1, 2, 3), slice(0, 2))
        self.assertEqual(len(op.generic_getitem.cache), 0)

    @torch._dynamo.config.patch(enable_method_specialization=True)
    def test_m_cached_hit_matches_eager(self):
        t = (3, 4, 5)

        def fn(x, i, a, b):
            n = len(t) + t[i] * a - (-b) + abs(a) + ~b
            return x + n + int(float(a)) + len(t * 2 + t)

        opt = torch.compile(fn, backend="eager", fullgraph=True)
        x = torch.ones(1)
        self.assertEqual(opt(x, 1, 2, 3), fn(x, 1, 2, 3))
        self.assertEqual(opt(x, -1, 7, -2), fn(x, -1, 7, -2))
        self.assertGreater(counters["m_cache"]["m_cache_hit"], 0)


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
