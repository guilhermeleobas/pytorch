# Owner(s): ["module: dynamo"]
"""The Dynamo IR each object_protocol function records on U* VTs.

Each test calls one protocol function on U* VTs and checks the instructions it
records: the guards on the types and values it decided on, and the ops.
"""

import collections
import operator

import torch._dynamo.test_case
from torch._dynamo import variables
from torch._dynamo.comptime import comptime
from torch._dynamo.ir import cache as m_cache
from torch._dynamo.ir.instruction import GuardFailure
from torch._dynamo.testing import replay_values as replay, trace_protocol_ir as trace
from torch._dynamo.utils import counters
from torch._dynamo.variables import builtin, ConstantVariable, object_protocol as op
from torch._dynamo.variables.base import ValueMutationNew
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
v4 = call(int.__add__, v2, v3)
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
v4 = call(float.__radd__, v3, v2)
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
v2 = unbox(v0)
v3 = unbox(v1)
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
     call(int.__floordiv__, v2, v3)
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
v2 = call(int.__neg__, v1)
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
v4 = call(int.__lt__, v2, v3)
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
v4 = call(int.__sub__, v2, v3)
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
v4 = call(int.__mul__, v2, v3)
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
v4 = call(int.__floordiv__, v2, v3)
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
v4 = call(int.__truediv__, v2, v3)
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
v4 = call(int.__mod__, v2, v3)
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
v4 = call(int.__divmod__, v2, v3)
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
v4 = call(int.__and__, v2, v3)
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
v4 = call(int.__or__, v2, v3)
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
v4 = call(int.__xor__, v2, v3)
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
v4 = call(int.__lshift__, v2, v3)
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
v4 = call(int.__rshift__, v2, v3)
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
v4 = call(int.__le__, v2, v3)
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
v4 = call(int.__eq__, v2, v3)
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
v4 = call(int.__ne__, v2, v3)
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
v4 = call(int.__gt__, v2, v3)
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
v4 = call(int.__ge__, v2, v3)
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
v2 = call(int.__pos__, v1)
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
v2 = call(int.__abs__, v1)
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
v2 = call(int.__invert__, v1)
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
v2 = call(int.__float__, v1)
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
v4 = call(float.__add__, v2, v3)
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
v4 = call(float.__sub__, v2, v3)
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
v4 = call(float.__mul__, v2, v3)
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
v4 = call(float.__floordiv__, v2, v3)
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
v4 = call(float.__truediv__, v2, v3)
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
v4 = call(float.__mod__, v2, v3)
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
v4 = call(float.__divmod__, v2, v3)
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
v4 = call(float.__lt__, v2, v3)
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
v4 = call(float.__le__, v2, v3)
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
v4 = call(float.__eq__, v2, v3)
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
v4 = call(float.__ne__, v2, v3)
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
v4 = call(float.__gt__, v2, v3)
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
v4 = call(float.__ge__, v2, v3)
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
v2 = call(float.__neg__, v1)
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
v2 = call(float.__pos__, v1)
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
v2 = call(float.__abs__, v1)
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
v2 = call(float.__int__, v1)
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
v4 = call(bool.__and__, v2, v3)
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
v4 = call(bool.__or__, v2, v3)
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
v4 = call(bool.__xor__, v2, v3)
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
v2 = call(bool.__invert__, v1)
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
v4 = call(int.__add__, v2, v3)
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
v4 = call(int.__lt__, v2, v3)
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
v2 = call(int.__neg__, v1)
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
v2 = call(int.__float__, v1)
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
v3 = call(int.__index__, v2)
v4 = call(range.__contains__, range(-9223372036854775808, 922337203..., v3)
     guard_true(v4)
v5 = unbox(v0)
v6 = call(tuple.__getitem__, v5, v3)
     output(v6)""",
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
v3 = call(int.__index__, v2)
v4 = call(range.__contains__, range(-9223372036854775808, 922337203..., v3)
     guard_true(v4)
v5 = unbox(v0)
v6 = call(tuple.__getitem__, v5, v3)
     output(v6)""",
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
v3 = call(int.__index__, v2)
v4 = call(range.__contains__, range(-9223372036854775808, 922337203..., v3)
     guard_true(v4)
v5 = unbox(v0)
     call(tuple.__getitem__, v5, v3)
     raise ObservedIndexError()""",
        )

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
v2 = call(len, v1)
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
     guard_true(v2)
v3 = unbox(v1)
     guard_true(v3)
v4 = call(tuple.__add__, v2, v3)
     output(v4)""",
        )
        self.assertEqual(replay(rg, (1,), (2,)), (1, 2))

    def test_tuple_sq_item(self):
        # tupleitem takes no index from the end: PySequence_GetItem adds the
        # length first, so -4 of a tuple of 3 stays negative.
        def sq_item(tx, t, i):
            return t.sq_item_impl(tx, i)

        rg = trace(sq_item, (1, 2, 3), 1)
        self.assertExpectedInline(
            str(rg),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
v2 = unbox(v1)
v3 = const(0)
v4 = call(lt, v2, v3)
     guard_false(v4)
v5 = unbox(v0)
v6 = call(tuple.__getitem__, v5, v2)
     output(v6)""",
        )
        self.assertEqual(replay(rg, (4, 5, 6, 7), 3), 7)
        with self.assertRaises(GuardFailure):
            replay(rg, (1, 2, 3), -1)

    def test_list_sq_ass_item(self):
        # list_ass_item takes no index from the end. The guard on the index is
        # before the write.
        def sq_ass_item(tx, i, v):
            x = variables.ListVariable([v, v], mutation_type=ValueMutationNew())
            tx.ir_builder.input("x", x)
            return x.sq_ass_item_impl(tx, i, v)

        self.assertExpectedInline(
            str(trace(sq_ass_item, 1, 5)),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
v2 = input(x)
v3 = unbox(v0)
v4 = const(0)
v5 = call(lt, v3, v4)
     guard_false(v5)
     call(record_write, tx, v2)
v6 = unbox(v2)
v7 = call(list.__setitem__, v6, v3, v1)
     output(v7)""",
        )

    def test_tuple_multiply(self):
        # int's nb_multiply gives NotImplemented for a tuple (CHECK_BINOP): a guard
        # on the types, not an int_mul. The count is v1, not a const.
        rg = trace(op.pynumber_multiply, (1, 2), 2)
        self.assertExpectedInline(
            str(rg),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
v2 = unbox(v1)
v3 = call(int.__index__, v2)
v4 = call(range.__contains__, range(-9223372036854775808, 922337203..., v3)
     guard_true(v4)
v5 = const(1)
v6 = call(int.__eq__, v3, v5)
     guard_false(v6)
v7 = unbox(v0)
     guard_true(v7)
v8 = call(tuple.__mul__, v7, v3)
     output(v8)""",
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


def _module_graphs(cls, name):
    return [
        str(g)
        for key, graphs in op._user_object_getattr.cache.items()
        if key[0].cls is cls and key[1] == name
        for g in graphs
        if g is not m_cache._BYPASS
    ]


def _attr_graphs(cls, name, slot=op.object_generic_getattr_suppress):
    """The graphs of a read of name on a cls object, as text."""
    entry = []
    for key, graphs in slot.cache.items():
        if key[1] == name and getattr(key[0], "cls", None) is cls:
            entry += [str(g) for g in graphs if g is not m_cache._BYPASS]
    return entry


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
        trace(op.generic_getitem, (1, 2, 3), slice(0, 2))
        ((graph,),) = op.generic_getitem.cache.values()
        self.assertIn("call(tuple.__getitem__, ", str(graph))
        self.assertEqual(replay(graph, (4, 5, 6), slice(1, None)), (5, 6))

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


class Attr:
    k = 5

    def __init__(self, x):
        self.x = x

    def m(self):
        return self.x


class PropertyAttr(Attr):
    x = property(lambda self: 100, lambda self, v: None)


# A function given to comptime cannot have free variables.
_comptime_callbacks = []


class SlotAttr:
    __slots__ = ("x", "unset")

    def __init__(self, x):
        self.x = x


class BaseConfig:
    # Like a Hugging Face config.
    def __getattribute__(self, key):
        spec = super().__getattribute__("__dict__").get("_spec")
        if spec is not None:
            if key in spec:
                raise RuntimeError(key)
        return super().__getattribute__(key)


class Config(BaseConfig):
    names = {"num_layers": "n_layer"}
    k = 5

    def __init__(self, n):
        self.n_layer = n

    def __getattribute__(self, key):
        if key != "names" and key in super().__getattribute__("names"):
            key = super().__getattribute__("names")[key]
        return super().__getattribute__(key)

    def m(self):
        return self.n_layer + 1


class Block(torch.nn.Module):
    def __init__(self, sub=None):
        super().__init__()
        self.w = torch.nn.Parameter(torch.ones(2))
        self.register_parameter("bias", None)
        self.register_buffer("buf", torch.full((2,), 3.0))
        self.sub = sub

    def forward(self, x):
        x = x * self.w + self.buf
        if self.bias is not None:
            x = x + self.bias
        return x if self.sub is None else self.sub(x)


# The same for the live value and for a pending write.
INSTANCE = """\
v0 = input({0})
v1 = input(stack[1])
v2 = call(UserDefinedObjectVariable.lookup_instance_dict, v0, tx, v1)
     guard_is_not(v2, None)
     output(v2)"""


@torch._dynamo.config.patch(enable_method_specialization=True)
class GetattrIRTests(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def check(self, fn, make, hits=None):
        """Compile fn(t, *make()), compare it with eager, and check the number
        of replays."""
        t = torch.ones(1)
        counters.clear()
        got = torch.compile(fn, backend="eager", fullgraph=True)(t, *make())
        self.assertEqual(got, fn(t, *make()))
        if hits is not None:
            self.assertEqual(counters["m_cache"]["m_cache_hit"], hits)

    def test_instance(self):
        def fn(t, a, b):
            x = a.x
            y = b.x
            return t, x, y

        self.check(fn, lambda: (Attr(1), Attr(2)), hits=1)
        self.assertEqual(_attr_graphs(Attr, "x"), [INSTANCE.format("L['a']")])

    def test_instance_types(self):
        # One graph is for a value of any type.
        def fn(t, a, b, c, d, e):
            return t, a.x, b.x, c.x + [1], d.x, e.x

        make = lambda: (Attr(1), Attr("s"), Attr([2]), Attr(3), Attr({"k": 4}))  # noqa: E731
        self.check(fn, make, hits=4)
        self.assertEqual(_attr_graphs(Attr, "x"), [INSTANCE.format("L['a']")])

    def test_instance_none(self):
        def fn(t, a, b):
            return t, a.x is None, b.x is None

        self.check(fn, lambda: (Attr(None), Attr(2)))
        self.assertEqual(len(_attr_graphs(Attr, "x")), 1)

    def test_pending(self):
        def fn(t, a, b):
            a.x = [1, 2]
            a.x.append(3)
            y = b.x
            b.x = True
            return t, y, a.x, b.x

        self.check(fn, lambda: (Attr(1), Attr(2)))
        self.assertEqual(_attr_graphs(Attr, "x"), [INSTANCE.format("L['a']")])

    def test_deleted(self):
        def fn(t, a, b):
            del b.x
            return t, a.x, hasattr(b, "x"), getattr(b, "x", 7)

        self.check(fn, lambda: (Attr(1), Attr(2)))
        self.assertEqual(_attr_graphs(Attr, "x"), [INSTANCE.format("L['a']")])

    def test_replaced_dict(self):
        def fn(t, a, b):
            x = a.x
            b.__dict__ = {"x": 9}
            return t, x, b.x, hasattr(b, "y")

        self.check(fn, lambda: (Attr(1), Attr(2)))

    def test_missing(self):
        def fn(t, a, b):
            return t, hasattr(a, "y"), getattr(b, "y", 3), hasattr(b, "y")

        self.check(fn, lambda: (Attr(1), Attr(2)), hits=2)
        # A read that raises has no graph, but hasattr has one.
        self.assertEqual(_attr_graphs(Attr, "y"), [])
        (graph,) = _attr_graphs(Attr, "y", op._user_object_hasattr)
        self.assertExpectedInline(
            graph,
            """\
v0 = input(L['a'])
v1 = input(stack[1])
v2 = call(UserDefinedObjectVariable.lookup_instance_dict, v0, tx, v1)
     guard_is(v2, None)
v3 = const(False)
     output(v3)""",
        )

        # The same graphs with an instance that has the name.
        def make():
            b = Attr(2)
            b.y = 5
            return Attr(1), b

        torch._dynamo.eval_frame.reset_code(fn.__code__)
        self.check(fn, make)

    def test_missing_without_nodes(self):
        # False for an unset slot has a graph, and a raise in user code has none.
        class Raises(Attr):
            @property
            def p(self):
                if self.x > 1:
                    raise AttributeError("p")
                return self.x

        def fn(t, a, b):
            return t, hasattr(a, "p"), hasattr(b, "p"), hasattr(a, "p")

        self.check(fn, lambda: (Raises(2), Raises(1)))

        def fn(t, a, b):
            return t, hasattr(a, "unset"), hasattr(b, "unset"), hasattr(a, "unset")

        def make():
            b = SlotAttr(2)
            b.unset = 3
            return SlotAttr(1), b

        self.check(fn, make)
        unset, found = _attr_graphs(SlotAttr, "unset", op._user_object_hasattr)
        self.assertIn("const(False)", unset)
        self.assertIn("const(True)", found)

    def test_property(self):
        class P(Attr):
            @property
            def p(self):
                return self.x

            @property
            def const(self):
                return 5

            @property
            def is_none(self):
                return self.x is None

            @property
            def choose(self):
                if self.x:
                    return self.k
                return getattr(self, "zz", "none")

            @property
            def nested(self):
                return self.p if hasattr(self, "p") else None

        def fn(t, a, b):
            r = [a.p, b.p, a.const, b.const, a.is_none, b.is_none]
            r += [a.choose, b.choose, a.nested, b.nested, hasattr(b, "p")]
            b.x = 9
            return t, r, a.p, b.p, a.choose, b.choose, b.is_none

        for x in (1, 0, None, "s", "", 2.5, [1], []):
            for y in (2, 0, None, []):
                with self.subTest(x=x, y=y):
                    self.check_all(fn, lambda: (P(x), P(y)))
        for name in ("p", "const", "is_none", "nested"):
            self.assertTrue(_attr_graphs(P, name, op._user_object_getattr), name)

    def test_missing_then_found(self):
        def fn(t, a, b):
            b.y = 4
            return t, getattr(a, "y", 3), b.y, getattr(a, "y", 3), b.y

        self.check(fn, lambda: (Attr(1), Attr(2)))
        self.assertEqual(_attr_graphs(Attr, "y"), [INSTANCE.format("L['b']")])

    def test_method(self):
        def fn(t, a, b):
            c = Attr(7)
            return t, a.m(), b.m(), c.m()

        self.check(fn, lambda: (Attr(1), Attr(2)))
        # c has no source: the graph is for it too.
        (graph,) = _attr_graphs(Attr, "m")
        self.assertExpectedInline(
            graph,
            """\
v0 = input(L['a'])
v1 = input(stack[1])
v2 = call(UserDefinedObjectVariable.lookup_instance_dict, v0, tx, v1)
     guard_is(v2, None)
v3 = call(bind_method, tx, v0, v1, m)
     guard_is_not(v3, None)
     output(v3)""",
        )

    def test_input_guards(self):
        # A change to the class or to the instance __dict__ is seen.
        class A(Attr):
            k = 1

            def m(self):
                return 2

        def fn(t, a, b):
            return t + a.k + b.k + a.m() + b.m()

        opt = torch.compile(fn, backend="eager", fullgraph=True)
        t, a, b = torch.ones(1), A(1), A(2)
        self.assertEqual(opt(t, a, b), fn(t, a, b))
        for name in ("k", "m"):
            self.assertEqual(len(_attr_graphs(A, name)), 1)
        A.k = 10
        self.assertEqual(opt(t, a, b), fn(t, a, b))
        A.m = lambda self: 20
        self.assertEqual(opt(t, a, b), fn(t, a, b))
        # b hides them.
        b.k = 100
        self.assertEqual(opt(t, a, b), fn(t, a, b))
        b.m = lambda: 200
        self.assertEqual(opt(t, a, b), fn(t, a, b))

    def test_class_attr(self):
        # b.k = 10 hides the class attribute.
        def fn(t):
            a, b, c = Attr(7), Attr(8), Attr(9)
            b.k = 10
            return t, a.k, c.k, a.k, b.k, c.k

        self.check(fn, lambda: ())
        graphs = _attr_graphs(Attr, "k")
        self.assertExpectedInline(
            graphs[0],
            """\
v0 = input(stack[0])
v1 = input(stack[1])
v2 = call(UserDefinedObjectVariable.lookup_instance_dict, v0, tx, v1)
     guard_is(v2, None)
v3 = const(5)
v4 = call(class_attr, tx, v0, v1, v3)
     guard_is_not(v4, None)
     output(v4)""",
        )
        self.assertEqual(graphs[1:], [INSTANCE.format("stack[0]")])

    def test_slot(self):
        def fn(t, a, b):
            x = a.x
            y = b.x
            b.x = 6
            return t, x, y, b.x, hasattr(a, "unset"), hasattr(b, "unset")

        self.check(fn, lambda: (SlotAttr(1), SlotAttr(2)))
        (graph,) = _attr_graphs(SlotAttr, "x")
        self.assertExpectedInline(
            graph,
            """\
v0 = input(L['a'])
v1 = input(stack[1])
v2 = call(member, tx, v0, v1, <member 'x' of 'SlotAttr' objects>)
     guard_is_not(v2, None)
     output(v2)""",
        )
        self.assertEqual(_attr_graphs(SlotAttr, "unset"), [])

    def test_class_change(self):
        # The class has a new version tag, so the old graph is not used.
        class A(Attr):
            pass

        def fn(t, a):
            return t, a.x

        self.check(fn, lambda: (A(1),))
        A.x = property(lambda self: 100, lambda self, v: None)
        torch._dynamo.eval_frame.reset_code(fn.__code__)
        self.check(fn, lambda: (A(1),), hits=0)
        self.assertEqual(len(_attr_graphs(A, "x")), 2)

    def test_base_class_change(self):
        class A:
            pass

        class B(A):
            pass

        before = m_cache.type_version(B)
        self.assertNotEqual(before, 0)
        self.assertEqual(m_cache.type_version(B), before)
        A.x = 1
        self.assertNotEqual(m_cache.type_version(B), before)

    def test_user_code(self):
        # Each getter runs once per read, and no graph is stored.
        class P:
            def __init__(self):
                self.n = 0

            @property
            def x(self):
                self.n += 1
                return self.n

            def __getattr__(self, name):
                self.n += 10
                return self.n

        def fn(t, p):
            return t, p.x, p.x, p.x, p.x, p.y, p.y, p.n

        self.check(fn, lambda: (P(),))
        self.assertEqual(_attr_graphs(P, "x"), [])

    def check_all(self, fn, *make):
        """check() for each input in make: the graphs of one are for the next."""
        for m in make:
            torch._dynamo.eval_frame.reset_code(fn.__code__)
            self.check(fn, m)

    def test_getattr_builtin(self):
        def fn(t, a, b):
            x, y = getattr(a, "x"), getattr(b, "x")  # noqa: B009
            return t, x, y, a.x, b.x, getattr(a, "k"), getattr(b, "m")()  # noqa: B009

        self.check_all(fn, lambda: (Attr(1), Attr(2)), lambda: (Attr("s"), Attr(3)))
        ((_, graphs),) = [
            (k, g)
            for k, g in builtin._user_object_getattr_builtin.cache.items()
            if k[1] == "x"
        ]
        # The graph of the slot is the graph of the whole call.
        self.assertEqual(str(graphs[0]).splitlines()[2:], INSTANCE.splitlines()[2:])

    def test_getattr_self_reference(self):
        def fn(t, a, b, c):
            a.me = a
            b.me = c
            c.me = b
            return t, getattr(a, "me").x, getattr(b, "me").x, c.me.x, a.me.x  # noqa: B009

        self.check(fn, lambda: (Attr(1), Attr(2), Attr(3)))

    def test_getattr_hooks(self):
        # No graph skips a user __getattribute__ or __getattr__, and each runs once.
        class Hook:
            def __init__(self):
                self.n = 0

            def __getattribute__(self, name):
                if name != "y":
                    return object.__getattribute__(self, name)
                self.n += 1
                return object.__getattribute__(self, "n")

        class Fallback:
            k = 5

            def __init__(self):
                self.n = 0

            def __getattr__(self, name):
                self.n += 1
                return self.n

        def fn(t, h, f):
            r = [h.y, h.y, h.y, h.y, getattr(h, "y"), f.y, f.y, f.y, f.y]  # noqa: B009
            f.y = 100
            return t, r, f.y, getattr(f, "y"), f.k, h.n, f.n  # noqa: B009

        self.check(fn, lambda: (Hook(), Fallback()))

    def test_getattr_missing(self):
        def read(a):
            try:
                return a.y
            except AttributeError as e:
                return str(e)

        def fn(t, a, b):
            r = [read(a), read(a), read(a), read(a), hasattr(a, "y")]
            b.y = 1
            return t, r, read(b), hasattr(b, "y"), getattr(a, "y", 3)

        self.check(fn, lambda: (Attr(1), Attr(2)))

    def test_hasattr(self):
        def fn(t, a, b):
            r = [hasattr(a, "x"), hasattr(a, "k"), hasattr(a, "m"), hasattr(b, "x")]
            r += [hasattr(a, "zz"), hasattr(b, "zz")]
            del b.x
            r += [hasattr(b, "x"), hasattr(a, "x")]
            b.x = 1
            b.zz = 1
            return t, r, hasattr(b, "x"), hasattr(b, "zz"), hasattr(a, "zz")

        self.check_all(fn, lambda: (Attr(1), Attr(2)), lambda: (Attr("s"), Attr(3)))
        names = {k[1] for k, g in op._user_object_hasattr.cache.items() if g[0].nodes}
        self.assertTrue({"x", "k", "m"} <= names)

    def test_hasattr_graph(self):
        # getattr with a default is hasattr, then the read.
        def fn(t, a, b):
            r = hasattr(a, "x"), hasattr(b, "x")
            return t, r, getattr(a, "x", 3), getattr(b, "x", 3)

        self.check(fn, lambda: (Attr(1), Attr("s")))
        caches = op._user_object_hasattr, builtin._user_object_getattr_builtin
        has, get = (
            [str(g) for k, gs in c.cache.items() if k[0].cls is Attr for g in gs]
            for c in caches
        )
        self.assertExpectedInline(
            has[0],
            """\
v0 = input(L['a'])
v1 = input(stack[1])
v2 = call(UserDefinedObjectVariable.lookup_instance_dict, v0, tx, v1)
     guard_is_not(v2, None)
v3 = const(True)
     output(v3)""",
        )
        self.assertEqual(len(has), 1)
        self.assertEqual(
            [g.count("lookup_instance_dict,") for g in get],
            [2],
        )

    def test_module_none_submodule(self):
        def fn(t, a, b, c):
            return t, a.opt.w, b.opt is None, c.opt.w

        def make(sub):
            m = Block()
            m.register_module("opt", sub)
            return m

        self.check(fn, lambda: (make(Block()), make(None), make(Block())))

    def test_getattr_default(self):
        def fn(t, a, b):
            r = [getattr(a, "x", 7), getattr(b, "x", 8), getattr(a, "k", None)]
            r += [getattr(a, "zz", 7), getattr(b, "zz", 8), getattr(b, "zz", a.x)]
            del b.x
            r += [getattr(b, "x", 9), getattr(a, "x", 9)]
            b.x = 1
            b.zz = 2
            return t, r, getattr(b, "x", 7), getattr(b, "zz", 7), getattr(a, "zz", 5)

        self.check_all(fn, lambda: (Attr(1), Attr(2)), lambda: (Attr("s"), Attr(3)))

    def test_hasattr_hooks(self):
        # No graph skips a user __getattr__: it runs once per hasattr.
        class Fallback:
            k = 5

            def __init__(self):
                self.n = 0

            def __getattr__(self, name):
                if name != "y":
                    raise AttributeError(name)
                self.n += 1
                return self.n

        def fn(t, f):
            r = [hasattr(f, "y"), hasattr(f, "y"), hasattr(f, "y"), hasattr(f, "y")]
            r += [hasattr(f, "zz"), hasattr(f, "zz"), hasattr(f, "k")]
            return t, r, getattr(f, "zz", 3), getattr(f, "k", 3), f.n

        self.check(fn, lambda: (Fallback(),))

    def _compile_module(self, make, x):
        counters.clear()
        backend = torch._dynamo.testing.EagerAndRecordGraphs()
        out = torch.compile(make(), backend=backend, fullgraph=True)(x)
        (gm,) = backend.graphs
        stacks = [n.meta.get("nn_module_stack", {}).values() for n in gm.graph.nodes]
        return out, gm.code, [str(list(s)) for s in stacks]

    def test_module_attrs(self):
        # The same FX graph and nn_module_stack as with no IR.
        def make():
            linear = torch.nn.Linear(2, 2, bias=False)
            torch.nn.init.ones_(linear.weight)
            blocks = [Block(), Block(Block()), Block(torch.nn.Linear(2, 2)), Block()]
            return torch.nn.Sequential(*blocks[:2], linear, blocks[3])

        x = torch.ones(3, 2)
        got = self._compile_module(make, x)
        self.assertGreater(counters["m_cache"]["m_cache_hit"], 0)
        # nn.Module.__getattr__ is not recorded.
        for name in ("w", "buf"):
            self.assertEqual(_module_graphs(Block, name), [])
        # sub is None: it is in the instance __dict__.
        (graph,) = _module_graphs(Block, "sub")
        self.assertNotIn("nn_module", graph)
        self.assertIn("lookup_instance_dict", graph)
        torch._dynamo.reset()
        with torch._dynamo.config.patch(enable_method_specialization=False):
            self.assertEqual(got, self._compile_module(make, x))
        self.assertEqual(got[0], make()(x))

    def test_module_attr_writes(self):
        def fn(t, a, b):
            r = [a.buf, b.buf, a.w, b.w]
            b._buffers.update(buf=t)
            r += [a.buf, b.buf, b.w]
            b._buffers.pop("buf")
            return r, hasattr(a, "buf"), hasattr(b, "buf"), hasattr(b, "w"), a.bias

        self.check(fn, lambda: (Block(), Block()))

    def test_module_same_object(self):
        def fn(t, a, b):
            same = a.sub is b.sub, a.sub is a.sub, a.w is a.w, a.w is b.w
            return t, same, a.sub.w, a.opt is None, b.opt is None, b.opt.w

        def make():
            sub = Block()
            a, b = Block(sub), Block(sub)
            a.register_module("opt", None)
            b.register_module("opt", sub)
            return a, b

        self.check(fn, make)

    def test_getattribute(self):
        def fn(t, a, b):
            r = [a.n_layer, b.n_layer, a.num_layers, b.num_layers, a.k, b.k, b.m()]
            return t, r, hasattr(a, "zz"), getattr(b, "zz", 3), hasattr(b, "n_layer")

        self.check_all(fn, lambda: (Config(1), Config(2)))
        for name in ("n_layer", "num_layers", "k", "m"):
            graphs = _attr_graphs(Config, name, op._user_object_getattr)
            self.assertEqual(len(graphs), 1, name)
        # A name that is in names is read under its other name.
        (graph,) = _attr_graphs(Config, "n_layer", op._user_object_getattr)
        self.assertIn("guard_false(", graph)
        self.assertNotIn("guard_eq(", graph)
        (graph,) = _attr_graphs(Config, "num_layers", op._user_object_getattr)
        self.assertIn("guard_true(", graph)
        self.assertRegex(graph, r"guard_eq\(v\d+, 'n_layer'\)")
        for name in ("zz", "n_layer"):
            graphs = _attr_graphs(Config, name, op._user_object_hasattr)
            self.assertEqual(len(graphs), 1, name)

    def test_getattribute_writes(self):
        def fn(t, a, b):
            r = [a.n_layer, b.n_layer, a.num_layers, b.num_layers]
            b.n_layer = 7
            r += [a.num_layers, b.num_layers, b.n_layer]
            b.names = {"num_layers": "other"}
            b.other = 9
            r += [a.num_layers, b.num_layers]
            return t, r

        self.check(fn, lambda: (Config(1), Config(2)))

    def test_getattribute_instance_state(self):
        # b has a _spec, or its own names.
        def fn(t, a, b):
            return t, a.n_layer, b.n_layer, a.num_layers, b.num_layers

        def make(**attrs):
            b = Config(2)
            vars(b).update(attrs)
            return Config(1), b

        self.check(fn, lambda: make(_spec=None))
        self.check(fn, lambda: make(_spec=["other"]))
        self.check(fn, lambda: make(names={"n_layer": "z", "num_layers": "z"}, z=8))

    def test_getattribute_not_recorded(self):
        # A write, a loop, a caught exception, an FX node, a call of a value
        # or a jump on one.
        class Log:
            def __init__(self):
                vars(self).update(log=[], x=1, xs=[1, 2])

        class Append(Log):
            def __getattribute__(self, k):
                if k == "x":
                    super().__getattribute__("log").append(k)
                return super().__getattribute__(k)

        class Store(Log):
            def __getattribute__(self, k):
                if k == "x":
                    self.count = len(k)
                return super().__getattribute__(k)

        class Loop(Log):
            def __getattribute__(self, k):
                n = 0
                if k == "x":
                    for _ in super().__getattribute__("xs"):
                        n += 1
                    return n
                return super().__getattribute__(k)

        class Catch(Log):
            def __getattribute__(self, k):
                try:
                    return super().__getattribute__(k + "s")
                except AttributeError:
                    return super().__getattribute__(k)

        class Jump(Log):
            def __getattribute__(self, k):
                if k == "x" and super().__getattribute__("x") > 1:
                    return "large"
                return super().__getattribute__(k)

        class Tensor(Log):
            def __getattribute__(self, k):
                if k == "x":
                    return torch.ones(2) + len(super().__getattribute__("xs"))
                return super().__getattribute__(k)

        class Call(Log):
            def __init__(self, f=abs):
                super().__init__()
                vars(self).update(f=f)

            def __getattribute__(self, k):
                if k == "x":
                    return super().__getattribute__("f")(-3)
                return super().__getattribute__(k)

        def fn(t, a, b):
            return t, a.x, b.x, a.x, a.log, b.log

        for cls in (Append, Store, Loop, Catch, Jump, Tensor, Call):
            with self.subTest(cls=cls.__name__):

                def make():
                    b = cls()
                    vars(b).update(x=5, xs=[1, 2, 3])
                    if cls is Call:
                        vars(b).update(f=float)
                    return cls(), b

                self.check_all(fn, make)

    def test_module_missing(self):
        def fn(t, a):
            try:
                a.zz
            except AttributeError:
                t = t + 1
            return t, hasattr(a, "zz"), getattr(a, "zz", 3), hasattr(a, "w")

        self.check(fn, lambda: (Block(),))

    def test_nested_recording(self):
        # The object comes from the tuple, so its class is not in the key of
        # the outer graph: the outer graph guards it.
        def read(tx, t):
            zero = tx.ir_builder.literal(ConstantVariable(0))
            item = t.mp_subscript_impl(tx, zero)
            return op.object_generic_getattr_suppress(tx, item, "x")

        cached = m_cache.m_cached(read)
        seen = []

        def cb(ctx):
            tx = ctx._ComptimeContext__tx
            for name in ("t1", "t2", "t3", "t1"):
                seen.append(cached(tx, tx.symbolic_locals[name]).as_python_constant())

        def fn(t):
            t1, t2, t3 = (Attr(1),), (Attr(2),), (PropertyAttr(3),)
            comptime(lambda ctx: _comptime_callbacks[-1](ctx))
            return t, t1, t2, t3

        _comptime_callbacks.append(cb)
        self.addCleanup(_comptime_callbacks.pop)
        torch.compile(fn, backend="eager", fullgraph=True)(torch.ones(1))
        self.assertEqual(seen, [1, 2, 100, 1])
        ((graph, *_),) = cached.cache.values()
        self.assertIn("guard_type(v5, Attr, ", str(graph))


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
