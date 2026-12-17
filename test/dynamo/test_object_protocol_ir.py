# Owner(s): ["module: dynamo"]
"""The Dynamo IR each object_protocol function records on U* VTs.

Each test calls one protocol function on U* VTs and checks the rows it
records: the guards on the types and values it decided on, and the ops.
"""

import torch._dynamo.test_case
from torch._dynamo.testing import trace_protocol_ir as trace
from torch._dynamo.variables import object_protocol as op
from torch._dynamo.variables.base import VariableTracker
from torch._dynamo.variables.constant import ConstantVariable
from torch.testing._internal.common_utils import HardwareClassification


class ObjectProtocolIRTests(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_generic_getitem(self):
        self.assertExpectedInline(
            trace(op.generic_getitem, (1, 2, 3), -1),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
     guard_type(v0, tuple)
     guard_type(v1, int)
v2 = as_ssize_t(v1)
v3 = tuple_get(v0, v2)
     output(v3)""",
        )

    def test_generic_getitem_not_subscriptable(self):
        self.assertExpectedInline(
            trace(op.generic_getitem, 1, 0),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
     guard_type(v0, int)
     raise ObservedTypeError()""",
        )

    def test_binary_op1(self):
        self.assertExpectedInline(
            trace(op.binary_op1, 3, 4, extra=("nb_add",)),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
     guard_type(v0, int)
     guard_type(v1, int)
v2 = int_add(v0, v1)
     output(v2)""",
        )

    def test_binary_op1_reflected(self):
        # int's nb_add gives NotImplemented for a float, then float's runs.
        self.assertExpectedInline(
            trace(op.binary_op1, 3, 4.0, extra=("nb_add",)),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
     guard_type(v0, int)
     guard_type(v1, float)
v2 = float_add(v0, v1)
     output(v2)""",
        )

    def test_generic_richcompare(self):
        self.assertExpectedInline(
            trace(op.generic_richcompare, 1, 2, extra=("__lt__",)),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
     guard_type(v0, int)
     guard_type(v1, int)
v2 = int_cmp('__lt__', v0, v1)
     output(v2)""",
        )

    def test_pysequence_contains(self):
        self.assertExpectedInline(
            trace(op.pysequence_contains, [1, 2], 2),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
     guard_type(v0, list)
v2 = list_len(v0)
     guard_eq(v2, 2)
v3 = const(0)
v4 = list_get(v0, v3)
v5 = is_(v4, v1)
     guard_false(v5)
     guard_type(v4, int)
     guard_type(v1, int)
v6 = prim_cmp('__eq__', v4, v1)
     guard_false(v6)
v7 = const(1)
v8 = list_get(v0, v7)
v9 = is_(v8, v1)
     guard_true(v9)
v10 = const(True)
     output(v10)""",
        )


# The Dynamo IR the sequence and mapping functions of object_protocol record
# on U* VTs: getitem, setitem, delitem, size, length hint, repeat and contains.


# pysequence_repeat and _sq_contains run after their caller found the slot on
# the type; that lookup is the type guard of the receiver.
def repeat(tx, seq, n):
    if seq.tp_as_sequence.sq_repeat is not None:
        return op.pysequence_repeat(tx, seq, n)


def inplace_repeat(tx, seq, n):
    if seq.tp_as_sequence.sq_inplace_repeat is not None:
        return op.pysequence_inplace_repeat(tx, seq, n)


def sq_contains(tx, obj, item):
    if op._sq_contains_slot(obj) is not None:
        return op._sq_contains(obj, tx, item)


def length_hint_of_iter(tx, obj, default):
    return op.pyobject_length_hint(tx, op.generic_getiter(tx, obj), default)


class ObjectProtocolSeqMappingIRTests(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_generic_getitem_list(self):
        self.assertExpectedInline(
            trace(op.generic_getitem, [1, 2, 3], -1),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
     guard_type(v0, list)
     guard_type(v1, int)
v2 = as_ssize_t(v1)
v3 = list_get(v0, v2)
     output(v3)""",
        )

    def test_generic_getitem_dict(self):
        self.assertExpectedInline(
            trace(op.generic_getitem, {1: 2}, 1),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
     guard_type(v0, dict)
     guard_type(v1, int)
v2 = dict_get(v0, v1)
     output(v2)""",
        )

    def test_generic_getitem_str(self):
        self.assertExpectedInline(
            trace(op.generic_getitem, "abc", 1),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
     guard_type(v0, str)
     guard_type(v1, int)
v2 = as_ssize_t(v1)
v3 = str_get(v0, v2)
     output(v3)""",
        )

    def test_generic_getitem_out_of_range(self):
        self.assertExpectedInline(
            trace(op.generic_getitem, [1], 5),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
     guard_type(v0, list)
     guard_type(v1, int)
v2 = as_ssize_t(v1)
     list_get(v0, v2)
     raise ObservedIndexError()""",
        )

    def test_generic_getitem_missing_key(self):
        self.assertExpectedInline(
            trace(op.generic_getitem, {1: 2}, 3),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
     guard_type(v0, dict)
     guard_type(v1, int)
     dict_get(v0, v1)
     raise ObservedKeyError()""",
        )

    def test_generic_getitem_bad_key(self):
        self.assertExpectedInline(
            trace(op.generic_getitem, [1], "a"),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
     guard_type(v0, list)
     guard_type(v1, str)
     list_get(v0, v1)
     raise ObservedTypeError()""",
        )

    def test_pysequence_getitem(self):
        self.assertExpectedInline(
            trace(op.pysequence_getitem, [1, 2, 3], -1),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
     guard_type(v0, list)
     guard_type(v1, int)
v2 = as_ssize_t(v1)
v3 = list_get(v0, v2)
     output(v3)""",
        )

    def test_pysequence_getitem_not_sequence(self):
        self.assertExpectedInline(
            trace(op.pysequence_getitem, {1: 2}, 1),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
     guard_type(v0, dict)
     raise ObservedTypeError()""",
        )

    def test_pysequence_setitem(self):
        self.assertExpectedInline(
            trace(op.pysequence_setitem, [1, 2], -1, 5),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
v2 = input(stack[2])
     guard_type(v0, list)
     guard_type(v1, int)
v3 = as_ssize_t(v1)
     list_set(v0, v3, v2)
v4 = const(None)
     output(v4)""",
        )

    def test_pysequence_setitem_immutable(self):
        self.assertExpectedInline(
            trace(op.pysequence_setitem, (1, 2), 0, 5),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
v2 = input(stack[2])
     guard_type(v0, tuple)
     raise ObservedTypeError()""",
        )

    def test_generic_setitem_list(self):
        self.assertExpectedInline(
            trace(op.generic_setitem, [1, 2], 0, 5),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
v2 = input(stack[2])
     guard_type(v0, list)
     guard_type(v1, int)
v3 = as_ssize_t(v1)
     list_set(v0, v3, v2)
v4 = const(None)
     output(v4)""",
        )

    def test_generic_setitem_dict(self):
        self.assertExpectedInline(
            trace(op.generic_setitem, {1: 2}, 3, 4),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
v2 = input(stack[2])
     guard_type(v0, dict)
     guard_type(v1, int)
     dict_set(v0, v1, v2)
v3 = const(None)
     output(v3)""",
        )

    def test_generic_setitem_immutable(self):
        self.assertExpectedInline(
            trace(op.generic_setitem, (1, 2), 0, 5),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
v2 = input(stack[2])
     guard_type(v0, tuple)
     raise ObservedTypeError()""",
        )

    def test_pysequence_delitem(self):
        self.assertExpectedInline(
            trace(op.pysequence_delitem, [1, 2], -1),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
     guard_type(v0, list)
     guard_type(v1, int)
v2 = as_ssize_t(v1)
     list_delete(v0, v2)
v3 = const(None)
     output(v3)""",
        )

    def test_pysequence_delitem_not_sequence(self):
        self.assertExpectedInline(
            trace(op.pysequence_delitem, {1: 2}, 1),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
     guard_type(v0, dict)
     raise ObservedTypeError()""",
        )

    def test_generic_delitem_list(self):
        self.assertExpectedInline(
            trace(op.generic_delitem, [1, 2], 0),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
     guard_type(v0, list)
     guard_type(v1, int)
v2 = as_ssize_t(v1)
     list_delete(v0, v2)
v3 = const(None)
     output(v3)""",
        )

    def test_generic_delitem_dict(self):
        self.assertExpectedInline(
            trace(op.generic_delitem, {1: 2}, 1),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
     guard_type(v0, dict)
     guard_type(v1, int)
     dict_delete(v0, v1)
v2 = const(None)
     output(v2)""",
        )

    def test_generic_delitem_index_overflow(self):
        # PyNumber_AsSsize_t raises IndexError before the slot lookup.
        self.assertExpectedInline(
            trace(op.generic_delitem, (1, 2), 2**63),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
     guard_type(v0, tuple)
     guard_type(v1, int)
     as_ssize_t(v1)
     raise ObservedIndexError()""",
        )

    def test_generic_delitem_immutable(self):
        # PyObject_DelItem converts the index before it finds no slot.
        self.assertExpectedInline(
            trace(op.generic_delitem, (1, 2), 0),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
     guard_type(v0, tuple)
     guard_type(v1, int)
v2 = as_ssize_t(v1)
     raise ObservedTypeError()""",
        )

    def test_pymapping_size(self):
        self.assertExpectedInline(
            trace(op.pymapping_size, {1: 2}),
            """\
v0 = input(stack[0])
     guard_type(v0, dict)
v1 = dict_len(v0)
     output(v1)""",
        )

    def test_pymapping_size_no_len(self):
        self.assertExpectedInline(
            trace(op.pymapping_size, 1),
            """\
v0 = input(stack[0])
     guard_type(v0, int)
     raise ObservedTypeError()""",
        )

    def test_generic_size(self):
        self.assertExpectedInline(
            trace(op.generic_size, {1, 2}),
            """\
v0 = input(stack[0])
     guard_type(v0, set)
v1 = set_len(v0)
     output(v1)""",
        )

    def test_generic_size_no_len(self):
        self.assertExpectedInline(
            trace(op.generic_size, 1.0),
            """\
v0 = input(stack[0])
     guard_type(v0, float)
     raise ObservedTypeError()""",
        )

    def test_pyobject_length_hint_len(self):
        self.assertExpectedInline(
            trace(op.pyobject_length_hint, [1, 2], extra=(5,)),
            """\
v0 = input(stack[0])
     guard_type(v0, list)
v1 = list_len(v0)
     output(v1)""",
        )

    def test_pyobject_length_hint_default(self):
        self.assertExpectedInline(
            trace(op.pyobject_length_hint, 1, extra=(5,)),
            """\
v0 = input(stack[0])
     guard_type(v0, int)
v1 = const(5)
     output(v1)""",
        )

    def test_pyobject_length_hint_method(self):
        self.assertExpectedInline(
            trace(length_hint_of_iter, "ab", extra=(5,)),
            """\
v0 = input(stack[0])
     guard_type(v0, str)
v1 = str_isascii(v0)
     guard_true(v1)
v2 = str_iter(v0)
v3 = striter_len(v2)
v4 = const(0)
v5 = int_cmp('__lt__', v3, v4)
     guard_false(v5)
v6 = const(9223372036854775807)
v7 = int_cmp('__le__', v3, v6)
     guard_true(v7)
     output(v3)""",
        )

    def test_pysequence_repeat(self):
        self.assertExpectedInline(
            trace(repeat, [1], 3),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
     guard_type(v0, list)
     guard_type(v1, int)
v2 = as_ssize_t(v1, OverflowError)
v3 = list_repeat(v0, v2)
     output(v3)""",
        )

    def test_pysequence_repeat_not_index(self):
        self.assertExpectedInline(
            trace(repeat, [1], "a"),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
     guard_type(v0, list)
     guard_type(v1, str)
     raise ObservedTypeError()""",
        )

    def test_pysequence_repeat_overflow(self):
        self.assertExpectedInline(
            trace(repeat, "a", 2**63),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
     guard_type(v0, str)
     guard_type(v1, int)
     as_ssize_t(v1, OverflowError)
     raise ObservedOverflowError()""",
        )

    def test_pysequence_inplace_repeat(self):
        self.assertExpectedInline(
            trace(inplace_repeat, [1], 3),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
     guard_type(v0, list)
     guard_type(v1, int)
v2 = as_ssize_t(v1, OverflowError)
     list_repeat_inplace(v0, v2)
     output(v0)""",
        )

    def test_pysequence_contains_dict(self):
        self.assertExpectedInline(
            trace(op.pysequence_contains, {1: 2}, 1),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
     guard_type(v0, dict)
     guard_type(v1, int)
v2 = dict_contains(v0, v1)
     output(v2)""",
        )

    def test_pysequence_contains_str(self):
        self.assertExpectedInline(
            trace(op.pysequence_contains, "abc", "b"),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
     guard_type(v0, str)
     guard_type(v1, str)
v2 = str_contains(v0, v1)
     output(v2)""",
        )

    def test_pysequence_contains_not_iterable(self):
        self.assertExpectedInline(
            trace(op.pysequence_contains, 1, 1),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
     guard_type(v0, int)
     raise ObservedTypeError()""",
        )

    def test_sq_contains(self):
        self.assertExpectedInline(
            trace(sq_contains, (1, 2), 2),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
     guard_type(v0, tuple)
v2 = tuple_len(v0)
     guard_eq(v2, 2)
v3 = const(0)
v4 = tuple_get(v0, v3)
v5 = is_(v4, v1)
     guard_false(v5)
     guard_type(v4, int)
     guard_type(v1, int)
v6 = prim_cmp('__eq__', v4, v1)
     guard_false(v6)
v7 = const(1)
v8 = tuple_get(v0, v7)
v9 = is_(v8, v1)
     guard_true(v9)
v10 = const(True)
     output(v10)""",
        )

    def test_mappingproxy_check_mapping(self):
        self.assertExpectedInline(
            trace(op.mappingproxy_check_mapping, {1: 2}),
            """\
v0 = input(stack[0])
     guard_type(v0, dict)""",
        )

    def test_mappingproxy_check_mapping_not_mapping(self):
        self.assertExpectedInline(
            trace(op.mappingproxy_check_mapping, [1]),
            """\
v0 = input(stack[0])
     guard_type(v0, list)
     raise ObservedTypeError()""",
        )


# The Dynamo IR the number functions of object_protocol record on U* VTs.


def as_value(fn):
    # fn gives a Python value, which its caller uses at compile time: the
    # trace shows the guards it needs, then the value as a const.
    return lambda tx, x: ConstantVariable.create(fn(tx, x))


class ObjectProtocolNumbersIRTests(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_pynumber_int(self):
        self.assertExpectedInline(
            trace(op.pynumber_int, 3),
            """\
v0 = input(stack[0])
     guard_type(v0, int)
     output(v0)""",
        )

    def test_pynumber_int_nb_int(self):
        self.assertExpectedInline(
            trace(op.pynumber_int, 2.5),
            """\
v0 = input(stack[0])
     guard_type(v0, float)
v1 = to_int(v0)
     output(v1)""",
        )

    def test_pynumber_int_str(self):
        self.assertExpectedInline(
            trace(op.pynumber_int, "12"),
            """\
v0 = input(stack[0])
     guard_type(v0, str)
v1 = to_int(v0)
     output(v1)""",
        )

    def test_pynumber_int_bad_str(self):
        self.assertExpectedInline(
            trace(op.pynumber_int, "x"),
            """\
v0 = input(stack[0])
     guard_type(v0, str)
     to_int(v0)
     raise ObservedValueError()""",
        )

    def test_pynumber_int_type_error(self):
        self.assertExpectedInline(
            trace(op.pynumber_int, [1]),
            """\
v0 = input(stack[0])
     guard_type(v0, list)
     raise ObservedTypeError()""",
        )

    def test_pylong_from_base(self):
        self.assertExpectedInline(
            trace(op.pylong_from_base, "ff", 16),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
     guard_type(v1, int)
     guard_type(v0, str)
v2 = str_to_int(v0, v1)
     output(v2)""",
        )

    def test_pylong_from_base_bad_base(self):
        self.assertExpectedInline(
            trace(op.pylong_from_base, "ff", 1),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
     guard_type(v1, int)
     guard_type(v0, str)
     str_to_int(v0, v1)
     raise ObservedValueError()""",
        )

    def test_pylong_from_base_non_str(self):
        self.assertExpectedInline(
            trace(op.pylong_from_base, 1.0, 10),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
     guard_type(v1, int)
     guard_type(v0, float)
     guard_eq(v1, 10)
     raise ObservedTypeError()""",
        )

    def test_pynumber_float(self):
        self.assertExpectedInline(
            trace(op.pynumber_float, 3.5),
            """\
v0 = input(stack[0])
     guard_type(v0, float)
     output(v0)""",
        )

    def test_pynumber_float_nb_float(self):
        self.assertExpectedInline(
            trace(op.pynumber_float, 3),
            """\
v0 = input(stack[0])
     guard_type(v0, int)
v1 = to_float(v0)
     output(v1)""",
        )

    def test_pynumber_float_str(self):
        self.assertExpectedInline(
            trace(op.pynumber_float, "1.5"),
            """\
v0 = input(stack[0])
     guard_type(v0, str)
v1 = to_float(v0)
     output(v1)""",
        )

    def test_pynumber_float_type_error(self):
        self.assertExpectedInline(
            trace(op.pynumber_float, [1]),
            """\
v0 = input(stack[0])
     guard_type(v0, list)
     raise ObservedTypeError()""",
        )

    def test_pyfloat_as_double_macro(self):
        macro = lambda tx, x: op.pyfloat_as_double_macro(x)  # noqa: E731
        self.assertExpectedInline(
            trace(as_value(macro), 1.5),
            """\
v0 = input(stack[0])
     guard_eq(v0, 1.5)
v1 = const(1.5)
     output(v1)""",
        )

    def test_pyfloat_as_double(self):
        self.assertExpectedInline(
            trace(op.pyfloat_as_double, 3),
            """\
v0 = input(stack[0])
     guard_type(v0, int)
v1 = to_float(v0)
     output(v1)""",
        )

    def test_pyfloat_as_double_type_error(self):
        self.assertExpectedInline(
            trace(op.pyfloat_as_double, "x"),
            """\
v0 = input(stack[0])
     guard_type(v0, str)
     raise ObservedTypeError()""",
        )

    def test_getindex(self):
        self.assertExpectedInline(
            trace(op.getindex, [1, 2, 3], -1),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
     guard_type(v1, int)
v2 = as_ssize_t(v1, OverflowError)
v3 = const(0)
v4 = int_cmp('__lt__', v2, v3)
     guard_true(v4)
     guard_type(v0, list)
v5 = list_len(v0)
v6 = int_add(v2, v5)
     output(v6)""",
        )

    def test_getindex_nonnegative(self):
        self.assertExpectedInline(
            trace(op.getindex, [1, 2, 3], 1),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
     guard_type(v1, int)
v2 = as_ssize_t(v1, OverflowError)
v3 = const(0)
v4 = int_cmp('__lt__', v2, v3)
     guard_false(v4)
     output(v2)""",
        )

    def test_getindex_overflow(self):
        self.assertExpectedInline(
            trace(op.getindex, [1, 2, 3], 2**70),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
     guard_type(v1, int)
     as_ssize_t(v1, OverflowError)
     raise ObservedOverflowError()""",
        )

    def test_pylong_as_double(self):
        self.assertExpectedInline(
            trace(as_value(op.pylong_as_double), 3),
            """\
v0 = input(stack[0])
     guard_type(v0, int)
     guard_eq(v0, 3)
v1 = const(3.0)
     output(v1)""",
        )

    def test_pylong_as_ssize_t(self):
        self.assertExpectedInline(
            trace(as_value(op.pylong_as_ssize_t), 3),
            """\
v0 = input(stack[0])
     guard_type(v0, int)
     guard_eq(v0, 3)
v1 = const(3)
     output(v1)""",
        )

    def test_pynumber_as_ssize_t(self):
        self.assertExpectedInline(
            trace(op.pynumber_as_ssize_t, 5),
            """\
v0 = input(stack[0])
     guard_type(v0, int)
v1 = as_ssize_t(v0)
     output(v1)""",
        )

    def test_pynumber_as_ssize_t_index_error(self):
        self.assertExpectedInline(
            trace(op.pynumber_as_ssize_t, 2**70),
            """\
v0 = input(stack[0])
     guard_type(v0, int)
     as_ssize_t(v0)
     raise ObservedIndexError()""",
        )

    def test_pynumber_as_ssize_t_overflow_error(self):
        self.assertExpectedInline(
            trace(op.pynumber_as_ssize_t, -(2**70), extra=(OverflowError,)),
            """\
v0 = input(stack[0])
     guard_type(v0, int)
     as_ssize_t(v0, OverflowError)
     raise ObservedOverflowError()""",
        )

    def test_pynumber_as_ssize_t_clip(self):
        self.assertExpectedInline(
            trace(op.pynumber_as_ssize_t, 2**70, extra=(None,)),
            """\
v0 = input(stack[0])
     guard_type(v0, int)
v1 = as_ssize_t(v0, None)
     output(v1)""",
        )

    def test_pynumber_index(self):
        self.assertExpectedInline(
            trace(op.pynumber_index, True),
            """\
v0 = input(stack[0])
     guard_type(v0, bool)
v1 = to_int(v0)
     output(v1)""",
        )

    def test_pynumber_index_type_error(self):
        self.assertExpectedInline(
            trace(op.pynumber_index, 1.0),
            """\
v0 = input(stack[0])
     guard_type(v0, float)
     raise ObservedTypeError()""",
        )

    def test_pynumber_tobase(self):
        self.assertExpectedInline(
            trace(op.pynumber_tobase, 255, extra=(16,)),
            """\
v0 = input(stack[0])
     guard_type(v0, int)
v1 = int_tobase(v0, 16)
     output(v1)""",
        )

    def test_pynumber_tobase_type_error(self):
        self.assertExpectedInline(
            trace(op.pynumber_tobase, 1.0, extra=(2,)),
            """\
v0 = input(stack[0])
     guard_type(v0, float)
     raise ObservedTypeError()""",
        )

    def test_pynumber_negative(self):
        self.assertExpectedInline(
            trace(op.pynumber_negative, 3),
            """\
v0 = input(stack[0])
     guard_type(v0, int)
v1 = int_neg(v0)
     output(v1)""",
        )

    def test_pynumber_negative_type_error(self):
        self.assertExpectedInline(
            trace(op.pynumber_negative, "a"),
            """\
v0 = input(stack[0])
     guard_type(v0, str)
     raise ObservedTypeError()""",
        )

    def test_pynumber_positive(self):
        self.assertExpectedInline(
            trace(op.pynumber_positive, 3.0),
            """\
v0 = input(stack[0])
     guard_type(v0, float)
v1 = float_pos(v0)
     output(v1)""",
        )

    def test_pynumber_absolute(self):
        self.assertExpectedInline(
            trace(op.pynumber_absolute, -3),
            """\
v0 = input(stack[0])
     guard_type(v0, int)
v1 = int_abs(v0)
     output(v1)""",
        )

    def test_pynumber_invert(self):
        self.assertExpectedInline(
            trace(op.pynumber_invert, 3),
            """\
v0 = input(stack[0])
     guard_type(v0, int)
v1 = int_invert(v0)
     output(v1)""",
        )

    def test_pynumber_invert_type_error(self):
        self.assertExpectedInline(
            trace(op.pynumber_invert, 3.0),
            """\
v0 = input(stack[0])
     guard_type(v0, float)
     raise ObservedTypeError()""",
        )


# The Dynamo IR the binary-operator protocol functions record on U* VTs.


def pow3(tx, v, w, z):
    return op.ternary_op(tx, v, w, z, "nb_power", "** or pow()")


def ipow3(tx, v, w, z):
    return op.ternary_iop(tx, v, w, z, "nb_inplace_power", "nb_power", "**=")


class BinaryProtocolIRTests(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_binary_op1_not_implemented(self):
        # Both slots give NotImplemented: a constant, no row.
        self.assertExpectedInline(
            trace(op.binary_op1, 1, "a", extra=("nb_add",)),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
     guard_type(v0, int)
     guard_type(v1, str)
     output(ConstantVariable)""",
        )

    def test_binary_op(self):
        self.assertExpectedInline(
            trace(op.binary_op, 3, 4, extra=("nb_subtract", "-")),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
     guard_type(v0, int)
     guard_type(v1, int)
v2 = int_sub(v0, v1)
     output(v2)""",
        )

    def test_binary_op_type_error(self):
        self.assertExpectedInline(
            trace(op.binary_op, 3, "a", extra=("nb_subtract", "-")),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
     guard_type(v0, int)
     guard_type(v1, str)
     raise ObservedTypeError()""",
        )

    def test_ternary_op(self):
        self.assertExpectedInline(
            trace(op.ternary_op, 2, -1, extra=(None, "nb_power", "** or pow()")),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
     guard_type(v0, int)
     guard_type(v1, int)
v2 = int_pow(v0, v1)
     output(v2)""",
        )

    def test_ternary_op_modulus(self):
        self.assertExpectedInline(
            trace(pow3, 2, 3, 5),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
v2 = input(stack[2])
     guard_type(v0, int)
     guard_type(v1, int)
     guard_type(v2, int)
v3 = int_powmod(v0, v1, v2)
     output(v3)""",
        )

    def test_ternary_op_modulus_none(self):
        self.assertExpectedInline(
            trace(pow3, 2, 3, None),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
v2 = input(stack[2])
     guard_type(v0, int)
     guard_type(v1, int)
     guard_type(v2, NoneType)
v3 = int_pow(v0, v1)
     output(v3)""",
        )

    def test_ternary_op_modulus_zero(self):
        self.assertExpectedInline(
            trace(pow3, 2, 3, 0),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
v2 = input(stack[2])
     guard_type(v0, int)
     guard_type(v1, int)
     guard_type(v2, int)
     int_powmod(v0, v1, v2)
     raise ObservedValueError()""",
        )

    def test_ternary_op_float_modulus(self):
        # int's slot gives NotImplemented for a float modulus; float's slot,
        # tried as the modulus's, raises TypeError.
        self.assertExpectedInline(
            trace(pow3, 2, 3, 5.0),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
v2 = input(stack[2])
     guard_type(v0, int)
     guard_type(v1, int)
     guard_type(v2, float)
     raise ObservedTypeError()""",
        )

    def test_ternary_op_type_error(self):
        self.assertExpectedInline(
            trace(pow3, 2, "a", 5),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
v2 = input(stack[2])
     guard_type(v0, int)
     guard_type(v1, str)
     guard_type(v2, int)
     raise ObservedTypeError()""",
        )

    def test_ternary_iop(self):
        # int has no nb_inplace_power: falls back to nb_power.
        self.assertExpectedInline(
            trace(ipow3, 2, 3, 5),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
v2 = input(stack[2])
     guard_type(v0, int)
     guard_type(v1, int)
     guard_type(v2, int)
v3 = int_powmod(v0, v1, v2)
     output(v3)""",
        )

    def test_binary_iop1(self):
        self.assertExpectedInline(
            trace(op.binary_iop1, {1}, {2}, extra=("nb_inplace_or", "nb_or")),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
     guard_type(v0, set)
     guard_type(v1, set)
     set_update(v0, v1)
     output(v0)""",
        )

    def test_binary_iop1_fallback(self):
        self.assertExpectedInline(
            trace(op.binary_iop1, 2, 3, extra=("nb_inplace_add", "nb_add")),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
     guard_type(v0, int)
     guard_type(v1, int)
v2 = int_add(v0, v1)
     output(v2)""",
        )

    def test_binary_iop_type_error(self):
        self.assertExpectedInline(
            trace(op.binary_iop, 1, "a", extra=("nb_inplace_or", "nb_or", "|=")),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
     guard_type(v0, int)
     guard_type(v1, str)
     raise ObservedTypeError()""",
        )

    def test_pynumber_add_list(self):
        self.assertExpectedInline(
            trace(op.pynumber_add, [1], [2]),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
     guard_type(v0, list)
     guard_type(v1, list)
v2 = list_concat(v0, v1)
     output(v2)""",
        )

    def test_pynumber_add_tuple(self):
        self.assertExpectedInline(
            trace(op.pynumber_add, (1,), (2,)),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
     guard_type(v0, tuple)
     guard_type(v1, tuple)
v2 = tuple_concat(v0, v1)
     output(v2)""",
        )

    def test_pynumber_add_str(self):
        self.assertExpectedInline(
            trace(op.pynumber_add, "a", "b"),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
     guard_type(v0, str)
     guard_type(v1, str)
v2 = str_concat(v0, v1)
     output(v2)""",
        )

    def test_pynumber_add_list_tuple(self):
        # list_concat raises TypeError for a non-list.
        self.assertExpectedInline(
            trace(op.pynumber_add, [1], (2,)),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
     guard_type(v0, list)
     guard_type(v1, tuple)
     raise ObservedTypeError()""",
        )

    def test_pynumber_add_type_error(self):
        self.assertExpectedInline(
            trace(op.pynumber_add, 1, "b"),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
     guard_type(v0, int)
     guard_type(v1, str)
     raise ObservedTypeError()""",
        )

    def test_pynumber_inplace_add(self):
        # list += mutates the list and gives the list itself.
        self.assertExpectedInline(
            trace(op.pynumber_inplace_add, [1], (2,)),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
     guard_type(v0, list)
     guard_type(v1, tuple)
     list_extend(v0, v1)
     output(v0)""",
        )

    def test_pynumber_inplace_add_tuple(self):
        # tuple has no sq_inplace_concat: falls back to sq_concat.
        self.assertExpectedInline(
            trace(op.pynumber_inplace_add, (1,), (2,)),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
     guard_type(v0, tuple)
     guard_type(v1, tuple)
v2 = tuple_concat(v0, v1)
     output(v2)""",
        )

    def test_pynumber_multiply_tuple(self):
        self.assertExpectedInline(
            trace(op.pynumber_multiply, (1, 2), 2),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
     guard_type(v0, tuple)
     guard_type(v1, int)
v2 = as_ssize_t(v1, OverflowError)
v3 = tuple_repeat(v0, v2)
     output(v3)""",
        )

    def test_pynumber_multiply_str(self):
        # A bool count goes through PyNumber_Index first.
        self.assertExpectedInline(
            trace(op.pynumber_multiply, "ab", True),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
     guard_type(v0, str)
     guard_type(v1, bool)
v2 = to_int(v1)
v3 = as_ssize_t(v2, OverflowError)
v4 = str_repeat(v0, v3)
     output(v4)""",
        )

    def test_pynumber_multiply_reflected(self):
        self.assertExpectedInline(
            trace(op.pynumber_multiply, 2, [1]),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
     guard_type(v0, int)
     guard_type(v1, list)
v2 = as_ssize_t(v0, OverflowError)
v3 = list_repeat(v1, v2)
     output(v3)""",
        )

    def test_pynumber_multiply_overflow(self):
        self.assertExpectedInline(
            trace(op.pynumber_multiply, [1], 2**70),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
     guard_type(v0, list)
     guard_type(v1, int)
     as_ssize_t(v1, OverflowError)
     raise ObservedOverflowError()""",
        )

    def test_pynumber_multiply_type_error(self):
        self.assertExpectedInline(
            trace(op.pynumber_multiply, [1], 2.0),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
     guard_type(v0, list)
     guard_type(v1, float)
     raise ObservedTypeError()""",
        )

    def test_pynumber_inplace_multiply(self):
        self.assertExpectedInline(
            trace(op.pynumber_inplace_multiply, [1], 2),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
     guard_type(v0, list)
     guard_type(v1, int)
v2 = as_ssize_t(v1, OverflowError)
     list_repeat_inplace(v0, v2)
     output(v0)""",
        )

    def test_pynumber_inplace_multiply_tuple(self):
        self.assertExpectedInline(
            trace(op.pynumber_inplace_multiply, (1,), 2),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
     guard_type(v0, tuple)
     guard_type(v1, int)
v2 = as_ssize_t(v1, OverflowError)
v3 = tuple_repeat(v0, v2)
     output(v3)""",
        )

    def test_pynumber_matrix_multiply(self):
        self.assertExpectedInline(
            trace(op.pynumber_matrix_multiply, 1, 2),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
     guard_type(v0, int)
     guard_type(v1, int)
     raise ObservedTypeError()""",
        )

    def test_pynumber_inplace_matrix_multiply(self):
        self.assertExpectedInline(
            trace(op.pynumber_inplace_matrix_multiply, [1], [2]),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
     guard_type(v0, list)
     guard_type(v1, list)
     raise ObservedTypeError()""",
        )

    def test_slot_wrapper_mul(self):
        self.assertExpectedInline(
            trace(op.slot_wrapper_mul, [1], 2),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
     guard_type(v0, list)
     guard_type(v1, int)
v2 = as_ssize_t(v1, OverflowError)
v3 = list_repeat(v0, v2)
     output(v3)""",
        )

    def test_slot_wrapper_mul_reverse(self):
        self.assertExpectedInline(
            trace(op.slot_wrapper_mul, 2, 3, extra=(True,)),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
     guard_type(v0, int)
     guard_type(v1, int)
v2 = int_mul(v1, v0)
     output(v2)""",
        )

    def test_slot_wrapper_mul_type_error(self):
        self.assertExpectedInline(
            trace(op.slot_wrapper_mul, None, 3),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
     guard_type(v0, NoneType)
     guard_type(v1, int)
     raise ObservedTypeError()""",
        )

    def test_slot_wrapper_imul(self):
        self.assertExpectedInline(
            trace(op.slot_wrapper_imul, [1], 2),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
     guard_type(v0, list)
     guard_type(v1, int)
v2 = as_ssize_t(v1, OverflowError)
     list_repeat_inplace(v0, v2)
     output(v0)""",
        )

    def test_slot_wrapper_add(self):
        self.assertExpectedInline(
            trace(op.slot_wrapper_add, [1], [2]),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
     guard_type(v0, list)
     guard_type(v1, list)
v2 = list_concat(v0, v1)
     output(v2)""",
        )

    def test_slot_wrapper_add_reverse(self):
        # sq_concat backs only __add__: list.__radd__ does not exist.
        self.assertExpectedInline(
            trace(op.slot_wrapper_add, [1], [2], extra=(True,)),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
     guard_type(v0, list)
     guard_type(v1, list)
     raise ObservedTypeError()""",
        )

    def test_slot_wrapper_iadd(self):
        self.assertExpectedInline(
            trace(op.slot_wrapper_iadd, [1], [2]),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
     guard_type(v0, list)
     guard_type(v1, list)
     list_extend(v0, v1)
     output(v0)""",
        )

    def test_is_nb_not_implemented(self):
        # The NotImplemented of int's nb_add follows from the guard on the
        # other operand's type, so the decision adds no row.
        def proto(tx, v, w):
            return op.is_nb_not_implemented(v.nb_add_impl(tx, w))

        self.assertExpectedInline(
            trace(proto, 3, 4.0),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
     guard_type(v1, float)
     output(bool)""",
        )

    def test_is_not_implemented(self):
        self.assertExpectedInline(
            trace(lambda tx, r: op._is_not_implemented(r), NotImplemented),
            """\
v0 = input(stack[0])
     guard_eq(v0, NotImplemented)
     output(bool)""",
        )

    def test_is_python_subtype(self):
        self.assertExpectedInline(
            trace(lambda tx, w, v: op.is_python_subtype(w, v), True, 1),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
     guard_type(v1, int)
     guard_type(v0, bool)
     output(bool)""",
        )

    def test_binop_type_error(self):
        self.assertExpectedInline(
            trace(op.binop_type_error, 1, "a", extra=("+",)),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
     guard_type(v0, int)
     guard_type(v1, str)
     raise ObservedTypeError()""",
        )


# The Dynamo IR the compare, truth, repr/str/format and hash functions of
# object_protocol record on U* VTs.


def identity(tx, a, b):
    return op.vt_identity_compare(a, b)


def hash_impl(tx, a):
    h, is_fake = op.generic_hash_impl(tx, a)
    if is_fake:
        raise AssertionError("expected a hash that is not an id")
    return ConstantVariable.create(h)


class ObjectProtocolCompareIRTests(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_vt_identity_compare(self):
        self.assertExpectedInline(
            trace(identity, 1, 2),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
     guard_type(v0, int)
     guard_type(v1, int)
v2 = is_(v0, v1)
     output(v2)""",
        )

    def test_vt_identity_compare_types_differ(self):
        self.assertExpectedInline(
            trace(identity, 1, "a"),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
     guard_type(v0, int)
     guard_type(v1, str)
v2 = const(False)
     output(v2)""",
        )

    def test_vt_identity_compare_singleton(self):
        self.assertExpectedInline(
            trace(identity, None, None),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
     guard_type(v0, NoneType)
     guard_type(v1, NoneType)
v2 = const(True)
     output(v2)""",
        )

    def test_generic_is_true(self):
        # No nb_bool: the truth of the length, like `len > 0`.
        self.assertExpectedInline(
            trace(op.generic_is_true, []),
            """\
v0 = input(stack[0])
     guard_type(v0, list)
v1 = list_len(v0)
v2 = truth(v1)
     output(v2)""",
        )

    def test_generic_is_true_dict(self):
        self.assertExpectedInline(
            trace(op.generic_is_true, {1: 2}),
            """\
v0 = input(stack[0])
     guard_type(v0, dict)
v1 = dict_len(v0)
v2 = truth(v1)
     output(v2)""",
        )

    def test_generic_is_true_nb_bool(self):
        self.assertExpectedInline(
            trace(op.generic_is_true, 0),
            """\
v0 = input(stack[0])
     guard_type(v0, int)
v1 = truth(v0)
     output(v1)""",
        )

    def test_generic_is_true_none(self):
        self.assertExpectedInline(
            trace(op.generic_is_true, None),
            """\
v0 = input(stack[0])
     guard_type(v0, NoneType)
v1 = truth(v0)
     output(v1)""",
        )

    def test_generic_repr(self):
        self.assertExpectedInline(
            trace(op.generic_repr, [1, "a"]),
            """\
v0 = input(stack[0])
     guard_type(v0, list)
v1 = list_len(v0)
     guard_eq(v1, 2)
v2 = const(0)
v3 = list_get(v0, v2)
     guard_type(v3, int)
v4 = const(1)
v5 = list_get(v0, v4)
     guard_type(v5, str)
v6 = container_repr(v0)
     output(v6)""",
        )

    def test_generic_repr_primitive(self):
        self.assertExpectedInline(
            trace(op.generic_repr, 1.5),
            """\
v0 = input(stack[0])
     guard_type(v0, float)
v1 = repr(v0)
     output(v1)""",
        )

    def test_generic_str(self):
        self.assertExpectedInline(
            trace(op.generic_str, {1: "a"}),
            """\
v0 = input(stack[0])
     guard_type(v0, dict)
v1 = dict_len(v0)
     guard_eq(v1, 1)
v2 = const(0)
v3 = dict_item_at(v0, v2)
v4 = tuple_len(v3)
     guard_eq(v4, 2)
v5 = const(0)
v6 = tuple_get(v3, v5)
     guard_type(v6, int)
v7 = const(1)
v8 = tuple_get(v3, v7)
     guard_type(v8, str)
v9 = container_repr(v0)
     output(v9)""",
        )

    def test_generic_str_of_str(self):
        self.assertExpectedInline(
            trace(op.generic_str, "a"),
            """\
v0 = input(stack[0])
     guard_type(v0, str)
     output(v0)""",
        )

    def test_object_format(self):
        self.assertExpectedInline(
            trace(op.object_format, (1,), ""),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
     guard_type(v1, str)
v2 = truth(v1)
     guard_false(v2)
     guard_type(v0, tuple)
v3 = tuple_len(v0)
     guard_eq(v3, 1)
v4 = const(0)
v5 = tuple_get(v0, v4)
     guard_type(v5, int)
v6 = container_repr(v0)
     output(v6)""",
        )

    def test_object_format_spec(self):
        self.assertExpectedInline(
            trace(op.object_format, (1,), "x"),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
     guard_type(v1, str)
v2 = truth(v1)
     guard_true(v2)
     guard_type(v0, tuple)
     raise ObservedTypeError()""",
        )

    def test_pyobject_format(self):
        self.assertExpectedInline(
            trace(op.pyobject_format, 1, ""),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
     guard_type(v1, str)
v2 = truth(v1)
     guard_false(v2)
     guard_type(v0, int)
v3 = repr(v0)
     output(v3)""",
        )

    def test_python_constant_richcompare_impl(self):
        # Only old VTs use it as their slot; a U operand is read with a guard.
        def proto(tx, a, b):
            return op.python_constant_richcompare_impl(a, tx, b, "__lt__")

        self.assertExpectedInline(
            trace(proto, 1, 2),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
     guard_eq(v0, 1)
     guard_eq(v1, 2)
     output(BoolConstantVariable)""",
        )

    def test_generic_richcompare_list_eq(self):
        self.assertExpectedInline(
            trace(op.generic_richcompare, [1, 2], [1, 3], extra=("__eq__",)),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
     guard_type(v0, list)
     guard_type(v1, list)
v2 = list_len(v0)
     guard_eq(v2, 2)
v3 = list_len(v1)
     guard_eq(v3, 2)
v4 = const(0)
v5 = list_get(v0, v4)
v6 = const(0)
v7 = list_get(v1, v6)
v8 = is_(v5, v7)
     guard_true(v8)
v9 = const(1)
v10 = list_get(v0, v9)
v11 = const(1)
v12 = list_get(v1, v11)
v13 = is_(v10, v12)
     guard_false(v13)
     guard_type(v10, int)
     guard_type(v12, int)
v14 = prim_cmp('__eq__', v10, v12)
     guard_false(v14)
v15 = const(False)
     output(v15)""",
        )

    def test_generic_richcompare_tuple_lt(self):
        self.assertExpectedInline(
            trace(op.generic_richcompare, (1, 2), (1, 3), extra=("__lt__",)),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
     guard_type(v0, tuple)
     guard_type(v1, tuple)
v2 = tuple_len(v0)
     guard_eq(v2, 2)
v3 = tuple_len(v1)
     guard_eq(v3, 2)
v4 = const(0)
v5 = tuple_get(v0, v4)
v6 = const(0)
v7 = tuple_get(v1, v6)
v8 = is_(v5, v7)
     guard_true(v8)
v9 = const(1)
v10 = tuple_get(v0, v9)
v11 = const(1)
v12 = tuple_get(v1, v11)
v13 = is_(v10, v12)
     guard_false(v13)
     guard_type(v10, int)
     guard_type(v12, int)
v14 = prim_cmp('__eq__', v10, v12)
     guard_false(v14)
v15 = prim_cmp('__lt__', v10, v12)
     output(v15)""",
        )

    def test_generic_richcompare_int_float(self):
        self.assertExpectedInline(
            trace(op.generic_richcompare, 1, 2.0, extra=("__lt__",)),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
     guard_type(v0, int)
     guard_type(v1, float)
v2 = float_cmp('__gt__', v1, v0)
     output(v2)""",
        )

    def test_generic_richcompare_str(self):
        self.assertExpectedInline(
            trace(op.generic_richcompare, "a", "b", extra=("__ge__",)),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
     guard_type(v0, str)
     guard_type(v1, str)
v2 = str_cmp('__ge__', v0, v1)
     output(v2)""",
        )

    def test_generic_richcompare_identity_fallback_eq(self):
        # Both slots give NotImplemented: `==` falls back to `is`.
        self.assertExpectedInline(
            trace(op.generic_richcompare, 1, "a", extra=("__eq__",)),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
     guard_type(v0, int)
     guard_type(v1, str)
v2 = const(False)
     output(v2)""",
        )

    def test_generic_richcompare_identity_fallback_ne(self):
        self.assertExpectedInline(
            trace(op.generic_richcompare, 1, "a", extra=("__ne__",)),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
     guard_type(v0, int)
     guard_type(v1, str)
v2 = const(True)
     output(v2)""",
        )

    def test_generic_richcompare_none(self):
        self.assertExpectedInline(
            trace(op.generic_richcompare, None, None, extra=("__eq__",)),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
     guard_type(v0, NoneType)
     guard_type(v1, NoneType)
v2 = const(True)
     output(v2)""",
        )

    def test_generic_richcompare_unordered(self):
        self.assertExpectedInline(
            trace(op.generic_richcompare, 1, "a", extra=("__lt__",)),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
     guard_type(v0, int)
     guard_type(v1, str)
     raise ObservedTypeError()""",
        )

    def test_generic_richcompare_bool(self):
        self.assertExpectedInline(
            trace(op.generic_richcompare_bool, 1.0, 2.0, extra=("__ne__",)),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
     guard_type(v0, float)
     guard_type(v1, float)
v2 = is_(v0, v1)
     guard_false(v2)
v3 = float_cmp('__ne__', v0, v1)
     output(v3)""",
        )

    def test_generic_richcompare_bool_same(self):
        self.assertExpectedInline(
            trace(op.generic_richcompare_bool, 1, 1, extra=("__eq__",)),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
     guard_type(v0, int)
     guard_type(v1, int)
v2 = is_(v0, v1)
     guard_true(v2)
v3 = const(True)
     output(v3)""",
        )

    # str hashes are salted per process: the values here are ints and floats.

    def test_generic_hash_impl(self):
        self.assertExpectedInline(
            trace(hash_impl, (1, 2.5)),
            """\
v0 = input(stack[0])
     guard_type(v0, tuple)
v1 = tuple_len(v0)
     guard_eq(v1, 2)
v2 = const(0)
v3 = tuple_get(v0, v2)
     guard_type(v3, int)
v4 = const(1)
v5 = tuple_get(v0, v4)
     guard_type(v5, float)
v6 = hash(v0)
     guard_eq(v6, 396935360214441795)
     output(IntConstantVariable)""",
        )

    def test_generic_hash(self):
        self.assertExpectedInline(
            trace(op.generic_hash, 3),
            """\
v0 = input(stack[0])
     guard_type(v0, int)
     guard_eq(v0, 3)
v1 = const(3)
     output(v1)""",
        )

    def test_generic_hash_tuple(self):
        self.assertExpectedInline(
            trace(op.generic_hash, (1, (2.0,))),
            """\
v0 = input(stack[0])
     guard_type(v0, tuple)
v1 = tuple_len(v0)
     guard_eq(v1, 2)
v2 = const(0)
v3 = tuple_get(v0, v2)
     guard_type(v3, int)
v4 = const(1)
v5 = tuple_get(v0, v4)
     guard_type(v5, tuple)
v6 = tuple_len(v5)
     guard_eq(v6, 1)
v7 = const(0)
v8 = tuple_get(v5, v7)
     guard_type(v8, float)
v9 = hash(v0)
     guard_eq(v9, -2301627717594549351)
v10 = const(-2301627717594549351)
     output(v10)""",
        )

    def test_generic_hash_unhashable_item(self):
        self.assertExpectedInline(
            trace(op.generic_hash, (1, [2])),
            """\
v0 = input(stack[0])
     guard_type(v0, tuple)
v1 = tuple_len(v0)
     guard_eq(v1, 2)
v2 = const(0)
v3 = tuple_get(v0, v2)
     guard_type(v3, int)
v4 = const(1)
v5 = tuple_get(v0, v4)
     guard_type(v5, list)
     hash(v0)
     raise ObservedTypeError()""",
        )

    def test_generic_hash_unhashable(self):
        self.assertExpectedInline(
            trace(op.generic_hash, [1]),
            """\
v0 = input(stack[0])
     guard_type(v0, list)
     raise ObservedTypeError()""",
        )


# The Dynamo IR of the iteration functions and the VT-level type checks of
# object_protocol on U* VTs.


class Expr(str):
    """A value given as the source of an expression, for an input that is not
    a constant (an iterator, a dict view)."""

    __slots__ = ()
    __repr__ = str.__str__


def check(fn):
    # The result as a U bool: a const row, decided by the guards.
    return lambda tx, x: ConstantVariable.create(fn(x))


class ObjectProtocolIterChecksIRTests(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_pyiter_send(self):
        self.assertExpectedInline(
            trace(op.pyiter_send, Expr("iter([1, 2])"), None),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
     guard_type(v0, list_iterator)
     guard_type(v1, NoneType)
v2 = seqiter_next(v0)
     output(v2)""",
        )

    def test_pyiter_send_value(self):
        # list_iterator has no `send`.
        self.assertExpectedInline(
            trace(op.pyiter_send, Expr("iter([1, 2])"), 1),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
     guard_type(v0, list_iterator)
     guard_type(v1, int)
     raise ObservedAttributeError()""",
        )

    def test_pyiter_next(self):
        self.assertExpectedInline(
            trace(op.pyiter_next, Expr("iter([1, 2])")),
            """\
v0 = input(stack[0])
     guard_type(v0, list_iterator)
v1 = seqiter_next(v0)
     output(v1)""",
        )

    def test_pyiter_next_exhausted(self):
        # The end of the iteration is the raise of seqiter_next.
        self.assertExpectedInline(
            trace(op.pyiter_next, Expr("iter([])")),
            """\
v0 = input(stack[0])
     guard_type(v0, list_iterator)
     seqiter_next(v0)
     raise ObservedUserStopIteration()""",
        )

    def test_pyiter_next_not_iterator(self):
        self.assertExpectedInline(
            trace(op.pyiter_next, [1, 2]),
            """\
v0 = input(stack[0])
     guard_type(v0, list)
     raise ObservedTypeError()""",
        )

    def test_generic_getiter_list(self):
        self.assertExpectedInline(
            trace(op.generic_getiter, [1, 2]),
            """\
v0 = input(stack[0])
     guard_type(v0, list)
v1 = list_iter(v0)
     output(v1)""",
        )

    def test_generic_getiter_tuple(self):
        self.assertExpectedInline(
            trace(op.generic_getiter, (1, 2)),
            """\
v0 = input(stack[0])
     guard_type(v0, tuple)
v1 = tuple_iter(v0)
     output(v1)""",
        )

    def test_generic_getiter_str(self):
        self.assertExpectedInline(
            trace(op.generic_getiter, "ab"),
            """\
v0 = input(stack[0])
     guard_type(v0, str)
v1 = str_isascii(v0)
     guard_true(v1)
v2 = str_iter(v0)
     output(v2)""",
        )

    def test_generic_getiter_dict(self):
        self.assertExpectedInline(
            trace(op.generic_getiter, {1: 2}),
            """\
v0 = input(stack[0])
     guard_type(v0, dict)
v1 = dict_iter(v0)
     output(v1)""",
        )

    def test_generic_getiter_dict_view(self):
        self.assertExpectedInline(
            trace(op.generic_getiter, Expr("{1: 2}.items()")),
            """\
v0 = input(stack[0])
     guard_type(v0, dict_items)
v1 = dictview_iter(v0)
     output(v1)""",
        )

    def test_generic_getiter_iterator(self):
        self.assertExpectedInline(
            trace(op.generic_getiter, Expr("iter((1, 2))")),
            """\
v0 = input(stack[0])
     guard_type(v0, tuple_iterator)
     output(v0)""",
        )

    def test_generic_getiter_not_iterable(self):
        self.assertExpectedInline(
            trace(op.generic_getiter, 1),
            """\
v0 = input(stack[0])
     guard_type(v0, int)
     raise ObservedTypeError()""",
        )

    def test_vt_is_iterable(self):
        self.assertExpectedInline(
            trace(check(op.vt_is_iterable), "ab"),
            """\
v0 = input(stack[0])
     guard_type(v0, str)
v1 = const(True)
     output(v1)""",
        )

    def test_pymapping_check(self):
        self.assertExpectedInline(
            trace(check(op.pymapping_check), {1: 2}),
            """\
v0 = input(stack[0])
     guard_type(v0, dict)
v1 = const(True)
     output(v1)""",
        )

    def test_pylist_check(self):
        self.assertExpectedInline(
            trace(check(op.pylist_check), [1]),
            """\
v0 = input(stack[0])
     guard_type(v0, list)
v1 = const(True)
     output(v1)""",
        )

    def test_pytuple_check(self):
        self.assertExpectedInline(
            trace(check(op.pytuple_check), (1,)),
            """\
v0 = input(stack[0])
     guard_type(v0, tuple)
v1 = const(True)
     output(v1)""",
        )

    def test_pytuple_checkexact(self):
        self.assertExpectedInline(
            trace(check(op.pytuple_checkexact), (1,)),
            """\
v0 = input(stack[0])
     guard_type(v0, tuple)
v1 = const(True)
     output(v1)""",
        )

    def test_pylist_checkexact(self):
        self.assertExpectedInline(
            trace(check(op.pylist_checkexact), [1]),
            """\
v0 = input(stack[0])
     guard_type(v0, list)
v1 = const(True)
     output(v1)""",
        )

    def test_pyslice_check(self):
        self.assertExpectedInline(
            trace(check(op.pyslice_check), 1),
            """\
v0 = input(stack[0])
     guard_type(v0, int)
v1 = const(False)
     output(v1)""",
        )

    def test_pydict_check(self):
        self.assertExpectedInline(
            trace(check(op.pydict_check), {1: 2}),
            """\
v0 = input(stack[0])
     guard_type(v0, dict)
v1 = const(True)
     output(v1)""",
        )

    def test_pydict_checkexact(self):
        self.assertExpectedInline(
            trace(check(op.pydict_checkexact), {1: 2}),
            """\
v0 = input(stack[0])
     guard_type(v0, dict)
v1 = const(True)
     output(v1)""",
        )

    def test_pyanyset_check(self):
        self.assertExpectedInline(
            trace(check(op.pyanyset_check), {1}),
            """\
v0 = input(stack[0])
     guard_type(v0, set)
v1 = const(True)
     output(v1)""",
        )

    def test_pyanyset_checkexact(self):
        self.assertExpectedInline(
            trace(check(op.pyanyset_checkexact), {1}),
            """\
v0 = input(stack[0])
     guard_type(v0, set)
v1 = const(True)
     output(v1)""",
        )

    def test_pyset_check(self):
        self.assertExpectedInline(
            trace(check(op.pyset_check), {1}),
            """\
v0 = input(stack[0])
     guard_type(v0, set)
v1 = const(True)
     output(v1)""",
        )

    def test_pyexception_class_check(self):
        self.assertExpectedInline(
            trace(check(op.pyexception_class_check), 1),
            """\
v0 = input(stack[0])
     guard_type(v0, int)
v1 = const(False)
     output(v1)""",
        )

    def test_pyexception_instance_check(self):
        self.assertExpectedInline(
            trace(check(op.pyexception_instance_check), 1),
            """\
v0 = input(stack[0])
     guard_type(v0, int)
v1 = const(False)
     output(v1)""",
        )


# The Dynamo IR the attribute and issubclass protocol functions record on U* VTs.


class ObjectProtocolAttrsIRTests(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_generic_getattr_member(self):
        self.assertExpectedInline(
            trace(op.generic_getattr, 3 + 4j, extra=("real",)),
            """\
v0 = input(stack[0])
     guard_type(v0, complex)
v1 = complex_real(v0)
     output(v1)""",
        )

    def test_generic_getattr_getset(self):
        self.assertExpectedInline(
            trace(op.generic_getattr, True, extra=("real",)),
            """\
v0 = input(stack[0])
     guard_type(v0, bool)
v1 = to_int(v0)
     output(v1)""",
        )

    def test_generic_getattr_getset_self(self):
        self.assertExpectedInline(
            trace(op.generic_getattr, 2.5, extra=("real",)),
            """\
v0 = input(stack[0])
     guard_type(v0, float)
     output(v0)""",
        )

    def test_generic_getattr_getset_const(self):
        self.assertExpectedInline(
            trace(op.generic_getattr, 3, extra=("denominator",)),
            """\
v0 = input(stack[0])
     guard_type(v0, int)
v1 = const(1)
     output(v1)""",
        )

    def test_generic_getattr_method(self):
        # The bound method is a CallMethodVariable, not an IR value yet.
        self.assertExpectedInline(
            trace(op.generic_getattr, [1], extra=("append",)),
            """\
v0 = input(stack[0])
     guard_type(v0, list)
     output(CallMethodVariable)""",
        )

    def test_generic_getattr_missing(self):
        self.assertExpectedInline(
            trace(op.generic_getattr, (1,), extra=("foo",)),
            """\
v0 = input(stack[0])
     guard_type(v0, tuple)
     raise ObservedAttributeError()""",
        )

    def test_object_generic_getattr(self):
        self.assertExpectedInline(
            trace(op.object_generic_getattr, "x", extra=("upper",)),
            """\
v0 = input(stack[0])
     guard_type(v0, str)
     output(CallMethodVariable)""",
        )

    def test_object_generic_getattr_missing(self):
        self.assertExpectedInline(
            trace(op.object_generic_getattr, None, extra=("foo",)),
            """\
v0 = input(stack[0])
     guard_type(v0, NoneType)
     raise ObservedAttributeError()""",
        )

    def test_generic_hasattr(self):
        self.assertExpectedInline(
            trace(op.generic_hasattr, "x", "upper"),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
     guard_type(v1, str)
     guard_eq(v1, 'upper')
     guard_type(v0, str)
v2 = const(True)
     output(v2)""",
        )

    def test_generic_hasattr_missing(self):
        self.assertExpectedInline(
            trace(op.generic_hasattr, {1: 2}, "foo"),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
     guard_type(v1, str)
     guard_eq(v1, 'foo')
     guard_type(v0, dict)
v2 = const(False)
     output(v2)""",
        )

    def test_generic_hasattr_not_str(self):
        self.assertExpectedInline(
            trace(op.generic_hasattr, "x", 1),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
     guard_type(v1, int)
     raise ObservedTypeError()""",
        )

    def test_generic_hasattr_str(self):
        def proto(tx, obj):
            return ConstantVariable.create(op.generic_hasattr_str(tx, obj, "count"))

        self.assertExpectedInline(
            trace(proto, (1, 2)),
            """\
v0 = input(stack[0])
     guard_type(v0, tuple)
v1 = const(True)
     output(v1)""",
        )

    def test_generic_setattr(self):
        self.assertExpectedInline(
            trace(op.generic_setattr, [1], "x", 2),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
v2 = input(stack[2])
     guard_type(v1, str)
     guard_eq(v1, 'x')
     guard_type(v0, list)
     raise ObservedAttributeError()""",
        )

    def test_generic_setattr_not_str(self):
        self.assertExpectedInline(
            trace(op.generic_setattr, [1], 1, 2),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
v2 = input(stack[2])
     guard_type(v1, int)
     raise ObservedTypeError()""",
        )

    def test_object_generic_setattr(self):
        self.assertExpectedInline(
            trace(op.object_generic_setattr, {1}, "x", 2),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
v2 = input(stack[2])
     guard_type(v1, str)
     guard_eq(v1, 'x')
     guard_type(v0, set)
     raise ObservedAttributeError()""",
        )

    def test_object_generic_setattr_not_str(self):
        self.assertExpectedInline(
            trace(op.object_generic_setattr, {1}, 1, 2),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
v2 = input(stack[2])
     guard_type(v1, int)
     raise ObservedTypeError()""",
        )

    def test_object_generic_setattr_str_readonly(self):
        self.assertExpectedInline(
            trace(op.object_generic_setattr_str, 1j, 2.0, extra=("real",)),
            """\
v0 = input(stack[0])
v1 = input(stack[1])
     guard_type(v0, complex)
     raise ObservedAttributeError()""",
        )

    def test_object_generic_setattr_str_method(self):
        # A delete (value None) of a method name.
        self.assertExpectedInline(
            trace(op.object_generic_setattr_str, [1], extra=("append", None)),
            """\
v0 = input(stack[0])
     guard_type(v0, list)
     raise ObservedAttributeError()""",
        )

    def test_generic_issubclass_derived_not_class(self):
        def proto(tx, derived):
            return op.generic_issubclass(tx, derived, VariableTracker.build(tx, int))

        self.assertExpectedInline(
            trace(proto, 1),
            """\
v0 = input(stack[0])
     guard_type(v0, int)
     raise ObservedTypeError()""",
        )

    def test_generic_issubclass_cls_not_class(self):
        def proto(tx, cls):
            return op.generic_issubclass(tx, VariableTracker.build(tx, bool), cls)

        self.assertExpectedInline(
            trace(proto, 1),
            """\
v0 = input(stack[0])
     guard_type(v0, int)
     raise ObservedTypeError()""",
        )

    def test_generic_issubclass_empty_tuple(self):
        def proto(tx, cls):
            return op.generic_issubclass(tx, VariableTracker.build(tx, bool), cls)

        self.assertExpectedInline(
            trace(proto, ()),
            """\
v0 = input(stack[0])
     guard_type(v0, tuple)
v1 = tuple_len(v0)
     guard_eq(v1, 0)
v2 = const(False)
     output(v2)""",
        )

    def test_generic_issubclass_tuple(self):
        def proto(tx, cls):
            return op.generic_issubclass(tx, VariableTracker.build(tx, bool), cls)

        self.assertExpectedInline(
            trace(proto, ((), 1)),
            """\
v0 = input(stack[0])
     guard_type(v0, tuple)
v1 = tuple_len(v0)
     guard_eq(v1, 2)
v2 = const(0)
v3 = tuple_get(v0, v2)
v4 = const(1)
v5 = tuple_get(v0, v4)
     guard_type(v3, tuple)
v6 = tuple_len(v3)
     guard_eq(v6, 0)
     guard_type(v5, int)
     raise ObservedTypeError()""",
        )


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
