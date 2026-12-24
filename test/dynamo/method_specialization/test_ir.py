# Owner(s): ["module: dynamo"]
import functools
import operator
import sys
import warnings
from unittest import mock

import torch._dynamo.test_case
from torch._dynamo.ir import builder, ir
from torch._dynamo.ir.instruction import GuardFailure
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
            b = tx.ir_builder
            const = lambda v: ir.unbox(b.literal(ConstantVariable.create(v)))  # noqa: E731
            t = b.call(ir.tuple_new, [const(1), const(2)], {})
            if ir.type_of(b, t) is tuple:
                n = b.call(ir.tuple_len, [t], {})
                b.call(
                    ir.tuple_get,
                    [t, ir.unbox(b.call(ir.int_sub, [ir.unbox(n), const(1)], {}))],
                    {},
                )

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
v5 = int_sub(v3, v4)
v6 = tuple_get(v2, v5)""",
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
                    ir.tuple_get,
                    [(), ir.unbox(tx.ir_builder.literal(ConstantVariable.create(0)))],
                    {},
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
        # A tuple literal operand has no C++ lowering: the graph is not stored.
        self.assertIsNone(graph.compile())

    def test_replay(self):
        # The graph of 3 + 4 gives 5 + 6 on the inputs 5 and 6.
        tx = FakeTx()
        a, b = ConstantVariable.create(3), ConstantVariable.create(4)
        graph = RecordGraph()
        builder.record(
            tx, [a, b], lambda: ir.int_add(tx, ir.unbox(a), ir.unbox(b)), graph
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
        self.assertEqual(ir.int_add.fn(None, 3, 4), 7)
        self.assertEqual(ir.int_add.name, "int_add")

    def test_int_unary_ops(self):
        self.assertIs(ir.int_bool.fn(None, 3), True)
        self.assertEqual(ir.int_int.fn(None, True), 1)
        self.assertEqual(ir.int_index.fn(None, 3), 3)

    def test_float_unary_ops(self):
        self.assertIs(ir.float_bool.fn(None, 2.5), True)
        self.assertEqual(ir.float_float.fn(None, 2.5), 2.5)


class IROpsTests(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_pynumber_as_ssize_t(self):
        self.assertEqual(ir.pynumber_as_ssize_t.fn(None, True, IndexError), 1)
        msg = "cannot fit 'int' into an index-sized integer"
        self.assertEqual(
            run(ir.pynumber_as_ssize_t.fn, None, 2**70, IndexError),
            ("err", IndexError, msg),
        )
        self.assertEqual(
            run(ir.pynumber_as_ssize_t.fn, None, 2**70, OverflowError),
            ("err", OverflowError, msg),
        )


def _outcome(f, *args):
    """f's result, or the type and message of the exception it raises."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        try:
            r = f(*args)
        except Exception as e:
            return ("raise", type(e), str(e))
    return ("value", type(r), repr(r))


def _cpp_op(op, n):
    """A program that runs op's C++ node on n inputs."""
    from torch._C._dynamo import ir as cir

    node_cls = cir.CallOp if isinstance(op.fn, cir.COp) else cir.PyOp
    node = node_cls(n, list(range(n)), [None] * n, op.fn)
    return functools.partial(cir.Program(n, n + 1, n, [node]), None)


def _pynumber_as_ssize_t(x, err):
    if not -sys.maxsize - 1 <= x <= sys.maxsize:
        if err is None:
            return sys.maxsize if x > 0 else -sys.maxsize - 1
        raise err("cannot fit 'int' into an index-sized integer")
    return int(x)


def _wrap_index(i, n):
    return i + n if i < 0 else i


# The CPython operation of each constant C op: the reference the tests compare to.
_REFERENCE = {
    "int_add": int.__add__,
    "int_sub": operator.sub,
    "int_mul": operator.mul,
    "int_floordiv": operator.floordiv,
    "int_mod": operator.mod,
    "int_divmod": divmod,
    "int_truediv": operator.truediv,
    "int_and": operator.and_,
    "int_or": operator.or_,
    "int_xor": operator.xor,
    "int_lshift": operator.lshift,
    "int_rshift": operator.rshift,
    "int_lt": operator.lt,
    "int_le": operator.le,
    "int_eq": operator.eq,
    "int_ne": operator.ne,
    "int_gt": operator.gt,
    "int_ge": operator.ge,
    "int_neg": int.__neg__,
    "int_pos": int.__pos__,
    "int_abs": int.__abs__,
    "int_invert": int.__invert__,
    "int_bool": int.__bool__,
    "int_int": int.__int__,
    "int_index": int.__index__,
    "int_float": int.__float__,
    "float_add": operator.add,
    "float_sub": operator.sub,
    "float_mul": operator.mul,
    "float_truediv": operator.truediv,
    "float_floordiv": operator.floordiv,
    "float_mod": operator.mod,
    "float_divmod": divmod,
    "float_lt": operator.lt,
    "float_le": operator.le,
    "float_eq": operator.eq,
    "float_ne": operator.ne,
    "float_gt": operator.gt,
    "float_ge": operator.ge,
    "float_neg": float.__neg__,
    "float_pos": float.__pos__,
    "float_abs": float.__abs__,
    "float_bool": float.__bool__,
    "float_int": float.__int__,
    "float_float": float.__float__,
    "bool_and": operator.and_,
    "bool_or": operator.or_,
    "bool_xor": operator.xor,
    "bool_invert": bool.__invert__,
    "complex_add": operator.add,
    "complex_sub": operator.sub,
    "complex_mul": operator.mul,
    "complex_truediv": operator.truediv,
    "complex_neg": complex.__neg__,
    "complex_pos": complex.__pos__,
    "complex_abs": complex.__abs__,
    "complex_bool": complex.__bool__,
    "complex_eq": operator.eq,
    "complex_ne": operator.ne,
    "str_len": str.__len__,
    "bytes_len": bytes.__len__,
    "int_repr": int.__repr__,
    "bool_repr": bool.__repr__,
    "float_repr": float.__repr__,
    "complex_repr": complex.__repr__,
    "str_repr": str.__repr__,
    "bytes_repr": bytes.__repr__,
    "NoneType_repr": type(None).__repr__,
    "NoneType_bool": type(None).__bool__,
    "ellipsis_repr": type(...).__repr__,
    "str_mod": operator.mod,
    "str_getitem": str.__getitem__,
    "str_contains": str.__contains__,
    "str_add": str.__add__,
    "str_mul": str.__mul__,
    "str_lt": operator.lt,
    "str_le": operator.le,
    "str_eq": operator.eq,
    "str_ne": operator.ne,
    "str_gt": operator.gt,
    "str_ge": operator.ge,
    "bytes_mod": operator.mod,
    "bytes_getitem": bytes.__getitem__,
    "bytes_contains": bytes.__contains__,
    "bytes_add": bytes.__add__,
    "bytes_mul": bytes.__mul__,
    "bytes_lt": operator.lt,
    "bytes_le": operator.le,
    "bytes_eq": operator.eq,
    "bytes_ne": operator.ne,
    "bytes_gt": operator.gt,
    "bytes_ge": operator.ge,
}


_VALUES = [0, 1, -1, 7, -7, 2**70, -(2**70), True, False, 0.0, -0.0, 2.5, -2.5]
_VALUES += [float("inf"), float("nan"), 1 + 2j, "ab", "%s", b"a", b"%d", None, ...]


class CppOpsTests(torch._dynamo.test_case.TestCase):
    """Each op's C++ node gives what its Python fn gives."""

    hw_classification = HardwareClassification.GENERIC

    def check(self, op, *args):
        n = len(args)
        self.assertEqual(
            _outcome(_cpp_op(op, n), *args),
            _outcome(op.fn, None, *args),
            (op.name, args),
        )

    def check_c_op(self, op, reference, *args):
        """op is a C op (op.fn is a cir.COp): its fn and a replayed CallOp give
        what reference gives. The op trusts its operands: args are of the types
        the slot code calls it with."""
        want = _outcome(reference, *args)
        got = _outcome(op.fn, None, *args)
        replayed = _outcome(_cpp_op(op, len(args)), *args)
        self.assertEqual(got, want, (op.name, args))
        self.assertEqual(replayed, want, (op.name, args))

    def test_scalar_ops(self):
        from torch._C._dynamo import ir as cir
        from torch._dynamo.ir.node import OpNode

        ops = [
            o
            for o in vars(ir).values()
            if isinstance(o, type) and issubclass(o, OpNode) and o is not OpNode
        ]
        c_ops = {o.name for o in ops if isinstance(o.fn, cir.COp)}
        self.assertEqual(
            c_ops - set(_REFERENCE),
            {
                "attr_source",
                "check_side_effect",
                "const_hash",
                "entry_key",
                "entry_value",
                "guard_dict_unmodified",
                "guard_no_pending_attr",
                "guard_not_in_instance_dict",
                "guard_not_in_pydict",
                "guard_vt_type",
                "instance_dict",
                "lazy_constant",
                "member_get",
                "method_function",
                "method_new",
                "module_stack_source",
                "mro_source",
                "nn_module_source",
                "pending_attr",
                "pydict_contains",
                "pydict_getitem",
                "pynumber_as_ssize_t",
                "pytype_lookup",
                "reconstruct_all",
                "const_equal",
                "view_dict",
                "wrap_index",
                *(
                    n
                    for n in c_ops
                    if n.startswith(("tuple_", "list_", "dict_", "set_", "vt_"))
                ),
            },
        )
        types = {t.__name__: t for t in (int, float, bool, complex, str, bytes)}
        types |= {"NoneType": type(None), "ellipsis": type(...)}
        for name, reference in _REFERENCE.items():
            op = getattr(ir, name)
            # The first operand is of the op's type, as the slot code calls it.
            t = types[name.rsplit("_", 1)[0]]
            with self.subTest(op=name):
                for a in (v for v in _VALUES if isinstance(v, t)):
                    if op.fn.arity == 1:
                        self.check_c_op(op, reference, a)
                    else:
                        for b in _VALUES:
                            self.check_c_op(op, reference, a, b)

    def test_index_ops(self):
        for x in [0, 5, -5, 2**63 - 1, 2**63, -(2**63), -(2**63) - 1, 2**70, True]:
            for err in (IndexError, OverflowError, None):
                self.check_c_op(ir.pynumber_as_ssize_t, _pynumber_as_ssize_t, x, err)
            for n in (0, 3, 2**70):
                self.check_c_op(ir.wrap_index, _wrap_index, x, n)

    def test_tuple_ops(self):
        # Operands as the slot code gives them: exact tuples, and an index or
        # count from pynumber_as_ssize_t (an int that fits in a Py_ssize_t).
        def get(t, i):
            if not 0 <= i < len(t):
                raise IndexError("tuple index out of range")
            return t[i]

        def concat(t, u):
            if not t or not u:
                raise GuardFailure("tuple_concat: an empty operand")
            return t + u

        def repeat(t, n):
            if n == 1 or not t:
                raise GuardFailure("tuple_repeat: the result is the operand")
            return t * n

        seqs = [(), (1, 2), ("a",), (1, 2, 3)]
        for t in seqs:
            self.check_c_op(ir.tuple_len, len, t)
            for i in (0, 1, 2, 3, -1, -5, 2**62):
                self.check_c_op(ir.tuple_get, get, t, i)
            for s in (
                slice(None),
                slice(1, None),
                slice(None, None, -1),
                slice(0, 5, 2),
            ):
                self.check_c_op(ir.tuple_slice, lambda t, s: t[s], t, s)
            for n in (0, 1, 2, -1):
                self.check_c_op(ir.tuple_repeat, repeat, t, n)
            for u in seqs:
                self.check_c_op(ir.tuple_concat, concat, t, u)
        for items in ((), (1,), (1, "a", None)):
            self.check_c_op(ir.tuple_new, lambda *a: a, *items)

    def check_c_write(self, op, reference, t, *args):
        """A C list write: on copies of t, its fn and a replayed CallOp give
        what reference gives, and leave t as reference leaves it."""
        outcomes = []
        fn = functools.partial(op.fn, None)
        for f in (reference, fn, _cpp_op(op, 1 + len(args))):
            u = list(t)
            outcomes.append((_outcome(f, u, *args), u))
        self.assertEqual(outcomes[1], outcomes[0], (op.name, t, args))
        self.assertEqual(outcomes[2], outcomes[0], (op.name, t, args))

    def test_list_ops(self):
        def get(t, i):
            if not 0 <= i < len(t):
                raise IndexError("list index out of range")
            return t[i]

        seqs = [[], [1, 2, 3], ["a"]]
        for t in seqs:
            self.check_c_op(ir.list_len, len, t)
            for i in (0, 1, 2, 3, -1, -5, 2**62):
                self.check_c_op(ir.list_get, get, t, i)
            for s in (
                slice(None),
                slice(1, None),
                slice(None, None, -1),
                slice(0, 5, 0),
            ):
                self.check_c_op(ir.list_slice, lambda t, s: t[s], t, s)
            for n in (0, 2, -1, 2**62):
                self.check_c_op(ir.list_repeat, lambda t, n: t * n, t, n)
            for u in seqs:
                self.check_c_op(ir.list_concat, lambda t, u: t + u, t, u)

    def test_list_writes(self):
        def setitem(t, i, v):
            if not 0 <= i < len(t):
                raise IndexError("list assignment index out of range")
            t[i] = v

        def delitem(t, i):
            if not 0 <= i < len(t):
                raise IndexError("list assignment index out of range")
            del t[i]

        def setslice(t, s, v):
            t[s] = v

        def delslice(t, s):
            del t[s]

        def extend(t, v):
            t.extend(list(v))

        for t in ([], [1, 2, 3]):
            for i in (0, 2, 3, -1):
                self.check_c_write(ir.list_setitem, setitem, t, i, "v")
                self.check_c_write(ir.list_delitem, delitem, t, i)
            for s in (
                slice(None),
                slice(1, None),
                slice(None, None, -1),
                slice(0, 5, 0),
            ):
                self.check_c_write(ir.list_setslice, setslice, t, s, ["x", "y", "z"])
                self.check_c_write(ir.list_delslice, delslice, t, s)
            for v in ([], [4, 5]):
                self.check_c_write(ir.list_extend, extend, t, v)
        # t extends itself: from a snapshot.
        t = [1, 2]
        ir.list_extend.fn(None, t, t)
        self.assertEqual(t, [1, 2, 1, 2])


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
