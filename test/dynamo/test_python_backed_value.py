# Owner(s): ["module: dynamo"]

import ast
import inspect
import textwrap

import torch
import torch._dynamo.test_case
import torch._dynamo.variables
from torch._dynamo.variables.base import (
    NO_SUCH_SUBOBJ,
    PythonBackedValue,
    VariableTracker,
)
from torch._dynamo.variables.constant import ConstantVariable
from torch.testing._internal.common_utils import HardwareClassification


def _all_vt_classes():
    seen, todo = set(), [VariableTracker]
    while todo:
        for sub in todo.pop().__subclasses__():
            if sub not in seen:
                seen.add(sub)
                todo.append(sub)
    return seen


def _backed_field(cls):
    """Name of the field cls.get_real_python_backed_value() returns, if it is
    just `return self.<field>`."""
    try:
        src = inspect.getsource(cls.get_real_python_backed_value)
    except (OSError, TypeError):
        return None
    (fn,) = ast.parse(textwrap.dedent(src)).body
    stmts = [s for s in fn.body if not isinstance(s, ast.Expr)]
    if len(stmts) != 1 or not isinstance(stmts[0], ast.Return):
        return None
    ret = stmts[0].value
    if (
        isinstance(ret, ast.Attribute)
        and isinstance(ret.value, ast.Name)
        and ret.value.id == "self"
    ):
        return ret.attr
    return None


def _direct_reads(cls):
    """`module.Class.method` for each method of cls (own source only) that reads
    self.value, or the field its backed value returns, without the handle."""
    (node,) = ast.parse(textwrap.dedent(inspect.getsource(cls))).body
    fields = {"value", _backed_field(cls)} - {None}
    prefix = (
        f"{cls.__module__.removeprefix('torch._dynamo.variables.')}.{cls.__qualname__}"
    )
    return {
        f"{prefix}.{m.name}"
        for m in node.body
        if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))
        and m.name not in _NOT_LIVE_READS
        for a in ast.walk(m)
        if isinstance(a, ast.Attribute)
        and a.attr in fields
        and isinstance(a.ctx, ast.Load)
        and isinstance(a.value, ast.Name)
        and a.value.id == "self"
    }


# Methods that may touch the field directly: construction, the backed value
# itself, and debug text.
_NOT_LIVE_READS = {"__init__", "get_real_python_backed_value", "__repr__", "__str__"}


class PythonBackedValueTests(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_handle(self):
        obj = object()
        h = PythonBackedValue(obj)
        self.assertTrue(h.exists())
        self.assertIs(h.unsafe_raw(), obj)
        self.assertIs(h.type(), object)
        self.assertTrue(h.is_(PythonBackedValue(obj)))
        self.assertFalse(h.is_(PythonBackedValue(object())))

    def test_handle_without_object(self):
        h = PythonBackedValue(NO_SUCH_SUBOBJ)
        self.assertFalse(h.exists())
        self.assertIs(h.unsafe_raw(), NO_SUCH_SUBOBJ)
        with self.assertRaises(AssertionError):
            h.type()
        with self.assertRaises(AssertionError):
            h.is_(PythonBackedValue(object()))

    def test_identity_through_handle(self):
        class C:
            pass

        def fn(x, a, b):
            return x + 1 if a is b else x - 1

        c = C()
        opt = torch.compile(fn, backend="eager", fullgraph=True)
        x = torch.ones(2)
        self.assertEqual(opt(x, c, c), fn(x, c, c))
        self.assertEqual(opt(x, c, C()), fn(x, c, C()))

    # Methods that still read their live object directly, grouped by reason.
    # A new read needs a reason here, or should go through the handle.
    _ALLOWED_DIRECT_READS = {
        # fn is a builtin (immutable), read on the hottest dispatch path
        *(
            f"builtin.BuiltinVariable.{m}"
            for m in (
                "_call_min_max",
                "_call_min_max_binary",
                "_call_min_max_seq_with_key",
                "_comparison_with_symnode",
                "_comparison_with_tensor",
                "_dyn_proxy",
                "_handle_insert_op_in_graph",
                "as_python_constant",
                "call_function",
                "call_method",
                "can_constant_fold_through",
                "can_insert_in_graph",
                "nb_or_impl",
                "tp_getattro_impl",
                "tp_init_impl",
                "tp_repr_impl",
            )
        ),
        # value is a constant id, not a live object
        *(
            f"constant.FakeIdVariable.{m}"
            for m in (
                "_nb_binary_impl",
                "as_python_constant",
                "nb_absolute_impl",
                "nb_bool_impl",
                "nb_index_impl",
                "nb_int_impl",
                "nb_invert_impl",
                "nb_negative_impl",
                "nb_positive_impl",
                "reconstruct",
                "tp_hash_impl",
                "tp_repr_impl",
                "tp_richcompare_impl",
            )
        ),
        # value is built at trace time, not taken from the user
        "optimizer.OptimizerCapturableVariable.nb_bool_impl",
        "tensor.CurrentDeviceVariable.as_proxy",
        "tensor.CurrentDeviceVariable.tp_getattro_impl",
        "tensor.CurrentDeviceVariable.tp_hash_impl",
        "tensor.CurrentDeviceVariable.tp_richcompare_impl",
        # value is a VT
        "exception.StopIterationVariable.reconstruct",
        # backed value is a bound method rebuilt from the descriptor
        "descriptors.BoundBuiltinMethodVariable.tp_hash_impl",
        "descriptors.BoundBuiltinMethodVariable.tp_richcompare_impl",
        # wraps a descriptor; has no backed value on purpose
        "functions._WrappedSkipFunctionMethodDescriptorCommonVariable._get_copied_attr",
        "functions._WrappedSkipFunctionMethodDescriptorCommonVariable.call_getattr_fallback",
        # subclasses with a different backed value inherit these methods
        "functions.SkipFunctionVariable.as_python_constant",
        "functions.SkipFunctionVariable.call_function",
        "functions.SkipFunctionVariable.call_getattr_fallback",
        "functions.SkipFunctionVariable.lookup_instance_dict",
        "functions.UserFunctionVariable.call_function",
        "user_defined.UserDefinedVariable._maybe_get_baseclass_method",
    }

    def test_class_eq_traces_the_other_side(self):
        # C == k used to run k.__eq__ on the live objects at trace time, so it
        # missed the pending write to Flag.on and folded the old answer.
        class Flag:
            on = False

            def __eq__(self, other):
                return Flag.on

        class C:
            pass

        def fn(x, k):
            Flag.on = True
            return x + 1 if C == k else x - 1

        k = Flag()
        out = torch.compile(fn, backend="eager")(torch.zeros(1), k)
        self.assertEqual(out, torch.ones(1))
        self.assertTrue(
            torch.compile(lambda: C == C, backend="eager", fullgraph=True)()
        )
        self.assertFalse(
            torch.compile(lambda: C == int, backend="eager", fullgraph=True)()
        )
        self.assertTrue(
            torch.compile(lambda: C != int, backend="eager", fullgraph=True)()
        )

    def test_no_direct_live_reads(self):
        """VTs read their live object through get_python_backed_value()."""
        reads = set()
        for cls in _all_vt_classes():
            if issubclass(cls, ConstantVariable):
                continue
            reads |= _direct_reads(cls)
        self.assertEqual(
            reads,
            self._ALLOWED_DIRECT_READS,
            msg="Use self.get_python_backed_value() instead of reading the field",
        )


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
