# Owner(s): ["module: dynamo"]
import ast
import inspect
from unittest import mock

import torch
import torch._dynamo.test_case
from torch._dynamo.output_graph import OutputGraph
from torch._dynamo.side_effects import SideEffects
from torch._dynamo.symbolic_convert import InstructionTranslator
from torch._dynamo.variables import (
    ConstantVariable,
    ConstDictVariable,
    deques,
    dicts,
    lists,
    ListVariable,
    sets,
)
from torch._dynamo.variables.base import ValueMutationNew
from torch._dynamo.variables.dicts import HashableTracker, OrderedDictVariable
from torch.testing._internal.common_utils import HardwareClassification
from torch.utils._ordered_set import OrderedSet


_CONTAINERS = (dict, list, set, OrderedSet)

_MUTATING_METHODS = {
    "append",
    "clear",
    "extend",
    "insert",
    "pop",
    "popitem",
    "remove",
    "reverse",
    "setdefault",
    "sort",
    "update",
}

# Methods that write self.items without _items_for_write, and why.
_ALLOWED_DIRECT_WRITES = {
    "ConstDictVariable.__init__": "construction",
    "ConstDictVariable.dict_pop": "checks first with check_allowed_side_effect, so a missing key stays a read",
    "ConstDictVariable.dict_setdefault": "checks first with check_allowed_side_effect, so a present key stays a read",
    "DequeVariable._clamp_maxlen": "only called right after an authorized write",
    "DunderDictVariable.setitem": "items is a SideEffectsProxyDict that records through store_attr",
    "DunderDictVariable.delitem": "items is a SideEffectsProxyDict that records through store_attr",
    "DunderDictVariable.getitem_or_default": "items is a SideEffectsProxyDict that records through store_attr",
}


def _is_self_items(node):
    return (
        isinstance(node, ast.Attribute)
        and node.attr == "items"
        and isinstance(node.value, ast.Name)
        and node.value.id == "self"
    )


def _writes_self_items(func):
    for node in ast.walk(func):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr in _MUTATING_METHODS and _is_self_items(node.func.value):
                return True
        targets = (
            node.targets
            if isinstance(node, (ast.Assign, ast.Delete))
            else [node.target]
            if isinstance(node, ast.AugAssign)
            else []
        )
        for target in targets:
            if any(
                isinstance(n, ast.Subscript) and _is_self_items(n.value)
                for n in ast.walk(target)
            ):
                return True
    return False


class _Obj:
    flag = False


class SideEffectsStateTests(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_clone_copies_every_container(self):
        side_effects = SideEffects(output_graph=mock.Mock())
        cloned = side_effects.clone()
        self.assertEqual(vars(cloned).keys(), vars(side_effects).keys())
        for name, value in vars(side_effects).items():
            if isinstance(value, _CONTAINERS):
                self.assertIsNot(getattr(cloned, name), value, name)

    def test_rollback_is_in_place(self):
        side_effects = SideEffects(output_graph=mock.Mock())
        snapshot = side_effects.clone()
        side_effects.ignore_mutation_on_these_variables.add(mock.Mock())
        side_effects.deferred_attr_mutations[(1, "x")] = (0, 1)
        side_effects.rollback(snapshot)
        self.assertEqual(side_effects.ignore_mutation_on_these_variables, set())
        self.assertEqual(side_effects.deferred_attr_mutations, {})

    def test_outer_write_after_nested_hop_is_checked(self):
        # The inner cond used to swap tx.output.side_effects for a copy, so the
        # outer cond validated a stale object and dropped the write.
        obj = _Obj()

        def true_fn(x):
            y = torch.cond(x.sum() > 0, lambda x: x + 1, lambda x: x - 1, (x,))
            obj.flag = True
            return y

        def fn(x):
            return torch.cond(x.sum() > 0, true_fn, lambda x: x * 2, (x,))

        with self.assertRaisesRegex(Exception, "Non-nullified side effect"):
            torch.compile(fn, backend="eager", fullgraph=True)(torch.ones(3))
        self.assertFalse(obj.flag)

    def test_backward_trace_writes_are_rolled_back(self):
        # Tracing an autograd.Function backward used to keep the attribute
        # writes it made on ctx.
        class Fn(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                ctx.scale = 2
                return x * 2

            @staticmethod
            def backward(ctx, grad):
                ctx.from_backward = 3
                return grad * ctx.scale

        written = set()
        compile_subgraph = OutputGraph.compile_subgraph

        def spy(output_graph, *args, **kwargs):
            for attrs in output_graph.side_effects.store_attr_mutations.values():
                written.update(attrs)
            return compile_subgraph(output_graph, *args, **kwargs)

        with mock.patch.object(OutputGraph, "compile_subgraph", spy):
            torch.compile(Fn.apply, backend="eager", fullgraph=True)(
                torch.ones(2, requires_grad=True)
            )
        self.assertIn("scale", written)
        self.assertNotIn("from_backward", written)

    def test_container_writes_wait_for_the_check(self):
        # A write refused by check_allowed_side_effect (e.g. an outer-scope list
        # inside a HOP) must leave the container unchanged.
        class Refused(Exception):
            pass

        tx = mock.Mock()
        tx.output.side_effects.mutation.side_effect = Refused
        const = ConstantVariable.create

        def new_list():
            return ListVariable(
                [const(1), const(2), const(3)], mutation_type=ValueMutationNew()
            )

        list_writes = {
            "reverse": lambda lst: lst.list_reverse(tx, [], {}),
            "extend": lambda lst: lst.list_extend(tx, [ListVariable([const(4)])], {}),
            "setitem": lambda lst: lst.sq_ass_item_impl(tx, const(0), const(9)),
            "delitem": lambda lst: lst.sq_ass_item_impl(tx, const(0), None),
            "del slice": lambda lst: lst.mp_ass_subscript_impl(
                tx, const(slice(0, 2)), None
            ),
            "set slice": lambda lst: lst.mp_ass_subscript_impl(
                tx, const(slice(0, 2)), ListVariable([const(7)])
            ),
        }
        for name, write in list_writes.items():
            lst = new_list()
            with self.assertRaises(Refused):
                write(lst)
            self.assertEqual(
                [item.as_python_constant() for item in lst.items], [1, 2, 3], name
            )

        with mock.patch.object(InstructionTranslator, "current_tx", return_value=tx):
            items = {HashableTracker(const("a")): const(1)}
            dct = ConstDictVariable(dict(items), mutation_type=ValueMutationNew())
            odict = OrderedDictVariable(dict(items), mutation_type=ValueMutationNew())
            for pop in (dct.dict_popitem, odict.popitem):
                with self.assertRaises(Refused):
                    pop(tx, [], {})
            self.assertEqual(len(dct.items), 1)
            self.assertEqual(len(odict.items), 1)

    def test_container_writes_use_items_for_write(self):
        direct = set()
        for module in (lists, deques, dicts, sets):
            tree = ast.parse(inspect.getsource(module))
            for cls in (n for n in tree.body if isinstance(n, ast.ClassDef)):
                for func in (n for n in cls.body if isinstance(n, ast.FunctionDef)):
                    if _writes_self_items(func):
                        direct.add(f"{cls.name}.{func.name}")
        self.assertEqual(direct, set(_ALLOWED_DIRECT_WRITES))


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
