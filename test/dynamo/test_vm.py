# Owner(s): ["module: dynamo"]

import contextlib
import dis
import gc
import re
import sys
import types
import unittest

import torch
import torch._dynamo.test_case
from torch._dynamo.comptime import comptime
from torch._dynamo.eval_frame import _debug_get_cache_entry_list
from torch._dynamo.vm import defs, lower
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
)


class _Obj:
    def __init__(self):
        self.x = 3
        self.t = torch.ones(3)
        self.none = None


class _ClassAttr:
    y = 7

    def __init__(self):
        self.x = 1


class _Property:
    @property
    def y(self):
        return 7


class _GetAttr:
    def __getattr__(self, name):
        if name == "y":
            return 7
        raise AttributeError(name)


class _GetAttribute:
    def __init__(self):
        self.y = 7

    def __getattribute__(self, name):
        return object.__getattribute__(self, name)


def _module():
    m = torch.nn.Module()
    m.y = 7
    return m


_seen_vms = []


def _probe_vm(ctx):
    _seen_vms.append(ctx._ComptimeContext__tx._vm)


def _tensors():
    return torch.ones(3), torch.zeros(3), _Obj()


@unittest.skipIf(sys.version_info[:2] != (3, 13), "the VM runs on Python 3.13")
class BytecodeVMTests(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def _compile(self, fn, args, vm, **config_kwargs):
        """The results of two calls, the graphs, the guards, the number of graph
        breaks and the VM stats of compiling a fresh copy of fn."""
        from torch._C._dynamo import vm as cvm

        torch._dynamo.reset()
        fresh = types.FunctionType(
            fn.__code__.replace(),
            fn.__globals__,
            fn.__name__,
            fn.__defaults__,
            fn.__closure__,
        )
        fresh.__kwdefaults__ = fn.__kwdefaults__
        graphs = []

        def backend(gm, example_inputs):
            graphs.append(str(gm.graph))
            return gm.forward

        with torch._dynamo.config.patch(enable_bytecode_vm=vm, **config_kwargs):
            cvm.reset_stats()
            breaks_before = dict(torch._dynamo.utils.counters["graph_break"])
            compiled = torch.compile(fresh, backend=backend)
            results = []
            for _ in range(2):
                call_args = args()
                try:
                    results.append(("return", compiled(*call_args), call_args))
                except Exception as e:
                    results.append(("raise", f"{type(e).__name__}: {e}", call_args))
            stats = cvm.stats()
        guards = [
            entry.guard_manager.code_parts
            for entry in _debug_get_cache_entry_list(fresh)
        ]
        breaks = {
            k: v - breaks_before.get(k, 0)
            for k, v in torch._dynamo.utils.counters["graph_break"].items()
            if v != breaks_before.get(k, 0)
        }
        return results, graphs, guards, breaks, stats

    def _same(self, fn, args=_tensors, taken=(), not_taken=(), **config_kwargs):
        off = self._compile(fn, args, False, **config_kwargs)
        on = self._compile(fn, args, True, **config_kwargs)
        for (kind, value, call_args), (kind2, value2, call_args2) in zip(off[0], on[0]):
            self.assertEqual(kind, kind2, msg=f"{value} vs {value2}")
            self.assertEqual(value, value2)
            # Replayed side effects.
            self.assertEqual(
                [a for a in call_args if isinstance(a, (list, dict, torch.Tensor))],
                [a for a in call_args2 if isinstance(a, (list, dict, torch.Tensor))],
            )
        self.assertEqual(off[1], on[1])
        # Guard sources are numbered by a global counter.
        guards = [re.sub(r"___\d+", "", repr(x[2])) for x in (off, on)]
        self.assertEqual(guards[0], guards[1])
        self.assertEqual(off[3], on[3])
        self.assertEqual(off[4], {})
        stats = on[4]
        for opname in taken:
            self.assertGreater(
                stats.get(dis.opmap[opname], (0, 0))[0], 0, f"{opname} not taken"
            )
        for opname in not_taken:
            self.assertEqual(
                stats.get(dis.opmap[opname], (0, 0))[0], 0, f"{opname} taken"
            )
        return stats

    def _tx_vm(self, **config_kwargs):
        def fn(x):
            comptime(_probe_vm)
            return x + 1

        _seen_vms.clear()
        with torch._dynamo.config.patch(**config_kwargs):
            torch._dynamo.reset()
            torch.compile(fn, backend="eager")(torch.ones(1))
        return _seen_vms[0]

    def test_off_by_default(self):
        self.assertIsNone(self._tx_vm(enable_bytecode_vm=False))
        self.assertIsNotNone(self._tx_vm(enable_bytecode_vm=True))

    def test_verbose_disables(self):
        self.assertIsNone(self._tx_vm(enable_bytecode_vm=True, verbose=True))

    @parametrize("log", ["bytecode", "trace_source"])
    def test_logging_disables(self, log):
        import logging

        logger = logging.getLogger(f"torch._dynamo.{log}")
        if log == "bytecode":
            from torch._dynamo.symbolic_convert import trace_bytecode_log as logger
        else:
            from torch._dynamo.symbolic_convert import trace_source_log as logger
        level = logger.level
        logger.setLevel(logging.DEBUG)
        try:
            with contextlib.redirect_stderr(None):
                self.assertIsNone(self._tx_vm(enable_bytecode_vm=True))
        finally:
            logger.setLevel(level)

    def test_stack_ops(self):
        def fn(t, t2, o):
            a = t
            b = a
            c = 3
            return b + c

        self._same(fn, taken=["LOAD_FAST", "STORE_FAST", "LOAD_CONST"])

    @parametrize(
        "case,opname",
        [
            ("load_store", "STORE_FAST"),
            ("attr", "LOAD_ATTR"),
            ("attr_chain_none", "IS_OP"),
            ("int_add", "BINARY_OP"),
            ("list_sub", "BINARY_SUBSCR"),
            ("tuple_sub", "BINARY_SUBSCR"),
            ("dict_sub", "BINARY_SUBSCR"),
            ("list_store", "STORE_SUBSCR"),
            # CPython compiles p, q = t, t2 to a SWAP, not to a tuple.
            ("build_unpack", "STORE_FAST"),
            ("build_list", "BUILD_LIST"),
            ("compare", "COMPARE_OP"),
            ("branch", "POP_JUMP_IF_FALSE"),
        ],
    )
    def test_baseline_cases(self, case, opname):
        lines = {
            "load_store": ("b = a", "a = 3"),
            "attr": ("b = o.x", "pass"),
            "attr_chain_none": ("b = o.t is None", "pass"),
            "int_add": ("b = a + 1", "a = 3"),
            "list_sub": ("b = l[1]", "l = [t, t2, 3]"),
            "tuple_sub": ("b = l[1]", "l = (t, t2, 3)"),
            "dict_sub": ("b = d['k']", "d = {'k': t, 'j': 1}"),
            "list_store": ("l[0] = t", "l = [t, t2, 3]"),
            "build_unpack": ("p, q = t, t2", "pass"),
            "build_list": ("b = [t, t2]", "pass"),
            "compare": ("b = a < 5", "a = 3"),
            "branch": ("if a < 5: b = a", "a = 3"),
        }
        line, setup = lines[case]
        ret = {"load_store": "b", "list_store": "l[0]", "build_unpack": "(p, q)"}
        src = (
            f"def fn(t, t2, o):\n    u = t + 1\n    {setup}\n"
            + f"    {line}\n" * 3
            + f"    return u, {ret.get(case, 'b')}\n"
        )
        namespace = {}
        exec(src, {"torch": torch}, namespace)
        self._same(namespace["fn"], taken=[opname])

    def test_defined_opcodes_are_not_overridden(self):
        from torch._C._dynamo import vm as cvm
        from torch._dynamo.symbolic_convert import InstructionTranslatorBase

        table = lower.lower(defs.DEFS, defs.CLASSES, cvm.micro_ops(), cvm.flags())
        pending = InstructionTranslatorBase.__subclasses__()
        while pending:
            cls = pending.pop()
            pending += cls.__subclasses__()
            for opcode in table:
                base = InstructionTranslatorBase.dispatch_table[opcode]
                self.assertIs(cls.dispatch_table[opcode], base, msg=dis.opname[opcode])

    def test_push_null(self):
        def fn(t, t2, o):
            f = torch.neg
            g = torch.sin
            return f(t) + g(t2)

        self._same(fn, taken=["PUSH_NULL"])

    def test_copy_swap(self):
        def fn(t, t2, o):
            l = [t, t2]
            l[0] += t2
            x = 1
            return l[0], 0 < x < 5, 0 < x < 1

        self._same(fn, taken=["COPY", "SWAP"])

    def test_jumps_unconditional(self):
        def fn(t, t2, o):
            x = (t if o is not None else t2) + 1
            for i in range(3):
                if i:
                    continue
                x = x + 1
            return x

        self._same(fn, taken=["JUMP_FORWARD", "JUMP_BACKWARD"])

    def test_load_const_without_arg(self):
        # Dynamo splits POP_JUMP_IF_NONE into a LOAD_CONST without arg, IS_OP and
        # a jump.
        def fn(t, t2, o):
            a = o.none
            if a is not None:
                return t
            return t2

        self._same(fn, taken=["LOAD_CONST"])

    def _global_fn(self, src, **globals_):
        namespace = {"torch": torch, **globals_}
        exec(src, namespace)
        return namespace["fn"]

    def test_load_builtin(self):
        def fn(t, t2, o):
            a = len([t, t2])
            if isinstance(t, torch.Tensor):
                a = abs(-a)
            return a

        self._same(fn, taken=["LOAD_GLOBAL"])

    def test_shadowed_builtin(self):
        src = "def fn(t, t2, o):\n    u = t\n    return abs(u)\n"
        fn = self._global_fn(src, abs=torch.neg)
        self._same(fn, not_taken=["LOAD_GLOBAL"])

    def test_global_written_and_deleted_in_trace(self):
        src = """
def fn(t, t2, o):
    global len
    len = torch.neg
    a = len(t)
    del len
    u = t2
    return a, len([u, u])
"""
        # Only the read after the delete may take a builtin, and does not, since
        # the name is still in symbolic_globals.
        self._same(self._global_fn(src), not_taken=["LOAD_GLOBAL"])

    def test_load_cell(self):
        x = torch.full((3,), 2.0)

        def fn(t, t2, o):
            a = t
            return a + x

        self._same(fn, taken=["LOAD_DEREF"])

    def test_cell_written_in_trace(self):
        x = 1

        def fn(t, t2, o):
            nonlocal x
            x = t
            a = t2
            b = x + a
            x = 1
            return b

        self._same(fn, not_taken=["LOAD_DEREF"])

    def test_deleted_cell(self):
        x = 1

        def fn(t, t2, o):
            nonlocal x
            x = 2
            del x
            a = t
            return a + x  # noqa: F821

        self._same(fn, not_taken=["LOAD_DEREF"])

    def test_cell_made_in_trace(self):
        # Making the cell writes it, so its reads stay in Python.
        def fn(t, t2, o):
            a = t

            def inner():
                b = t2
                return a + b

            return inner()

        self._same(fn, not_taken=["LOAD_DEREF"])

    @parametrize("op", ["==", "!=", "<", ">="])
    def test_str_compare(self, op):
        src = f"def fn(t, t2, o):\n    a = 'ab'\n    return a {op} 'b', a {op} 'ab'\n"
        self._same(self._global_fn(src), taken=["COMPARE_OP"])

    def test_mixed_compare_stays_python(self):
        def fn(t, t2, o):
            a = "ab"
            return a == 1, a != 1

        self._same(fn, not_taken=["COMPARE_OP"])

    def test_user_function_is_none(self):
        def fn(t, t2, o):
            a = _module
            return a is None, a is not None

        self._same(fn, taken=["IS_OP"])

    @parametrize("key", ["k", "z"])
    def test_str_in_dict(self, key):
        # The dict has a source, so the lookup is guarded.
        src = f"""
def fn(t, t2, d):
    u = t
    return "{key}" in d, "{key}" not in d
"""

        def args():
            return torch.ones(3), torch.zeros(3), {"k": 1}

        self._same(self._global_fn(src), args, taken=["CONTAINS_OP"])

    def test_contains_stays_python(self):
        def fn(t, t2, o):
            d = {1: t}
            l = ["k"]
            s = "kk"
            return 1 in d, "k" in l, "k" in s

        self._same(fn, not_taken=["CONTAINS_OP"])

    def test_break_on_tensor_index(self):
        # The VM gives the subscript back and Python breaks the graph there.
        def fn(t, t2, o):
            l = [t, t2]
            i = t.long()[0]
            a = l[0]
            b = l[i]
            return a + b + 1

        stats = self._same(fn, taken=["BINARY_SUBSCR"])
        self.assertGreater(stats[dis.opmap["BINARY_SUBSCR"]][1], 0)
        self.assertNotEqual(self._compile(fn, _tensors, True)[3], {})

    def test_speculation_log_is_identical(self):
        logs = []

        def probe(ctx):
            tx = ctx._ComptimeContext__tx
            entries = tx.speculation_log.entries
            logs.append(
                (
                    [(e.instruction_pointer, e.lineno, e.inst.opname) for e in entries],
                    tx.current_speculation
                    and tx.current_speculation.instruction_pointer,
                )
            )

        def fn(t, t2, o):
            l = [t, t2]
            a = l[0]
            l[1] = a
            two = 2
            n = 1 < two
            if n:
                b = l[1]
            comptime(probe)
            return b

        for vm in (False, True):
            with torch._dynamo.config.patch(enable_bytecode_vm=vm):
                torch._dynamo.reset()
                torch.compile(fn, backend="eager")(*_tensors())
        self.assertEqual(logs[0], logs[1])

    def test_graph_break_resume_point(self):
        def fn(t, t2, o):
            l = [t, t2]
            a = l[0]
            print("break")
            b = l[1]
            c = (a, print("break with a stack"), b)
            d, _, e = c
            return d + e

        with contextlib.redirect_stdout(None):
            self._same(fn, taken=["BINARY_SUBSCR", "UNPACK_SEQUENCE"])

    def test_failed_checkpoint_given_back(self):
        # BUILD_SET breaks with no checkpoint of its own, so the restart finds
        # a failed entry at the LOAD_FAST that starts the statement.
        def fn(t, t2, o):
            a = t + 1
            a = a + 1
            b = {a}
            return t2, len(b)

        stats = self._same(
            fn, taken=["LOAD_FAST"], inject_BUILD_SET_unimplemented_TESTING_ONLY=True
        )
        self.assertGreater(stats[dis.opmap["LOAD_FAST"]][1], 0)

    def test_break_in_decorated_op(self):
        def fn(t, t2, o):
            d = {"k": t}
            a = d["k"]
            try:
                b = d["missing"]
            except KeyError:
                b = a
            l = [t]
            c = l[0]
            return b + c

        self._same(fn, taken=["BINARY_SUBSCR"])

    def test_lineno_after_vm(self):
        def fn(t, t2, o):
            a = t
            b = a
            l = [b]
            b = l[0]
            raise ValueError("after VM lines")

        off = self._compile(fn, _tensors, False)
        on = self._compile(fn, _tensors, True)
        self.assertEqual(off[0][0][1], on[0][0][1])
        messages = []
        for vm in (False, True):
            with torch._dynamo.config.patch(enable_bytecode_vm=vm):
                torch._dynamo.reset()
                with self.assertRaises(torch._dynamo.exc.Unsupported) as cm:
                    torch.compile(fn, backend="eager", fullgraph=True)(*_tensors())
                messages.append(str(cm.exception))
        self.assertEqual(messages[0], messages[1])
        self.assertIn('raise ValueError("after VM lines")', messages[1])

    def test_blocks_stay_python(self):
        def fn(t, t2, o):
            with torch.no_grad():
                a = t
                b = a
            try:
                c = b
                d = c
            finally:
                e = t2
            return d + e

        self._same(fn)

    def test_inline(self):
        def inner(a, b):
            l = [a, b]
            x = l[0]
            y = l[1]
            return x + y

        def fn(t, t2, o):
            return inner(t, t2) + inner(t2, t)

        stats = self._same(fn, taken=["BINARY_SUBSCR"])
        self.assertEqual(stats[dis.opmap["BINARY_SUBSCR"]][0], 4)

    def test_lazy_not_realized_by_vm(self):
        def fn(t, t2, o):
            l = [t, t2]
            a = o.t is None
            b = o.t is None
            return l[0], a, b

        stats = self._same(fn, taken=["IS_OP"])
        taken, given_back = stats[dis.opmap["IS_OP"]]
        self.assertEqual((taken, given_back), (1, 1))

    def test_lazy_constant_stays_lazy(self):
        def fn(t, t2, o):
            a = o.x + 1
            b = o.x < 5
            return t, a, b

        self._same(fn, not_taken=["BINARY_OP", "COMPARE_OP"])

    def test_container_any_item(self):
        def fn(t, t2, o):
            l = [t, o.t, [t2]]
            a = l[1]
            b = l[2]
            c = b[0]
            p, q, r = l
            return l[0] is t, c is t2, a is q, b is r

        self._same(fn, taken=["BINARY_SUBSCR", "UNPACK_SEQUENCE"])

    @parametrize("index", ["0", "-1", "-3", "3", "-4", "10**30"])
    def test_index_edges(self, index):
        namespace = {}
        exec(
            "def fn(t, t2, o):\n"
            "    l = [t, t2, t + 2]\n"
            "    u = t\n"
            f"    return l[{index}]\n",
            {},
            namespace,
        )
        self._same(namespace["fn"])

    def test_unpack(self):
        def fn(t, t2, o):
            p, q = [t, t2]
            r, s = (q, p)
            u = (p, q, t)
            a, b, c = u
            return r - s, a, b, c

        self._same(fn, taken=["BUILD_LIST", "BUILD_TUPLE", "UNPACK_SEQUENCE"])

    @parametrize("targets", ["a, b", "a, b, c, d"])
    def test_unpack_length(self, targets):
        namespace = {}
        exec(
            f"def fn(t, t2, o):\n    l = [t, t2, t]\n    {targets} = l\n    return a\n",
            {},
            namespace,
        )
        self._same(namespace["fn"], not_taken=["UNPACK_SEQUENCE"])

    def test_list_store_side_effect(self):
        def fn(l, t):
            u = t
            l[0] = u
            l[-1] = u
            return l[0] + l[1]

        self._same(
            fn,
            args=lambda: ([torch.zeros(3), torch.zeros(3)], torch.ones(3)),
            taken=["STORE_SUBSCR"],
        )

    def test_store_in_hop_scope(self):
        def fn(x, pred):
            l = [x, x]

            def true_fn(y):
                l[0] = y
                return l[0] + 1

            def false_fn(y):
                return y

            return torch.cond(pred, true_fn, false_fn, (x,))

        self._same(
            fn,
            args=lambda: (torch.ones(3), torch.tensor(True)),
            not_taken=["STORE_SUBSCR"],
        )

    def test_attr_after_store(self):
        def fn(t, t2, o):
            u = t
            o.x = 11
            a = o.x
            return a, u

        self._same(fn, not_taken=["LOAD_ATTR"])

    @parametrize(
        "make,attr",
        [
            (_ClassAttr, "y"),
            (_Property, "y"),
            (_GetAttr, "y"),
            (_GetAttribute, "y"),
            (_Obj, "__dict__"),
            (_Obj, "__class__"),
            (_module, "y"),
        ],
        name_fn=lambda make, attr: f"{make.__name__.strip('_')}_{attr.strip('_')}",
    )
    def test_attr_not_instance_dict(self, make, attr):
        namespace = {}
        exec(
            "def fn(t, o):\n"
            "    u = t\n"
            f"    a = o.{attr}\n"
            f"    b = o.{attr}\n"
            "    return u\n",
            {},
            namespace,
        )
        self._same(
            namespace["fn"],
            args=lambda: (torch.ones(3), make()),
            not_taken=["LOAD_ATTR"],
        )

    def test_attr_cached_vt(self):
        def fn(t, t2, o):
            u = t
            a = o.t
            b = o.t
            return a is b, a + b, o.none, o.x, u

        self._same(fn, taken=["LOAD_ATTR"])

    @parametrize("value", ["None", "t", "[t]", "(t,)", "{1: t}", "3", "'a'"])
    def test_is_none(self, value):
        namespace = {}
        exec(
            "def fn(t, t2, o):\n"
            f"    x = {value}\n"
            "    return x is None, x is not None, x is x, None is None\n",
            {},
            namespace,
        )
        self._same(namespace["fn"])

    @parametrize("key", ["'k'", "'missing'", "True", "1"])
    def test_dict_subscr(self, key):
        namespace = {}
        exec(
            f"def fn(d, t):\n    u = t\n    return d[{key}]\n",
            {},
            namespace,
        )
        self._same(
            namespace["fn"], args=lambda: ({"k": torch.ones(2), 1: 5}, torch.ones(3))
        )

    def test_int_ops(self):
        def fn(t, t2, o):
            a = 3
            b = 10**30
            c = a + b
            d = a - b
            e = a * b
            a += 1
            f = b / 7
            g = True + 1
            return t, c, d, e, a, f, g

        stats = self._same(fn, taken=["BINARY_OP"])
        self.assertEqual(stats[dis.opmap["BINARY_OP"]][0], 3)

    def test_jumps(self):
        def fn(t, t2, o):
            n = None
            one = 1
            flag = one < 2
            out = []
            if flag:
                out.append(t)
            if not flag:
                out.append(t2)
            if one:
                out.append(t)
            if n:
                out.append(t2)
            while one < 3:
                one = one + 1
            if flag:
                out.append(t)
            return out, one

        self._same(fn, taken=["POP_JUMP_IF_FALSE", "POP_JUMP_IF_TRUE"])

    def test_assert_stays_python(self):
        namespace = {}
        exec(
            "def fn(t, t2, o):\n    flag = True\n    assert flag\n    return t\n",
            {},
            namespace,
        )
        self._same(namespace["fn"], not_taken=["POP_JUMP_IF_TRUE"])

    def test_with_method_specialization(self):
        def fn(t, t2, o):
            l = [t, t2]
            a = l[0]
            b = 1
            c = b + 2
            return a + o.t, c

        self._same(fn, enable_method_specialization=True)

    def test_no_leaks(self):
        from torch._dynamo.variables.base import VariableTracker
        from torch._dynamo.variables.constant import CONSTANT_VARIABLE_TRUE

        def fn(t, t2, o):
            l = [t, t2, 3]
            d = {"k": t}
            a = l[1]
            l[0] = a
            p, q = t, d["k"]
            three = 3
            if three < 5:
                b = o.x
            return p + q + b

        def compile_once():
            torch._dynamo.reset()
            torch.compile(fn, backend="eager")(*_tensors())

        def live():
            gc.collect()
            vts = sum(issubclass(type(x), VariableTracker) for x in gc.get_objects())
            return vts, sys.getrefcount(CONSTANT_VARIABLE_TRUE)

        with torch._dynamo.config.patch(enable_bytecode_vm=True):
            for _ in range(3):
                compile_once()
            before = live()
            for _ in range(20):
                compile_once()
            after = live()
        for x, y in zip(before, after):
            self.assertLess(y - x, 20)

    @parametrize(
        "text,message",
        [
            ("op NOPE\n POP 1", "not a bytecode"),
            ("POP 1", "outside an op block"),
            ("op NOP\n FOO", "unknown micro-op"),
            ("op NOP\n v = PEEK", "expected operands"),
            ("op NOP\n PEEK 0", "needs result register"),
            ("op NOP\n v = POP 1", "has no result register"),
            ("op NOP\n PUSH v", "not written yet"),
            ("op NOP\n POP 1\n v = PEEK 0", "a guard after an effect"),
            ("op NOP\n v = PEEK x", "expected a number or arg"),
            ("op NOP\n v = PEEK 0\n GUARD_TYPE v, Foo", "unknown class"),
            ("op NOP\n GUARD_INST foo", "unknown flag"),
            ("op NOP\n v = LOCAL name", "expected argval"),
            ("op NOP\n v = PEEK 0\n JUMP_IF v, 1", "expected True or False"),
            (
                "op NOP\n" + "".join(f" v{i} = PEEK 0\n" for i in range(9)),
                "more than 8 registers",
            ),
        ],
        name_fn=lambda text, message: message.replace(" ", "_"),
    )
    def test_lower_errors(self, text, message):
        from torch._C._dynamo import vm as cvm

        with self.assertRaisesRegex(AssertionError, message):
            lower.lower(text, defs.CLASSES, cvm.micro_ops(), cvm.flags())


instantiate_parametrized_tests(BytecodeVMTests)


if __name__ == "__main__":
    run_tests()
