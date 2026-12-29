# Owner(s): ["module: dynamo"]
"""Dict slots recorded as IR: a replay gives what plain Python gives."""

import dataclasses

import torch
import torch._dynamo.test_case
from torch._dynamo import config
from torch._dynamo.utils import counters
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
)


class OneField:
    def __init__(self, x, y=0):
        self.x = x
        self.y = y

    def __hash__(self):
        return hash(self.x)

    def __eq__(self, other):
        return self.x == other.x


class TwoFields(OneField):
    def __hash__(self):
        return hash((self.x, self.y))

    def __eq__(self, other):
        return self.x == other.x and self.y == other.y


class IsInstance(OneField):
    def __hash__(self):
        return hash((self.x, self.y))

    def __eq__(self, other):
        return isinstance(other, IsInstance) and self.x == other.x


class TypeHash(OneField):
    def __hash__(self):
        return hash((type(self), self.x))

    def __eq__(self, other):
        return type(self) is type(other) and self.x == other.x


class Method(OneField):
    def key(self):
        return (self.x, self.y)

    def __hash__(self):
        return hash(self.key())

    def __eq__(self, other):
        return self.key() == other.key()


class TupleNotEqual(OneField):
    def __eq__(self, other):
        return not ((self.x, self.y) != (other.x, other.y))

    __hash__ = OneField.__hash__


class TupleLess(OneField):
    # The order of tuples first compares the items for equality.
    def __eq__(self, other):
        a, b = (self.y, self.x), (other.y, other.x)
        return a <= b and b <= a

    __hash__ = OneField.__hash__


class TupleField(OneField):
    # A tuple that __eq__ reads, not one that it makes.
    def __init__(self, x, y=0):
        super().__init__(x, y)
        self.t = (x, y)

    def __eq__(self, other):
        return self.t == (other.x, other.y)

    __hash__ = OneField.__hash__


class InstanceMethod(Method):
    # The instance __dict__ hides the method of the class for some keys.
    def __init__(self, x, y=0):
        super().__init__(x, y)
        if y == -1:
            self.key = lambda: ("other", x)


class OneBucket(OneField):
    def __hash__(self):
        return 7

    __eq__ = OneField.__eq__


class WritesThenBranches(OneField):
    # A guard on y comes after the write.
    def __eq__(self, other):
        self.x.append(self.y)
        return "big" if self.y > 4 else "small"

    __hash__ = None


class ReadsIterator(OneField):
    # A guard on y comes after the steps of the iterator.
    def __eq__(self, other):
        items = tuple(self.x)
        return ("big" if self.y > 4 else "small"), items

    __hash__ = None


class Default:
    def __init__(self, x, y=0):
        self.x = x


@dataclasses.dataclass(frozen=True)
class Frozen:
    x: object
    y: object = 0


NAN = float("nan")
_LOG = []


class Effect(OneField):
    def __hash__(self):
        return hash(self.x)

    def __eq__(self, other):
        _LOG.append(self.x)
        return self.x == other.x


_KEY_CLASSES = [
    OneField,
    TwoFields,
    IsInstance,
    TypeHash,
    Method,
    InstanceMethod,
    TupleNotEqual,
    TupleLess,
    TupleField,
    OneBucket,
    Default,
    Frozen,
    Effect,
]


class DictIRTests(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def setUp(self):
        super().setUp()
        patch = config.patch(enable_method_specialization=True)
        patch.__enter__()
        self.addCleanup(patch.__exit__, None, None, None)

    def check(self, fn, hits=1):
        """fn() traced gives what fn() gives, with some calls replayed."""
        _LOG.clear()
        want, want_log = fn(), list(_LOG)
        _LOG.clear()
        compiled = torch.compile(
            lambda x: (x + 1, fn()), backend="eager", fullgraph=True
        )
        # repr: 1, 1.0 and True are equal.
        self.assertEqual(repr(compiled(torch.ones(1))[1]), repr(want))
        self.assertEqual(_LOG, want_log)
        self.assertGreaterEqual(counters["m_cache"]["m_cache_hit"], hits)

    # -1 and -2 have one hash, and so do 1, 1.0 and True.
    @parametrize("key_class", _KEY_CLASSES)
    def test_user_keys(self, key_class):
        def fn():
            d = {key_class(-1): "a", key_class(1, -1): "b"}
            out = [key_class(-1) in d for _ in range(3)]
            for x, y in (
                (-1, 0),
                (-2, 0),
                (1, -1),
                (1, -2),
                (1.0, -1),
                (True, -1),
                (5, 0),
            ):
                k = key_class(x, y)
                out.append((k in d, d.get(k), d.pop(k, "absent"), len(d)))
                d[k] = x
                out.append((d[k], d.setdefault(k, "c"), len(d)))
            return out, list(d.values())

        self.check(fn)

    @parametrize("key_class", [TwoFields, IsInstance, Method, Frozen])
    def test_fields_share_a_value(self, key_class):
        # self.x, self.y and other.x are one VT in the recording.
        def fn():
            one = 1
            d = {key_class(one, one): "a"}
            return [
                d.get(key_class(*k)) for k in ((one, one), (one, 2), (2, one), (one, 2))
            ]

        self.check(fn)

    def test_constant_keys(self):
        def fn():
            d = {1: "int", "a": "str", None: "none", (1, "b"): "tuple", -1: "minus"}
            keys = (
                1,
                1.0,
                True,
                "a",
                "z",
                None,
                (1, "b"),
                (1.0, "b"),
                (1, "c"),
                -1,
                -2,
            )
            return [(k in d, d.get(k, "absent")) for k in keys for _ in range(2)]

        self.check(fn)

    def test_missing_key_raises(self):
        def fn():
            d = {"a": 1}
            out = []
            for k in ("a", "b", "a", "c"):
                try:
                    out.append(d[k])
                except KeyError as e:
                    out.append(e.args)
            return out

        self.check(fn)

    def test_writes(self):
        def fn():
            out = []
            for i in range(4):
                d = {"a": i, "b": 2}
                d["a"] = 5
                d["c"] = i
                del d["b"]
                out += [
                    d.pop("a"),
                    d.pop("a", "gone"),
                    d.setdefault("e", i),
                    d.setdefault("e", 9),
                ]
                d.update({"e": 0, "f": 1})
                out += [d.popitem(), list(d.items()), d.copy(), d | {"c": 7}]
                d |= {"g": i}
                out.append(len(d))
                d.clear()
                out.append((len(d), d))
            return out

        self.check(fn)

    def test_guard_after_a_write(self):
        # A guard that fails after the append must not append again.
        def fn():
            objs = [WritesThenBranches([], y) for y in (1, 2, 7, 8)]
            return [(o == 0, o.x) for o in objs]

        self.check(fn)

    def test_guard_after_an_iterator(self):
        def fn():
            return [ReadsIterator(iter(range(3)), y) == 0 for y in (1, 2, 7, 8)]

        self.check(fn)

    def test_input_dict_is_written(self):
        def fn(x, d):
            for k in ("a", "b", "c"):
                d[k] = d.get(k, 0) + 1
            del d["b"]
            d["b"] = 9
            return x + d["a"]

        got, want = {"a": 1, "b": 2}, {"a": 1, "b": 2}
        x = torch.ones(1)
        self.assertEqual(
            torch.compile(fn, backend="eager", fullgraph=True)(x, got), fn(x, want)
        )
        self.assertEqual(list(got.items()), list(want.items()))

    def test_merge_and_copy_of_equal_hashes(self):
        def fn():
            out = []
            for _ in range(3):
                d = {OneField(-1): 1}
                e = {OneField(-2): 2, OneField(-1): 3}
                out.append(list((d | e).values()))
                d.update(e)
                out.append((list(d.values()), list(d.copy().values()), d == e))
            return out

        self.check(fn)

    def test_compare(self):
        def fn():
            pairs = (
                ({"a": 1}, {"a": 1}),
                ({"a": 1}, {"a": 1.0}),
                ({"a": 1}, {"a": 2}),
                ({"a": 1}, {"b": 1}),
                ({"a": 1, "b": 2}, {"b": 2, "a": 1}),
                ({"a": 1}, {}),
                ({"a": float("nan")}, {"a": float("nan")}),
                ({"a": OneField(1)}, {"a": OneField(1)}),
                ({"a": [1]}, {"a": [1]}),
            )
            return [(a == b, a != b) for a, b in pairs for _ in range(2)]

        self.check(fn)

    # Without the cache too, dict == dict calls __eq__ more times than CPython.
    @parametrize("key_class", [c for c in _KEY_CLASSES if c is not Effect])
    def test_compare_user_keys(self, key_class):
        def fn():
            k = key_class
            same = k(1)
            pairs = (
                ({k(1): 1}, {k(1): 1}),
                ({k(1): 1}, {k(1): 2}),
                ({k(1): 1}, {k(2): 1}),
                ({k(-1): 1}, {k(-2): 1}),
                ({k(1, 1): 1}, {k(1, 2): 1}),
                ({k(1): 1, "a": 2}, {"a": 2, k(1.0): 1.0}),
                ({same: 1, k(2): 2}, {k(2): 2, same: 1}),
                ({(k(1), 2): 1}, {(k(1), 2): 1}),
                ({"a": k(1)}, {"a": k(1)}),
                ({"a": k(1)}, {"a": k(2)}),
                ({k(1): float("nan")}, {k(1): float("nan")}),
                ({k(1): NAN}, {k(1): NAN}),
                ({k(1): [1]}, {k(1): [1]}),
                ({k(1): {"b": 1}}, {k(1): {"b": 2}}),
            )
            return [(a == b, a != b) for a, b in pairs for _ in range(2)]

        self.check(fn)

    def test_compare_symbolic_float(self):
        # The second float makes the input symbolic. Its VT adds FX nodes.
        def fn(x, y, n):
            d, e = {OneField(0): y}, {OneField(0): 0}
            for i in range(1, n):
                d[OneField(i)] = e[OneField(i)] = i
            return x + 1, d == e

        # The compare can be in the root frame or in an inlined one.
        def outer(x, y, n):
            return fn(x, y, n)

        for f in (fn, outer):
            self.check_floats(f)

    def check_floats(self, fn):
        torch._dynamo.reset()
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        for n, y in enumerate((1.0, 2.0, 3.0, 0.0), 1):
            self.assertEqual(compiled(torch.ones(1), y, n), fn(torch.ones(1), y, n))

    def test_user_setitem_runs_once(self):
        # The write is in code that is not an op, so it is not stored and fn does
        # not run again.
        class Log:
            def __init__(self):
                self.log = []

            def __setitem__(self, k, v):
                self.log.append((k, v))

        def fn():
            o = Log()
            for i in range(5):
                o["a"] = i
            return o.log

        self.check(fn, hits=0)

    def test_views(self):
        def fn():
            out = []
            for i in range(3):
                d = {"a": i, "b": 2}
                keys, items = d.keys(), d.items()
                d["c"] = 3
                out += [
                    len(keys),
                    "c" in keys,
                    "z" in keys,
                    list(items),
                    list(d.values()),
                ]
            return out

        self.check(fn)


instantiate_parametrized_tests(DictIRTests)

if __name__ == "__main__":
    from torch.testing._internal.common_utils import run_tests

    run_tests()
