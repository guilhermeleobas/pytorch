"""Build the graph of a call from its path and its bytecode."""

from __future__ import annotations

import builtins
import dis
import functools
import importlib
import inspect
import operator
import sys
import types
from typing import Any, cast, NamedTuple, TYPE_CHECKING

from torch._C._dynamo.ir import CachedFn, UnboxField

from .graph import (
    BINARY,
    BoundMethod,
    Build,
    call_ex,
    COMPARE,
    Const,
    contains,
    Graph,
    Node,
    not_contains,
    Ref,
)


if TYPE_CHECKING:
    from collections.abc import Callable

    from .path import Event, Frame


class CannotTrace(Exception):
    pass


class _Raised(Exception):
    """The path ends in an exception that the slot does not catch."""


class _Null:
    pass


class _Iter:
    """An iterator over items whose number is a constant."""

    def __init__(self, items: list[Any]) -> None:
        self.items = items
        self.next = 0


class _Cell:
    def __init__(self, content: Any = None) -> None:
        self.content = content


class _Function:
    """A function that the slot makes: a generator expression or a comprehension."""

    def __init__(self, code: types.CodeType) -> None:
        self.code = code
        self.closure: list[_Cell] = []


class _Generator:
    def __init__(self, function: _Function, args: list[Any]) -> None:
        self.function = function
        self.args = args


def build_string(*parts: str) -> str:
    return "".join(parts)


_NULL = _Null()
_IMMUTABLE = (
    types.ModuleType,
    types.FunctionType,
    types.BuiltinFunctionType,
    types.WrapperDescriptorType,
    types.MethodDescriptorType,
    type,
    tuple,
    str,
    int,
    float,
    frozenset,
    range,
    type(None),
    type(NotImplemented),
    type(...),
)
# Computed while tracing if all the operands are immutable constants.
_FOLDED = {
    hasattr,
    *BINARY.values(),
    *COMPARE.values(),
    bool,
    build_string,
    contains,
    format,
    getattr,
    isinstance,
    issubclass,
    len,
    not_contains,
    operator.getitem,
    operator.is_,
    operator.is_not,
    operator.neg,
    operator.not_,
    str,
    type,
}
# C functions that only read. If one runs Python code, _only_reads checks that too.
_PURE = _FOLDED | {
    all,
    any,
    call_ex,
    callable,
    hash,
    id,
    iter,
    max,
    min,
    repr,
    slice,
    sorted,
}
_READ_METHODS = {
    "__contains__",
    "__get__",
    "__getitem__",
    "__hash__",
    "__instancecheck__",
    "__len__",
    "copy",
    "count",
    "get",
    "index",
    "items",
    "keys",
    "values",
}
_WRITES = {
    "DELETE_ATTR",
    "DELETE_GLOBAL",
    "DELETE_SUBSCR",
    "STORE_ATTR",
    "STORE_DEREF",
    "STORE_GLOBAL",
    "STORE_SLICE",
    "STORE_SUBSCR",
}
# The identity and the type of the operands decide the result.
_TYPE_CHECKS = {callable, isinstance, operator.is_, operator.is_not, type}
_OBJECT_CLASS = object.__dict__["__class__"]
_HEAP_TYPE = 1 << 9  # Py_TPFLAGS_HEAPTYPE
# The same operands give the same value until something is written.
_REUSED = {
    bool,
    contains,
    getattr,
    isinstance,
    issubclass,
    not_contains,
    operator.is_,
    operator.is_not,
    operator.not_,
    type,
}
# A slot of these types writes nothing.
_VALUE_TYPES = (
    int,
    float,
    complex,
    bool,
    str,
    bytes,
    tuple,
    frozenset,
    range,
    slice,
    type(None),
)
CONTAINERS = (list, tuple, slice, dict, set, frozenset, range)
_CONVERT = {1: str, 2: repr, 3: ascii}
_NEGATED = {"true": "false", "false": "true"}


class _Decoded(NamedTuple):
    instructions: list[dis.Instruction]
    # offset -> the index of its instruction
    position: dict[int, int]
    tries: list[tuple[int, int]]


@functools.cache
def _decode(code: types.CodeType) -> _Decoded:
    instructions = list(dis.get_instructions(code))
    index = {inst.offset: i for i, inst in enumerate(instructions)}
    is_generator = code.co_flags & inspect.CO_GENERATOR
    bytecode: Any = dis.Bytecode(code)
    entries = () if is_generator else bytecode.exception_entries
    return _Decoded(instructions, index, [(e.start, e.end) for e in entries])


@functools.cache
def _has_write(code: types.CodeType) -> bool:
    writes = {inst.opname for inst in _decode(code).instructions} & _WRITES
    # An __init__ sets the attributes of a new object.
    return bool(writes - {"STORE_ATTR"} if code.co_name == "__init__" else writes)


class Rules:
    """What the tracer has to be told about functions."""

    def __init__(
        self,
        inline: Callable[[types.CodeType], bool],
        writes_nothing: set[Any],
        python_type: Callable[[type], type | None],
        type_only: set[Any],
        class_only: set[Any],
        user_class_attr: Callable[[Any], str | None],
        is_own_class: Callable[[type], bool],
        build: Any,
        box: Any,
        num_items: dict[type, int],
        is_lazy: Callable[[Any], bool],
    ) -> None:
        # Walk into the function. Any other function is one node, and so is one
        # that has something the tracer cannot follow.
        self.inline = inline
        # Has no effect that matters if the slot runs again, so a guard can come
        # after it.
        self.writes_nothing = writes_nothing
        self.reading_code = {
            code
            for fn in writes_nothing
            if (code := getattr(inspect.unwrap(fn), "__code__", None)) is not None
        }
        # The Python type of a VariableTracker class, or None if it is not fixed.
        self.python_type = python_type
        # The classes of the arguments fix the result.
        self.type_only = type_only
        # A user's class that is in the key fixes the result, with the constants.
        self.class_only = class_only
        # The attribute of a VariableTracker with the user's class that is in the key.
        self.user_class_attr = user_class_attr
        # A class of Dynamo, which does not change.
        self.is_own_class = is_own_class
        # VariableTracker.build(tx, value). With a source, it adds guards to the
        # frame.
        self.build = build
        # ConstantVariable.create. The .value of its result is its argument.
        self.box = box
        # The number of .items of a VariableTracker class, if it is fixed.
        self.num_items = num_items
        # Its class says nothing about the value.
        self.is_lazy = is_lazy

    def skip(self, code: types.CodeType) -> bool:
        """What the function runs is not needed: it is one node, and it is known if
        it writes."""
        return code in self.reading_code or _has_write(code) and not self.inline(code)


def _is_wrapper(fn: Any) -> bool:
    return type(fn) is CachedFn


class Tracer:
    def __init__(
        self,
        rules: Rules,
        names: list[str],
        values: list[Any],
        opaque: set[types.CodeType],
    ) -> None:
        self.rules = rules
        # The functions that are one node, because the tracer cannot follow them.
        self.opaque = opaque
        self.names = names
        self.inputs = [
            Ref(i, None if rules.is_lazy(v) else v) for i, v in enumerate(values)
        ]
        for ref in self.inputs:
            if ref.vt is not None and (attr := rules.user_class_attr(ref.vt)):
                ref.user_class = getattr(ref.vt, attr)
        self.nodes: list[Node] = []
        self.written = False
        # What learn_class learned: (ref, attribute, old value).
        self.learned: list[tuple[Ref, str, Any]] = []
        self.reused: dict[Any, Ref] = {}
        self.guards: set[Any] = set()
        self.built: list[Build] = []

    # Nodes

    def node(
        self, fn: Any, *args: Any, in_try: bool = False, pure: bool | None = None
    ) -> Any:
        folded = self._fold(fn, args)
        if folded is not None:
            return folded
        pure = self._is_pure(fn, args) if pure is None else pure
        key = self._key((Const(fn), *args)) if pure and fn in _REUSED else None
        if key is not None and key in self.reused:
            return self.reused[key]
        for a in args:
            self.use(a)
        self.written = self.written or not pure
        self.nodes.append(Node(fn, args, in_try, self.written))
        ref = Ref(len(self.names) + len(self.nodes) - 1)
        if not pure:
            self.reused.clear()
        if key is not None:
            self.reused[key] = ref
        return ref

    def use(self, x: Any) -> None:
        """A list or dict is made where it is used, so a second use would be of
        another object."""
        if isinstance(x, Build):
            if x.kind is not tuple:
                if any(x is b for b in self.built):
                    raise CannotTrace(f"a second use of a new {x.kind.__name__}")
                self.built.append(x)
            for item in x.items:
                self.use(item[1] if x.kind is dict else item)

    def _key(self, x: Any) -> Any:
        if isinstance(x, tuple):
            keys = tuple(map(self._key, x))
            return None if None in keys else keys
        if isinstance(x, Ref):
            return ("ref", x.i)
        # The node holds the constant, so its id stays valid.
        return ("const", id(x.value)) if isinstance(x, Const) else None

    def _fold(self, fn: Any, args: tuple[Any, ...]) -> Any:
        first = cast(Any, args[0] if args else None)
        if (
            fn in (contains, not_contains, isinstance, issubclass)
            and isinstance(args[1], Build)
            and all(isinstance(x, Const) for x in args[1].items)
        ):
            args = (first, Const(tuple(x.value for x in args[1].items)))
        if isinstance(first, Ref) and first.value_type is not None:
            return self._fold_typed(fn, first.value_type, args[1:])
        if isinstance(first, Ref) and first.user_class and first.vt is None:
            return self._fold_user_value(fn, first.user_class, args[1:])
        if fn in _TYPE_CHECKS and all(isinstance(a, Const) for a in args):
            return Const(fn(*(a.value for a in args)))
        if isinstance(first, Ref) and first.vt is not None:
            if fn is type and len(args) == 1:
                return Const(type(first.vt))
            if fn is isinstance and isinstance(args[1], Const):
                return Const(isinstance(first.vt, args[1].value))
        if fn not in _FOLDED or not all(
            isinstance(a, Const) and (a.frozen or isinstance(a.value, _IMMUTABLE))
            for a in args
        ):
            return None
        if fn is getattr and isinstance(first.value, types.ModuleType):
            return self._module_attr(first.value, args[1].value)
        try:
            value = fn(*(a.value for a in args))
        except Exception:
            return None
        frozen = fn in (getattr, operator.getitem) and first.frozen
        return Const(value, frozen) if frozen or isinstance(value, _IMMUTABLE) else None

    def _fold_user_value(
        self, fn: Any, cls: type, others: tuple[Any, ...]
    ) -> Const | None:
        if fn is type and not others:
            return Const(cls)
        if fn is isinstance and isinstance(others[0], Const):
            # Without code of a metaclass, or a __class__ of the object.
            plain = inspect.getattr_static(cls, "__class__") is _OBJECT_CLASS
            if plain and type(others[0].value) is type:
                return Const(issubclass(cls, others[0].value))
        if fn in (operator.is_, operator.is_not) and isinstance(others[0], Const):
            if type(others[0].value) is not cls:
                return Const(fn is operator.is_not)
        return None

    def _fold_typed(
        self, fn: Any, value_type: type, others: tuple[Any, ...]
    ) -> Const | None:
        """What the type of the first operand decides."""
        if fn is type and not others:
            return Const(value_type)
        if len(others) != 1 or not isinstance(others[0], Const):
            return None
        other = others[0].value
        if fn is isinstance:
            return Const(issubclass(value_type, other))
        # Of another type, so it is not None or NotImplemented, and not equal to them.
        if fn in (operator.is_, operator.is_not) and type(other) is not value_type:
            return Const(fn is operator.is_not)
        if fn in (contains, not_contains) and type(other) is tuple:
            if all(
                x is None or x is NotImplemented for x in other
            ) and value_type is not type(None):
                return Const(fn is not_contains)
        return None

    def num_items(self, x: Any) -> int | None:
        if not isinstance(x, Ref) or x.i < len(self.names):
            return None
        node = self.nodes[x.i - len(self.names)]
        if (
            node.fn is getattr
            and isinstance(node.args[0], Ref)
            and node.args[0].vt is not None
            and isinstance(node.args[1], Const)
            and node.args[1].value == "items"
        ):
            return self.rules.num_items.get(type(node.args[0].vt))
        return None

    def _module_attr(self, module: types.ModuleType, name: str) -> Const | None:
        value = getattr(module, name)
        constant = (
            name.isupper()
            or module is sys
            or isinstance(value, (type, *_IMMUTABLE[:5]))
        )
        # Any other attribute, such as a config flag, is read on each replay.
        return Const(value) if constant else None

    def _is_pure(self, fn: Any, args: tuple[Any, ...] = ()) -> bool:
        if fn is call_ex:
            return isinstance(args[0], Const) and self._is_pure(args[0].value)
        if isinstance(fn, (types.WrapperDescriptorType, types.MethodDescriptorType)):
            return fn.__objclass__ in _VALUE_TYPES or fn.__name__ in _READ_METHODS
        if isinstance(fn, (types.MethodWrapperType, types.BuiltinMethodType)):
            if type(fn.__self__) in _VALUE_TYPES or fn.__name__ in _READ_METHODS:
                return True
            if fn == object.__init__.__get__(fn.__self__):
                return True
        if isinstance(fn, functools._lru_cache_wrapper):
            return True
        try:
            return (
                fn in _PURE
                or fn in self.rules.writes_nothing
                or fn in self.rules.type_only
            )
        except TypeError:
            return False

    def _only_reads(self, events: list[Event]) -> bool:
        """The Python code that the call ran has no write, and the C functions that
        it called only read."""
        for e in events:
            if e.kind == "frame":
                if e.data.code in self.rules.reading_code:
                    continue
                if _has_write(e.data.code) or not self._only_reads(e.data.events):
                    return False
            elif e.kind == "call":
                func = e.data[0]
                # The path has the frame of a Python function or an __init__.
                has_frame = isinstance(func, (types.FunctionType, type))
                if not has_frame and not self._is_pure(func):
                    return False
        return True

    def guard(self, kind: str, x: Any, want: Any = None) -> None:
        while kind in _NEGATED and isinstance(x, Ref) and x.i >= len(self.names):
            node = self.nodes[x.i - len(self.names)]
            if node.fn not in (bool, operator.not_) or type(node.args[0]) is not Ref:
                break
            kind = _NEGATED[kind] if node.fn is operator.not_ else kind
            x = node.args[0]
        if kind in _NEGATED and x.i >= len(self.names):
            node = self.nodes[x.i - len(self.names)]
            if node.fn in (operator.is_, operator.is_not) and (
                isinstance(node.args[0], Ref)
                and isinstance(node.args[1], Const)
                and node.args[1].value is None
            ):
                is_none = (node.fn is operator.is_) == (kind == "true")
                kind, x = "none" if is_none else "not none", node.args[0]
        key = (kind, x.i, want)
        if key in self.guards:
            return
        self.guards.add(key)
        args = (x,) if want is None else (x, Const(want))
        self.nodes.append(Node(kind, args, written=self.written))

    def learn_class(self, x: Ref, vt: Any) -> None:
        """Make x a VariableTracker of the class of vt, with a guard."""
        node = self.nodes[x.i - len(self.names)] if x.i >= len(self.names) else None
        python_type = self.rules.python_type(type(vt))
        # Both make a constant of a value: build(tx, value) and create(value).
        if node is not None and (
            node.fn is self.rules.box
            and len(node.args) == 1
            or node.fn is self.rules.build
        ):
            value = node.args[-1]
            if isinstance(value, Const):
                self.learn(x, "boxed", value)
            elif (
                python_type is not None
                and python_type not in CONTAINERS
                and isinstance(value, Ref)
            ):
                # The type of the value decides the class of its box.
                if value.value_type is None:
                    self.guard("type", value, python_type)
                    self.learn(value, "value_type", python_type)
                self.learn(x, "boxed", value)
        if x.boxed is None:
            self.guard("type", x, type(vt))
        if not self.rules.is_lazy(vt):
            self.learn(x, "vt", vt)

    def learn(self, ref: Ref, name: str, value: Any) -> None:
        self.learned.append((ref, name, getattr(ref, name)))
        setattr(ref, name, value)

    # Attributes and calls

    def getattr(self, x: Any, name: str, events: list[Event], in_try: bool) -> Any:
        if isinstance(x, Const) and self._is_fixed(x) and isinstance(x.value, type):
            attr = inspect.getattr_static(x.value, name, None)
            if isinstance(attr, classmethod):
                return BoundMethod(attr.__func__, x)
        if not isinstance(x, Ref) or x.vt is None:
            return self.node(getattr, x, Const(name), in_try=in_try, pure=True)
        if name == "value" and x.boxed is not None:
            return x.boxed
        vt = x.vt
        cls = type(vt)
        if name.startswith("tp_as_") and self.rules.python_type(cls) is not None:
            return Const(getattr(vt, name), frozen=True)
        user_class_attr = self.rules.user_class_attr(vt)
        if x.user_class is not None and name == user_class_attr:
            return Const(x.user_class)
        attr = inspect.getattr_static(cls, name, None)
        if isinstance(attr, (types.FunctionType, UnboxField)) or _is_wrapper(attr):
            return BoundMethod(attr, x)
        if isinstance(attr, staticmethod):
            return Const(attr.__func__)
        if isinstance(attr, classmethod):
            return BoundMethod(attr.__func__, Const(cls))
        getter: Any = attr.fget if isinstance(attr, property) else None
        if getter is not None and self.can_inline(getter):
            saved = self.save()
            try:
                return self.inline(getter, events, [x], {}, in_try)
            except CannotTrace:
                self.restore(saved, getter)
        # Another instance can have its own value of any other class attribute.
        if isinstance(attr, type) and name not in vars(vt):
            return Const(attr)
        ref = self.node(getattr, x, Const(name), in_try=in_try, pure=True)
        if name == "value" and self.rules.python_type(cls) not in (*CONTAINERS, None):
            ref.value_type = self.rules.python_type(cls)
        if name == "value":
            ref.user_class = x.user_class
        return ref

    def call(
        self,
        fn: Any,
        args: list[Any],
        kwargs: dict[str, Any],
        events: list[Event],
        in_try: bool,
    ) -> Any:
        if isinstance(fn, _Function):
            if not fn.code.co_flags & inspect.CO_GENERATOR:
                raise CannotTrace("a call of a function made by the slot")
            return _Generator(fn, args)
        if isinstance(fn, BoundMethod):
            return self.call(
                Const(fn.func), [fn.receiver, *args], kwargs, events, in_try
            )
        if isinstance(fn, Const):
            return self._call_constant(fn.value, args, kwargs, events, in_try)
        node = self.nodes[fn.i - len(self.names)] if fn.i >= len(self.names) else None
        if (
            node is not None
            and node.fn is getattr
            and isinstance(node.args[0], Ref)
            and isinstance(node.args[1], Const)
        ):
            func, receiver = next(
                (e.data for e in events if e.kind == "call"), (None, None)
            )
            x, name = node.args[0], node.args[1].value
            if (
                isinstance(func, types.FunctionType)
                and inspect.getattr_static(type(receiver), name, None) is func
                and self.rules.inline(func.__code__)
            ):
                # With this guard, it is the same method on a replay.
                self.learn_class(x, receiver)
                return self.call(Const(func), [x, *args], kwargs, events, in_try)
        return self.node(
            call_ex,
            fn,
            Build(args),
            Build(kwargs.items(), dict),
            in_try=in_try,
            pure=bool(events) and self._only_reads(events),
        )

    def _call_constant(
        self,
        fn: Any,
        args: list[Any],
        kwargs: dict[str, Any],
        events: list[Event],
        in_try: bool,
    ) -> Any:
        if isinstance(fn, UnboxField):
            return self.getattr(args[0], fn.name, events, in_try)
        if isinstance(fn, types.MethodType):
            return self.call(
                Const(fn.__func__), [Const(fn.__self__), *args], kwargs, events, in_try
            )
        if isinstance(fn, functools.partial):
            kwargs = {**{k: Const(v) for k, v in fn.keywords.items()}, **kwargs}
            return self.call(
                Const(fn.func), [*map(Const, fn.args), *args], kwargs, events, in_try
            )
        if any(
            isinstance(a, (_Generator, _Function, _Iter))
            for a in (*args, *kwargs.values())
        ):
            raise CannotTrace(f"a generator given to {fn}")
        if (
            getattr(fn, "__name__", "") == "python_type"
            and isinstance(args[0], Ref)
            and args[0].vt is not None
        ):
            python_type = self.rules.python_type(type(args[0].vt))
            if python_type is not None:
                return Const(python_type)
        try:
            type_only = fn in self.rules.type_only
            class_only = fn in self.rules.class_only
        except TypeError:
            type_only = class_only = False
        if class_only and not kwargs and all(map(self._is_fixed, args)):
            values = [a.vt if isinstance(a, Ref) else a.value for a in args]
            return Const(fn(*values))
        if type_only and not any(
            isinstance(a, Ref) and a.vt is None for a in (*args, *kwargs.values())
        ):
            values = [a.vt if isinstance(a, Ref) else a.value for a in args]
            return Const(fn(*values, **{k: a.value for k, a in kwargs.items()}))
        if _is_wrapper(fn):
            code = fn.__wrapped__.__code__
            events = [e for e in events if e.kind == "frame" and e.data.code is code]
            return self.inline(fn.__wrapped__, events, args, kwargs, in_try)
        if self._is_needless_cycle_check(fn, args):
            # The wrapper only runs __wrapped__.
            frame = next((e.data for e in events if e.kind == "frame"), None)
            code = fn.__wrapped__.__code__
            inner = [
                e
                for e in (frame.events if frame else ())
                if e.kind == "frame" and e.data.code is code
            ]
            return self.inline(fn.__wrapped__, inner, args, kwargs, in_try)
        if (
            isinstance(fn, types.FunctionType)
            and not self._is_pure(fn)
            and self.can_inline(fn)
        ):
            saved = self.save()
            try:
                return self.inline(fn, events, args, kwargs, in_try)
            except CannotTrace:
                self.restore(saved, fn)
        pure = self._is_pure(fn) or bool(events) and self._only_reads(events)
        if fn in (int, float) and len(args) == 1 and isinstance(args[0], Ref):
            pure = args[0].value_type in _VALUE_TYPES
        return self._add_call(fn, args, kwargs, in_try, pure)

    def _is_fixed(self, x: Any) -> bool:
        """x is a VariableTracker or a constant. If it is a class, or stands for one,
        the class cannot change in the life of the graph."""
        if isinstance(x, Ref):
            return x.vt is not None and x.user_class is not None
        if not isinstance(x, Const) or not isinstance(x.value, type):
            return isinstance(x, Const) and isinstance(x.value, _IMMUTABLE)
        if self.rules.is_own_class(x.value) or not x.value.__flags__ & _HEAP_TYPE:
            return True
        users = (ref.user_class for ref in self.inputs if ref.user_class is not None)
        return any(x.value in cls.__mro__ for cls in users)

    def save(self) -> tuple[Any, ...]:
        copies = (dict(self.reused), set(self.guards), list(self.built))
        return len(self.nodes), len(self.learned), self.written, copies

    def can_inline(self, fn: types.FunctionType) -> bool:
        return fn.__code__ not in self.opaque and self.rules.inline(fn.__code__)

    def restore(self, saved: tuple[Any, ...], fn: types.FunctionType) -> None:
        """Forget what came after save(), and make fn one node."""
        self.opaque.add(fn.__code__)
        nodes, learned, self.written, copies = saved
        self.reused, self.guards, self.built = copies
        del self.nodes[nodes:]
        while len(self.learned) > learned:
            ref, name, value = self.learned.pop()
            setattr(ref, name, value)

    def _is_needless_cycle_check(self, fn: Any, args: list[Any]) -> bool:
        """VariableTracker._add_call_once_guard, on a value that is not a container."""
        if not getattr(fn, "_call_once_guarded", False):
            return False
        vt = args[0].vt if isinstance(args[0], Ref) else None
        return vt is not None and self.rules.python_type(type(vt)) not in (
            *CONTAINERS,
            None,
        )

    def _add_call(
        self, fn: Any, args: list[Any], kwargs: dict[str, Any], in_try: bool, pure: bool
    ) -> Any:
        if kwargs or isinstance(fn, types.FunctionType) and fn in (contains, call_ex):
            return self.node(
                call_ex,
                Const(fn),
                Build(args),
                Build(kwargs.items(), dict),
                in_try=in_try,
                pure=pure,
            )
        try:
            hash(fn)
        except TypeError:
            return self.node(
                call_ex,
                Const(fn),
                Build(args),
                Build((), dict),
                in_try=in_try,
                pure=pure,
            )
        return self.node(fn, *args, in_try=in_try, pure=pure)

    def inline(
        self,
        fn: types.FunctionType,
        events: list[Event],
        args: list[Any],
        kwargs: dict[str, Any],
        in_try: bool,
    ) -> Any:
        frame = next((e.data for e in events if e.kind == "frame"), None)
        if frame is None or frame.code is not fn.__code__:
            raise CannotTrace(f"no frame of {fn.__qualname__}")
        return self.walk(fn, frame, args, kwargs, in_try)

    def walk(
        self,
        fn: types.FunctionType,
        frame: Frame,
        args: list[Any],
        kwargs: dict[str, Any],
        in_try: bool = False,
    ) -> Any:
        code = fn.__code__
        if code.co_flags & inspect.CO_GENERATOR:
            raise CannotTrace(f"{fn.__qualname__} is a generator")
        closure = [_Cell(Const(c.cell_contents)) for c in fn.__closure__ or ()]
        variables = _bind(fn, args, kwargs)
        return _Walk(
            self,
            code,
            fn.__globals__,
            fn.__qualname__,
            closure,
            variables,
            frame.events,
            in_try,
        ).run()

    def unpack(
        self, generator: _Generator, events: list[Event], globals_: dict[str, Any]
    ) -> list[Any]:
        """The items of a generator expression that is read to its end."""
        code = generator.function.code
        # It has one frame for each time that it runs up to a yield.
        path = [
            e
            for f in events
            if f.kind == "frame" and f.data.code is code
            for e in f.data.events
        ]
        variables = {code.co_varnames[0]: generator.args[0]}
        walk = _Walk(
            self,
            code,
            globals_,
            code.co_qualname,
            generator.function.closure,
            variables,
            path,
            False,
        )
        walk.run()
        return walk.yielded


def _bind(
    fn: types.FunctionType, args: list[Any], kwargs: dict[str, Any]
) -> dict[str, Any]:
    signature = inspect.signature(fn, follow_wrapped=False)
    try:
        bound = signature.bind(*args, **kwargs)
    except TypeError as e:
        raise CannotTrace(str(e)) from e
    variables: dict[str, Any] = {}
    for name, p in signature.parameters.items():
        if p.kind is p.VAR_POSITIONAL:
            variables[name] = Build(bound.arguments.get(name, ()))
        elif p.kind is p.VAR_KEYWORD:
            variables[name] = Build(bound.arguments.get(name, {}).items(), dict)
        else:
            variables[name] = (
                bound.arguments[name] if name in bound.arguments else Const(p.default)
            )
    return variables


class _Walk:
    """One frame: the instructions of its path, with a stack of symbols."""

    def __init__(
        self,
        tracer: Tracer,
        code: types.CodeType,
        globals_: dict[str, Any],
        name: str,
        closure: list[_Cell],
        variables: dict[str, Any],
        events: list[Event],
        in_try: bool,
    ) -> None:
        if any(e.kind == "handled" for e in events):
            raise CannotTrace(f"an exception caught in {name}")
        self.tracer = tracer
        self.code = code
        self.globals = globals_
        self.name = name
        self.cells = dict(zip(code.co_freevars, closure))
        self.variables = variables
        self.events = events
        self.caller_in_try = in_try
        self.stack: list[Any] = []
        self.yielded: list[Any] = []
        self.result: Any = None
        self.instructions, self.index, self.tries = _decode(code)

    def run(self) -> Any:
        position = 0
        i = 0
        while self.result is None:
            inst = self.instructions[i]
            last = i + 1 == len(self.instructions)
            end = sys.maxsize if last else self.instructions[i + 1].offset
            first = position
            while (
                position < len(self.events)
                and inst.offset <= self.events[position].offset < end
            ):
                position += 1
            self.current = self.events[first:position]
            self.in_try = self.caller_in_try or any(
                a <= inst.offset < b for a, b in self.tries
            )
            handler = getattr(self, inst.opname, None)
            if handler is None:
                raise CannotTrace(f"{inst.opname} in {self.name}")
            target = handler(inst)
            if any(e.kind == "raise" for e in self.current):
                raise _Raised
            i = i + 1 if target is None else target
        return self.result

    def pop(self, n: int) -> list[Any]:
        items = self.stack[len(self.stack) - n :]
        del self.stack[len(self.stack) - n :]
        return items

    def push_node(self, fn: Any, *args: Any) -> None:
        self.stack.append(self.tracer.node(fn, *args, in_try=self.in_try))

    def nothing(self, inst: Any) -> None:
        pass

    RESUME = NOP = EXTENDED_ARG = COPY_FREE_VARS = nothing

    # Variables and constants

    def load(self, name: str) -> Any:
        return self.cells[name] if name in self.cells else self.variables[name]

    def LOAD_FAST(self, inst: Any) -> None:
        self.stack.append(self.load(inst.argval))

    LOAD_FAST_CHECK = LOAD_CLOSURE = LOAD_FAST

    def LOAD_FAST_LOAD_FAST(self, inst: Any) -> None:
        self.stack.extend(map(self.load, inst.argval))

    def STORE_FAST(self, inst: Any) -> None:
        self.variables[inst.argval] = self.stack.pop()

    def STORE_FAST_STORE_FAST(self, inst: Any) -> None:
        for name in inst.argval:
            self.variables[name] = self.stack.pop()

    def STORE_FAST_LOAD_FAST(self, inst: Any) -> None:
        self.variables[inst.argval[0]] = self.stack.pop()
        self.stack.append(self.load(inst.argval[1]))

    def MAKE_CELL(self, inst: Any) -> None:
        self.cells[inst.argval] = _Cell(self.variables.get(inst.argval))

    def LOAD_DEREF(self, inst: Any) -> None:
        self.stack.append(self.cells[inst.argval].content)

    def STORE_DEREF(self, inst: Any) -> None:
        if inst.argval in self.code.co_freevars:
            raise CannotTrace(f"a write to an outer variable in {self.name}")
        self.cells[inst.argval].content = self.stack.pop()

    def LOAD_CONST(self, inst: Any) -> None:
        self.stack.append(Const(inst.argval))

    def LOAD_GLOBAL(self, inst: Any) -> None:
        name = inst.argval
        builtin = name not in self.globals
        value = getattr(builtins, name) if builtin else self.globals[name]
        frozen = builtin or name.lstrip("_").isupper()
        if (
            not frozen
            and not callable(value)
            and not isinstance(value, types.ModuleType)
        ):
            # It can change, so a replay reads it.
            self.push_node(operator.getitem, Const(self.globals), Const(name))
        else:
            self.stack.append(Const(value, frozen))
        if inst.arg & 1:
            self.stack.append(_NULL)

    def IMPORT_NAME(self, inst: Any) -> None:
        level, _ = self.pop(2)
        name = "." * level.value + inst.argval
        self.stack.append(
            Const(importlib.import_module(name, self.globals["__package__"]))
        )

    def IMPORT_FROM(self, inst: Any) -> None:
        self.push_node(getattr, self.stack[-1], Const(inst.argval))

    # The stack

    def PUSH_NULL(self, inst: Any) -> None:
        self.stack.append(_NULL)

    def POP_TOP(self, inst: Any) -> None:
        self.stack.pop()

    def COPY(self, inst: Any) -> None:
        self.stack.append(self.stack[-inst.arg])

    def SWAP(self, inst: Any) -> None:
        stack, n = self.stack, inst.arg
        stack[-1], stack[-n] = stack[-n], stack[-1]

    # Operators

    def LOAD_ATTR(self, inst: Any) -> None:
        x = self.stack.pop()
        self.stack.append(
            self.tracer.getattr(x, inst.argval, self.current, self.in_try)
        )
        if inst.arg & 1:
            self.stack.append(_NULL)

    def STORE_ATTR(self, inst: Any) -> None:
        value, x = self.pop(2)
        self.tracer.node(setattr, x, Const(inst.argval), value, in_try=self.in_try)

    def TO_BOOL(self, inst: Any) -> None:
        x = self.stack.pop()
        truth = self._truth(x)
        if truth is not None:
            self.stack.append(Const(truth))
        else:
            self.push_node(bool, x)

    def _truth(self, x: Any) -> bool | None:
        if isinstance(x, Build):
            return bool(x.items)
        if isinstance(x, Ref) and x.vt is not None:
            cls = type(x.vt)
            return None if hasattr(cls, "__bool__") or hasattr(cls, "__len__") else True
        return None if isinstance(x, (Const, Ref)) else True

    def UNARY_NOT(self, inst: Any) -> None:
        self.push_node(operator.not_, self.stack.pop())

    def UNARY_NEGATIVE(self, inst: Any) -> None:
        self.push_node(operator.neg, self.stack.pop())

    def BINARY_OP(self, inst: Any) -> None:
        if inst.argrepr not in BINARY:
            raise CannotTrace(f"{inst.argrepr} in {self.name}")
        self.push_node(BINARY[inst.argrepr], *self.pop(2))

    def BINARY_SUBSCR(self, inst: Any) -> None:
        x, i = self.pop(2)
        if isinstance(x, Build) and x.kind is not dict and isinstance(i, Const):
            self.stack.append(x.items[i.value])
        else:
            self.push_node(operator.getitem, x, i)

    def BINARY_SLICE(self, inst: Any) -> None:
        x, start, stop = self.pop(3)
        self.push_node(operator.getitem, x, self.tracer.node(slice, start, stop))

    def BUILD_SLICE(self, inst: Any) -> None:
        self.push_node(slice, *self.pop(inst.arg))

    def COMPARE_OP(self, inst: Any) -> None:
        op = inst.argval.removeprefix("bool(").removesuffix(")")
        self.push_node(COMPARE[op], *self.pop(2))

    def IS_OP(self, inst: Any) -> None:
        a, b = self.pop(2)
        same = None
        if isinstance(a, Ref) and isinstance(b, Ref) and a.i == b.i:
            same = True
        elif any(
            isinstance(x, Ref) and x.vt is not None and isinstance(y, Const)
            for x, y in ((a, b), (b, a))
        ):
            # A VariableTracker is never one of the constants of a slot.
            same = False
        elif not isinstance(a, (Const, Ref)) or not isinstance(b, (Const, Ref)):
            if not isinstance(a, Const) and not isinstance(b, Const):
                raise CannotTrace(f"is on a new object in {self.name}")
            same = False
        if same is not None:
            self.stack.append(Const(same != bool(inst.arg)))
        else:
            self.push_node(operator.is_not if inst.arg else operator.is_, a, b)

    def CONTAINS_OP(self, inst: Any) -> None:
        self.push_node(not_contains if inst.arg else contains, *self.pop(2))

    def CONVERT_VALUE(self, inst: Any) -> None:
        self.push_node(_CONVERT[inst.arg], self.stack.pop())

    def FORMAT_SIMPLE(self, inst: Any) -> None:
        self.push_node(format, self.stack.pop())

    def BUILD_STRING(self, inst: Any) -> None:
        self.push_node(build_string, *self.pop(inst.arg))

    # Tuples, lists and dicts

    def BUILD_TUPLE(self, inst: Any) -> None:
        self.stack.append(Build(self.pop(inst.arg)))

    def BUILD_LIST(self, inst: Any) -> None:
        self.stack.append(Build(self.pop(inst.arg), list))

    def BUILD_MAP(self, inst: Any) -> None:
        items = self.pop(2 * inst.arg)
        self.stack.append(
            Build([(k.value, v) for k, v in zip(items[::2], items[1::2])], dict)
        )

    def STORE_SUBSCR(self, inst: Any) -> None:
        value, x, i = self.pop(3)
        if not isinstance(x, Ref):
            raise CannotTrace(f"a write to a new object in {self.name}")
        self.push_node(operator.setitem, x, i, value)
        self.stack.pop()

    def LIST_APPEND(self, inst: Any) -> None:
        x = self.stack.pop()
        self.stack[-inst.arg].items.append(x)

    def LIST_EXTEND(self, inst: Any) -> None:
        x = self.stack.pop()
        self.stack[-inst.arg].items.extend(self._items(x, "* of"))

    def DICT_MERGE(self, inst: Any) -> None:
        x = self.stack.pop()
        if not isinstance(x, Build):
            raise CannotTrace(f"** of a value in {self.name}")
        self.stack[-inst.arg].items.extend(x.items)

    def UNPACK_SEQUENCE(self, inst: Any) -> None:
        items = self._items(self.stack.pop(), "unpacking")
        if len(items) != inst.arg:
            raise CannotTrace(f"unpacking {len(items)} items in {self.name}")
        self.stack.extend(reversed(items))

    def _items(self, x: Any, what: str) -> list[Any]:
        """The items of x if their number is a constant."""
        if isinstance(x, _Generator):
            return self.tracer.unpack(x, self.current, self.globals)
        if isinstance(x, Build) and x.kind is not dict:
            return list(x.items)
        if isinstance(x, Const) and isinstance(x.value, tuple):
            return [Const(v) for v in x.value]
        raise CannotTrace(f"{what} a value in {self.name}")

    # Calls

    def MAKE_FUNCTION(self, inst: Any) -> None:
        self.stack.append(_Function(self.stack.pop().value))

    def SET_FUNCTION_ATTRIBUTE(self, inst: Any) -> None:
        function, value = self.stack.pop(), self.stack.pop()
        if inst.arg != 8:
            raise CannotTrace(f"a function with defaults in {self.name}")
        function.closure = value.items
        self.stack.append(function)

    def CALL(self, inst: Any, names: tuple[str, ...] = ()) -> None:
        fn, receiver, *args = self.pop(inst.arg + 2)
        if receiver is not _NULL:
            args.insert(0, receiver)
        positional = len(args) - len(names)
        kwargs = dict(zip(names, args[positional:]))
        self.stack.append(
            self.tracer.call(fn, args[:positional], kwargs, self.current, self.in_try)
        )

    def CALL_KW(self, inst: Any) -> None:
        self.CALL(inst, self.stack.pop().value)

    def CALL_FUNCTION_EX(self, inst: Any) -> None:
        kwargs = self.stack.pop() if inst.arg & 1 else Build((), dict)
        fn, _, args = self.pop(3)
        if isinstance(args, (_Generator, Build)) and isinstance(kwargs, Build):
            items = self._items(args, "* of")
            self.stack.append(
                self.tracer.call(
                    fn, items, dict(kwargs.items), self.current, self.in_try
                )
            )
        else:
            raise CannotTrace(f"* of a value in {self.name}")

    def CALL_INTRINSIC_1(self, inst: Any) -> None:
        if inst.argrepr != "INTRINSIC_LIST_TO_TUPLE":
            raise CannotTrace(f"{inst.argrepr} in {self.name}")
        self.stack.append(Build(self.stack.pop().items))

    # Control flow

    def JUMP_FORWARD(self, inst: Any) -> int:
        return self.index[inst.argval]

    def _branch(self, inst: Any, kind: str, other: str) -> int:
        """kind is the guard if the jump is taken, and other if it is not."""
        x = self.stack.pop()
        target = next((e.data for e in self.current if e.kind == "branch"), None)
        if target is None:
            raise CannotTrace(f"a branch with no event in {self.name}")
        taken = target == inst.argval
        if isinstance(x, Ref) and x.vt is None:
            self.tracer.guard(kind if taken else other, x)
        else:
            truth = x.value if isinstance(x, Const) else object()
            jumps = {
                "true": bool(truth),
                "false": not truth,
                "none": truth is None,
                "not none": truth is not None,
            }
            if jumps[kind] != taken:
                raise CannotTrace(f"a constant that changed in {self.name}")
        return self.index[target]

    def POP_JUMP_IF_TRUE(self, inst: Any) -> int:
        return self._branch(inst, "true", "false")

    def POP_JUMP_IF_FALSE(self, inst: Any) -> int:
        return self._branch(inst, "false", "true")

    def POP_JUMP_IF_NONE(self, inst: Any) -> int:
        return self._branch(inst, "none", "not none")

    def POP_JUMP_IF_NOT_NONE(self, inst: Any) -> int:
        return self._branch(inst, "not none", "none")

    def GET_ITER(self, inst: Any) -> None:
        x = self.stack.pop()
        n = self.tracer.num_items(x)
        if isinstance(x, _Iter):
            self.stack.append(x)
        elif n is not None:
            items = [
                self.tracer.node(operator.getitem, x, Const(i), in_try=self.in_try)
                for i in range(n)
            ]
            self.stack.append(_Iter(items))
        else:
            self.stack.append(_Iter(self._items(x, "a loop over")))

    def FOR_ITER(self, inst: Any) -> int | None:
        iterator = self.stack[-1]
        if not isinstance(iterator, _Iter):
            raise CannotTrace(f"a loop over a value in {self.name}")
        if iterator.next < len(iterator.items):
            self.stack.append(iterator.items[iterator.next])
            iterator.next += 1
            return None
        self.stack.pop()
        # It jumps to END_FOR, and skips it and the POP_TOP after it.
        return self.index[inst.argval] + 2

    def JUMP_BACKWARD(self, inst: Any) -> int:
        target = self.index[inst.argval]
        if self.instructions[target].opname != "FOR_ITER":
            raise CannotTrace(f"a while loop in {self.name}")
        return target

    def RETURN_GENERATOR(self, inst: Any) -> None:
        self.stack.append(Const(None))

    def YIELD_VALUE(self, inst: Any) -> None:
        self.yielded.append(self.stack.pop())
        self.stack.append(Const(None))

    def RETURN_VALUE(self, inst: Any) -> None:
        self.result = self.stack.pop()

    def RETURN_CONST(self, inst: Any) -> None:
        self.result = Const(inst.argval)


def trace(
    rules: Rules,
    fn: types.FunctionType,
    frame: Frame,
    args: tuple[Any, ...],
    num_inputs: int,
    raised: bool,
    opaque: set[types.CodeType],
) -> Graph:
    """The graph of a call fn(*args) with the path frame. The first num_inputs args
    after the tx are inputs, and the others are constants. Functions that it cannot
    follow are added to opaque."""
    names = ["tx", *(f"a{i}" for i in range(len(args) - 1))]
    # The class of the tx is not in the key.
    tracer = Tracer(rules, names, [None, *args[1:]], opaque)
    symbols = [*tracer.inputs[: num_inputs + 1], *map(Const, args[num_inputs + 1 :])]
    try:
        output = tracer.walk(fn, frame, symbols, {})
        tracer.use(output)
    except _Raised:
        output = None
    for ref in (*tracer.inputs, *(ref for ref, _, _ in tracer.learned)):
        if ref.vt is not None:
            ref.vt_class, ref.vt = type(ref.vt), None
    if raised != (output is None):
        raise CannotTrace("the exception was lost")
    return Graph(names, tracer.nodes, output, rules.box)
