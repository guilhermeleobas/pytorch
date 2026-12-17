"""The Dynamo IR ops (@op). Each op is the Python operation it names on
plain values: list_append(lst, x) is lst.append(x). While a recording is
active, the call also appends its row (recorder.py).

A value is a Python object: a primitive, a container (list, tuple, dict, set)
of values, an iterator or view of one, or an FX proxy for a tensor or a
symbolic int, float or bool (SymInt, SymFloat, SymBool). On bad input an op
raises the exception CPython raises, with CPython's message.
"""

from __future__ import annotations

import operator
import sys
from typing import Any, TYPE_CHECKING

from .recorder import guard, op, unsupported


if TYPE_CHECKING:
    from collections.abc import Callable


# Guards. A slot calls these when it makes a decision on a value; each one
# records a guard row.


def py_type(u: Any) -> type:
    """The Python type of u at run time: the type a proxy stands for."""
    if is_sym(u):
        return sym_example(u).node.pytype
    if is_tensor(u):
        import torch

        return torch.Tensor
    return type(u)


def type_of(u: Any) -> type:
    """The Python type of u, recorded as guard_type."""
    t = py_type(u)
    guard("guard_type", u, t)
    return t


def branch(b: Any) -> bool:
    """The outcome of a branch on a bool value, recorded as guard_true or
    guard_false."""
    outcome = sym_concrete(b) if is_sym(b) else b
    guard("guard_true" if outcome else "guard_false", b)
    return outcome


def value(u: Any) -> Any:
    """u's value, recorded as guard_eq: the slot uses the value itself."""
    v = sym_concrete(u) if is_sym(u) else u
    guard("guard_eq", u, v)
    return v


@op(name="as_ssize_t", symbolic=True)
def _as_ssize_t(x: Any, err: type[Exception] | None = IndexError) -> int:
    """x as an index, like PyNumber_AsSsize_t(x, err): out of range raises err,
    or clips to the Py_ssize_t range when err is None."""
    i = operator.index(sym_concrete(x) if is_sym(x) else x)
    if not -sys.maxsize - 1 <= i <= sys.maxsize:
        if err is None:
            i = sys.maxsize if i > 0 else -sys.maxsize - 1
        else:
            raise err("cannot fit 'int' into an index-sized integer")
    return i


def as_ssize_t(x: Any, *err: type[Exception] | None) -> int:
    # PyLong_AsSsize_t needs a concrete int: a symbolic x is specialized, with
    # a guard_eq row.
    if is_sym(x):
        value(x)
    return _as_ssize_t(x, *err)


as_ssize_t.row_name = "as_ssize_t"  # type: ignore[attr-defined]


@op
def none_new() -> None:
    """None, the result of a method that returns nothing."""


@op
def not_implemented_new() -> Any:
    """NotImplemented, the result of a binary or compare slot that does not
    take the other operand's type."""
    return NotImplemented


@op(name="is_", symbolic=True)
def is_(a: Any, b: Any) -> bool:
    return a is b


# object


@op(symbolic=True)
def object_new(cls: type, *fields: Any) -> Any:
    """A new cls object with these fields, e.g. PySlice_New(start, stop, step)."""
    return cls(*fields)


@op(varying_type=True)
def field_get(o: Any, name: str) -> Any:
    """A READONLY member of o, e.g. slice.start."""
    return getattr(o, name)


# tuple


@op(symbolic=True)
def tuple_new(*items: Any) -> tuple[Any, ...]:
    return items


@op
def tuple_len(t: tuple[Any, ...]) -> int:
    return len(t)


@op(varying_type=True)
def tuple_get(t: tuple[Any, ...], i: int) -> Any:
    """t[i]. IndexError if out of range."""
    return t[i]


@op
def tuple_slice(t: tuple[Any, ...], s: slice) -> tuple[Any, ...]:
    """t[s]. t[:] is t, like CPython."""
    return t[s]


@op
def tuple_concat(a: tuple[Any, ...], b: tuple[Any, ...]) -> tuple[Any, ...]:
    return a + b


@op
def tuple_repeat(t: tuple[Any, ...], n: int) -> tuple[Any, ...]:
    return t * n


@op
def list_as_tuple(lst: list[Any]) -> tuple[Any, ...]:
    """PyList_AsTuple."""
    return tuple(lst)


# list


@op(symbolic=True)
def list_new(*items: Any) -> list[Any]:
    return list(items)


@op
def list_len(lst: list[Any]) -> int:
    return len(lst)


@op(varying_type=True)
def list_get(lst: list[Any], i: int) -> Any:
    """l[i]. IndexError if out of range."""
    return lst[i]


@op(symbolic=True)
def list_set(lst: list[Any], i: int, x: Any) -> None:
    lst[i] = x


@op(symbolic=True)
def list_append(lst: list[Any], x: Any) -> None:
    lst.append(x)


@op(symbolic=True)
def list_insert(lst: list[Any], i: int, x: Any) -> None:
    lst.insert(i, x)


@op
def list_delete(lst: list[Any], i: int) -> None:
    del lst[i]


@op
def list_extend(lst: list[Any], items: list[Any] | tuple[Any, ...]) -> None:
    lst.extend(items)


@op
def list_slice(lst: list[Any], s: slice) -> list[Any]:
    return lst[s]


@op
def list_set_slice(lst: list[Any], s: slice, items: Any) -> None:
    """l[s] = items. ValueError if an extended slice and items differ in size."""
    lst[s] = items


@op
def list_delete_slice(lst: list[Any], s: slice) -> None:
    del lst[s]


@op
def list_concat(a: list[Any], b: list[Any]) -> list[Any]:
    return a + b


@op
def list_repeat(lst: list[Any], n: int) -> list[Any]:
    return lst * n


@op
def list_repeat_inplace(lst: list[Any], n: int) -> None:
    lst *= n


@op(varying_type=True)
def list_pop(lst: list[Any], i: int) -> Any:
    """l.pop(i). IndexError if l is empty or i is out of range."""
    return lst.pop(i)


@op
def list_clear(lst: list[Any]) -> None:
    lst.clear()


@op
def list_copy(lst: list[Any]) -> list[Any]:
    return lst.copy()


@op
def list_reverse(lst: list[Any]) -> None:
    lst.reverse()


@op
def list_sort(lst: list[Any], keys: list[Any], reverse: bool) -> None:
    """l.sort(reverse=reverse), ordered by keys[i] for l[i] (keys is l itself
    without key=). A stable sort; TypeError for keys that do not order."""
    pairs = list(zip(keys, lst))
    pairs.sort(key=operator.itemgetter(0), reverse=reverse)
    lst[:] = [x for _, x in pairs]


# iterators: list, tuple, str, dict, range and reversed iterators all go
# through iter() and next().


@op
def list_iter(lst: list[Any]) -> Any:
    return iter(lst)


@op
def tuple_iter(t: tuple[Any, ...]) -> Any:
    return iter(t)


@op
def str_iter(s: str) -> Any:
    return iter(s)


@op(varying_type=True)
def iter_next(it: Any) -> Any:
    """next(it). StopIteration at the end."""
    return next(it)


@op
def iter_len(it: Any) -> int:
    """it.__length_hint__(): the count of items left."""
    return operator.length_hint(it)


# dict


@op
def dict_new() -> dict[Any, Any]:
    return {}


@op
def dict_len(d: dict[Any, Any]) -> int:
    return len(d)


@op(varying_type=True)
def dict_get(d: dict[Any, Any], k: Any) -> Any:
    """d[k]. KeyError if absent."""
    return d[k]


@op(varying_type=True)
def dict_get_or(d: dict[Any, Any], k: Any, default: Any) -> Any:
    return d.get(k, default)


@op(symbolic=True)
def dict_set(d: dict[Any, Any], k: Any, v: Any) -> None:
    d[k] = v


@op
def dict_delete(d: dict[Any, Any], k: Any) -> None:
    """del d[k]. KeyError if absent."""
    del d[k]


@op
def dict_contains(d: dict[Any, Any], k: Any) -> bool:
    return k in d


@op(varying_type=True)
def dict_setdefault(d: dict[Any, Any], k: Any, default: Any) -> Any:
    return d.setdefault(k, default)


@op(varying_type=True)
def dict_pop(d: dict[Any, Any], k: Any) -> Any:
    """d.pop(k). KeyError if absent."""
    return d.pop(k)


@op(varying_type=True)
def dict_pop_or(d: dict[Any, Any], k: Any, default: Any) -> Any:
    return d.pop(k, default)


@op
def dict_popitem(d: dict[Any, Any]) -> tuple[Any, Any]:
    """d.popitem(). KeyError if d is empty."""
    return d.popitem()


@op
def dict_clear(d: dict[Any, Any]) -> None:
    d.clear()


@op
def dict_copy(d: dict[Any, Any]) -> dict[Any, Any]:
    return d.copy()


@op
def dict_merge(d: dict[Any, Any], other: dict[Any, Any], override: bool = True) -> None:
    """d.update(other). Like _PyDict_MergeEx, without override a key already
    in d raises KeyError(key)."""
    if override:
        d.update(other)
        return
    for k, v in other.items():
        if k in d:
            raise KeyError(k)
        d[k] = v


@op
def dict_union(a: dict[Any, Any], b: dict[Any, Any]) -> dict[Any, Any]:
    return a | b


@op
def dict_keys(d: dict[Any, Any]) -> Any:
    return d.keys()


@op
def dict_values(d: dict[Any, Any]) -> Any:
    return d.values()


@op(name="dict_items")
def dict_items_view(d: dict[Any, Any]) -> Any:
    return d.items()


@op
def dictview_len(v: Any) -> int:
    return len(v)


@op
def dictkeys_contains(v: Any, k: Any) -> bool:
    return k in v


@op
def dict_iter(d: dict[Any, Any]) -> Any:
    return iter(d)


@op
def dictview_iter(v: Any) -> Any:
    return iter(v)


# set


@op(symbolic=True)
def set_new(*items: Any) -> set[Any]:
    return set(items)


@op
def set_len(s: set[Any]) -> int:
    return len(s)


@op(symbolic=True)
def set_add(s: set[Any], x: Any) -> None:
    s.add(x)


@op
def set_discard(s: set[Any], x: Any) -> None:
    s.discard(x)


@op
def set_remove(s: set[Any], x: Any) -> None:
    """s.remove(x). KeyError if absent."""
    s.remove(x)


@op
def set_contains(s: set[Any], x: Any) -> bool:
    return x in s


@op(varying_type=True)
def set_pop(s: set[Any]) -> Any:
    """s.pop(). KeyError if s is empty."""
    return s.pop()


@op
def set_clear(s: set[Any]) -> None:
    s.clear()


@op
def set_copy(s: set[Any]) -> set[Any]:
    return s.copy()


@op
def set_cmp(cmp: str, a: set[Any], b: set[Any]) -> bool:
    """a <cmp> b for two sets (set_richcompare)."""
    return getattr(operator, cmp)(a, b)


@op
def set_isdisjoint(a: set[Any], b: set[Any]) -> bool:
    return a.isdisjoint(b)


set_union = op(set.union, name="set_union")
set_intersection = op(set.intersection, name="set_intersection")
set_difference = op(set.difference, name="set_difference")
set_symmetric_difference = op(set.symmetric_difference, name="set_symmetric_difference")
set_update = op(set.update, name="set_update")
set_intersection_update = op(set.intersection_update, name="set_intersection_update")
set_difference_update = op(set.difference_update, name="set_difference_update")
set_symmetric_difference_update = op(
    set.symmetric_difference_update, name="set_symmetric_difference_update"
)


# int, float, complex and str. The Python operation picks the result type, so
# bool & bool stays a bool and int ** -1 is a float, like CPython.


# The ops that take a symbolic operand (see the symbolic section below).
_SYM_FLOAT_OPS = ("add", "sub", "mul", "floordiv", "mod", "truediv", "pow", "neg")
_SYM_FLOAT_OPS += ("pos", "abs", "cmp", "round")
_SYM_INT_OPS = _SYM_FLOAT_OPS + ("and", "or", "xor", "lshift", "rshift")
_SYMBOLIC_OPS = frozenset(
    [f"int_{op}" for op in _SYM_INT_OPS]
    + [f"float_{op}" for op in _SYM_FLOAT_OPS]
    + ["to_int", "to_float", "truth", "prim_cmp"]
)


def _binop(
    name: str, py: Callable[[Any, Any], Any], varying_type: bool = False
) -> Callable[..., Any]:
    def run(a: Any, b: Any) -> Any:
        if is_sym(a) or is_sym(b):
            return sym_call(py, a, b)
        return py(a, b)

    return op(run, name=name, varying_type=varying_type, symbolic=name in _SYMBOLIC_OPS)


def _unop(name: str, py: Callable[[Any], Any]) -> Callable[..., Any]:
    def run(a: Any) -> Any:
        if is_sym(a):
            return _SYM_UNARY.get(name, lambda a: sym_call(py, a))(a)
        return py(a)

    return op(run, name=name, symbolic=name in _SYMBOLIC_OPS)


def _cmp(name: str) -> Callable[..., Any]:
    # cmp is the dunder name, e.g. "__lt__".
    def run(cmp: str, a: Any, b: Any) -> Any:
        if is_sym(a) or is_sym(b):
            return sym_call(getattr(operator, cmp), a, b)
        return getattr(operator, cmp)(a, b)

    return op(run, name=name, symbolic=name in _SYMBOLIC_OPS)


int_add = _binop("int_add", operator.add)
int_sub = _binop("int_sub", operator.sub)
int_mul = _binop("int_mul", operator.mul)
int_floordiv = _binop("int_floordiv", operator.floordiv)
int_mod = _binop("int_mod", operator.mod)
int_divmod = _binop("int_divmod", divmod)
int_truediv = _binop("int_truediv", operator.truediv)
# int ** -1 is a float; (-1.0) ** 0.5 is a complex.
int_pow = _binop("int_pow", operator.pow, varying_type=True)
# pow(a, b, m): ValueError for m == 0 or a base not invertible mod m.
int_powmod = op(pow, name="int_powmod")
int_and = _binop("int_and", operator.and_)
int_or = _binop("int_or", operator.or_)
int_xor = _binop("int_xor", operator.xor)
int_lshift = _binop("int_lshift", operator.lshift)
int_rshift = _binop("int_rshift", operator.rshift)
int_neg = _unop("int_neg", operator.neg)
int_pos = _unop("int_pos", operator.pos)
int_abs = _unop("int_abs", abs)
int_invert = _unop("int_invert", operator.invert)
int_cmp = _cmp("int_cmp")
int_round = _binop("int_round", round)
to_int = _unop("to_int", int)
# int(s, base): long_new_impl checks the base range, then parses s.
str_to_int = _binop("str_to_int", int)


@op
def int_tobase(x: int, base: int) -> str:
    """bin(x), oct(x) or hex(x) of an int x, like PyNumber_ToBase."""
    return {2: bin, 8: oct, 16: hex}[base](x)


to_float = _unop("to_float", float)
float_add = _binop("float_add", operator.add)
float_sub = _binop("float_sub", operator.sub)
float_mul = _binop("float_mul", operator.mul)
float_truediv = _binop("float_truediv", operator.truediv)
float_floordiv = _binop("float_floordiv", operator.floordiv)
float_mod = _binop("float_mod", operator.mod)
float_divmod = _binop("float_divmod", divmod)
float_pow = _binop("float_pow", operator.pow, varying_type=True)
float_neg = _unop("float_neg", operator.neg)
float_pos = _unop("float_pos", operator.pos)
float_abs = _unop("float_abs", abs)
float_cmp = _cmp("float_cmp")
float_round = _binop("float_round", round)

# complex has no //, % or divmod, and only == and != (complex_richcompare).
to_complex = _unop("to_complex", complex)
complex_add = _binop("complex_add", operator.add)
complex_sub = _binop("complex_sub", operator.sub)
complex_mul = _binop("complex_mul", operator.mul)
complex_truediv = _binop("complex_truediv", operator.truediv)
complex_pow = _binop("complex_pow", operator.pow)
complex_neg = _unop("complex_neg", operator.neg)
complex_pos = _unop("complex_pos", operator.pos)
complex_abs = _unop("complex_abs", abs)
complex_cmp = _cmp("complex_cmp")
complex_real = _unop("complex_real", operator.attrgetter("real"))
complex_imag = _unop("complex_imag", operator.attrgetter("imag"))
complex_conjugate = _unop("complex_conjugate", complex.conjugate)

str_len = _unop("str_len", len)
str_get = _binop("str_get", operator.getitem)
str_slice = _binop("str_slice", operator.getitem)
str_concat = _binop("str_concat", operator.add)
str_repeat = _binop("str_repeat", operator.mul)
str_contains = _binop("str_contains", operator.contains)
str_cmp = _cmp("str_cmp")
str_upper = _unop("str_upper", str.upper)
str_isascii = _unop("str_isascii", str.isascii)
# s % arg
str_mod = _binop("str_mod", operator.mod)
str_join = _binop("str_join", str.join)
str_count = op(str.count, name="str_count")
str_split = op(str.split, name="str_split")


# Any primitive. The Python names end in _ where the row name is a builtin.

prim_cmp = _cmp("prim_cmp")
truth = _unop("truth", bool)
repr_ = _unop("repr", repr)
container_repr = _unop("container_repr", repr)
hash_ = _unop("hash", hash)
format_ = op(format, name="format")


# tensor. A tensor is its FX proxy in the graph Dynamo builds; the proxy node's
# example_value (a fake tensor) holds its shape, dtype and device. An op on
# tensors adds an FX node.


def _example(p: Any) -> Any:
    import torch.fx

    if not isinstance(p, torch.fx.Proxy):
        return None
    return p.node.meta.get("example_value")


def is_tensor(u: object) -> bool:
    import torch

    return isinstance(_example(u), torch.Tensor)


def tensor_example(t: Any) -> Any:
    return t.node.meta["example_value"]


@op(symbolic=True)
def tensor_call(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """fn(*args, **kwargs) as a new FX node, e.g. tensor_call(add, x, y). Fake
    tensor propagation gives the result's metadata. The result is a tensor, a
    symbol (x.item() under capture_scalar_outputs) or a tuple of tensors
    (x.split(n))."""
    proxy, example = _tensor_node(fn, args, kwargs)
    return _tensor_result(fn, proxy, example)


@op(symbolic=True)
def tensor_write(fn: Callable[..., Any], t: Any, *args: Any, **kwargs: Any) -> None:
    """fn(t, *args, **kwargs) as a new FX node that writes t in place, e.g.
    tensor_write(Tensor.add_, x, y) or tensor_write(setitem, x, k, v). Like
    list_set, it has no result: t stays the same tensor, with the same proxy,
    and the graph runs the write before the later reads of t."""
    _tensor_node(fn, (t, *args), kwargs)


def _tensor_node(
    fn: Callable[..., Any], args: tuple[Any, ...], kwargs: dict[str, Any]
) -> tuple[Any, Any]:
    from torch._dynamo.exc import Unsupported
    from torch._dynamo.symbolic_convert import InstructionTranslator
    from torch._dynamo.utils import get_fake_value

    tx = InstructionTranslator.current_tx()
    proxy = tx.output.create_proxy("call_function", fn, args, kwargs)
    try:
        example = get_fake_value(proxy.node, tx)
    except Unsupported as e:
        # A data-dependent result (item() without capture_scalar_outputs).
        unsupported(f"{fn.__name__}: {str(e).splitlines()[0]}")
    return proxy, example


def _tensor_result(fn: Callable[..., Any], proxy: Any, example: Any) -> Any:
    import torch
    from torch._dynamo import config
    from torch._dynamo.symbolic_convert import InstructionTranslator
    from torch._dynamo.utils import set_example_value
    from torch.fx.experimental.symbolic_shapes import free_unbacked_symbols

    tx = InstructionTranslator.current_tx()
    set_example_value(proxy.node, example)
    if type(example) is tuple:
        return tuple(_tensor_result(fn, proxy[i], e) for i, e in enumerate(example))
    if isinstance(example, (torch.SymInt, torch.SymFloat, torch.SymBool)):
        # A tensor's value (item()) is captured only under the config, like
        # TensorVariable.
        if free_unbacked_symbols(example) and not config.capture_scalar_outputs:
            unsupported(f"{fn.__name__}: needs capture_scalar_outputs")
    elif not isinstance(example, torch.Tensor):
        unsupported(f"{fn.__name__} with a {type(example).__name__} result")
    tx.output.current_tracer.track_produced_symints(example, proxy)
    return proxy


def _size_item(t: Any, i: int, s: Any) -> Any:
    # A static dim is an int. A dynamic one is a symbol: the graph input of
    # its free symbol (s0) when it has one, else read from t with
    # aten.sym_size.int, like track_produced_symints.
    import torch
    from torch._dynamo.output_graph import LazyProxy
    from torch._dynamo.symbolic_convert import InstructionTranslator
    from torch._dynamo.utils import set_example_value
    from torch.fx.experimental.symbolic_shapes import is_concrete_int

    if is_concrete_int(s):
        return int(s)
    tx = InstructionTranslator.current_tx()
    bound = tx.output.current_tracer.bound_symbols
    proxy = bound.get(s.node.expr)
    if proxy is not None:
        if isinstance(proxy, LazyProxy):
            proxy = bound[s.node.expr] = proxy()
        return proxy
    sym_size = torch.ops.aten.sym_size.int
    proxy = tx.output.create_proxy("call_function", sym_size, (t, i), {})
    set_example_value(proxy.node, s)
    tx.output.current_tracer.track_produced_symints(s, proxy)
    return proxy


@op
def tensor_size(t: Any) -> tuple[Any, ...]:
    """t.shape: an int for each static dim, a symbol for each dynamic one."""
    shape = tensor_example(t).shape
    return tuple(_size_item(t, i, s) for i, s in enumerate(shape))


def tensor_meta(t: Any, name: str) -> Any:
    """t's dtype or device, recorded as guard_<name>: the trace goes on with
    the value as a constant."""
    v = getattr(tensor_example(t), name)
    guard(f"guard_{name}", t, v)
    return v


# symbolic. A SymInt, SymFloat or SymBool (an int, float or bool whose value
# the trace does not know, e.g. an input under dynamic=True) is its FX proxy;
# the proxy node's example_value is the torch.SymInt / SymFloat / SymBool. An
# op on it adds an FX node. Only ops marked symbolic=True take one.


def is_sym(u: object) -> bool:
    import torch

    return isinstance(_example(u), (torch.SymInt, torch.SymFloat, torch.SymBool))


def sym_example(u: Any) -> Any:
    return u.node.meta["example_value"]


def sym_concrete(u: Any) -> bool | int | float:
    """u's value, which adds a shape env guard: the trace is specialized to it.
    A slot that uses it records a guard row (branch, value)."""
    from torch.fx.experimental.symbolic_shapes import guard_scalar

    return guard_scalar(sym_example(u))


@op(symbolic=True)
def sym_call(fn: Callable[..., Any], *args: Any) -> Any:
    """fn(*args) with a symbolic operand, as a new FX node. A primitive operand
    is a constant in the node. The int and float ops use it; it is a row of
    its own for a torch.sym_* function (math.sqrt is torch._sym_sqrt)."""
    import torch
    from torch._dynamo.symbolic_convert import InstructionTranslator
    from torch._dynamo.utils import set_example_value

    examples = [sym_example(a) if is_sym(a) else a for a in args]
    try:
        example = fn(*examples)
    except TypeError:
        # A dunder SymInt / SymFloat / SymBool does not have (SymBool < 1).
        unsupported(f"{fn.__name__} on {', '.join(map(repr, examples))}")
    if not isinstance(example, (torch.SymInt, torch.SymFloat, torch.SymBool)):
        return example
    tx = InstructionTranslator.current_tx()
    proxy = tx.output.create_proxy("call_function", fn, args, {})
    set_example_value(proxy.node, example)
    tx.output.current_tracer.track_produced_symints(example, proxy)
    return proxy


def _sym_truth(a: Any) -> Any:
    # int_bool / float_bool: x != 0. A SymBool is its own truth.
    return a if py_type(a) is bool else sym_call(operator.ne, a, 0)


def _sym_to_int(a: Any) -> Any:
    # long_long: an exact int is itself.
    import torch

    return a if py_type(a) is int else sym_call(torch.sym_int, a)


def _sym_to_float(a: Any) -> Any:
    import torch

    return a if py_type(a) is float else sym_call(torch.sym_float, a)


_SYM_UNARY: dict[str, Callable[[Any], Any]] = {
    "truth": _sym_truth,
    "to_int": _sym_to_int,
    "to_float": _sym_to_float,
}


# builtins


@op
def range_len(r: range) -> int:
    """range_length: the count of items."""
    return len(r)


@op
def range_iter(r: range) -> Any:
    return iter(r)


@op
def reversed_new(seq: Any) -> Any:
    """reversed(seq): an iterator from the last item down."""
    return reversed(seq)
