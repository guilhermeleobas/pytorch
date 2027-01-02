"""Bytecode definitions of the Dynamo micro VM. One `op` block per definition; an
opcode may have several, tried in order. Guards (pure) come first, then effects."""

DEFS = """
op LOAD_FAST
    GUARD_INST plain_name
    v = LOCAL argval
    PUSH v

op STORE_FAST
    GUARD_INST plain_name
    v = PEEK 0
    POP 1
    STORE_LOCAL argval, v

op LOAD_CONST
    GUARD_INST has_arg
    v = CONSTANT
    PUSH v

# a LOAD_CONST Dynamo made itself, such as half of a RETURN_CONST
op LOAD_CONST
    GUARD_INST no_arg
    v = ARGVAL
    r = CONST v
    PUSH r

op PUSH_NULL
    r = NEW_NULL
    PUSH r

op COPY
    v = STACK arg
    PUSH v

op SWAP
    v = STACK arg
    SWAP_TOP arg

op JUMP_FORWARD
    JUMP

op JUMP_BACKWARD
    JUMP

op JUMP_BACKWARD_NO_INTERRUPT
    JUMP

# a closure variable the trace has not written
op LOAD_DEREF
    cell = CELL argval
    GUARD_NO_ATTR_WRITES cell
    v = FIELD cell, pre_existing_contents
    GUARD_TRUTHY v
    src = FIELD cell, source
    RECORD_READ src, cell_contents
    PUSH v

# a callable builtin, with the NULL of a call if arg is odd
op LOAD_GLOBAL
    val = BUILTIN argval
    src = BUILTIN_SOURCE argval
    r = BUILD val, src
    PUSH r
    PUSH_NULL_IF odd_arg

op POP_TOP
    v = PEEK 0
    POP 1

op NOP
    GUARD_INST no_argval

op TO_BOOL
    GUARD_INST bool_next

# o.x read from the instance dict of a plain user object
op LOAD_ATTR
    obj = PEEK 0
    obj = REALIZED obj
    GUARD_TYPE obj, UserObject
    GUARD_NO_ATTR_WRITES obj
    src = FIELD obj, source
    GUARD_NOT_NONE src
    val = INSTANCE_ATTR obj
    r = BUILD_ATTR val, src
    POP 1
    PUSH r

# x is None / x is not None, x of a type that is never None
op IS_OP
    b = PEEK 0
    a = PEEK 1
    a = REALIZED a
    b = REALIZED b
    GUARD_TYPE b, NoneConst
    GUARD_TYPE a, Tensor, List, Tuple, ConstDict, UserObject, UserFunction
    z = IS a, b
    r = CONST z
    POP 2
    PUSH r

# identity of two constants is the identity of their values
op IS_OP
    b = PEEK 0
    a = PEEK 1
    a = REALIZED a
    b = REALIZED b
    GUARD_TYPE a, NoneConst, BoolConst, IntConst, StrConst
    GUARD_TYPE b, NoneConst, BoolConst, IntConst, StrConst
    x = FIELD a, value
    y = FIELD b, value
    z = IS x, y
    r = CONST z
    POP 2
    PUSH r

# l[i], t[i]
op BINARY_SUBSCR
    key = PEEK 0
    obj = PEEK 1
    key = REALIZED key
    obj = REALIZED obj
    GUARD_TYPE obj, List, Tuple
    GUARD_TYPE key, IntConst
    items = FIELD obj, items
    k = FIELD key, value
    r = ITEM items, k
    POP 2
    PUSH r

# d[constant]
op BINARY_SUBSCR
    key = PEEK 0
    obj = PEEK 1
    key = REALIZED key
    obj = REALIZED obj
    GUARD_TYPE obj, ConstDict
    GUARD_TYPE key, StrConst, IntConst
    ks = FIELD key, source
    GUARD_NONE ks
    items = FIELD obj, items
    r = DICT_GET items, key
    POP 2
    PUSH r

# l[i] = v
op STORE_SUBSCR
    key = PEEK 0
    obj = PEEK 1
    val = PEEK 2
    key = REALIZED key
    obj = REALIZED obj
    GUARD_TYPE obj, List
    GUARD_TYPE key, IntConst
    GUARD_MUTABLE obj
    items = FIELD obj, items
    k = FIELD key, value
    old = ITEM items, k
    MUTATE obj
    LIST_SET items, k, val
    POP 3

op BUILD_TUPLE
    items = TOP_N arg
    r = NEW_TUPLE items
    POP arg
    PUSH r

op BUILD_LIST
    GUARD_INST nonzero_arg
    items = TOP_N arg
    r = NEW_LIST items
    POP arg
    PUSH r

op UNPACK_SEQUENCE
    seq = PEEK 0
    seq = REALIZED seq
    GUARD_TYPE seq, List, Tuple
    items = FIELD seq, items
    GUARD_LEN items, arg
    POP 1
    PUSH_REVERSED items

# a + b, a - b, a * b: int's own number slots
op BINARY_OP
    b = PEEK 0
    a = PEEK 1
    a = REALIZED a
    b = REALIZED b
    GUARD_TYPE a, IntConst
    GUARD_TYPE b, IntConst
    x = FIELD a, value
    y = FIELD b, value
    z = INT_BINARY x, y
    r = CONST z
    POP 2
    PUSH r

# a < b and the other five, two ints or two strings: the type's tp_richcompare
op COMPARE_OP
    b = PEEK 0
    a = PEEK 1
    a = REALIZED a
    b = REALIZED b
    GUARD_TYPE a, IntConst, StrConst
    GUARD_TYPE b, IntConst, StrConst
    x = FIELD a, value
    y = FIELD b, value
    z = COMPARE x, y
    r = CONST z
    POP 2
    PUSH r

# "k" in d, "k" not in d
op CONTAINS_OP
    obj = PEEK 0
    item = PEEK 1
    obj = REALIZED obj
    item = REALIZED item
    GUARD_TYPE obj, ConstDict
    GUARD_TYPE item, StrConst
    source = FIELD item, source
    GUARD_NONE source
    items = FIELD obj, items
    key = HASH_KEY item
    found = DICT_CONTAINS items, key
    z = NOT_IF_ARG found
    GUARD_CONTAINS obj, key, found
    r = CONST z
    POP 2
    PUSH r

op POP_JUMP_IF_FALSE
    v = PEEK 0
    v = REALIZED v
    GUARD_TYPE v, BoolConst, IntConst, NoneConst
    x = FIELD v, value
    t = TRUTH x
    POP 1
    JUMP_IF t, False

op POP_JUMP_IF_TRUE
    GUARD_INST not_assert
    v = PEEK 0
    v = REALIZED v
    GUARD_TYPE v, BoolConst, IntConst, NoneConst
    x = FIELD v, value
    t = TRUTH x
    POP 1
    JUMP_IF t, True
"""

# The Python handlers of these are under break_graph_if_unsupported, which makes
# a speculation entry before the handler. The VM makes the same one, so that the
# log does not depend on which instructions the VM took.
SPECULATES = ("BINARY_SUBSCR", "STORE_SUBSCR", "COMPARE_OP")

CLASSES = {
    "IntConst": "torch._dynamo.variables.constant.IntConstantVariable",
    "BoolConst": "torch._dynamo.variables.constant.BoolConstantVariable",
    "StrConst": "torch._dynamo.variables.constant.StrConstantVariable",
    "NoneConst": "torch._dynamo.variables.constant.NoneConstantVariable",
    "List": "torch._dynamo.variables.lists.ListVariable",
    "Tuple": "torch._dynamo.variables.tuples.TupleVariable",
    "ConstDict": "torch._dynamo.variables.dicts.ConstDictVariable",
    "UserObject": "torch._dynamo.variables.user_defined.UserDefinedObjectVariable",
    "Tensor": "torch._dynamo.variables.tensor.TensorVariable",
    "UserFunction": "torch._dynamo.variables.functions.UserFunctionVariable",
}
