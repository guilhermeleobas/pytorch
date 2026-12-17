"""Per-bytecode inline cache for the symbolic interpreter.

A site is an instruction (code object, offset); its key is the tuple of the
VariableTracker types of the instruction's inputs. The first execution with a
key resolves the leaf handler; later executions with the same key call it
directly.

With TORCH_LOGS=+dynamo_ir, each execution runs under the IR recorder
(recorder.py) and logs the rows it recorded.

A site keeps at most MAX_ENTRIES keys, like CPython's polymorphic caches. The
cache lives on the OutputGraph, so it lasts for one trace.
"""

import logging
from collections.abc import Callable
from typing import Any, TYPE_CHECKING, TypeVar

import torch._logging

from . import recorder


if TYPE_CHECKING:
    from types import CodeType

    from ..symbolic_convert import InstructionTranslatorBase
    from ..variables.base import VariableTracker


_T = TypeVar("_T")

# A leaf gives the instruction's result VT, or None for a store.
Leaf = Callable[
    [
        "InstructionTranslatorBase",
        list["VariableTracker"],
        dict[str, "VariableTracker"],
    ],
    _T,
]

MAX_ENTRIES = 4

dynamo_ir_log = torch._logging.getArtifactLogger(__name__, "dynamo_ir")


def _site(tx: "InstructionTranslatorBase", offset: int, key: tuple[type, ...]) -> str:
    code = tx.f_code
    inst = getattr(tx, "current_instruction", None)
    opname = inst.opname if inst is not None else "?"
    types = ", ".join(t.__name__ for t in key)
    return f"{code.co_name} {code.co_filename}:{tx.lineno} @{offset} {opname} ({types})"


class InlineCache:
    def __init__(self) -> None:
        # (id(code), offset) -> (code, {key: leaf}). The code object is kept
        # so its id is not reused while the entry exists.
        self._sites: dict[
            tuple[int, int], tuple[CodeType, dict[tuple[type, ...], Leaf[Any]]]
        ] = {}

    def call(
        self,
        tx: "InstructionTranslatorBase",
        offset: int,
        args: list["VariableTracker"],
        resolve: Callable[[tuple[type, ...]], Leaf[_T]],
    ) -> _T:
        key = tuple(map(type, args))
        site_key = (id(tx.f_code), offset)
        site = self._sites.get(site_key)
        if site is None:
            site = self._sites[site_key] = (tx.f_code, {})
        leaves = site[1]
        leaf = leaves.get(key)
        if leaf is None:
            leaf = resolve(key)
            if len(leaves) < MAX_ENTRIES:
                leaves[key] = leaf
        if not dynamo_ir_log.isEnabledFor(logging.DEBUG):
            return leaf(tx, args, {})
        rows: list[recorder.Row] = []
        try:
            return recorder.record(args, lambda: leaf(tx, args, {}), rows)
        finally:
            if not recorder.only_return(rows):
                dynamo_ir_log.debug(
                    "%s\n%s\n", _site(tx, offset, key), recorder.format_rows(rows)
                )
