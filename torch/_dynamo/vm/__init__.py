"""The Dynamo bytecode micro VM.

defs.py says what a bytecode does in micro-ops, lower.py checks and lowers that
text, and torch/csrc/dynamo/vm/vm.cpp runs it on the translator's own stack and
locals. step() calls it after each instruction it ran in Python; it takes the
following instructions while a definition applies to them.
"""

from __future__ import annotations

import dis
import functools
import sys
from typing import Any, TYPE_CHECKING

from .. import config


if TYPE_CHECKING:
    from ..symbolic_convert import InstructionTranslatorBase


@functools.cache
def _load() -> Any:
    from torch._C._dynamo import vm as cvm
    from torch._guards import TracingContext

    from ..current_scope_id import _current_scope_id
    from ..output_graph import GeneratorReconstructionMode
    from ..source import AttrSource, DictGetItemSource, GlobalSource
    from ..symbolic_convert import SpeculationEntry
    from ..utils import _get_error_on_graph_break
    from ..variables.base import ValueMutationNew, VariableTracker
    from ..variables.constant import (
        CONSTANT_VARIABLE_FALSE,
        CONSTANT_VARIABLE_NONE,
        CONSTANT_VARIABLE_TRUE,
        ConstantVariable,
    )
    from ..variables.hashable import HashableTracker
    from ..variables.lazy import LazyConstantVariable, LazyVariableTracker
    from ..variables.lists import ListVariable
    from ..variables.misc import CellVariable, NullVariable
    from ..variables.tuples import TupleVariable
    from . import defs, lower

    objects = {
        "lazy_type": LazyVariableTracker,
        "with_source_location": VariableTracker.with_source_location,
        "set_name_hint": VariableTracker.set_name_hint,
        "constant_create": ConstantVariable.create,
        "none_vt": CONSTANT_VARIABLE_NONE,
        "null_vt": NullVariable,
        "true_vt": CONSTANT_VARIABLE_TRUE,
        "false_vt": CONSTANT_VARIABLE_FALSE,
        "tuple_vt": TupleVariable,
        "list_vt": ListVariable,
        "mutation_new": ValueMutationNew,
        "hashable_tracker": HashableTracker,
        "attr_source": AttrSource,
        "cell_type": CellVariable,
        "global_source": GlobalSource,
        "dict_getitem_source": DictGetItemSource,
        "vt_build": VariableTracker.build,
        "speculation_entry": SpeculationEntry,
        "try_get_tracing_context": TracingContext.try_get,
        "get_error_on_graph_break": _get_error_on_graph_break,
        "reconstruction_off": GeneratorReconstructionMode.OFF,
        "scope_id": _current_scope_id,
        "lazy_constant_types": LazyConstantVariable.supported_types,
    }
    table = lower.lower(defs.DEFS, defs.CLASSES, cvm.micro_ops(), cvm.flags())
    cvm.load(table, objects, [dis.opmap[name] for name in defs.SPECULATES])
    return cvm


def make_vm(tx: InstructionTranslatorBase) -> Any:
    """The VM of tx, or None if tx runs every instruction in Python."""
    if not config.enable_bytecode_vm or sys.version_info[:2] != (3, 13):
        return None
    # These look at each instruction.
    if tx.is_trace_bytecode_log_enabled or tx.is_trace_source_log_enabled:
        return None
    if tx._is_verbose or tx.exec_recorder is not None:
        return None
    if type(tx.f_code.co_filename) is not str:
        return None
    context = tx.output.tracing_context
    return _load().Vm(tx, {} if context is None else context.vm_cache)
