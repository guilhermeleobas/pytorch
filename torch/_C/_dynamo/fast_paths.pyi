from collections.abc import Callable
from typing import Any

def install_config_getattro(
    cls: type, sentinel: object, immutable_types: tuple[type, ...]
) -> bool: ...
def stack_trace_key(
    tx: Any,
    uninteresting_files: Any,
    cache: dict[str, Any],
    getline: Callable[[str, int], str],
) -> tuple[tuple[Any, ...], ...]: ...
