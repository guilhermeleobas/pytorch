from collections.abc import Callable
from typing import Any

class GuardFailure(Exception): ...

class Node:
    in_try: bool

class Const(Node):
    def __init__(self, out: int, value: object) -> None: ...

class Unbox(Node):
    def __init__(self, out: int, x: int, vt_class: type) -> None: ...

class Call(Node):
    def __init__(
        self,
        out: int,
        slots: list[int],
        literals: list[object],
        fn: Callable[..., Any],
        names: tuple[str, ...],
    ) -> None: ...

class BuildSequence(Node):
    def __init__(
        self, out: int, slots: list[int], literals: list[object], is_list: bool
    ) -> None: ...

class Guard(Node):
    def __init__(self, out: int, slots: list[int], literals: list[object]) -> None: ...

class GuardTrue(Guard): ...
class GuardFalse(Guard): ...
class GuardIs(Guard): ...
class GuardIsNot(Guard): ...
class GuardType(Guard): ...

class Program:
    def __init__(
        self, num_inputs: int, num_slots: int, output: int, nodes: list[Node]
    ) -> None: ...
    def __call__(self, *inputs: object) -> Any: ...

class UnboxField:
    """UnboxField(name) is the method def unbox(self): return self.<name>."""

    name: str
    def __init__(self, name: str) -> None: ...
    def __get__(self, obj: object, cls: type | None = ...) -> Callable[..., Any]: ...

class CachedFn:
    cache: dict[tuple[Any, ...], list[Program | None]]
    __wrapped__: Callable[..., Any]
    def __init__(
        self,
        fn: Callable[..., Any],
        record: Callable[..., Any],
        vt_classes: dict[type, type],
        cache: dict[tuple[Any, ...], list[Program | None]],
    ) -> None: ...
    def __call__(self, *args: Any, **kwargs: Any) -> Any: ...

def set_recording(on: bool) -> None: ...
