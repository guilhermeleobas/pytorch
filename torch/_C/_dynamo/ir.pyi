from collections.abc import Callable
from typing import Any

class GuardFailure(Exception): ...
class LateGuardFailure(Exception): ...

class Node:
    in_try: bool
    written: bool
    on_fail: int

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

class End(Node):
    def __init__(self, output: int) -> None: ...

class Program:
    def __init__(self, num_inputs: int, num_slots: int, nodes: list[Node]) -> None: ...
    def __call__(self, *inputs: object) -> Any: ...

class UnboxField:
    """UnboxField(name) is the method def unbox(self): return self.<name>."""

    name: str
    def __init__(self, name: str) -> None: ...
    def __get__(self, obj: object, cls: type | None = ...) -> Callable[..., Any]: ...

class CachedFn:
    cache: dict[tuple[Any, ...], Program | None]
    __wrapped__: Callable[..., Any]
    def __init__(
        self,
        fn: Callable[..., Any],
        record: Callable[..., Any],
        restart: Callable[[tuple[Any, ...]], None],
        vt_classes: dict[type, str | None],
        cache: dict[tuple[Any, ...], Program | None],
    ) -> None: ...
    def __call__(self, *args: Any, **kwargs: Any) -> Any: ...

def set_recording(on: bool) -> None: ...
