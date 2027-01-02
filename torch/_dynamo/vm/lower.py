"""Check the definitions of defs.py and lower them to the tuples vm.cpp loads."""

from __future__ import annotations

import dis
import importlib
from typing import Any


NUM_REGISTERS = 8

# {opcode: [(n_guard, [(op, dst, a, b, c, n, lit)])]}
Table = dict[int, list[tuple[int, list[tuple[Any, ...]]]]]


def _blocks(text: str) -> list[tuple[str, list[tuple[int, str]]]]:
    blocks: list[tuple[str, list[tuple[int, str]]]] = []
    for lineno, raw in enumerate(text.split("\n"), 1):
        line = raw.split("#")[0].strip()
        if not line:
            continue
        if line.startswith("op "):
            blocks.append((line[3:].strip(), []))
        elif not blocks:
            raise AssertionError(f"line {lineno}: {line!r} is outside an op block")
        else:
            blocks[-1][1].append((lineno, line))
    return blocks


def lower(
    text: str,
    classes: dict[str, str],
    micro_ops: list[tuple[str, str, str]],
    flags: dict[str, int],
) -> Table:
    infos = {name: (i, kind, sig) for i, (name, kind, sig) in enumerate(micro_ops)}
    table: Table = {}
    for opname, lines in _blocks(text):
        if opname not in dis.opmap:
            raise AssertionError(f"op {opname}: not a bytecode")
        registers: dict[str, int] = {}
        ops: list[tuple[Any, ...]] = []
        n_guard = 0
        for lineno, line in lines:
            where = f"op {opname}, line {lineno} ({line!r})"
            dst_name, _, call = line.rpartition("=")
            words = call.replace(",", " ").split()
            if not words or words[0] not in infos:
                raise AssertionError(f"{where}: unknown micro-op")
            op, kind, sig = infos[words[0]]
            if kind == "G":
                if n_guard != len(ops):
                    raise AssertionError(f"{where}: a guard after an effect")
                n_guard += 1
            has_dst = sig.startswith("d")
            if has_dst != bool(dst_name.strip()):
                raise AssertionError(
                    f"{where}: {'needs' if has_dst else 'has no'} result register"
                )
            operands = words[1:]
            letters = sig.removeprefix("d")
            if letters.endswith("c"):
                letters += "c" * (len(operands) - len(letters))
            if len(operands) != len(letters) or not all(operands):
                raise AssertionError(f"{where}: expected operands {sig!r}")

            regs: list[int] = []
            n = 0
            lit: Any = None
            for letter, word in zip(letters, operands):
                if letter == "r":
                    if word not in registers:
                        raise AssertionError(f"{where}: {word} is not written yet")
                    regs.append(registers[word])
                elif letter == "n":
                    if word != "arg" and not word.isdecimal():
                        raise AssertionError(f"{where}: expected a number or arg")
                    n = -1 if word == "arg" else int(word)
                elif letter == "a":
                    lit = word
                elif letter == "c":
                    if word not in classes:
                        raise AssertionError(f"{where}: unknown class {word}")
                    module, _, name = classes[word].rpartition(".")
                    cls = getattr(importlib.import_module(module), name)
                    lit = (*(lit or ()), cls)
                elif letter == "f":
                    if word not in flags:
                        raise AssertionError(f"{where}: unknown flag {word}")
                    n = flags[word]
                elif letter == "N":
                    if word != "argval":
                        raise AssertionError(f"{where}: expected argval")
                elif letter == "b":
                    if word not in ("True", "False"):
                        raise AssertionError(f"{where}: expected True or False")
                    lit = word == "True"

            dst = 0
            if has_dst:
                name = dst_name.strip()
                dst = registers.setdefault(name, len(registers))
                if dst >= NUM_REGISTERS:
                    raise AssertionError(
                        f"{where}: more than {NUM_REGISTERS} registers"
                    )
            a, b, c = regs + [0] * (3 - len(regs))
            ops.append((op, dst, a, b, c, n, lit))
        table.setdefault(dis.opmap[opname], []).append((n_guard, ops))
    return table
