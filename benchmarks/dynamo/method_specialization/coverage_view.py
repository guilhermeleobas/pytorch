"""Terminal viewer for out.json (trace.py): the cases on the left, the colored
call tree of the selected case on the right, details of the selected frame at
the bottom.

  green  recorded and stored (replayed next time)   orange  recorded, not stored
  red    outside any recording                       grey    cached call, no recording
  red kinds: m = step machinery (dim), p = path to a cached call, w = work outside the graph (bold)

Keys: up/down/enter move and open, tab switch pane, e expand all, c collapse,
w open only the path to cached calls and red work, m hide machinery, q quit.
Usage: python coverage_view.py OUT  (OUT from coverage_trace.py)
"""

import collections
import json
import sys

from rich.text import Text
from textual.app import App, ComposeResult
from textual.containers import Horizontal, Vertical
from textual.widgets import DataTable, Footer, Header, Static, Tree


# Red frames every bytecode runs: the step itself and the stack helpers.
MACHINERY = {
    "InstructionTranslatorBase.step",
    "_get_error_on_graph_break",
    "break_graph_if_unsupported.<locals>.decorator.<locals>.wrapper",
    "InstructionTranslatorBase.speculate",
    "SpeculationLog.next",
    "SpeculationEntry.failed",
    "_records_graph_break_ops",
    "InstructionTranslatorBase.popn",
    "InstructionTranslatorBase.pop",
    "InstructionTranslatorBase.push",
    "InstructionTranslatorBase._source_location_of",
    "VariableTracker.with_source_location",
    "ConstantVariable.with_source_location",
    "InstructionTranslatorBase.starts_line",
    "InstructionTranslatorBase.update_block_stack",
}


def compact(n, color, out_counts, red_kinds):
    """Color the tree and give each node a compact dict for the page."""
    c = n.get("outcome") or color
    node = {"n": n["name"], "w": n["where"], "c": c}
    if n.get("info"):
        node["i"] = n["info"]
    kids = [compact(ch, c, out_counts, red_kinds) for ch in n["children"]]
    node["ch"] = kids
    has_cached = bool(n.get("outcome")) or any(k.get("hc") for k in kids)
    if has_cached:
        node["hc"] = 1
    if c == "red":
        if (
            n["name"] in MACHINERY
            or n["name"].startswith(
                (
                    "COMPARE_OP",
                    "BINARY",
                    "CALL",
                    "STORE",
                    "LOAD",
                    "FOR_ITER",
                    "UNPACK",
                    "BUILD",
                    "CONTAINS",
                )
            )
            and not n["where"]
        ):
            kind = "m"
        elif has_cached:
            kind = "p"
        else:
            kind = "w"
        node["k"] = kind
        red_kinds[kind] += 1
    out_counts[c] += 1
    return node


STYLE = {"green": "green", "orange": "dark_orange", "grey": "grey50", "red": "red"}
RED_KIND = {"m": "dim red", "p": "red", "w": "bold red"}


def style(node: dict) -> str:
    return (
        RED_KIND.get(node.get("k"), "red") if node["c"] == "red" else STYLE[node["c"]]
    )


def label(node: dict) -> Text:
    t = Text(node["n"], style=style(node))
    if node.get("k"):
        t.append(f" [{node['k']}]", style="dim")
    if node["w"]:
        t.append(f"  {node['w']}", style="dim")
    key = node.get("i", {}).get("key")
    if key:
        t.append(f"  ({key})", style="cyan")
    return t


class Coverage(App):
    CSS = """
    #cases { width: 74; }
    #tree { height: 1fr; }
    #detail { height: 12; border-top: solid $accent; overflow-y: auto; }
    """
    BINDINGS = [
        ("q", "quit", "quit"),
        ("e", "expand", "expand all"),
        ("c", "collapse", "collapse"),
        ("w", "path", "path to cached/work"),
        ("m", "machinery", "hide machinery"),
    ]

    def __init__(self, path: str):
        super().__init__()
        self.cases = []
        with open(path) as fh:
            data = json.load(fh)
        for case in data:
            counts, kinds = collections.Counter(), collections.Counter()
            self.cases.append(
                {
                    "name": case["name"],
                    "src": case["src"],
                    "tree": compact(case["tree"], "red", counts, kinds),
                    "counts": counts,
                    "kinds": kinds,
                }
            )
        self.current = 0
        self.hide_machinery = False

    def compose(self) -> ComposeResult:
        yield Header()
        with Horizontal():
            yield DataTable(id="cases", cursor_type="row")
            with Vertical():
                yield Tree("", id="tree")
                yield Static(id="detail")
        yield Footer()

    def on_mount(self) -> None:
        self.title = "bytecode IR coverage"
        table = self.query_one(DataTable)
        table.add_columns("case", "green", "orange", "grey", "work")
        for c in self.cases:
            n = c["counts"]
            table.add_row(
                Text(c["name"]),
                Text(str(n["green"]), "green"),
                Text(str(n["orange"]), "dark_orange"),
                Text(str(n["grey"]), "grey50"),
                Text(str(c["kinds"]["w"]), "bold red"),
            )
        self.show(0)

    def on_data_table_row_highlighted(self, event: DataTable.RowHighlighted) -> None:
        self.show(event.cursor_row)

    def show(self, i: int) -> None:
        self.current = i
        case = self.cases[i]
        tree = self.query_one(Tree)
        tree.clear()
        tree.root.set_label(Text(case["name"], style="bold"))
        tree.root.data = case["tree"]
        for ch in case["tree"]["ch"]:
            self.add(tree.root, ch)
        tree.root.expand()
        self.action_path()
        self.query_one("#detail", Static).update(Text(case["src"].strip()))

    def add(self, parent, node: dict) -> None:
        if self.hide_machinery and node.get("k") == "m" and not node.get("hc"):
            for ch in node["ch"]:
                self.add(parent, ch)
            return
        if node["ch"]:
            t = parent.add(label(node), data=node)
            for ch in node["ch"]:
                self.add(t, ch)
        else:
            parent.add_leaf(label(node), data=node)

    def on_tree_node_highlighted(self, event: Tree.NodeHighlighted) -> None:
        node = event.node.data
        if not node or "n" not in node:
            return
        out = Text()
        out.append(node["n"], style=style(node))
        out.append(f"  {node['w']}\n", style="dim")
        for k, v in node.get("i", {}).items():
            out.append(f"{k}: ", style="bold")
            out.append(f"{v}\n")
        self.query_one("#detail", Static).update(out)

    def action_expand(self) -> None:
        self.query_one(Tree).root.expand_all()

    def action_collapse(self) -> None:
        root = self.query_one(Tree).root
        root.collapse_all()
        root.expand()

    def action_path(self) -> None:
        """Open the nodes on the way to a cached call or to red work."""

        def walk(t) -> bool:
            wanted = False
            for ch in t.children:
                d = ch.data
                hit = walk(ch)
                if hit and not d["n"].startswith("@m_cached"):
                    ch.expand()
                else:
                    ch.collapse()
                wanted |= hit or d.get("hc", 0) == 1 or d.get("k") == "w"
            return wanted

        root = self.query_one(Tree).root
        walk(root)
        root.expand()

    def action_machinery(self) -> None:
        self.hide_machinery = not self.hide_machinery
        self.show(self.current)


if __name__ == "__main__":
    Coverage(sys.argv[1]).run()
