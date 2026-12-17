# Owner(s): ["module: dynamo"]
import torch._dynamo.test_case
from torch._dynamo.ir import ir, recorder
from torch.testing._internal.common_utils import HardwareClassification


def run(fn, *args):
    """fn's result, or the type and message of the exception it raises."""
    try:
        return ("ok", fn(*args))
    except Exception as e:
        return ("err", type(e), str(e))


class IRTests(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_record_rows(self):
        def body():
            lst = ir.list_new(1, 2)
            ir.list_append(lst, 3)
            if ir.type_of(lst) is list:
                ir.list_set(lst, ir.list_len(lst) - 1, lst)

        rows = []
        recorder.record([], body, rows)
        self.assertExpectedInline(
            recorder.format_rows(rows),
            """\
v0 = const(1)
v1 = const(2)
v2 = list_new(v0, v1)
v3 = const(3)
     list_append(v2, v3)
v4 = list_len(v2)
v5 = const(2)
     list_set(v2, v5, v2)""",
        )

    def test_raising_op_row(self):
        rows = []
        with self.assertRaises(IndexError):
            recorder.record([], lambda: ir.list_pop([], -1), rows)
        self.assertExpectedInline(
            recorder.format_rows(rows),
            """\
v0 = const(-1)
     list_pop([], v0)
     raise IndexError()""",
        )

    def test_ops_run_outside_recording(self):
        self.assertEqual(ir.int_add(3, 4), 7)
        self.assertEqual(ir.int_add.row_name, "int_add")
        self.assertEqual(ir.is_.row_name, "is_")
        self.assertEqual(ir.hash_.row_name, "hash")
        self.assertEqual(ir.dict_items_view.row_name, "dict_items")


class IROpsTests(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_as_ssize_t(self):
        self.assertEqual(ir.as_ssize_t(True), 1)
        self.assertEqual(
            run(ir.as_ssize_t, 2**70),
            ("err", IndexError, "cannot fit 'int' into an index-sized integer"),
        )
        self.assertEqual(ir.as_ssize_t(2**70, None), 2**63 - 1)

    def test_list_sort_by_keys(self):
        lst = ["a", "b", "c"]
        ir.list_sort(lst, [2, 1, 2], False)
        self.assertEqual(lst, ["b", "a", "c"])
        ir.list_sort(lst, [3, 1, 2], True)
        self.assertEqual(lst, ["b", "c", "a"])

    def test_dict_merge(self):
        d = {1: "a"}
        ir.dict_merge(d, {1: "b", 2: "c"})
        self.assertEqual(d, {1: "b", 2: "c"})
        self.assertEqual(run(ir.dict_merge, d, {2: "x"}, False), ("err", KeyError, "2"))

    def test_iter_next(self):
        it = ir.list_iter([1, 2])
        self.assertEqual(ir.iter_len(it), 2)
        self.assertEqual(ir.iter_next(it), 1)
        self.assertEqual(ir.iter_next(it), 2)
        self.assertEqual(run(ir.iter_next, it), ("err", StopIteration, ""))
        d = {1: 2}
        it = ir.dictview_iter(ir.dict_items_view(d))
        d[3] = 4
        self.assertEqual(
            run(ir.iter_next, it),
            ("err", RuntimeError, "dictionary changed size during iteration"),
        )


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
