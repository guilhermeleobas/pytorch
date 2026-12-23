// The set ops: reads on a set's storage, a Python dict from HashableTracker
// keys (the elements) to placeholder values. Each op is a C function,
// registered as a COp.

#include <torch/csrc/dynamo/ir/common.h>

namespace torch::dynamo::ir {
namespace {

// len(s)
PyObject* set_len(PyObject* /*tx*/, PyObject* const* args, size_t /*nargs*/) {
  return PyLong_FromSsize_t(PyDict_GET_SIZE(args[0]));
}

} // namespace

void init_set_ops(py::module& m) {
  def_cop(m, "set_len", set_len, 1);
}

} // namespace torch::dynamo::ir
