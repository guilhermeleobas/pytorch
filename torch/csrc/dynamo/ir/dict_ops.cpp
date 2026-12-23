// The dict ops: reads on a dict's storage, a Python dict from HashableTracker
// keys to value VTs. Each op is a C function, registered as a COp: record time
// (its __call__) and replay (a CallOp node) run the same function.

#include <torch/csrc/dynamo/ir/common.h>

namespace torch::dynamo::ir {
namespace {

// len(d)
PyObject* dict_len(PyObject* /*tx*/, PyObject* const* args, size_t /*nargs*/) {
  return PyLong_FromSsize_t(PyDict_GET_SIZE(args[0]));
}

} // namespace

void init_dict_ops(py::module& m) {
  def_cop(m, "dict_len", dict_len, 1);
}

} // namespace torch::dynamo::ir
