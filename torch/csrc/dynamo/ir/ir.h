#pragma once
#include <torch/csrc/python_headers.h>

namespace torch::dynamo {
// torch._C._dynamo.ir: the C++ nodes of a Dynamo IR graph (torch/_dynamo/ir).
PyObject* torch_c_dynamo_ir_init();
} // namespace torch::dynamo
