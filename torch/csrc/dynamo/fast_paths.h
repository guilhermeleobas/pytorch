#pragma once
#include <torch/csrc/python_headers.h>

namespace torch::dynamo {
// torch._C._dynamo.fast_paths: C versions of hot Python helpers.
PyObject* torch_c_dynamo_fast_paths_init();
} // namespace torch::dynamo
