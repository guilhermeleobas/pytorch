#pragma once
#include <torch/csrc/python_headers.h>

namespace torch::dynamo {
// torch._C._dynamo.vm: runs the micro-op definitions of
// torch/_dynamo/vm/defs.py directly on the state of an InstructionTranslator.
PyObject* torch_c_dynamo_vm_init();
} // namespace torch::dynamo
