#include "metal/abi/Gemma4.h"
#include "metal/abi/KernelABI.h"
#include "metal/kernels/common/activation.h"

// The elementwise steps of Gemma 4's layers and head that the kernels every
// target shares do not take (ops/Gemma4Ops.cpp), one thread per value.

// Its FFN's GeGLU: up times the GELU of gate, in the tanh approximation
// (gelu_pytorch_tanh), of the bf16 outputs of the two projections, rounded
// once to bf16 as the down projection reads it.
kernel void gemma4_geglu(device const bfloat *gate [[buffer(0)]], device const bfloat *up [[buffer(1)]],
                         device bfloat *output [[buffer(2)]], constant uint &count [[buffer(3)]],
                         uint index [[thread_position_in_grid]]) {
  if (index >= count) return;
  output[index] = bfloat(float(up[index]) * splash_gelu(float(gate[index])));
}

// Its head's cap of the fp32 logits, cap * tanh(logit / cap), in place.
kernel void gemma4_logit_softcap(device float *logits [[buffer(0)]], constant LogitSoftcapParams &p [[buffer(1)]],
                                 uint index [[thread_position_in_grid]]) {
  if (index >= p.count) return;
  logits[index] = p.cap * precise::tanh(logits[index] / p.cap);
}
