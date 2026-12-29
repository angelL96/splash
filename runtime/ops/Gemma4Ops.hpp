#pragma once

#include "metal/CommandGraph.hpp"

#include <cstdint>

namespace splash::ops {

// The elementwise steps of Gemma 4's layers and head (kernels/shared/gemma4.metal).
class Gemma4Ops final {
public:
  // Its FFN's GeGLU, of `rows` rows of `width` values of the gate's and the
  // up projection's bf16 outputs: up times the tanh-approximated GELU of gate
  // into `output`, which may be `gate` or `up`.
  static void addGeGlu(metal::CommandGraph &graph, metal::MetalBuffer gate, metal::MetalBuffer up,
                       metal::MetalBuffer output, uint32_t rows, uint32_t width);
  // Its head's cap of `rows` rows of `vocabulary` fp32 logits, in place:
  // cap * tanh(logit / cap).
  static void addLogitSoftcap(metal::CommandGraph &graph, metal::MetalBuffer logits, uint32_t rows,
                              uint32_t vocabulary, float cap);
};

} // namespace splash::ops
