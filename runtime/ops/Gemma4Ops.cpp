#include "ops/Gemma4Ops.hpp"

#include "metal/abi/Gemma4.h"
#include "ops/BufferExtent.hpp"

#include <limits>
#include <stdexcept>
#include <utility>

namespace splash::ops {

namespace {

// The count of `rows` rows of `width` values, which one thread each covers.
uint32_t elementCount(uint32_t rows, uint32_t width, const char *what) {
  const uint64_t count = uint64_t{rows} * width;
  if (!count || count > std::numeric_limits<uint32_t>::max()) throw std::invalid_argument(what);
  return static_cast<uint32_t>(count);
}

} // namespace

void Gemma4Ops::addGeGlu(metal::CommandGraph &graph, metal::MetalBuffer gate, metal::MetalBuffer up,
                         metal::MetalBuffer output, uint32_t rows, uint32_t width) {
  const uint32_t count = elementCount(rows, width, "invalid GeGLU shape");
  requireBytes(gate, uint64_t{count} * 2, "GeGLU gate");
  requireBytes(up, uint64_t{count} * 2, "GeGLU up");
  requireBytes(output, uint64_t{count} * 2, "GeGLU output");
  graph.add("gemma4_geglu", {std::move(gate), std::move(up), std::move(output)}, count, {(count + 255) / 256, 1, 1},
            {256, 1, 1});
}

void Gemma4Ops::addLogitSoftcap(metal::CommandGraph &graph, metal::MetalBuffer logits, uint32_t rows,
                                uint32_t vocabulary, float cap) {
  const uint32_t count = elementCount(rows, vocabulary, "invalid logit softcap shape");
  if (!(cap > 0.0F)) throw std::invalid_argument("a logit softcap is positive");
  requireBytes(logits, uint64_t{count} * sizeof(float), "softcapped logits");
  graph.add("gemma4_logit_softcap", {std::move(logits)}, LogitSoftcapParams{count, cap}, {(count + 255) / 256, 1, 1},
            {256, 1, 1});
}

} // namespace splash::ops
