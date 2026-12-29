#include "Normalization.hpp"

#include "metal/abi/ExecutionGeometry.h"
#include "ops/BufferExtent.hpp"

#include <utility>
#include <stdexcept>

namespace splash::ops {

std::string normKernel(std::string_view name, const NormWeights &weights, uint32_t width) {
  requireBytes(weights.buffer, weights.bytes(width), "norm weight");
  return std::string(name) + (weights.float32 ? "_f32" : "");
}

PreparedInput Normalization::addRms(metal::CommandGraph &graph,
                                    metal::MetalBuffer input,
                                    const NormWeights &weight,
                                    metal::MetalBuffer output, uint32_t width,
                                    uint32_t rows, LinearScratch scratch,
                                    LinearInput layout) {
  const uint64_t bytes = uint64_t{rows} * width * 2;
  requireBytes(input, bytes, "norm input");
  requireBytes(output, bytes, "norm output");
  if (layout != LinearInput::Plain) {
    requireTableScratch(scratch, layout, width, rows);
    graph.add(normKernel(std::string("norm_rms") + tableSuffix(layout) + "_decode", weight, width),
              {input, weight.buffer, output, scratch.input, scratch.sums}, width, {rows, 1, 1});
    return {std::move(output), layout};
  }
  if (rows <= SPLASH_STAGED_NORM_ROWS && width <= SPLASH_STAGED_NORM_WIDTH && width % 4 == 0)
    graph.add(normKernel("norm_rms_staged", weight, width), {std::move(input), weight.buffer, output},
              width, {rows, 1, 1}, {SPLASH_STAGED_NORM_THREADS, 1, 1});
  else
    graph.add(normKernel("norm_rms", weight, width), {std::move(input), weight.buffer, output},
              width, {rows, 1, 1});
  return {};
}

void Normalization::addRmsAdd(metal::CommandGraph &graph, metal::MetalBuffer input, const NormWeights &weight,
                              metal::MetalBuffer residual, metal::MetalBuffer output, uint32_t width, uint32_t rows,
                              metal::MetalBuffer scale) {
  if (!weight.float32) throw std::invalid_argument("a norm added to the residual takes F32 weights");
  const uint64_t bytes = uint64_t{rows} * width * 2;
  requireBytes(input, bytes, "norm input");
  requireBytes(residual, bytes, "norm residual");
  requireBytes(output, bytes, "norm output");
  if (!scale) {
    graph.add(normKernel("norm_rms_add", weight, width),
              {std::move(input), weight.buffer, std::move(residual), std::move(output)}, width, {rows, 1, 1});
    return;
  }
  requireBytes(scale, sizeof(float), "norm output scale");
  graph.add(normKernel("norm_rms_add_scaled", weight, width),
            {std::move(input), weight.buffer, std::move(residual), std::move(scale), std::move(output)}, width,
            {rows, 1, 1});
}

} // namespace splash::ops
