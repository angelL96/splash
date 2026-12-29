#include "LinearNumerics.hpp"
#include "NormReference.hpp"
#include "TestBuffers.hpp"
#include "TestChecks.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "ops/Gemma4Ops.hpp"
#include "ops/Normalization.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

// The steps of Gemma 4's layers and head that the kernels every target shares
// do not take, each through its production encoder against an fp64
// reference: the norm after a block, added to the residual and, at the end of
// a layer, times its output scale (ops::Normalization::addRmsAdd); its FFN's
// GeGLU and its head's cap of the logits (ops::Gemma4Ops). The scaled token
// gather is gguf_projection_test's (tokenGather).

namespace {

using namespace splash;
using test::bf16ToFloat;
using test::floatToBf16;
using test::rejects;
using test::require;
using test::ulpBf16;

// A value in [-1, 1) that depends on every bit of `seed`.
float unit(uint64_t seed) {
  seed += 0x9e3779b97f4a7c15ULL;
  seed = (seed ^ (seed >> 30)) * 0xbf58476d1ce4e5b9ULL;
  seed = (seed ^ (seed >> 27)) * 0x94d049bb133111ebULL;
  seed ^= seed >> 31;
  return float(seed >> 40) / float(1U << 23) - 1.0f;
}

metal::MetalBuffer bf16Buffer(metal::MetalBackend &backend, const std::vector<uint16_t> &values) {
  metal::MetalBuffer buffer = test::sharedBuffer(backend, values.size() * 2);
  std::memcpy(buffer.contents(), values.data(), values.size() * 2);
  return buffer;
}

template <class T> T *contents(const metal::MetalBuffer &buffer) { return static_cast<T *>(buffer.contents()); }

void run(metal::MetalBackend &backend, const metal::CommandGraph &graph) {
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
}

// `rows` rows of `width` bf16 values: a block's output rows of magnitudes
// that differ per row, as an attention's or an FFN's do, and residual rows
// up to 64. The result is each residual row plus the norm of its output row,
// times `scale` when not 0, rounded once to bf16, into the residual itself
// when `inPlace`.
void checkRmsAdd(metal::MetalBackend &backend, uint32_t width, uint32_t rows, float scale, bool inPlace) {
  const std::string what = "norm added to the residual, " + std::to_string(rows) + " x " + std::to_string(width) +
                           (scale ? ", scaled" : "") + (inPlace ? ", in place" : "");
  std::vector<uint16_t> input(size_t{rows} * width), residual(input.size());
  for (uint32_t row = 0; row < rows; ++row)
    for (uint32_t column = 0; column < width; ++column) {
      const size_t at = size_t{row} * width + column;
      input[at] = floatToBf16(unit(at) * float(1U << (row % 7)));
      residual[at] = floatToBf16(64.0f * unit(at + (uint64_t{1} << 40)));
    }
  const ops::NormWeights weight = test::makeNormWeights(
      backend, width, true, [](uint32_t index) { return 1.5f + 1.4f * unit(index + (uint64_t{1} << 41)); });
  metal::MetalBuffer scaleBuffer;
  if (scale) {
    scaleBuffer = test::sharedBuffer(backend, sizeof(float));
    *contents<float>(scaleBuffer) = scale;
  }
  const metal::MetalBuffer inputBuffer = bf16Buffer(backend, input), residualBuffer = bf16Buffer(backend, residual);
  const metal::MetalBuffer output = inPlace ? residualBuffer : bf16Buffer(backend, std::vector<uint16_t>(input.size(),
                                                                                                        0xffff));
  metal::CommandGraph graph;
  ops::Normalization::addRmsAdd(graph, inputBuffer, weight, residualBuffer, output, width, rows, scaleBuffer);
  run(backend, graph);
  size_t wrong = 0;
  for (uint32_t row = 0; row < rows; ++row) {
    const std::vector<double> normed = test::rmsNorm(input.data() + size_t{row} * width, weight, width);
    for (uint32_t column = 0; column < width; ++column) {
      const size_t at = size_t{row} * width + column;
      const double sum = bf16ToFloat(residual[at]) + normed[column];
      wrong += !test::roundedOnceToBf16(contents<uint16_t>(output)[at], scale ? sum * scale : sum);
    }
  }
  require(!wrong, what + ": " + std::to_string(wrong) + " values are not the sum rounded once to bf16");
}

// The tanh-approximated GELU, in fp64.
double gelu(double x) {
  return 0.5 * x * (1.0 + std::tanh(std::sqrt(2.0 / M_PI) * (x + 0.044715 * x * x * x)));
}

// Gates over [-8, 8) and up values over [-3, 3), and the gates that bound
// GELU's shape (zero, far below it, far above it). The kernel's 1 + tanh
// loses fp32's absolute precision for very negative gates, which every fp32
// GELU does, so each value is bf16 of the exact one up to that loss.
void checkGeGlu(metal::MetalBackend &backend, uint32_t rows, uint32_t width, bool inPlace) {
  const std::string what = "GeGLU, " + std::to_string(rows) + " x " + std::to_string(width) +
                           (inPlace ? ", into the gate" : "");
  const size_t count = size_t{rows} * width;
  std::vector<uint16_t> gate(count), up(count);
  const float edges[] = {0.0f, -0.0f, -40.0f, 40.0f, -3.5f, 1e-3f};
  for (size_t at = 0; at < count; ++at) {
    gate[at] = floatToBf16(at < std::size(edges) ? edges[at] : 8.0f * unit(at));
    up[at] = floatToBf16(3.0f * unit(at + (uint64_t{1} << 42)));
  }
  const metal::MetalBuffer gateBuffer = bf16Buffer(backend, gate), upBuffer = bf16Buffer(backend, up);
  const metal::MetalBuffer output = inPlace ? gateBuffer : bf16Buffer(backend, std::vector<uint16_t>(count, 0xffff));
  metal::CommandGraph graph;
  ops::Gemma4Ops::addGeGlu(graph, gateBuffer, upBuffer, output, rows, width);
  run(backend, graph);
  size_t wrong = 0;
  for (size_t at = 0; at < count; ++at) {
    const double g = bf16ToFloat(gate[at]), u = bf16ToFloat(up[at]), exact = u * gelu(g);
    const double got = bf16ToFloat(contents<uint16_t>(output)[at]);
    const double bound = 0.5 * ulpBf16(float(exact)) * (1 + 1.0 / 256) + std::fabs(g * u) * std::ldexp(1.0, -22);
    wrong += !(std::fabs(got - exact) <= bound);
  }
  require(!wrong, what + ": " + std::to_string(wrong) + " values are not bf16 of up x gelu(gate)");
}

// Logits over [-300, 300) and those that bound the cap's shape: each is
// cap x tanh(logit / cap) within 4 fp32 ulps.
void checkSoftcap(metal::MetalBackend &backend, uint32_t rows, uint32_t vocabulary, float cap) {
  const std::string what = "logit softcap " + std::to_string(cap) + ", " + std::to_string(rows) + " x " +
                           std::to_string(vocabulary);
  const size_t count = size_t{rows} * vocabulary;
  std::vector<float> logits(count);
  const float edges[] = {0.0f, -0.0f, 1e-30f, -1e-3f, 30.0f, -30.0f, 1e4f, -1e30f};
  for (size_t at = 0; at < count; ++at) logits[at] = at < std::size(edges) ? edges[at] : 300.0f * unit(at);
  metal::MetalBuffer buffer = test::sharedBuffer(backend, count * sizeof(float));
  std::memcpy(buffer.contents(), logits.data(), count * sizeof(float));
  metal::CommandGraph graph;
  ops::Gemma4Ops::addLogitSoftcap(graph, buffer, rows, vocabulary, cap);
  run(backend, graph);
  size_t wrong = 0;
  for (size_t at = 0; at < count; ++at) {
    const double exact = cap * std::tanh(double(logits[at]) / cap);
    const float got = contents<float>(buffer)[at];
    const double ulp = std::nextafter(std::fabs(float(exact)), std::numeric_limits<float>::infinity()) -
                       std::fabs(float(exact));
    wrong += !(std::fabs(got - exact) <= 4 * ulp) || std::signbit(got) != std::signbit(logits[at]);
  }
  require(!wrong, what + ": " + std::to_string(wrong) + " logits are not cap x tanh(logit / cap)");
}

void checkRejections(metal::MetalBackend &backend) {
  const metal::MetalBuffer rows = test::sharedBuffer(backend, 2 * 256 * 2);
  const ops::NormWeights bf16Weights = test::makeNormWeights(backend, 256, false, [](uint32_t) { return 1.0f; });
  metal::CommandGraph graph;
  rejects([&] { ops::Normalization::addRmsAdd(graph, rows, bf16Weights, rows, rows, 256, 2); }, "F32 weights",
          "a norm added to the residual takes bf16 weights");
  rejects([&] { ops::Gemma4Ops::addGeGlu(graph, rows, rows, rows, 3, 256); }, "GeGLU gate",
          "a GeGLU reads past its gate");
  rejects([&] { ops::Gemma4Ops::addLogitSoftcap(graph, rows, 1, 256, 0.0f); }, "positive",
          "a logit softcap takes a cap of 0");
  rejects([&] { ops::Gemma4Ops::addLogitSoftcap(graph, rows, 2, 256, 30.0f); }, "softcapped logits",
          "a logit softcap writes past its logits");
}

} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 2, "usage: gemma4-ops METALLIB");
    metal::MetalBackend backend(argv[1]);
    // Gemma 4 12B's hidden width, a narrow one and one that is no multiple of
    // a threadgroup; one row (decode), a verify step's and a prefill's.
    for (const uint32_t width : {3840U, 256U, 1000U})
      for (const uint32_t rows : {1U, 16U, 37U})
        for (const float scale : {0.0f, 0.052979f})
          for (const bool inPlace : {false, true}) checkRmsAdd(backend, width, rows, scale, inPlace);
    // Its FFN's width.
    for (const bool inPlace : {false, true}) checkGeGlu(backend, 37, 15360, inPlace);
    checkGeGlu(backend, 1, 100, false);
    // Its vocabulary and cap, over a verify step's rows.
    checkSoftcap(backend, 16, 262144, 30.0f);
    checkSoftcap(backend, 1, 1000, 5.0f);
    checkRejections(backend);
    std::cout << "Gemma 4 ops: PASS\n";
  } catch (const std::exception &error) {
    std::cerr << "Gemma 4 ops: FAIL: " << error.what() << '\n';
    return 1;
  }
}
