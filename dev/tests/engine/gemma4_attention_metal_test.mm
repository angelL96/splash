#include "HostKvExtents.hpp"
#include "LinearInputReference.hpp"
#include "LinearNumerics.hpp"
#include "NormReference.hpp"
#include "TestBuffers.hpp"
#include "TestChecks.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "metal/abi/KvExtent.h"
#include "ops/Linear.hpp"
#include "ops/PagedAttention.hpp"
#include "ops/RoPE.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <span>
#include <string>
#include <string_view>
#include <vector>

// Gemma 4's two compiled attention geometries (ops::PagedAttention,
// kCompiledAttention), 16 query heads each without an output gate or sinks:
// its sliding layers' 8 KV heads of 256, rotated whole (128 pairs) and
// attending a window of the 1023 keys before each row, and its global
// layers' one KV head of 512, of which RoPE turns the pairs (i, i + 256) of
// the first 64, attending the whole history. Their projection stores the
// values over their RMS and the queries times sqrt(head dimension), so that
// the attention's scores are scaled by 1. Each runs through the production
// encoders against an fp64 reference, its attention of the K/V its own store
// wrote (as attention_variants_metal_test does Flint's).

namespace {

using namespace splash;
using test::HostKvExtents;
using test::bf16ToFloat;
using test::floatToBf16;
using test::rejects;
using test::require;
using test::ulpBf16;

struct Geometry final {
  std::string_view name;
  uint32_t queryHeads, kvHeads, headDimension, rotaryPairs, pairOffset, window;
  std::string_view suffix, storeSuffix;

  [[nodiscard]] uint32_t group() const noexcept { return queryHeads / kvHeads; }
  [[nodiscard]] ops::AttentionVariant variant() const noexcept { return {.rotated = true, .windowTokens = window}; }
  [[nodiscard]] kv::Layout layout(kv::Format format, uint32_t layers = 1) const noexcept {
    return {.attentionLayers = layers, .kvHeads = kvHeads, .headDimension = headDimension, .format = format};
  }
};
constexpr Geometry kSliding{"sliding", 16, 8, 256, 128, 128, 1023, "_kv8_g2", "_kv8"};
constexpr Geometry kGlobal{"global", 16, 1, 512, 64, 256, 0, "_kv1_g16_d512", "_kv1_d512"};
// 26B-A4B's global layers, of two KV heads.
constexpr Geometry kGlobalPair{"global-pair", 16, 2, 512, 64, 256, 0, "_kv2_g8_d512", "_kv2_d512"};

constexpr uint32_t kPageTokens = kv::kPageTokens;
// The attention layer under test is the second of a pool's two, so its region
// starts past the first one's in every extent.
constexpr uint32_t kLayer = 1;

// A value in [-1, 1) that depends on every bit of `seed`.
float unit(uint64_t seed) {
  seed += 0x9e3779b97f4a7c15ULL;
  seed = (seed ^ (seed >> 30)) * 0xbf58476d1ce4e5b9ULL;
  seed = (seed ^ (seed >> 27)) * 0x94d049bb133111ebULL;
  seed ^= seed >> 31;
  return float(seed >> 40) / float(1U << 23) - 1.0f;
}

uint64_t seedOf(uint32_t kind, uint32_t lane, uint32_t head, uint32_t token, uint32_t dimension) {
  return ((((uint64_t{kind} * 5 + lane) * 64 + head) * 16384 + token) << 9) + dimension;
}

metal::MetalBuffer filled(metal::MetalBackend &backend, uint64_t bytes, int byte) {
  metal::MetalBuffer buffer = test::sharedBuffer(backend, std::max<uint64_t>(bytes, 1));
  std::memset(buffer.contents(), byte, buffer.sizeBytes());
  return buffer;
}

metal::MetalBuffer zeroed(metal::MetalBackend &backend, uint64_t bytes) { return filled(backend, bytes, 0); }

// A partial workspace of NaNs: a reduce that combines a split which wrote
// nothing reads them, where zeros would leave its output as it was.
metal::MetalBuffer poisoned(metal::MetalBackend &backend, uint64_t bytes) { return filled(backend, bytes, 0xff); }

template <class T> T *contents(const metal::MetalBuffer &buffer) { return static_cast<T *>(buffer.contents()); }

// One attention of `lanes` lanes after their histories: a prefill (one lane)
// of `rows` rows, or a verify step of every lane's eight. Each lane's pages
// are mixed over the extents of a pool of two layers, its history written
// into them directly, as a cached prefix's. With a window, the entries of a
// lane's table below its first row's window name a page of NaNs instead, so
// that a read through one shows in the output.
struct Case final {
  Geometry g;
  kv::Layout layout;
  uint32_t lanes;
  uint32_t rows;
  std::array<uint32_t, 4> histories;
  HostKvExtents pool;
  SplashKvLayer layer;
  std::array<std::vector<uint32_t>, 4> pages;
  std::array<metal::MetalBuffer, 4> tables;
  uint32_t poisoned = 0;

  [[nodiscard]] uint32_t page(uint32_t lane, uint32_t token) const { return pages[lane][token / kPageTokens]; }

  // The stored K/V of a lane's token, which the reference attends.
  [[nodiscard]] double key(uint32_t lane, uint32_t head, uint32_t token, uint32_t dimension) const {
    const uint64_t index = splash_kv_key_element(head, token % kPageTokens, dimension, g.headDimension);
    if (layout.format == kv::Format::BFloat16)
      return bf16ToFloat(pool.slab<uint16_t>(kLayer, SPLASH_KV_KEYS, page(lane, token))[index]);
    return double(pool.slab<int8_t>(kLayer, SPLASH_KV_KEYS, page(lane, token))[index]) *
           pool.slab<float>(kLayer, SPLASH_KV_KEY_SCALES, page(lane, token))[
               splash_kv_scale_element(head, token % kPageTokens)];
  }
  [[nodiscard]] double value(uint32_t lane, uint32_t head, uint32_t token, uint32_t dimension) const {
    const uint64_t index = pool.valueElement(head, token % kPageTokens, dimension);
    if (layout.format == kv::Format::BFloat16)
      return bf16ToFloat(pool.slab<uint16_t>(kLayer, SPLASH_KV_VALUES, page(lane, token))[index]);
    return double(pool.slab<int8_t>(kLayer, SPLASH_KV_VALUES, page(lane, token))[index]) *
           pool.slab<float>(kLayer, SPLASH_KV_VALUE_SCALES, page(lane, token))[
               splash_kv_scale_element(head, token % kPageTokens)];
  }
};

// The current rows' keys, values and queries, by absolute row of a lane's
// rows, whatever chunk stages them. The queries are of the magnitude the
// projection's sqrt(head dimension) leaves them, a unit-norm head's: their
// scores, scaled back by the attention, are those of normalized heads.
float chunkKey(uint32_t lane, uint32_t head, uint32_t row, uint32_t dimension) {
  return bf16ToFloat(floatToBf16(1.5f * unit(seedOf(0, lane, head, row, dimension))));
}
float chunkValue(uint32_t lane, uint32_t head, uint32_t row, uint32_t dimension) {
  return bf16ToFloat(floatToBf16(unit(seedOf(1, lane, head, row, dimension))));
}
float query(uint32_t lane, uint32_t head, uint32_t row, uint32_t dimension) {
  return bf16ToFloat(floatToBf16(3.0f * unit(seedOf(2, lane, head, row, dimension))));
}

Case makeCase(metal::MetalBackend &backend, const Geometry &g, kv::Format format, uint32_t lanes, uint32_t rows,
              std::array<uint32_t, 4> histories) {
  std::array<uint32_t, 4> pageCounts{};
  uint32_t allPages = 1;  // and the page of NaNs
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    pageCounts[lane] = (histories[lane] + rows + kPageTokens - 1) / kPageTokens;
    allPages += pageCounts[lane];
  }
  const auto spread = HostKvExtents::spread(allPages + 2);
  const std::vector<uint32_t> ids = HostKvExtents::mixedPages(spread, allPages, histories[0] + rows + lanes);
  Case data{g, g.layout(format), lanes, rows, histories,
            HostKvExtents(backend, g.layout(format, kLayer + 1), spread.extentPages, spread.extents),
            {}, {}, {}, 0};
  data.layer = data.pool.layer(kLayer);
  const bool quantized = format == kv::Format::Int8;
  const uint32_t nan = ids.back();
  for (uint32_t tensor = SPLASH_KV_KEYS; tensor <= SPLASH_KV_VALUE_SCALES; ++tensor) {
    const auto bytes = data.pool.layerSpans(nan, kLayer)[tensor];
    if (tensor % 2 == 0 && quantized)
      std::fill(bytes.begin(), bytes.end(), std::byte{0x7f});
    else
      for (size_t at = 0; at + 4 <= bytes.size(); at += 4) {
        const uint32_t bits = tensor % 2 ? 0x7fc00000u : 0x7fc07fc0u;
        std::memcpy(bytes.data() + at, &bits, 4);
      }
  }
  uint32_t firstPage = 0;
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    data.pages[lane].assign(ids.begin() + firstPage, ids.begin() + firstPage + pageCounts[lane]);
    firstPage += pageCounts[lane];
    std::vector<uint32_t> table = data.pages[lane];
    if (g.window)
      for (uint32_t page = 0; page < (histories[lane] - std::min(histories[lane], g.window)) / kPageTokens; ++page) {
        table[page] = nan;
        ++data.poisoned;
      }
    data.tables[lane] = zeroed(backend, table.size() * sizeof(SplashKvPage));
    data.pool.writeTable(table, data.tables[lane].contents());
    for (uint32_t token = 0; token < histories[lane]; ++token)
      for (uint32_t head = 0; head < g.kvHeads; ++head) {
        const uint32_t id = data.page(lane, token), place = token % kPageTokens;
        const uint64_t scale = splash_kv_scale_element(head, place);
        if (quantized) {
          // Scales differ from token to token, so that one read at another
          // token's place shows.
          data.pool.slab<float>(kLayer, SPLASH_KV_KEY_SCALES, id)[scale] = 0.012f * (1 + float((token + head) % 9) / 16);
          data.pool.slab<float>(kLayer, SPLASH_KV_VALUE_SCALES, id)[scale] = 0.008f * (1 + float((token * 5 + head) % 11) / 16);
        }
        for (uint32_t dimension = 0; dimension < g.headDimension; ++dimension) {
          const float key = unit(seedOf(3, lane, head, token, dimension)), value = unit(seedOf(4, lane, head, token, dimension));
          const uint64_t keyIndex = splash_kv_key_element(head, place, dimension, g.headDimension);
          const uint64_t valueIndex = data.pool.valueElement(head, place, dimension);
          if (quantized) {
            data.pool.slab<int8_t>(kLayer, SPLASH_KV_KEYS, id)[keyIndex] = int8_t(std::lround(127 * key));
            data.pool.slab<int8_t>(kLayer, SPLASH_KV_VALUES, id)[valueIndex] = int8_t(std::lround(127 * value));
          } else {
            data.pool.slab<uint16_t>(kLayer, SPLASH_KV_KEYS, id)[keyIndex] = floatToBf16(1.5f * key);
            data.pool.slab<uint16_t>(kLayer, SPLASH_KV_VALUES, id)[valueIndex] = floatToBf16(value);
          }
        }
      }
  }
  for (uint32_t lane = lanes; lane < 4; ++lane) data.tables[lane] = data.tables[0];
  return data;
}

// The staging of rows [first, first + rows) of each lane's rows, `stride`
// rows per KV head: queries [lane][KV head][row][query head in group]
// [dimension], keys [lane][KV head][row][dimension], values [lane][KV head]
// [dimension][row].
struct Staging final {
  Geometry g;
  uint32_t first;
  uint32_t rows;
  uint32_t stride;
  metal::MetalBuffer keys, values, queries, output;

  [[nodiscard]] uint64_t queryIndex(uint32_t lane, uint32_t head, uint32_t row, uint32_t dimension) const {
    return (((uint64_t{lane} * g.kvHeads + head / g.group()) * stride + row) * g.group() + head % g.group()) *
               g.headDimension +
           dimension;
  }
};

Staging stage(metal::MetalBackend &backend, const Case &data, uint32_t first, uint32_t rows, uint32_t stride) {
  const Geometry &g = data.g;
  const uint64_t kvElements = uint64_t{data.lanes} * g.kvHeads * stride * g.headDimension;
  Staging staging{g, first, rows, stride, zeroed(backend, kvElements * 2), zeroed(backend, kvElements * 2),
                  zeroed(backend, kvElements * g.group() * 2), zeroed(backend, kvElements * g.group() * 2)};
  for (uint32_t lane = 0; lane < data.lanes; ++lane)
    for (uint32_t row = 0; row < rows; ++row) {
      for (uint32_t head = 0; head < g.kvHeads; ++head)
        for (uint32_t dimension = 0; dimension < g.headDimension; ++dimension) {
          const uint64_t base = (uint64_t{lane} * g.kvHeads + head) * stride;
          contents<uint16_t>(staging.keys)[(base + row) * g.headDimension + dimension] =
              floatToBf16(chunkKey(lane, head, first + row, dimension));
          contents<uint16_t>(staging.values)[(base * g.headDimension) + uint64_t{dimension} * stride + row] =
              floatToBf16(chunkValue(lane, head, first + row, dimension));
        }
      for (uint32_t head = 0; head < g.queryHeads; ++head)
        for (uint32_t dimension = 0; dimension < g.headDimension; ++dimension)
          contents<uint16_t>(staging.queries)[staging.queryIndex(lane, head, row, dimension)] =
              floatToBf16(query(lane, head, first + row, dimension));
    }
  return staging;
}

// The first key a row at `position` attends.
uint32_t windowStart(const Geometry &g, uint32_t position) {
  return g.window && position > g.window ? position - g.window : 0;
}

// The stored K/V of tokens [first, end) of a lane, dequantized once:
// [token - first][KV head][dimension].
struct StoredKv final {
  Geometry g;
  uint32_t first = 0;
  std::vector<double> keys, values;

  [[nodiscard]] uint64_t index(uint32_t head, uint32_t token, uint32_t dimension) const {
    return (uint64_t{token - first} * g.kvHeads + head) * g.headDimension + dimension;
  }
};

StoredKv stored(const Case &data, uint32_t lane, uint32_t first, uint32_t end) {
  const Geometry &g = data.g;
  StoredKv kv{g, first, std::vector<double>(uint64_t{end - first} * g.kvHeads * g.headDimension), {}};
  kv.values.resize(kv.keys.size());
  for (uint32_t token = first; token < end; ++token)
    for (uint32_t head = 0; head < g.kvHeads; ++head)
      for (uint32_t dimension = 0; dimension < g.headDimension; ++dimension) {
        kv.keys[kv.index(head, token, dimension)] = data.key(lane, head, token, dimension);
        kv.values[kv.index(head, token, dimension)] = data.value(lane, head, token, dimension);
      }
  return kv;
}

// The fp64 attention of a lane's row (its position after the lane's
// history) and query head over the stored K/V of its window, or its whole
// history, its scores scaled by 1/sqrt(head dimension), as the attention
// scales them. `mass` is the sum of each key's weight times its value's
// magnitude, which bounds the error of the kernels' bf16 probabilities.
struct Reference final {
  std::vector<double> output, mass;
};

Reference reference(const Case &data, const StoredKv &kv, uint32_t lane, uint32_t row, uint32_t head) {
  const Geometry &g = data.g;
  const uint32_t position = data.histories[lane] + row, kvHead = head / g.group();
  const uint32_t start = windowStart(g, position);
  std::vector<double> queries(g.headDimension);
  for (uint32_t dimension = 0; dimension < g.headDimension; ++dimension)
    queries[dimension] = query(lane, head, row, dimension);
  std::vector<double> scores(position + 1 - start);
  double maximum = -INFINITY;
  for (uint32_t token = start; token <= position; ++token) {
    const double *keys = &kv.keys[kv.index(kvHead, token, 0)];
    double score = 0;
    for (uint32_t dimension = 0; dimension < g.headDimension; ++dimension) score += queries[dimension] * keys[dimension];
    scores[token - start] = score / std::sqrt(double(g.headDimension));
    maximum = std::max(maximum, scores[token - start]);
  }
  double denominator = 0;
  for (double &score : scores) {
    score = std::exp(score - maximum);
    denominator += score;
  }
  Reference result{std::vector<double>(g.headDimension), std::vector<double>(g.headDimension)};
  for (uint32_t token = start; token <= position; ++token) {
    const double weight = scores[token - start] / denominator;
    const double *values = &kv.values[kv.index(kvHead, token, 0)];
    for (uint32_t dimension = 0; dimension < g.headDimension; ++dimension) {
      result.output[dimension] += weight * values[dimension];
      result.mass[dimension] += weight * std::fabs(values[dimension]);
    }
  }
  return result;
}

// The rows of a chunk the reference checks: all of a short one's, and of a
// long one those of its first and last two tiles, those whose windows begin
// about the history's start, and a spread of the others.
std::vector<uint32_t> checkedRows(const Geometry &g, uint32_t position, uint32_t rows) {
  std::vector<uint32_t> checked;
  for (uint32_t row = 0; row < rows; ++row) {
    const uint32_t tile = row / kv::kPrefillAttentionTileRows, tiles = (rows + 7) / 8;
    const bool edge = tile < 2 || tile + 2 >= tiles ||
                      (g.window && position + row + 16 >= g.window && position + row < g.window + 16);
    if (rows <= 64 || edge || row % 13 == 0) checked.push_back(row);
  }
  return checked;
}

// Each checked output against the reference: within the bf16 rounding of
// the probabilities (2^-9 of the mass, twice over) and of the output.
// Returns the largest error in units of that bound.
double checkOutput(const Case &data, const Staging &staging, const std::string &what) {
  const Geometry &g = data.g;
  double largest = 0;
  for (uint32_t lane = 0; lane < data.lanes; ++lane) {
    const uint32_t position = data.histories[lane] + staging.first;
    const StoredKv kv = stored(data, lane, windowStart(g, position), position + staging.rows);
    for (const uint32_t row : checkedRows(g, position, staging.rows))
      for (uint32_t head = 0; head < g.queryHeads; ++head) {
        const Reference expected = reference(data, kv, lane, staging.first + row, head);
        for (uint32_t dimension = 0; dimension < g.headDimension; ++dimension) {
          const double actual =
              bf16ToFloat(contents<uint16_t>(staging.output)[staging.queryIndex(lane, head, row, dimension)]);
          const double bound = expected.mass[dimension] / 256 + ulpBf16(float(expected.output[dimension]));
          const double error = std::fabs(actual - expected.output[dimension]);
          if (!(std::isfinite(actual) && error <= bound))
            throw std::runtime_error(what + ": lane " + std::to_string(lane) + " row " +
                                     std::to_string(staging.first + row) + " head " + std::to_string(head) +
                                     " dimension " + std::to_string(dimension) + " is " + std::to_string(actual) +
                                     ", the reference " + std::to_string(expected.output[dimension]) + " (bound " +
                                     std::to_string(bound) + ")");
          largest = std::max(largest, error / bound);
        }
      }
  }
  return largest;
}

// The store wrote each staged row to its page: BF16 bit for bit, INT8 within
// half a step of its row's scale, the head's largest magnitude over 127.
void checkStore(const Case &data, const Staging &staging, const std::string &what) {
  const Geometry &g = data.g;
  for (uint32_t lane = 0; lane < data.lanes; ++lane)
    for (uint32_t row = 0; row < staging.rows; ++row) {
      const uint32_t token = data.histories[lane] + staging.first + row;
      for (uint32_t head = 0; head < g.kvHeads; ++head)
        for (const bool values : {false, true}) {
          const auto source = [&](uint32_t dimension) {
            return values ? chunkValue(lane, head, staging.first + row, dimension)
                          : chunkKey(lane, head, staging.first + row, dimension);
          };
          float largest = 0;
          for (uint32_t dimension = 0; dimension < g.headDimension; ++dimension)
            largest = std::max(largest, std::fabs(source(dimension)));
          const double scale = largest / 127;
          for (uint32_t dimension = 0; dimension < g.headDimension; ++dimension) {
            const double stored = values ? data.value(lane, head, token, dimension) : data.key(lane, head, token, dimension);
            const bool kept = data.layout.format == kv::Format::BFloat16
                                  ? stored == source(dimension)
                                  : std::fabs(stored - source(dimension)) <= scale * (0.5 + 1e-5);
            require(kept, what + ": the store's row differs from its staging");
          }
        }
    }
}

// The store, then the attention, as the runtime encodes them.
template <class Plan> metal::CommandGraph encode(const Case &data, const Staging &staging, const Plan &plan,
                                                 const metal::MetalBuffer &partials,
                                                 const metal::MetalBuffer &statistics) {
  metal::CommandGraph graph;
  if constexpr (std::is_same_v<Plan, ops::PrefillAttentionPlan>) {
    const kv::ChunkedPrefillParams chunk = ops::PagedAttention::prefillParams(
        data.histories[0] + staging.first, staging.rows, staging.stride, uint32_t(data.pages[0].size()));
    ops::PagedAttention::addPrefillStore(graph, data.layer, staging.keys, staging.values, data.tables[0], chunk,
                                         data.layout);
    ops::PagedAttention::addPrefill(graph, data.layer, staging.queries, staging.output, partials, statistics,
                                    data.tables[0], chunk, plan);
  } else {
    std::array<kv::ChunkedPrefillParams, 4> chunks{};
    for (uint32_t lane = 0; lane < data.lanes; ++lane)
      chunks[lane] = ops::PagedAttention::verifyParams(data.histories[lane], uint32_t(data.pages[lane].size()));
    ops::PagedAttention::addVerify(graph, data.layer,
                                   {staging.keys, staging.values, staging.queries, partials, statistics,
                                    staging.output, data.tables, {}},
                                   std::span(chunks).first(data.lanes), plan);
  }
  return graph;
}

// A plan's kernels and grids: the geometry's split and reduce of its window,
// no sinks, the store and reduce a thread per dimension, and the window's
// split counts.
template <class Plan> void checkPlan(const Case &data, const Plan &plan, const metal::CommandGraph &graph) {
  constexpr bool prefill = std::is_same_v<Plan, ops::PrefillAttentionPlan>;
  const Geometry &g = data.g;
  const std::string phase = prefill ? "prefill" : "verify";
  const std::string suffix = std::string(g.suffix) + (g.window ? "_w" + std::to_string(g.window) : "");
  const std::string format = data.layout.format == kv::Format::Int8 ? "q8" : "bf16";
  require(!plan.sinks && plan.splitPipeline == phase + "_attention_" + format + "_split" + suffix &&
              plan.reducePipeline == phase + "_attention_reduce" + suffix,
          "the plan names another geometry's kernels");
  const auto &dispatches = graph.dispatches();
  require(dispatches.size() == 3 &&
              dispatches[0].pipelineName == phase + "_attention_" + format + "_store" + std::string(g.storeSuffix) &&
              dispatches[0].threadsPerThreadgroup.x == g.headDimension &&
              dispatches[2].threadsPerThreadgroup.x == g.headDimension && dispatches[2].buffers.size() == 3,
          "the store and reduce run a thread per dimension, the reduce without sinks");
  const uint32_t pages = kv::windowAttentionPages(g.window);
  if constexpr (prefill) {
    const uint32_t splits = std::clamp(32U / plan.tiles, 1U, 32U);
    require(plan.splits == (g.window ? std::min(splits, pages) : splits), "a prefill's splits are not its window's");
  } else {
    for (uint32_t lane = 0; lane < data.lanes; ++lane) {
      const uint32_t splits = kv::verifyAttentionSplits(data.histories[lane]);
      require(plan.laneSplits[lane] == (g.window ? std::min(splits, pages) : splits),
              "a verify lane's splits are not its window's");
    }
  }
}

template <class Plan> void run(metal::MetalBackend &backend, const Case &data, const Staging &staging, const Plan &plan) {
  const metal::MetalBuffer partials = poisoned(backend, plan.workspace.partialsBytes);
  const metal::MetalBuffer statistics = poisoned(backend, plan.workspace.statisticsBytes);
  const metal::CommandGraph graph = encode(data, staging, plan, partials, statistics);
  checkPlan(data, plan, graph);
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
}

std::string describe(const Case &data, std::string_view phase) {
  std::string text = std::string(data.g.name) + " " + std::string(phase) + " " +
                     std::string(kv::formatName(data.layout.format)) + " history";
  for (uint32_t lane = 0; lane < data.lanes; ++lane) text += " " + std::to_string(data.histories[lane]);
  return text;
}

// A prefill of `rows` rows after a cached prefix of `history` tokens, as one
// chunk, and again as the chunks `split` lists, each over the K/V its
// predecessors stored, each row of each against the reference.
void checkPrefill(metal::MetalBackend &backend, const Geometry &g, kv::Format format, uint32_t history, uint32_t rows,
                  std::vector<uint32_t> split = {}) {
  const Case data = makeCase(backend, g, format, 1, rows, {history, 0, 0, 0});
  const std::string what = describe(data, "prefill") + " rows " + std::to_string(rows);
  double largest = 0;
  split.insert(split.begin(), rows);
  bool whole = true;
  for (const uint32_t chunk : split) {
    for (uint32_t first = 0; first < rows; first += chunk) {
      const uint32_t chunkRows = std::min(chunk, rows - first);
      const Staging staging = stage(backend, data, first, chunkRows, (chunkRows + kPageTokens - 1) / kPageTokens * kPageTokens);
      run(backend, data, staging, ops::PagedAttention::prefillPlan(chunkRows, g.queryHeads, data.layout, g.variant()));
      checkStore(data, staging, what);
      largest = std::max(largest, checkOutput(data, staging, what + (whole ? "" : " in chunks of " + std::to_string(chunk))));
    }
    whole = false;
  }
  std::cout << what << (split.size() > 1 ? " and in chunks" : "") << ": " << data.poisoned
            << " table entries of NaNs below the window, largest error " << largest << " of its bound PASS\n";
}

void checkVerify(metal::MetalBackend &backend, const Geometry &g, kv::Format format, std::span<const uint32_t> histories) {
  std::array<uint32_t, 4> lanes{};
  std::copy(histories.begin(), histories.end(), lanes.begin());
  const auto count = uint32_t(histories.size());
  const Case data = makeCase(backend, g, format, count, kv::kVerifyRows, lanes);
  const Staging staging = stage(backend, data, 0, kv::kVerifyRows, kv::kVerifyChunkStride);
  run(backend, data, staging, ops::PagedAttention::verifyPlan(count, g.queryHeads, data.layout, histories, g.variant()));
  const std::string what = describe(data, "verify");
  checkStore(data, staging, what);
  const double largest = checkOutput(data, staging, what);
  std::cout << what << ": " << data.poisoned << " table entries of NaNs below the windows, largest error "
            << largest << " of its bound PASS\n";
}

// Split and reduce derive the same pages for any split count, so every count
// the partial workspace holds gives the reference, the reduce combining
// exactly the splits that wrote: each lane of a verify with its split count
// set, and a prefill tile.
void checkSplitCounts(metal::MetalBackend &backend, const Geometry &g, kv::Format format) {
  const std::array<uint32_t, 3> histories{4097, 1025, 10000};
  const Case data = makeCase(backend, g, format, 3, kv::kVerifyRows, {4097, 1025, 10000, 0});
  const Staging staging = stage(backend, data, 0, kv::kVerifyRows, kv::kVerifyChunkStride);
  const auto plan = ops::PagedAttention::verifyPlan(3, g.queryHeads, data.layout, histories, g.variant());
  run(backend, data, staging, plan);
  for (const uint32_t splits : {1U, 2U, 3U, 7U, 33U, 34U, 35U, 128U}) {
    const metal::MetalBuffer partials = poisoned(backend, plan.workspace.partialsBytes);
    const metal::MetalBuffer statistics = poisoned(backend, plan.workspace.statisticsBytes);
    std::memset(staging.output.contents(), 0xff, staging.output.sizeBytes());
    std::array<kv::VerifyAttentionParams, 4> params{};
    for (uint32_t lane = 0; lane < 3; ++lane)
      params[lane] = {histories[lane], uint32_t(data.pages[lane].size()), data.layer, splits, splits, 0, 0};
    metal::CommandGraph graph;
    graph.add(plan.splitPipeline,
              {staging.queries, partials, statistics, data.tables[0], data.tables[1], data.tables[2], data.tables[3]},
              params, {g.kvHeads * SPLASH_ATTENTION_TILE_PARTS(g.group()), splits, 3});
    graph.add(plan.reducePipeline, {partials, statistics, staging.output}, params,
              {g.kvHeads, kv::kVerifyRows * g.group(), 3}, {g.headDimension, 1, 1});
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
    checkOutput(data, staging, describe(data, "verify") + " of " + std::to_string(splits) + " splits");
  }
  const Case tile = makeCase(backend, g, format, 1, 8, {4103, 0, 0, 0});
  const Staging tileStaging = stage(backend, tile, 0, 8, kPageTokens);
  const auto tilePlan = ops::PagedAttention::prefillPlan(8, g.queryHeads, tile.layout, g.variant());
  run(backend, tile, tileStaging, tilePlan);
  const uint64_t fusedRows = uint64_t{g.kvHeads} * kv::kPrefillAttentionTileRows * g.group();
  for (uint32_t splits = 1; splits <= SPLASH_PREFILL_ATTENTION_MAXIMUM_SPLITS; ++splits) {
    const metal::MetalBuffer partials = poisoned(backend, splits * fusedRows * g.headDimension * 4);
    const metal::MetalBuffer statistics = poisoned(backend, splits * fusedRows * 2 * 4);
    std::memset(tileStaging.output.contents(), 0xff, tileStaging.output.sizeBytes());
    const kv::PrefillAttentionParams params{4103, 8, kPageTokens, uint32_t(tile.pages[0].size()), tile.layer,
                                            splits, 0, 0};
    metal::CommandGraph graph;
    graph.add(tilePlan.splitPipeline, {tileStaging.queries, partials, statistics, tile.tables[0]}, params,
              {g.kvHeads * SPLASH_ATTENTION_TILE_PARTS(g.group()), 1, splits});
    graph.add(tilePlan.reducePipeline, {partials, statistics, tileStaging.output}, params,
              {g.kvHeads, kv::kPrefillAttentionTileRows * g.group(), 1}, {g.headDimension, 1, 1});
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
    checkOutput(tile, tileStaging, describe(tile, "prefill") + " of " + std::to_string(splits) + " splits");
  }
  std::cout << g.name << " split counts: " << kv::formatName(format) << " verify 1-128 and prefill 1-32 splits PASS\n";
}

// What the geometries compile and refuse: Gemma 4's heads alone, rotating
// their pairs; the sliding one over its window alone, the global one over
// the whole history alone, neither unrotated.
void checkPlans() {
  for (const kv::Format format : {kv::Format::Int8, kv::Format::BFloat16}) {
    const kv::Layout sliding = kSliding.layout(format), global = kGlobal.layout(format);
    require(ops::PagedAttention::compiles(16, sliding, false, 128, 0, true) &&
                ops::PagedAttention::compiles(16, global, false, 64, 256, true) &&
                ops::PagedAttention::compiles(16, kGlobalPair.layout(format), false, 64, 256, true),
            "Gemma 4's geometries do not compile its heads");
    require(!ops::PagedAttention::compiles(16, sliding, false, 128) &&
                !ops::PagedAttention::compiles(16, global, false, 64, 256) &&
                !ops::PagedAttention::compiles(16, global, false, 64, 0, true) &&
                !ops::PagedAttention::compiles(16, sliding, false, 128, 128, true),
            "Gemma 4's geometries compile other heads or another RoPE");
    for (const ops::AttentionVariant variant : {ops::AttentionVariant{.rotated = true, .windowTokens = 0},
                                                ops::AttentionVariant{.rotated = true, .windowTokens = 512},
                                                ops::AttentionVariant{.rotated = false, .windowTokens = 1023}})
      rejects([&] { (void)ops::PagedAttention::prefillPlan(8, 16, sliding, variant); },
              "no attention kernel for the layer's variant", "a sliding variant without kernels was accepted");
    for (const ops::AttentionVariant variant : {ops::AttentionVariant{.rotated = true, .windowTokens = 1023},
                                                ops::AttentionVariant{.rotated = false, .windowTokens = 0}})
      rejects([&] { (void)ops::PagedAttention::prefillPlan(8, 16, global, variant); },
              "no attention kernel for the layer's variant", "a global variant without kernels was accepted");
  }
  require(kv::windowAttentionPages(1023) == 34, "a window of 1023 keys reads at most 34 pages");
  std::cout << "Gemma 4 plans PASS\n";
}

// The projection rows of a geometry, without a gate: 16 query heads, then its
// K and V heads. Each query and key head is its norm (its F32 weights) and
// each value head its RMS norm without weights, rounded once; the queries
// times sqrt(head dimension). Each pair (i, i + pairOffset), i < rotaryPairs,
// of a normalized query or key head then rotates by its row's table entry,
// the others kept. Against fp64.
void checkProjection(metal::MetalBackend &backend, const Geometry &g, bool verify) {
  const kv::Layout layout = g.layout(kv::Format::Int8);
  const uint32_t D = g.headDimension, lanes = verify ? 3 : 1, rows = verify ? 8 : 37,
                 stride = verify ? kv::kVerifyChunkStride : 64;
  const uint32_t packedWidth = (g.queryHeads + 2 * g.kvHeads) * D;
  const metal::MetalBuffer packed = zeroed(backend, uint64_t{lanes} * rows * packedWidth * 2);
  const metal::MetalBuffer ropeCos = zeroed(backend, uint64_t{lanes} * rows * g.rotaryPairs * 4);
  const metal::MetalBuffer ropeSin = zeroed(backend, ropeCos.sizeBytes());
  const metal::MetalBuffer queries = zeroed(backend, uint64_t{lanes} * g.queryHeads * stride * D * 2);
  const metal::MetalBuffer keys = zeroed(backend, uint64_t{lanes} * g.kvHeads * stride * D * 2);
  const metal::MetalBuffer values = zeroed(backend, keys.sizeBytes());
  uint64_t seed = (D == 512 ? 300 : 400) + (verify ? 1 : 0);
  for (uint64_t i = 0; i < packed.sizeBytes() / 2; ++i) contents<uint16_t>(packed)[i] = floatToBf16(2 * unit(seed++ << 20));
  for (uint64_t i = 0; i < ropeCos.sizeBytes() / 4; ++i) {
    const double angle = 3.14159265358979 * unit(seed++ << 20);
    contents<float>(ropeCos)[i] = float(std::cos(angle));
    contents<float>(ropeSin)[i] = float(std::sin(angle));
  }
  const auto weight = [&](uint32_t) { return float(1.0 + 0.3 * unit(seed++ << 20)); };
  const ops::NormWeights queryNorm = test::makeNormWeights(backend, D, true, weight);
  const ops::NormWeights keyNorm = test::makeNormWeights(backend, D, true, weight);
  const ops::NormWeights ones = test::makeNormWeights(backend, D, true, [](uint32_t) { return 1.0f; });
  metal::CommandGraph graph;
  if (verify)
    ops::PagedAttention::addVerifyProjection(graph, packed, queryNorm, keyNorm, ropeCos, ropeSin, queries, keys,
                                             values, g.queryHeads, layout, lanes, g.variant());
  else
    ops::PagedAttention::addPrefillProjection(graph, packed, queryNorm, keyNorm, ropeCos, ropeSin, queries, keys,
                                              values, rows, stride, g.queryHeads, layout, g.variant());
  const std::string kernel = std::string(verify ? "verify" : "prefill") + "_attention_qkv" + std::string(g.suffix) + "_f32";
  require(graph.dispatches().size() == 1 && graph.dispatches()[0].pipelineName == kernel &&
              graph.dispatches()[0].threadsPerThreadgroup.x == D && graph.dispatches()[0].buffers.size() == 8,
          "the projection runs another kernel");
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
  const double queryScale = std::sqrt(double(D));
  for (uint32_t lane = 0; lane < lanes; ++lane)
    for (uint32_t row = 0; row < rows; ++row) {
      const uint64_t packedRow = (uint64_t{lane} * rows + row) * packedWidth;
      const uint64_t rope = (uint64_t{lane} * rows + row) * g.rotaryPairs;
      for (uint32_t head = 0; head < g.queryHeads + g.kvHeads; ++head) {
        const bool isQuery = head < g.queryHeads;
        const uint32_t h = isQuery ? head : head - g.queryHeads;
        const uint16_t *source = contents<uint16_t>(packed) + packedRow + (isQuery ? h : g.queryHeads + h) * D;
        const uint16_t *out =
            isQuery ? contents<uint16_t>(queries) +
                          (((uint64_t{lane} * g.kvHeads + h / g.group()) * stride + row) * g.group() + h % g.group()) * D
                    : contents<uint16_t>(keys) + ((uint64_t{lane} * g.kvHeads + h) * stride + row) * D;
        std::vector<double> normalized = test::rmsNorm(source, isQuery ? queryNorm : keyNorm, D);
        if (isQuery)
          for (double &value : normalized) value *= queryScale;
        for (uint32_t d = 0; d < D; ++d) {
          if (d < g.rotaryPairs) {
            const double first = bf16ToFloat(floatToBf16(float(normalized[d])));
            const double second = bf16ToFloat(floatToBf16(float(normalized[d + g.pairOffset])));
            const double c = contents<float>(ropeCos)[rope + d], s = contents<float>(ropeSin)[rope + d];
            const double rotatedHalves[2] = {first * c - second * s, second * c + first * s};
            for (uint32_t half = 0; half < 2; ++half)
              require(std::fabs(bf16ToFloat(out[d + half * g.pairOffset]) - rotatedHalves[half]) <=
                          ulpBf16(float(rotatedHalves[half])) +
                              ulpBf16(float(std::max(std::fabs(first), std::fabs(second)))),
                      "the prepare's rotation of the pairs (i, i + offset) differs from fp64");
          } else if (d < g.pairOffset || d >= g.pairOffset + g.rotaryPairs) {
            require(test::roundedOnceToBf16(out[d], normalized[d]),
                    "a dimension the RoPE keeps is not the norm rounded once");
          }
        }
        if (isQuery) continue;
        const std::vector<double> value = test::rmsNorm(source + g.kvHeads * D, ones, D);
        for (uint32_t d = 0; d < D; ++d)
          require(test::roundedOnceToBf16(
                      contents<uint16_t>(values)[((uint64_t{lane} * g.kvHeads + h) * D + d) * stride + row], value[d]),
                  "the prepare's value is not its RMS norm rounded once");
      }
    }
  std::cout << g.name << " attention prepare: RoPE " << g.rotaryPairs << " of pairs (i, i + " << g.pairOffset << ")"
            << (verify ? " verify" : " prefill") << ", normed values, queries times sqrt(" << D << ") PASS\n";
}

// The tables of `pairs` pairs a row: each row's angle, its position times
// the pair's inverse frequency, theta^(-i / span) (span the pairs of the
// head's half split: the sliding layers' 128 of 128, the global layers' 64
// of 256), to the KV ceiling.
void checkRopeTables(metal::MetalBackend &backend, uint32_t pairs, uint32_t span, double theta) {
  const std::vector<uint32_t> positions{0, 1, 1023, 1024, 4097, 262143, kv::kMaximumLogicalTokens - 1};
  const auto rows = uint32_t(positions.size());
  const metal::MetalBuffer targetPositions = zeroed(backend, rows * 3 * 4);
  for (uint32_t row = 0; row < rows; ++row)
    std::fill_n(contents<uint32_t>(targetPositions) + row * 3, 3, positions[row]);
  const metal::MetalBuffer inverse = zeroed(backend, pairs * 4);
  for (uint32_t pair = 0; pair < pairs; ++pair)
    contents<float>(inverse)[pair] = float(std::pow(theta, -double(pair) / span));
  const metal::MetalBuffer cosine = zeroed(backend, rows * pairs * 4), sine = zeroed(backend, cosine.sizeBytes());
  const metal::MetalBuffer draft = zeroed(backend, SPLASH_DRAFT_ROPE_PAIRS * 4);
  metal::CommandGraph graph;
  ops::RoPE::addTables(graph, targetPositions, draft, inverse, draft, cosine, sine, draft, draft, {rows, 0, 1.0F},
                       2048, pairs);
  require(graph.dispatches().size() == 1 &&
              graph.dispatches()[0].pipelineName == "rope_build_tables_p" + std::to_string(pairs),
          "the tables run another kernel");
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
  double largest = 0;
  for (uint32_t row = 0; row < rows; ++row)
    for (uint32_t pair = 0; pair < pairs; ++pair) {
      const float angle = float(positions[row]) * contents<float>(inverse)[pair];
      largest = std::max({largest, std::fabs(contents<float>(cosine)[row * pairs + pair] - std::cos(double{angle})),
                          std::fabs(contents<float>(sine)[row * pairs + pair] - std::sin(double{angle}))});
    }
  require(largest < 1e-6, "the tables lost precision");
  std::cout << "RoPE tables of " << pairs << " pairs over " << span << " to position " << positions.back()
            << ": largest error " << largest << " PASS\n";
}

// The ungated output gathers the staged attention rows into the
// out-projection's input rows as they are, prefill and verify, and verify's
// table variant writes the table the projection's own preparation writes of
// those rows.
void checkGather(metal::MetalBackend &backend, const Geometry &g) {
  const kv::Layout layout = g.layout(kv::Format::Int8);
  const uint32_t D = g.headDimension, width = g.queryHeads * D;
  for (const bool verify : {false, true}) {
    const uint32_t lanes = verify ? 3 : 1, rows = verify ? lanes * kv::kVerifyRows : 37,
                   stride = verify ? kv::kVerifyChunkStride : 64;
    const metal::MetalBuffer attention = zeroed(backend, uint64_t{lanes} * g.queryHeads * stride * D * 2);
    for (uint64_t i = 0; i < attention.sizeBytes() / 2; ++i) contents<uint16_t>(attention)[i] = floatToBf16(unit(i));
    const metal::MetalBuffer hidden = zeroed(backend, uint64_t{rows} * width * 2);
    metal::CommandGraph graph;
    if (verify)
      require(ops::PagedAttention::addVerifyGate(graph, {}, attention, hidden, g.queryHeads, layout, lanes, {},
                                                 ops::LinearInput::Plain)
                      .layout == ops::LinearInput::Plain,
              "the plain gather wrote a table");
    else
      ops::PagedAttention::addPrefillGate(graph, {}, attention, hidden, rows, stride, g.queryHeads, layout);
    require(graph.dispatches().size() == 1 &&
                graph.dispatches()[0].pipelineName ==
                    std::string(verify ? "verify" : "prefill") + "_attention_gather" + std::string(g.suffix),
            "the ungated output runs another kernel");
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
    for (uint32_t row = 0; row < rows; ++row)
      for (uint32_t head = 0; head < g.queryHeads; ++head)
        for (uint32_t d = 0; d < D; ++d) {
          const uint32_t lane = row / kv::kVerifyRows, local = verify ? row % kv::kVerifyRows : row;
          const uint64_t staged =
              (((uint64_t{verify ? lane : 0} * g.kvHeads + head / g.group()) * stride + local) * g.group() +
               head % g.group()) * D + d;
          require(contents<uint16_t>(hidden)[(uint64_t{row} * g.queryHeads + head) * D + d] ==
                      contents<uint16_t>(attention)[staged],
                  "the gather moved an attention row elsewhere or changed it");
        }
    if (!verify) continue;
    const ops::LinearScratch scratch{
        zeroed(backend, ops::tableBytes(width, rows)),
        zeroed(backend, ops::tableSumsBytes(ops::LinearInput::Table16, width, rows)), {}, {}};
    const ops::LinearScratch expected{
        zeroed(backend, ops::tableBytes(width, rows)),
        zeroed(backend, ops::tableSumsBytes(ops::LinearInput::Table16, width, rows)), {}, {}};
    const metal::MetalBuffer tabled = zeroed(backend, hidden.sizeBytes());
    metal::CommandGraph tableGraph;
    const ops::PreparedInput prepared = ops::PagedAttention::addVerifyGate(
        tableGraph, {}, attention, tabled, g.queryHeads, layout, lanes, scratch, ops::LinearInput::Table16);
    require(prepared.layout == ops::LinearInput::Table16 &&
                tableGraph.dispatches()[0].pipelineName == "verify_attention_gather_table16" + std::string(g.suffix),
            "the table gather reported no table");
    test::addReferencePreparation(tableGraph, ops::LinearInput::Table16, hidden, expected.input, expected.sums, width,
                                  lanes);
    static_cast<void>(backend.submitCommandAsync(tableGraph.dispatches()).wait());
    require(!std::memcmp(tabled.contents(), hidden.contents(), hidden.sizeBytes()) &&
                !std::memcmp(scratch.input.contents(), expected.input.contents(), scratch.input.sizeBytes()) &&
                !std::memcmp(scratch.sums.contents(), expected.sums.contents(), scratch.sums.sizeBytes()),
            "the table gather's rows or table differ from the plain gather's and its preparation");
  }
  std::cout << g.name << " ungated output: prefill and verify gathers, Table16 PASS\n";
}

} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 2, "usage: gemma4-attention METALLIB");
    metal::MetalBackend backend(argv[1]);
    checkPlans();
    checkRopeTables(backend, 128, 128, 1.0e4);
    checkRopeTables(backend, 64, 256, 1.0e6);
    for (const Geometry &g : {kSliding, kGlobal, kGlobalPair}) {
      for (const bool verify : {false, true}) checkProjection(backend, g, verify);
      checkGather(backend, g);
    }
    for (const kv::Format format : {kv::Format::Int8, kv::Format::BFloat16}) {
      // The sliding layers: prefill tiles whose rows straddle their window's
      // start, from the history's start, after a cached prefix on either side
      // of a window and of a page, and long chunks after a long prefix; a
      // chunk again as several. Verify lanes before, at and past their
      // windows, up to 10000 tokens.
      checkPrefill(backend, kSliding, format, 0, 2048);
      for (const uint32_t history : {31U, 1022U, 1023U, 1024U, 1025U, 1056U})
        for (const uint32_t rows : {1U, 8U, 33U}) checkPrefill(backend, kSliding, format, history, rows);
      checkPrefill(backend, kSliding, format, 4103, 2048, {509});
      checkPrefill(backend, kSliding, format, 1200, 1057, {31, 512});
      for (const std::vector<uint32_t> &histories : std::vector<std::vector<uint32_t>>{
               {0}, {1023, 1024}, {1025, 1056, 2047}, {0, 1017, 4097, 10000}, {31, 32, 4096, 7}})
        checkVerify(backend, kSliding, format, histories);
      // The global layers over their whole history.
      for (const Geometry &g : {kGlobal, kGlobalPair}) {
        checkPrefill(backend, g, format, 0, 300);
        checkPrefill(backend, g, format, 300, 517, {129});
        checkPrefill(backend, g, format, 2000, 33);
        for (const std::vector<uint32_t> &histories :
             std::vector<std::vector<uint32_t>>{{0}, {0, 31, 1000, 2047}, {10000}})
          checkVerify(backend, g, format, histories);
      }
      for (const Geometry &g : {kSliding, kGlobal, kGlobalPair}) checkSplitCounts(backend, g, format);
    }
    std::cout << "Gemma 4 attention: PASS\n";
  } catch (const std::exception &error) {
    std::cerr << "Gemma 4 attention: FAIL: " << error.what() << '\n';
    return 1;
  }
}
