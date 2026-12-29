#include "model/Gemma4Target.hpp"

#include "model/Gemma4.hpp"
#include "ops/Gemma4Ops.hpp"
#include "ops/MoE.hpp"
#include "ops/Normalization.hpp"

#include <cmath>
#include <stdexcept>
#include <utility>

namespace splash::model {

namespace {

constexpr uint32_t kVerifyRows = ExecutionLimits::targetVerifyRows;
constexpr uint32_t kChunkRows = ExecutionLimits::prefillTokenBudget;
// The rows of a verify of the widest batch, as many as its storage holds
// (QwenTarget::decodeStorageLanes).
constexpr uint32_t kStepRows = ExecutionLimits::maximumBatchWidth * kVerifyRows;

constexpr uint64_t alignUp(uint64_t bytes) { return (bytes + 255) / 256 * 256; }

// A table of the sliding layers' cosines or sines of `rows` rows.
uint64_t ropeBytes(const QwenTargetGeometry &geometry, uint32_t rows) {
  return alignUp(uint64_t{rows} * geometry.slidingRotaryPairs * sizeof(float));
}
// A verify's gate rows: its FFN's gate projection, which the GeGLU reads.
uint64_t gateBytes(const QwenTargetGeometry &geometry) {
  return alignUp(uint64_t{kStepRows} * geometry.intermediateSize * sizeof(uint16_t));
}

} // namespace

Gemma4Target::Gemma4Target(const Gemma4Weights &weights, const QwenTargetGeometry &geometry,
                           metal::MetalBackend &backend, const ops::ExecutionPlans &operators,
                           uint32_t prefillChunks)
    : QwenTarget(weights, geometry, backend, operators), weights_(weights), prefillChunks_(prefillChunks) {
  // Every layer attends, its sliding layers of heads of their own.
  requireLayers(weights.layers.size(), weights.layers.size());
  if (!prefillChunks_ || !geometry_.slidingKvHeads || !geometry_.slidingRotaryPairs ||
      !(geometry_.slidingRotaryTheta > 0.0F) || !geometry_.intermediateSize || !(geometry_.logitSoftcap > 0.0F))
    throw std::invalid_argument("invalid Gemma 4 target geometry");
  for (uint32_t pair = 0; pair < geometry_.slidingRotaryPairs; ++pair)
    slidingFrequencies_.push_back(
        std::pow(double{geometry_.slidingRotaryTheta}, -double(pair) / geometry_.slidingRotaryPairs));
  const QwenTargetScratchBytes bytes = scratchBytes(geometry_, prefillChunks_);
  prefill_ = backend_.allocateBuffer(bytes.prefill, metal::BufferStorage::Shared, "gemma4-prefill-scratch");
  decode_ = backend_.allocateBuffer(bytes.decode, metal::BufferStorage::Shared, "gemma4-decode-scratch");
}

QwenTargetScratchBytes Gemma4Target::scratchBytes(const QwenTargetGeometry &geometry, uint32_t prefillChunks) {
  return {.prefill = uint64_t{prefillChunks} * 2 * ropeBytes(geometry, kChunkRows),
          .decode = gateBytes(geometry) + 2 * ropeBytes(geometry, kStepRows)};
}

QwenTargetScratchBytes Gemma4Target::allocatedScratchBytes() const noexcept {
  return {prefill_.sizeBytes(), decode_.sizeBytes()};
}

metal::MetalBuffer Gemma4Target::prefillRope(uint32_t chunk, bool sine) const {
  const uint64_t table = ropeBytes(geometry_, kChunkRows);
  return backend_.view(prefill_, (uint64_t{chunk} * 2 + sine) * table, table);
}

metal::MetalBuffer Gemma4Target::verifyRope(bool sine) const {
  const uint64_t table = ropeBytes(geometry_, kStepRows);
  return backend_.view(decode_, gateBytes(geometry_) + sine * table, table);
}

metal::MetalBuffer Gemma4Target::verifyGate() const { return backend_.view(decode_, 0, gateBytes(geometry_)); }

// Each row's angles in fp64 of its position's RoPE position (the first of
// QwenTargetRequest::rotary's, a text row's own), rounded once to fp32.
void Gemma4Target::writeSlidingRope(const QwenTargetRequest &request, uint64_t position, uint32_t rows,
                                    const metal::MetalBuffer &cosine, const metal::MetalBuffer &sine,
                                    uint32_t row) const {
  const uint32_t pairs = geometry_.slidingRotaryPairs;
  if ((uint64_t{row} + rows) * pairs * sizeof(float) > cosine.sizeBytes())
    throw std::logic_error("Gemma 4 sliding RoPE rows past their table");
  auto *cosines = static_cast<float *>(cosine.contents()) + uint64_t{row} * pairs;
  auto *sines = static_cast<float *>(sine.contents()) + uint64_t{row} * pairs;
  for (uint32_t r = 0; r < rows; ++r) {
    const double at = request.rotary ? double(request.rotary(position + r)[0]) : double(position + r);
    for (uint32_t pair = 0; pair < pairs; ++pair) {
      const double angle = at * slidingFrequencies_[pair];
      cosines[uint64_t{r} * pairs + pair] = static_cast<float>(std::cos(angle));
      sines[uint64_t{r} * pairs + pair] = static_cast<float>(std::sin(angle));
    }
  }
}

std::vector<metal::MetalBuffer> Gemma4Target::addPrefill(metal::CommandGraph &graph,
                                                         std::span<const QwenTargetPrefillChunk> chunks,
                                                         const kv::PageStorage &kv, SpilledKvReads &spilled,
                                                         QwenPrefillLayers layers, ops::AneFfn *aneFfn) {
  // Its FFN is a GeGLU, which the Neural Engine's split does not run.
  if (aneFfn) throw std::invalid_argument("Gemma 4's FFN does not split with the Neural Engine");
  if (chunks.size() > prefillChunks_) throw std::invalid_argument("Gemma 4 prefill of more chunks than its scratch");
  std::vector<PrefillStep> steps = prefillSteps(graph, chunks, kv, spilled, layers, nullptr);
  for (uint32_t c = 0; c < steps.size(); ++c) {
    steps[c].slidingRopeCos = prefillRope(c, false);
    steps[c].slidingRopeSin = prefillRope(c, true);
    if (!layers.first)
      for (const QwenTargetPrefillSequence &sequence : chunks[c].sequences)
        writeSlidingRope(sequence.request, sequence.chunk.committed_tokens, sequence.rows, steps[c].slidingRopeCos,
                         steps[c].slidingRopeSin, sequence.rowBegin);
  }
  return addPrefillLayers(std::span(steps), *this, layers);
}

// The attention's output and the FFN's down projection land in
// attentionOutput, which their norms add to the residual rows. A MoE layer
// parks the normed dense FFN in `input`, the layer's input rows, which its
// attention's residual consumed; the router's rows and then the experts' sum
// land in attentionOutput, and the experts' rows in normalized.
void Gemma4Target::addPrefillLayer(PrefillStep &step, uint32_t index) const {
  const Gemma4LayerWeights &layer = weights_.layers[index];
  const QwenTargetPrefillBuffers &b = step.buffers;
  const ops::Linear &linear = operators_.linear();
  const uint32_t width = geometry_.hiddenSize, rows = step.rows;
  const metal::MetalBuffer input = b.hidden[index & 1], output = b.hidden[(index & 1) ^ 1];
  ops::Normalization::addRms(step.graph, input, layer.inputNorm, b.normalized, width, rows);
  addPrefillMixer(step, layer.mixer, {b.attentionOutput, {}});
  ops::Normalization::addRmsAdd(step.graph, b.attentionOutput, layer.attentionOutputNorm, input, output, width, rows);
  ops::Normalization::addRms(step.graph, output, layer.ffnInputNorm, b.normalized, width, rows);
  linear.addPrefill(step.graph, b.normalized, layer.gateProjection, b.denseGateScratch, rows, b.linearScratch);
  linear.addPrefill(step.graph, b.normalized, layer.upProjection, b.denseIntermediate, rows, b.linearScratch);
  ops::Gemma4Ops::addGeGlu(step.graph, b.denseGateScratch, b.denseIntermediate, b.denseIntermediate, rows,
                           geometry_.intermediateSize);
  linear.addPrefill(step.graph, b.denseIntermediate, layer.downProjection, b.attentionOutput, rows, b.linearScratch);
  if (layer.moe) {
    const Gemma4MoeWeights &moe = *layer.moe;
    ops::Normalization::addRms(step.graph, b.attentionOutput, moe.denseOutputNorm, input, width, rows);
    ops::Normalization::addRms(step.graph, output, moe.routerNorm, b.attentionOutput, width, rows);
    ops::Normalization::addRms(step.graph, output, moe.expertInputNorm, b.normalized, width, rows);
    step.ffn = {.input = b.normalized, .residual = {}, .output = b.attentionOutput, .scratch = b.moe,
                .verifyRows = {}, .routerInput = b.attentionOutput};
    ops::MoE::addRouting(step.graph, step.ffn, moe.block, *step.moe);
    return;
  }
  ops::Normalization::addRmsAdd(step.graph, b.attentionOutput, layer.ffnOutputNorm, output, output, width, rows,
                                layer.outputScale);
}

const ops::BlockMoeWeights *Gemma4Target::moe(uint32_t index) const { return qwenMoeBlock(weights_.layers[index]); }

void Gemma4Target::addPrefillExperts(PrefillStep &step, uint32_t index) const {
  const Gemma4LayerWeights &layer = weights_.layers[index];
  if (layer.moe) {
    const QwenTargetPrefillBuffers &b = step.buffers;
    const uint32_t width = geometry_.hiddenSize, rows = step.rows;
    const metal::MetalBuffer input = b.hidden[index & 1], output = b.hidden[(index & 1) ^ 1];
    ops::MoE::addRouted(step.graph, step.ffn, layer.moe->block, *step.moe);
    ops::Normalization::addRmsAdd(step.graph, b.attentionOutput, layer.moe->expertOutputNorm, input, input, width,
                                  rows);
    ops::Normalization::addRmsAdd(step.graph, input, layer.ffnOutputNorm, output, output, width, rows,
                                  layer.outputScale);
  }
  forEachPrefillCapture(step, index, [&](uint32_t slot, uint32_t source, uint32_t destination, uint32_t rows) {
    addCapture(step.graph, slot, step.buffers.hidden[(index & 1) ^ 1], source, step.buffers.captured, destination,
               rows);
  });
}

metal::MetalBuffer Gemma4Target::addPrefillEnd(PrefillStep &step) const {
  return step.buffers.hidden[geometry_.layers & 1];
}

void Gemma4Target::prepareVerifyLane(uint32_t lane, uint64_t position, const QwenTargetRequest &request) {
  if (lane >= ExecutionLimits::maximumBatchWidth) throw std::invalid_argument("invalid Gemma 4 verify lane");
  writeSlidingRope(request, position, kVerifyRows, verifyRope(false), verifyRope(true), lane * kVerifyRows);
}

// Each producer emits the table (if any) its consumer's plan reads; the up
// projection reads the one the gate's left, or prepares its own.
void Gemma4Target::addVerify(metal::CommandGraph &graph, QwenTargetVerifyBuffers buffers, const kv::PageStorage &kv,
                             SpilledKvReads &spilled, std::span<const kv::ChunkedPrefillParams> chunks,
                             uint32_t lanes) const {
  if (decodeStorageLanes(lanes) * kVerifyRows > kStepRows)
    throw std::logic_error("Gemma 4 verify storage past its scratch");
  VerifyStep step = verifyStep(graph, buffers, kv, spilled, chunks, lanes);
  step.slidingRopeCos = verifyRope(false);
  step.slidingRopeSin = verifyRope(true);
  const ops::Linear &linear = operators_.linear();
  const metal::MetalBuffer gate = verifyGate();
  const uint32_t width = geometry_.hiddenSize;
  for (uint32_t index = 0; index < geometry_.layers; ++index) {
    const Gemma4LayerWeights &layer = weights_.layers[index];
    const metal::MetalBuffer input = buffers.hidden[index & 1], output = buffers.hidden[(index & 1) ^ 1];
    const ops::PreparedInput normalized =
        ops::Normalization::addRms(step.graph, input, layer.inputNorm, buffers.normalized, width, step.rows,
                                   buffers.linearScratch, decodeInput(layer.mixer.inputProjection, lanes));
    addVerifyMixer(step, layer.mixer, normalized, {buffers.attentionOutput, {}});
    ops::Normalization::addRmsAdd(step.graph, buffers.attentionOutput, layer.attentionOutputNorm, input, output,
                                  width, step.rows);
    const ops::LinearPlan gatePlan = linear.decodePlan(layer.gateProjection, lanes);
    ops::PreparedInput prepared =
        ops::Normalization::addRms(step.graph, output, layer.ffnInputNorm, buffers.normalized, width, step.rows,
                                   buffers.linearScratch, gatePlan.input());
    prepared = linear.add(step.graph,
                          {.input = buffers.normalized, .output = gate, .scratch = buffers.linearScratch,
                           .prepared = prepared},
                          layer.gateProjection, gatePlan);
    addDecodeProjection(step.graph, buffers.normalized, layer.upProjection, buffers.denseIntermediate, lanes,
                        buffers.linearScratch, prepared);
    ops::Gemma4Ops::addGeGlu(step.graph, gate, buffers.denseIntermediate, buffers.denseIntermediate, step.rows,
                             geometry_.intermediateSize);
    addDecodeProjection(step.graph, buffers.denseIntermediate, layer.downProjection, buffers.attentionOutput, lanes,
                        buffers.linearScratch);
    if (layer.moe) {
      // As addPrefillLayer's.
      const Gemma4MoeWeights &moe = *layer.moe;
      ops::Normalization::addRms(step.graph, buffers.attentionOutput, moe.denseOutputNorm, input, width, step.rows);
      ops::Normalization::addRms(step.graph, output, moe.routerNorm, buffers.attentionOutput, width, step.rows);
      ops::Normalization::addRms(step.graph, output, moe.expertInputNorm, buffers.normalized, width, step.rows);
      ops::MoE::add(step.graph,
                    {.input = buffers.normalized, .residual = {}, .output = buffers.attentionOutput,
                     .scratch = buffers.moe, .verifyRows = buffers.verifyRows,
                     .routerInput = buffers.attentionOutput},
                    moe.block, *step.moe);
      ops::Normalization::addRmsAdd(step.graph, buffers.attentionOutput, moe.expertOutputNorm, input, input, width,
                                    step.rows);
      ops::Normalization::addRmsAdd(step.graph, input, layer.ffnOutputNorm, output, output, width, step.rows,
                                    layer.outputScale);
    } else {
      ops::Normalization::addRmsAdd(step.graph, buffers.attentionOutput, layer.ffnOutputNorm, output, output, width,
                                    step.rows, layer.outputScale);
    }
    if (const auto slot = geometry_.captureSlot(index))
      addCapture(step.graph, *slot, output, 0, buffers.capturedTargetHidden, 0, step.rows);
  }
  requireLayerPartition(step.gdnLayer, step.attentionLayer);
  addHeadBatch(step.graph, buffers.hidden[geometry_.layers & 1], buffers.finalHidden, buffers.logits, lanes,
               buffers.linearScratch);
}

void Gemma4Target::addHeadBatch(metal::CommandGraph &graph, metal::MetalBuffer hidden, metal::MetalBuffer finalHidden,
                                metal::MetalBuffer logits, uint32_t lanes, ops::LinearScratch scratch) const {
  addNormalizedHead(graph, weights_.finalNorm, std::move(hidden), std::move(finalHidden), logits, lanes, scratch);
  ops::Gemma4Ops::addLogitSoftcap(graph, std::move(logits), lanes * kVerifyRows, geometry_.vocabularySize,
                                  geometry_.logitSoftcap);
}

std::unique_ptr<QwenTarget> makeQwenTarget(const Gemma4Weights &weights, const QwenTargetGeometry &geometry,
                                           metal::MetalBackend &backend, const ops::ExecutionPlans &operators,
                                           uint32_t prefillChunks) {
  return std::make_unique<Gemma4Target>(weights, geometry, backend, operators, prefillChunks);
}

QwenTargetScratchBytes qwenTargetScratchBytes(const Gemma4Weights &, const QwenTargetGeometry &geometry,
                                              uint32_t prefillChunks, uint64_t) {
  return Gemma4Target::scratchBytes(geometry, prefillChunks);
}

} // namespace splash::model
