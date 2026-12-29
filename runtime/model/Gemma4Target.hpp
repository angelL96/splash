#pragma once

// Gemma 4's target (model/Gemma4.hpp): its layers over the blocks every Qwen
// target shares (model/QwenTarget.hpp). Layer l reads its input rows from
// buffers.hidden[l & 1] and writes its output into the other buffer. Every
// layer attends, of its own heads (QwenTargetDimensions::kvHeadsOf): a
// sliding layer's 8 KV heads over its window, a global layer's one over the
// whole history. Each block, the attention and the GeGLU FFN, reads the RMS
// norm of the residual rows and adds the RMS norm of its output to them
// (ops::Normalization::addRmsAdd); the second sum is times the layer's output
// scale. The rows enter the first layer as their token table rows times the
// square root of the hidden size (QwenTargetDimensions::embeddingScale), and
// the head caps the logits of the final norm (ops::Gemma4Ops).
//
// The runtime's RoPE tables are the global layers' (theta 1e6, 64 of 256
// pairs turning: QwenTargetDimensions::rotaryPairOffset); the target makes
// the sliding layers' (theta 1e4, every one of their 128 pairs) on the CPU,
// of the positions of a step's rows, in step scratch of its own beside the
// gate rows of its verify's FFN, which the runtime binds none of.

#include "model/QwenTarget.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace splash::model {

struct Gemma4Layout;
struct Gemma4LayerWeights;

class Gemma4Target final : public QwenTarget {
public:
  Gemma4Target(const QwenTargetWeights<Gemma4Layout, Gemma4LayerWeights> &weights, const QwenTargetGeometry &geometry,
               metal::MetalBackend &backend, const ops::ExecutionPlans &operators, uint32_t prefillChunks);

  // The step scratch of a target of `geometry` whose prefill commands run up
  // to `prefillChunks` chunks.
  [[nodiscard]] static QwenTargetScratchBytes scratchBytes(const QwenTargetGeometry &geometry,
                                                           uint32_t prefillChunks);
  [[nodiscard]] QwenTargetScratchBytes allocatedScratchBytes() const noexcept override;

  [[nodiscard]] std::vector<metal::MetalBuffer> addPrefill(metal::CommandGraph &graph,
                                                           std::span<const QwenTargetPrefillChunk> chunks,
                                                           const kv::PageStorage &kv, SpilledKvReads &spilled,
                                                           QwenPrefillLayers layers, ops::AneFfn *aneFfn) override;
  // Writes the sliding layers' RoPE tables of the lane's verify rows.
  void prepareVerifyLane(uint32_t lane, uint64_t position, const QwenTargetRequest &request) override;
  void addVerify(metal::CommandGraph &graph, QwenTargetVerifyBuffers buffers, const kv::PageStorage &kv,
                 SpilledKvReads &spilled, std::span<const kv::ChunkedPrefillParams> chunks,
                 uint32_t lanes) const override;
  void addHeadBatch(metal::CommandGraph &graph, metal::MetalBuffer hidden, metal::MetalBuffer finalHidden,
                    metal::MetalBuffer logits, uint32_t lanes, ops::LinearScratch scratch) const override;

private:
  // The shared prefill's layer loop runs the family's (QwenTarget::addPrefillLayers).
  friend class QwenTarget;

  void addPrefillBegin(PrefillStep &) const {}
  [[nodiscard]] bool attends(uint32_t) const { return true; }
  void addPrefillLayer(PrefillStep &step, uint32_t index) const;
  [[nodiscard]] const ops::BlockMoeWeights *moe(uint32_t index) const;
  void addPrefillExperts(PrefillStep &step, uint32_t index) const;
  [[nodiscard]] metal::MetalBuffer addPrefillEnd(PrefillStep &step) const;

  // The sliding layers' cosine and sine of `rows` rows of the positions from
  // `position` on, into `cosine` and `sine` from row `row`.
  void writeSlidingRope(const QwenTargetRequest &request, uint64_t position, uint32_t rows,
                        const metal::MetalBuffer &cosine, const metal::MetalBuffer &sine, uint32_t row) const;
  // Prefill chunk `chunk`'s tables and the verify's tables and gate rows.
  [[nodiscard]] metal::MetalBuffer prefillRope(uint32_t chunk, bool sine) const;
  [[nodiscard]] metal::MetalBuffer verifyRope(bool sine) const;
  [[nodiscard]] metal::MetalBuffer verifyGate() const;

  const QwenTargetWeights<Gemma4Layout, Gemma4LayerWeights> &weights_;
  uint32_t prefillChunks_;
  // The sliding layers' inverse frequencies, theta^(-i / pairs).
  std::vector<double> slidingFrequencies_;
  metal::MetalBuffer prefill_;
  metal::MetalBuffer decode_;
};

} // namespace splash::model
