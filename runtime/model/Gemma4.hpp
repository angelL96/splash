#pragma once

// Gemma 4 (google/gemma-4-12b-it and gemma-4-26B-A4B-it; GGUF architecture
// gemma4): a decoder whose layers all attend, as a layout of the Qwen
// hybrid's with no GDN layers (QwenHybridLayout). What it changes are values
// of the blocks the Qwen targets share, and some it adds:
//  - Two kinds of attention layer, both of 16 query heads with no output
//    gate: five of every six over a sliding window of the 1024 keys that end
//    at a row, with 8 KV heads of 256 rotated whole (theta 1e4); the sixth
//    over every key with 1 KV head of 512, whose values are its keys'
//    projection, rotated by a proportional RoPE that turns 64 of its 256
//    pairs (theta 1e6).
//  - Four norms a layer, around its attention and its FFN, and a learned
//    scalar its output rows multiply by.
//  - A dense GeGLU FFN of 15360.
//  - The head is the token table, its logits capped at 30.
// Its weights load from a GGUF only.
//
// 26B-A4B has the 12B's layers at other sizes (30 of 2816, global layers of 2
// KV heads, a dense FFN of 2112) and in each a MoE block beside the dense FFN
// (Gemma4MoeWeights): 128 GeGLU experts of 704, 8 per row.

#include "QwenHybridLayout.hpp"
#include "QwenTarget.hpp"
#include "QwenTargetFiles.hpp"
#include "ops/Linear.hpp"
#include "ops/MoE.hpp"
#include "ops/Normalization.hpp"

#include <cstdint>
#include <memory>
#include <optional>
#include <string_view>

namespace splash::model {

// Gemma 4's sliding layers, a bit per layer: all but every sixth (5, 11, ...),
// which attend every key.
constexpr uint64_t gemma4SlidingLayers(uint32_t count) {
  uint64_t layers = 0;
  for (uint32_t layer = 0; layer < count; ++layer)
    if (layer % 6 != 5) layers |= uint64_t{1} << layer;
  return layers;
}

struct Gemma4Layout final : QwenHybridLayout {
  // Its config's model type, whose text model's keys its config.json holds
  // in a text_config, and its GGUFs' architecture; no safetensors checkpoint
  // of it loads.
  static constexpr std::string_view modelType = "gemma4";
  // Its config.json is the one the installer derives from its GGUF, the
  // text model's keys at its top level.
  static constexpr bool flatConfig = true;
  static constexpr std::string_view ggufArchitecture = "gemma4";
  static constexpr bool loadsSafetensors = false;

  // Gemma 4 12B's. The fields of the attention are its global layers', the
  // sliding* fields its sliding layers'. A draft's mask rows read the
  // vocabulary's <mask>; <turn|> and <eos> end a turn, and <|tool_response>,
  // which the model writes after its calls, ends its output there.
  constexpr Gemma4Layout()
      : QwenHybridLayout{{.nativeContextTokens = 262'144,
                          .layers = 48,
                          .hiddenSize = 3840,
                          .vocabularySize = 262'144,
                          .packedFullWidth = 9216,
                          .attentionWidth = 8192,
                          .attentionQueryHeads = 16,
                          .attentionKvHeads = 1,
                          .attentionHeadDimension = 512,
                          .attentionGate = false,
                          .rotaryPairs = 64,
                          .rotaryTheta = 1'000'000.0F,
                          .slidingWindow = 1024,
                          .slidingLayers = gemma4SlidingLayers(48),
                          .slidingKvHeads = 8,
                          .slidingHeadDimension = 256,
                          .slidingRotaryPairs = 128,
                          .slidingRotaryTheta = 10'000.0F,
                          .rotaryPairOffset = 256,
                          .valuesFromKeys = true,
                          .tiedEmbeddings = true,
                          .logitSoftcap = 30.0F,
                          // sqrt(3840), as llama.cpp's sqrtf(n_embd).
                          .embeddingScale = 61.96773353931867F,
                          .gemma4Heads = true,
                          .fullAttentionPeriod = 1,
                          .maskToken = 4,
                          .stopTokens = {106, 1, 50},
                          .ffnKind = QwenFfnKind::Dense,
                          .intermediateSize = 15360},
                         "Gemma-4-12B"} {}
  // A family of the architecture.
  constexpr explicit Gemma4Layout(const QwenHybridLayout &family) : QwenHybridLayout(family) {}
  bool operator==(const Gemma4Layout &) const = default;
};

// Gemma 4 26B-A4B, of the 12B's heads but for its global layers' KV heads.
inline constexpr Gemma4Layout kGemma4_26BLayout{QwenHybridLayout{{.nativeContextTokens = 262'144,
                                                                  .layers = 30,
                                                                  .hiddenSize = 2816,
                                                                  .vocabularySize = 262'144,
                                                                  .packedFullWidth = 10240,
                                                                  .attentionWidth = 8192,
                                                                  .attentionQueryHeads = 16,
                                                                  .attentionKvHeads = 2,
                                                                  .attentionHeadDimension = 512,
                                                                  .attentionGate = false,
                                                                  .rotaryPairs = 64,
                                                                  .rotaryTheta = 1'000'000.0F,
                                                                  .slidingWindow = 1024,
                                                                  .slidingLayers = gemma4SlidingLayers(30),
                                                                  .slidingKvHeads = 8,
                                                                  .slidingHeadDimension = 256,
                                                                  .slidingRotaryPairs = 128,
                                                                  .slidingRotaryTheta = 10'000.0F,
                                                                  .rotaryPairOffset = 256,
                                                                  .valuesFromKeys = true,
                                                                  .tiedEmbeddings = true,
                                                                  .logitSoftcap = 30.0F,
                                                                  // sqrt(2816), as llama.cpp's sqrtf(n_embd).
                                                                  .embeddingScale = 53.06599664568664F,
                                                                  .gemma4Heads = true,
                                                                  .fullAttentionPeriod = 1,
                                                                  .maskToken = 4,
                                                                  .stopTokens = {106, 1, 50},
                                                                  .ffnKind = QwenFfnKind::SparseMoe,
                                                                  .intermediateSize = 2112,
                                                                  .experts = 128,
                                                                  .expertsPerToken = 8,
                                                                  .expertIntermediateSize = 704,
                                                                  .moeRouter = ops::MoeRouter::ScaledSoftmax,
                                                                  .sharedExpertSlices = 0,
                                                                  .sharedExpertGate = false},
                                                                 "Gemma-4-26B-A4B"}};

// What a 26B-A4B layer adds beside its dense FFN, from the rows the FFN reads:
// the norm of the dense FFN's output, the router's input norm (its weight
// ffn_gate_inp.scale), the experts' input norm, the block, each expert's
// scalar in it (BlockMoeWeights::expertScale) and the norm of the experts'
// sum. The two norms' outputs add up to what the layer's ffnOutputNorm reads.
struct Gemma4MoeWeights final {
  ops::NormWeights denseOutputNorm;
  ops::NormWeights routerNorm;
  ops::NormWeights expertInputNorm;
  ops::BlockMoeWeights block;
  ops::NormWeights expertOutputNorm;
};

// A layer: its attention of its own heads (QwenTargetDimensions::kvHeadsOf),
// whose input projection holds the queries, keys and values (a global
// layer's values its keys' projection again), each wrapped in a norm of its
// input and one of its output; the GeGLU FFN the same; and the scalar of F32
// the layer's output rows multiply by; and 26B-A4B's MoE block.
struct Gemma4LayerWeights final {
  ops::NormWeights inputNorm;
  QwenAttentionWeights mixer;
  ops::NormWeights attentionOutputNorm;
  ops::NormWeights ffnInputNorm;
  ops::Projection gateProjection;
  ops::Projection upProjection;
  ops::Projection downProjection;
  std::optional<Gemma4MoeWeights> moe;
  ops::NormWeights ffnOutputNorm;
  metal::MetalBuffer outputScale;
};

using Gemma4Weights = QwenTargetWeights<Gemma4Layout, Gemma4LayerWeights>;

[[nodiscard]] Gemma4Weights loadGemma4Weights(metal::MetalBackend &backend, Gemma4Layout layout,
                                              const QwenTargetFiles &files);

// Its layer's MoE block, of 26B-A4B's.
[[nodiscard]] inline const ops::BlockMoeWeights *qwenMoeBlock(const Gemma4LayerWeights &layer) noexcept {
  return layer.moe ? &layer.moe->block : nullptr;
}
// The projections of its FFNs (qwenTargetGeometry).
void includeFamilyProjections(QwenTargetGeometry &geometry, const Gemma4Weights &weights);
// Its target (model/Gemma4Target.hpp), whose prefill commands run up to
// `prefillChunks` chunks, and the step scratch it keeps itself.
[[nodiscard]] std::unique_ptr<QwenTarget> makeQwenTarget(const Gemma4Weights &weights,
                                                         const QwenTargetGeometry &geometry,
                                                         metal::MetalBackend &backend,
                                                         const ops::ExecutionPlans &operators,
                                                         uint32_t prefillChunks);
[[nodiscard]] QwenTargetScratchBytes qwenTargetScratchBytes(const Gemma4Weights &weights,
                                                            const QwenTargetGeometry &geometry,
                                                            uint32_t prefillChunks, uint64_t tableRowBytes);

} // namespace splash::model
