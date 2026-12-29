#include "model/Gemma4.hpp"

#include "model/GgufTarget.hpp"
#include "model/QwenTargetLoader.hpp"

namespace splash::model {

namespace {

// Layer `layer`'s attention, of its own heads: its queries', keys' and values'
// projection, the query and key norms and its output projection.
QwenAttentionWeights readGemma4Attention(WeightFile &file, const BlockTargetFormat &format,
                                         const Gemma4Layout &layout, uint32_t layer) {
  const uint32_t dimension = layout.headDimensionOf(layer);
  const uint32_t width = layout.attentionQueryHeads * dimension, kvRows = layout.kvHeadsOf(layer) * dimension;
  QwenAttentionWeights attention;
  attention.inputProjection =
      format.fused(file, width + 2 * kvRows, layout.hiddenSize, {"attn-q", "attn-k", "attn-v"});
  attention.queryNorm = format.norm(file, dimension, "query-norm");
  attention.keyNorm = format.norm(file, dimension, "key-norm");
  attention.outputProjection = format.projection(file, layout.hiddenSize, width, "attention-output");
  return attention;
}

} // namespace

// A layer image holds its sections in the order Gemma4Gguf (GgufImage.cpp)
// plans them: the input norm, the attention, the norm of its output, the
// FFN's input norm, its gate, up and down, a MoE layer's block
// (Gemma4MoeWeights: its norms and readMoeBlock, the experts' scalars after
// it), the norm of the FFN's output and the output scale. Every layer is an
// attention layer, the a-th attention layer the a-th layer.
Gemma4Weights loadGemma4Weights(metal::MetalBackend &backend, Gemma4Layout layout, const QwenTargetFiles &files) {
  return loadQwenTarget<Gemma4Weights>(
      backend, layout, files, [&](GgufTargetLoader &gguf, const BlockTargetFormat &format, const MoeExperts &experts) {
        Gemma4Weights result;
        result.layout = layout;
        result.layers.reserve(layout.layers);
        for (uint32_t index = 0; index < layout.layers; ++index) {
          WeightFile file = gguf.layer(index);
          Gemma4LayerWeights &layer = result.layers.emplace_back();
          layer.inputNorm = format.norm(file, layout.hiddenSize, "input-norm");
          layer.mixer = readGemma4Attention(file, format, layout, index);
          layer.attentionOutputNorm = format.norm(file, layout.hiddenSize, "attention-output-norm");
          layer.ffnInputNorm = format.norm(file, layout.hiddenSize, "ffn-input-norm");
          layer.gateProjection = format.projection(file, layout.intermediateSize, layout.hiddenSize, "mlp-gate");
          layer.upProjection = format.projection(file, layout.intermediateSize, layout.hiddenSize, "mlp-up");
          layer.downProjection = format.projection(file, layout.hiddenSize, layout.intermediateSize, "mlp-down");
          if (layout.isMoeLayer(index)) {
            Gemma4MoeWeights &moe = layer.moe.emplace();
            moe.denseOutputNorm = format.norm(file, layout.hiddenSize, "dense-output-norm");
            moe.expertInputNorm = format.norm(file, layout.hiddenSize, "expert-input-norm");
            moe.routerNorm = format.norm(file, layout.hiddenSize, "router-norm");
            moe.block = readMoeBlock(file, layout, experts, layout.moeBlock(index));
            moe.block.expertScale = file.section(uint64_t{layout.experts} * kFloat32Bytes, "expert-scale");
            moe.expertOutputNorm = format.norm(file, layout.hiddenSize, "expert-output-norm");
          }
          layer.ffnOutputNorm = format.norm(file, layout.hiddenSize, "ffn-output-norm");
          layer.outputScale = file.section(kFloat32Bytes, "layer-output-scale");
          file.finish();
          result.files.push_back(file.record());
        }
        readQwenTargetHead(result, layout, gguf, format);
        return result;
      });
}

void includeFamilyProjections(QwenTargetGeometry &geometry, const Gemma4Weights &weights) {
  for (const Gemma4LayerWeights &layer : weights.layers)
    includeDenseFfn(geometry, {&layer.gateProjection, &layer.upProjection, &layer.downProjection});
}

} // namespace splash::model
