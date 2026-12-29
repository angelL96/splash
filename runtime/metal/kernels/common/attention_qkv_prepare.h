#pragma once

#include "metal/abi/KernelABI.h"
#include "metal/kernels/common/rms_inverse.h"

// A threadgroup of HeadDim threads normalizes one head of one row of the
// packed projection: each query head's queries (and, Gated, its output gate
// after them), then the K and V heads. q_norm and k_norm are read in their
// stored type W: bfloat for an MLX target's, float for a GGUF's F32 norms.
// The pairs of dimensions (i, i + PairOffset) then rotate by the row's RoPE
// table row of RotaryPairs pairs, i < RotaryPairs, the others kept as
// normalized: with PairOffset RotaryPairs the half split of the first
// 2 x RotaryPairs dimensions (Qwen3.5's first 64, or with HeadDim / 2 pairs
// the whole head, NeoX's); with a wider offset the first RotaryPairs pairs of
// the head's half split (Gemma 4's proportional RoPE, whose table's
// frequencies span the offset's pairs). With no pairs (NoPE) the head is
// stored as normalized, and no table is read.
// NormedValues stores each V head over its RMS, with no weight; UnitScale
// stores the queries times sqrt(HeadDim), so that the attention's
// 1/sqrt(HeadDim) (splash_attention_scale) leaves their scores scaled by 1
// (Gemma 4's, whose q and k norms take its place).
template <uint QHeads, uint KHeads, uint HeadDim, uint RotaryPairs, bool Gated,
          uint PairOffset = RotaryPairs, bool NormedValues = false, bool UnitScale = false, class W>
inline void full_qkv_storage_phase(
    device const bfloat *qkv, device const W *q_norm,
    device const W *k_norm, device const float *rope_cos,
    device const float *rope_sin, device bfloat *queries,
    device bfloat *chunk_keys, device bfloat *chunk_values,
    FullPrefillParams params, threadgroup float *reductions,
    threadgroup bfloat *normalized, uint task, uint thread_index, uint lane,
    uint simd_group) {
  static_assert(QHeads % KHeads == 0);
  static_assert(RotaryPairs <= PairOffset && PairOffset + RotaryPairs <= HeadDim,
                "the rotated pairs are dimensions of the head");
  static_assert(!UnitScale || HeadDim == 256 || HeadDim == 512, "a query scale for each unit-scaled head dimension");
  // sqrt(HeadDim), the inverse of splash_attention_scale's.
  constexpr float QueryScale = !UnitScale ? 1.0f : HeadDim == 256 ? 16.0f : 22.627416997969522f;
  constexpr uint QStride = Gated ? 2 * HeadDim : HeadDim;
  constexpr uint PackedStride = QHeads * QStride + 2 * KHeads * HeadDim;
  constexpr uint QWidth = QHeads * QStride, KWidth = KHeads * HeadDim;
  uint query_tasks = params.tokens * QHeads;
  bool query = task < query_tasks;
  uint local_task = query ? task : task - query_tasks;
  uint heads = query ? QHeads : KHeads;
  uint row = local_task / heads;
  uint head_index = local_task % heads;
  uint position = row;
  device const bfloat *source =
      query ? qkv + ulong(row) * PackedStride + head_index * QStride
            : qkv + ulong(row) * PackedStride + QWidth + head_index * HeadDim;
  device const W *weight = query ? q_norm : k_norm;
  uint kv_head = head_index / (QHeads / KHeads);
  uint local_head = head_index % (QHeads / KHeads);
  device bfloat *destination =
      queries + ((ulong(kv_head) * params.stride + row) *
                     (QHeads / KHeads) +
                 local_head) *
                    HeadDim;
  if (!query) {
    ulong key_offset =
        (ulong(head_index) * params.stride + position) * HeadDim;
    destination = chunk_keys + key_offset;
  }

  float element = float(source[thread_index]);
  const float inverse = rms_inverse_of_sums<HeadDim / 32>(element * element, HeadDim,
                                                          reductions, thread_index, lane,
                                                          simd_group);
  if constexpr (UnitScale)
    normalized[thread_index] = bfloat(element * inverse * float(weight[thread_index]) * (query ? QueryScale : 1.0f));
  else
    normalized[thread_index] =
        bfloat(element * inverse * float(weight[thread_index]));
  if (!query) {
    ulong value_offset =
        (ulong(head_index) * HeadDim + thread_index) * params.stride +
        position;
    if constexpr (NormedValues) {
      // The key's reduction is read before the value's reuses it.
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const float value = float(source[KWidth + thread_index]);
      chunk_values[value_offset] = bfloat(
          value * rms_inverse_of_sums<HeadDim / 32>(value * value, HeadDim, reductions, thread_index, lane,
                                                    simd_group));
    } else {
      chunk_values[value_offset] = source[KWidth + thread_index];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (thread_index < RotaryPairs) {
    float first = float(normalized[thread_index]);
    float second = float(normalized[thread_index + PairOffset]);
    float cosine = rope_cos[ulong(row) * RotaryPairs + thread_index];
    float sine = rope_sin[ulong(row) * RotaryPairs + thread_index];
    destination[thread_index] = bfloat(first * cosine - second * sine);
    destination[thread_index + PairOffset] = bfloat(second * cosine + first * sine);
  } else if (thread_index >= PairOffset + RotaryPairs ||
             (PairOffset != RotaryPairs && thread_index < PairOffset)) {
    destination[thread_index] = normalized[thread_index];
  }
}
