#pragma once

// Parameter layouts shared by host dispatch code and Gemma 4's own kernels
// (kernels/shared/gemma4.metal).
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

struct LogitSoftcapParams {
  uint32_t count;
  float cap;
};

static_assert(sizeof(LogitSoftcapParams) == 8, "Logit softcap parameters are 8 bytes on both sides");
