#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace phasefield::cuda_detail {

// Device storage types for the field (selected by cuda_storage):
//   fp32    float
//   fp16    __half: 2 bytes, ~3 significant digits (spacing 4.9e-4 near 1)
//   fixed16 std::uint16_t holding eta * 32768: 2 bytes, range [0, 2), uniform
//           spacing 1/32768 = 3.05e-5. eta is clamped to >= 0 by the model and
//           stays near [0, 1], so the range covers it with headroom; values
//           above the range saturate.
// Values are widened to float on load, so all arithmetic is FP32; only the
// store rounds (round to nearest).
constexpr float fixed16_scale = 32768.0f;
constexpr float fixed16_max = 65535.0f / fixed16_scale;

__host__ __device__ inline float load(float value) { return value; }
__device__ inline float load(__half value) { return __half2float(value); }
__host__ __device__ inline float load(std::uint16_t value) {
    return static_cast<float>(value) * (1.0f / fixed16_scale);
}

template <typename T> __device__ inline T from_float(float value);
template <> __device__ inline float from_float<float>(float value) { return value; }
template <> __device__ inline __half from_float<__half>(float value) {
    return __float2half_rn(value);
}
template <> __device__ inline std::uint16_t from_float<std::uint16_t>(float value) {
    // fminf/fmaxf map NaN to the other operand, so NaN stores as 0.
    const float clamped = fminf(fmaxf(value, 0.0f), fixed16_max);
    return static_cast<std::uint16_t>(__float2uint_rn(clamped * fixed16_scale));
}

} // namespace phasefield::cuda_detail
