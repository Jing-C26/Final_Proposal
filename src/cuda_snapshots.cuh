#pragma once

#include "cuda_support.cuh"
#include "phasefield/types.hpp"

#include "storage.cuh"

#include <optional>

namespace phasefield::cuda_detail {

void transpose_field(const float *input, float *output, std::size_t rows, std::size_t columns);
void transpose_field(const __half *input, __half *output, std::size_t rows, std::size_t columns);
void transpose_field(const std::uint16_t *input, std::uint16_t *output, std::size_t rows,
                     std::size_t columns);

// Host <-> device copies of the field. The host is always FP32; 16-bit storage is
// converted on the device through a small FP32 staging buffer, so no full-size
// FP32 copy of the field is ever allocated on the GPU. The same holds for fixed16.
void copy_field_to_device(const float *host, float *device, std::size_t count);
void copy_field_to_device(const float *host, __half *device, std::size_t count);
void copy_field_to_host(const float *device, float *host, std::size_t count);
void copy_field_to_host(const __half *device, float *host, std::size_t count);
void copy_field_to_device(const float *host, std::uint16_t *device, std::size_t count);
void copy_field_to_host(const std::uint16_t *device, float *host, std::size_t count);

class DeviceSnapshots {
  public:
    explicit DeviceSnapshots(const Config &config);
    std::size_t device_bytes() const;

    // T is the storage type (float, __half, or std::uint16_t).
    template <typename T>
    void emit(int step, const DeviceBuffer<T> &field, std::vector<float> &host,
              DeviceBuffer<T> &scratch, const SnapshotCallback &callback);

  private:
    const Config &config_;
    int blocks_;
    DeviceBuffer<double> partials_, sum_;
    std::optional<DeviceBuffer<std::int8_t>> tags_;
    std::optional<DeviceBuffer<int>> invalid_;
    std::vector<std::int8_t> host_tags_;
};

} // namespace phasefield::cuda_detail
