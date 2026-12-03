#pragma once

#include "cuda_support.cuh"
#include "phasefield/types.hpp"

#include <optional>

namespace phasefield::cuda_detail {

void transpose_field(const float *input, float *output, std::size_t rows, std::size_t columns);

class DeviceSnapshots {
  public:
    explicit DeviceSnapshots(const Config &config);
    std::size_t device_bytes() const;

    void emit(int step, const DeviceBuffer<float> &field, std::vector<float> &host,
              DeviceBuffer<float> &scratch, const SnapshotCallback &callback);

  private:
    const Config &config_;
    int blocks_;
    DeviceBuffer<double> partials_, sum_;
    std::optional<DeviceBuffer<std::int8_t>> tags_;
    std::optional<DeviceBuffer<int>> invalid_;
    std::vector<std::int8_t> host_tags_;
};

} // namespace phasefield::cuda_detail
