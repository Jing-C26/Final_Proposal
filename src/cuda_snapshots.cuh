#pragma once

#include "cuda_support.cuh"
#include "phasefield/types.hpp"

#include <optional>

namespace phasefield::cuda_detail {

class DeviceSnapshots {
  public:
    explicit DeviceSnapshots(const Config &config);

    void emit(int step, const DeviceBuffer<float> &field, std::vector<float> &host,
              const SnapshotCallback &callback);

  private:
    const Config &config_;
    int blocks_;
    DeviceBuffer<double> partials_, sum_;
    std::optional<DeviceBuffer<std::int8_t>> tags_;
    std::optional<DeviceBuffer<int>> invalid_;
    std::vector<std::int8_t> host_tags_;
};

} // namespace phasefield::cuda_detail
