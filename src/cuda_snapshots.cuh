#pragma once

#include "cuda_field_transfer.cuh"
#include "phasefield/types.hpp"

#include <optional>

namespace phasefield::cuda_detail {

class DeviceSnapshots {
  public:
    explicit DeviceSnapshots(const Config &config);
    std::size_t device_bytes() const;

    template <typename T>
    void emit(int step, const DeviceBuffer<T> &field, std::vector<float> &host,
              DeviceBuffer<T> &scratch, DeviceFieldDownload &download,
              const SnapshotCallback &callback,
              PackedField *initial_snapshot = nullptr);

    template <typename T>
    double summarize(const T *field, bool include_tags);
    std::vector<std::int8_t> take_tags();

  private:
    const std::vector<std::int8_t> *host_tags() const;

    const Config &config_;
    int blocks_;
    DeviceBuffer<double> partials_, sum_;
    std::optional<DeviceBuffer<std::int8_t>> tags_;
    std::optional<DeviceBuffer<int>> invalid_;
    std::vector<std::int8_t> host_tags_;
    PackedField packed_snapshot_;
};

} // namespace phasefield::cuda_detail
