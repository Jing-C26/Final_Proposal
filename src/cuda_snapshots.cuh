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

void copy_field_to_device(const float *host, float *device, std::size_t count,
                          PackedField *initial_snapshot);
void copy_field_to_device(const float *host, __half *device, std::size_t count,
                          PackedField *initial_snapshot);
void copy_field_to_device(const float *host, std::uint16_t *device, std::size_t count,
                          PackedField *initial_snapshot);
void download_field(const float *device, float *host, std::size_t count);
void download_field(const __half *device, PackedField &host, std::size_t count);
void download_field(const std::uint16_t *device, PackedField &host, std::size_t count);

class DeviceSnapshots {
  public:
    explicit DeviceSnapshots(const Config &config);
    std::size_t device_bytes() const;
    std::size_t field_download_bytes() const { return field_download_bytes_; }

    template <typename T>
    void emit(int step, const DeviceBuffer<T> &field, std::vector<float> &host,
              DeviceBuffer<T> &scratch, const SnapshotCallback &callback,
              PackedField *initial_snapshot = nullptr);

    // Final FP32 run data with a 16-bit file: download packed output plus just
    // the original FP32 midplane, and reduce mean phi from the original field.
    void finish_packed(const DeviceBuffer<float> &field, DeviceBuffer<float> &scratch,
                       bool include_tags, RunResult &result);
    void emit_final(const SnapshotCallback &callback, const RunResult &result) const;

  private:
    template <typename T>
    double summarize(const T *field, bool include_tags);
    const std::vector<std::int8_t> *host_tags() const;
    void download_packed(const float *source, PackedField &host, double mean);

    const Config &config_;
    const FieldEncoding output_encoding_;
    int blocks_;
    DeviceBuffer<double> partials_, sum_;
    std::optional<DeviceBuffer<std::int8_t>> tags_;
    std::optional<DeviceBuffer<int>> invalid_;
    std::optional<DeviceBuffer<std::uint16_t>> packing_;
    std::vector<std::int8_t> host_tags_;
    PackedField packed_snapshot_;
    std::size_t field_download_bytes_ = 0;
};

} // namespace phasefield::cuda_detail
