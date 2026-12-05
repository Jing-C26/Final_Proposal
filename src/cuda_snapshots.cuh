#pragma once

#include "cuda_support.cuh"
#include "phasefield/types.hpp"

#include <cub/block/block_reduce.cuh>
#include <math_constants.h>

#include <optional>

namespace phasefield::cuda_detail {

inline constexpr int snapshot_threads = 256;
using SnapshotReduction = cub::BlockReduce<double, snapshot_threads>;

struct SnapshotSample {
    float amplitude;
    int orientation;
};

template <bool WriteOrientations, typename Field>
__global__ void snapshot_partials(Field field, std::size_t cells, float min_eta,
                                  std::int8_t *tags, int *invalid, double *partials) {
    const std::size_t cell = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    double sum = 0.0;
    if (cell < cells) {
        // Unstored sparse entries are zero. Dense rows contain all channels and can start below zero.
        [[maybe_unused]] float largest = Field::implicit_zeros ? 0.0f : -CUDART_INF_F;
        [[maybe_unused]] int winner = 0;
        [[maybe_unused]] bool finite = true;
        const auto first = field.begin(cell);
        const auto last = field.end(cell, first);
        for (auto position = first; position < last; ++position) {
            const auto sample = field.sample(cell, position);
            const double amplitude = sample.amplitude;
            sum += amplitude * amplitude;
            if constexpr (WriteOrientations) {
                finite &= isfinite(sample.amplitude);
                if (sample.amplitude > largest) {
                    largest = sample.amplitude;
                    winner = sample.orientation;
                }
            }
        }
        if constexpr (WriteOrientations) {
            if (!finite)
                atomicExch(invalid, 1);
            tags[cell] = largest >= min_eta ? static_cast<std::int8_t>(winner) : -1;
        }
    }
    __shared__ SnapshotReduction::TempStorage scratch;
    const double total = SnapshotReduction(scratch).Sum(sum);
    if (threadIdx.x == 0)
        partials[blockIdx.x] = total;
}

class SnapshotStatistics {
  public:
    explicit SnapshotStatistics(const Config &config);
    static std::size_t required_bytes(const Config &config);
    std::size_t download_bytes() const;

    template <typename Field>
    SnapshotData collect(Field field, const std::vector<float> *host_field) {
        if (tags_) {
            check(cudaMemset(invalid_->get(), 0, sizeof(int)), "clear invalid snapshot flag");
            snapshot_partials<true><<<blocks_, snapshot_threads>>>(field, config_.cells(),
                config_.orientation_min_eta, tags_->get(), invalid_->get(), partials_.get());
        } else {
            snapshot_partials<false><<<blocks_, snapshot_threads>>>(field, config_.cells(),
                0.0f, nullptr, nullptr, partials_.get());
        }
        check(cudaGetLastError(), "snapshot statistics kernel launch");
        return finish(host_field);
    }

  private:
    SnapshotData finish(const std::vector<float> *host_field);

    const Config &config_;
    int blocks_;
    DeviceBuffer<double> partials_, sum_;
    std::optional<DeviceBuffer<std::int8_t>> tags_;
    std::optional<DeviceBuffer<int>> invalid_;
    std::vector<std::int8_t> host_tags_;
};

class DeviceSnapshots {
  public:
    explicit DeviceSnapshots(const Config &config) : config_(config), statistics_(config) {}
    std::size_t device_bytes() const { return SnapshotStatistics::required_bytes(config_); }

    void emit(int step, const DeviceBuffer<float> &field, std::vector<float> &host,
              DeviceBuffer<float> &scratch, const SnapshotCallback &callback);

  private:
    const Config &config_;
    SnapshotStatistics statistics_;
};

} // namespace phasefield::cuda_detail
