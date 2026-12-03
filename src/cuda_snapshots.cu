#include "cuda_snapshots.cuh"

#include <cub/block/block_reduce.cuh>

namespace phasefield::cuda_detail {
namespace {
constexpr int threads = 256;
using SnapshotReduction = cub::BlockReduce<double, threads>;

template <bool WriteOrientations>
__global__ void snapshot_partials(const float *eta, std::size_t cells, int q,
                                  float min_eta, std::int8_t *orientations,
                                  int *invalid, double *partials) {
    const std::size_t cell = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    double sum = 0.0;
    if (cell < cells) {
        const float *values = eta + cell * q;
        [[maybe_unused]] float largest = values[0];
        [[maybe_unused]] int winner = 0;
        [[maybe_unused]] bool valid = true;
        for (int orientation = 0; orientation < q; ++orientation) {
            const float value = values[orientation];
            const double amplitude = value;
            sum += amplitude * amplitude;
            if constexpr (WriteOrientations) {
                valid &= isfinite(value);
                if (value > largest) {
                    largest = value;
                    winner = orientation;
                }
            }
        }
        if constexpr (WriteOrientations) {
            if (!valid)
                atomicExch(invalid, 1);
            orientations[cell] = largest >= min_eta ? static_cast<std::int8_t>(winner) : -1;
        }
    }
    __shared__ SnapshotReduction::TempStorage scratch;
    const double total = SnapshotReduction(scratch).Sum(sum);
    if (threadIdx.x == 0)
        partials[blockIdx.x] = total;
}

__global__ void finish_snapshot_sum(const double *partials, int blocks, double *sum) {
    double local = 0.0;
    for (int block = threadIdx.x; block < blocks; block += blockDim.x)
        local += partials[block];
    __shared__ SnapshotReduction::TempStorage scratch;
    const double total = SnapshotReduction(scratch).Sum(local);
    if (threadIdx.x == 0)
        *sum = total;
}

} // namespace

DeviceSnapshots::DeviceSnapshots(const Config &config)
    : config_(config), blocks_(static_cast<int>((config.cells() + threads - 1) / threads)),
      partials_(blocks_), sum_(1) {
    if (config.snapshot_orientations) {
        tags_.emplace(config.cells());
        invalid_.emplace(1);
        host_tags_.resize(config.cells());
    }
}

void DeviceSnapshots::emit(int step, const DeviceBuffer<float> &field,
                           std::vector<float> &host, const SnapshotCallback &callback) {
    if (tags_) {
        check(cudaMemset(invalid_->get(), 0, sizeof(int)), "clear invalid snapshot flag");
        snapshot_partials<true><<<blocks_, threads>>>(field.get(), config_.cells(),
            config_.q, config_.orientation_min_eta, tags_->get(), invalid_->get(), partials_.get());
    } else {
        snapshot_partials<false><<<blocks_, threads>>>(field.get(), config_.cells(),
            config_.q, 0.0f, nullptr, nullptr, partials_.get());
    }
    check(cudaGetLastError(), "snapshot statistics kernel launch");
    finish_snapshot_sum<<<1, threads>>>(partials_.get(), blocks_, sum_.get());
    check(cudaGetLastError(), "finish snapshot sum kernel launch");
    double phi = 0.0;
    check(cudaMemcpy(&phi, sum_.get(), sizeof(phi), cudaMemcpyDeviceToHost),
          "copy snapshot mean phi sum");
    if (tags_) {
        int invalid = 0;
        check(cudaMemcpy(&invalid, invalid_->get(), sizeof(invalid), cudaMemcpyDeviceToHost),
              "read invalid snapshot flag");
        if (invalid)
            throw std::runtime_error("non-finite eta in orientation snapshot");
        check(cudaMemcpy(host_tags_.data(), tags_->get(), tags_->bytes(), cudaMemcpyDeviceToHost),
              "copy snapshot orientations");
    }
    if (config_.snapshot_fields && step != 0)
        check(cudaMemcpy(host.data(), field.get(), field.bytes(), cudaMemcpyDeviceToHost),
              "copy full snapshot field");
    callback(step, {phi / static_cast<double>(config_.cells()),
                    config_.snapshot_fields ? &host : nullptr,
                    tags_ ? &host_tags_ : nullptr});
}

} // namespace phasefield::cuda_detail
