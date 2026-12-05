#include "cuda_snapshots.cuh"

#include <cmath>
#include <type_traits>
#include <utility>

#include <cub/block/block_reduce.cuh>

namespace phasefield::cuda_detail {
namespace {
constexpr int threads = 256;
using SnapshotReduction = cub::BlockReduce<double, threads>;
template <bool WriteOrientations, bool SoA, typename T>
__global__ void snapshot_partials(const T *eta, std::size_t cells, int q,
                                  float min_eta, std::int8_t *orientations,
                                  int *invalid, double *partials) {
    const std::size_t cell = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    double sum = 0.0;
    if (cell < cells) {
        [[maybe_unused]] float largest = load(eta[SoA ? cell : cell * q]);
        [[maybe_unused]] int winner = 0;
        [[maybe_unused]] bool valid = true;
        for (int orientation = 0; orientation < q; ++orientation) {
            const float value = load(eta[SoA ? orientation * cells + cell : cell * q + orientation]);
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
    if (config.snapshot_interval > 0 && config.snapshot_orientations) {
        tags_.emplace(config.cells());
        invalid_.emplace(1);
        host_tags_.resize(config.cells());
    }
}

std::size_t DeviceSnapshots::device_bytes() const {
    return partials_.bytes() + sum_.bytes() +
           (tags_ ? tags_->bytes() + invalid_->bytes() : 0);
}

template <typename T>
double DeviceSnapshots::summarize(const T *field, bool include_tags) {
    const bool with_tags = include_tags && tags_.has_value();
    const bool soa = config_.cuda_layout == "soa";
    if (with_tags) {
        check(cudaMemset(invalid_->get(), 0, sizeof(int)), "clear invalid snapshot flag");
        if (soa)
            snapshot_partials<true, true><<<blocks_, threads>>>(field, config_.cells(),
                config_.q, config_.orientation_min_eta, tags_->get(), invalid_->get(), partials_.get());
        else
            snapshot_partials<true, false><<<blocks_, threads>>>(field, config_.cells(),
                config_.q, config_.orientation_min_eta, tags_->get(), invalid_->get(), partials_.get());
    } else if (soa) {
        snapshot_partials<false, true><<<blocks_, threads>>>(field, config_.cells(),
            config_.q, 0.0f, nullptr, nullptr, partials_.get());
    } else {
        snapshot_partials<false, false><<<blocks_, threads>>>(field, config_.cells(),
            config_.q, 0.0f, nullptr, nullptr, partials_.get());
    }
    check(cudaGetLastError(), "snapshot statistics kernel launch");
    finish_snapshot_sum<<<1, threads>>>(partials_.get(), blocks_, sum_.get());
    check(cudaGetLastError(), "finish snapshot sum kernel launch");
    double phi = 0.0;
    check(cudaMemcpy(&phi, sum_.get(), sizeof(phi), cudaMemcpyDeviceToHost),
          "copy snapshot mean phi sum");
    if (with_tags) {
        int invalid = 0;
        check(cudaMemcpy(&invalid, invalid_->get(), sizeof(invalid), cudaMemcpyDeviceToHost),
              "read invalid snapshot flag");
        if (invalid)
            throw std::runtime_error("non-finite eta in orientation snapshot");
        check(cudaMemcpy(host_tags_.data(), tags_->get(), tags_->bytes(), cudaMemcpyDeviceToHost),
              "copy snapshot orientations");
    }
    return phi / static_cast<double>(config_.cells());
}

const std::vector<std::int8_t> *DeviceSnapshots::host_tags() const {
    return tags_ ? &host_tags_ : nullptr;
}

std::vector<std::int8_t> DeviceSnapshots::take_tags() {
    return std::move(host_tags_);
}

template <typename T>
void DeviceSnapshots::emit(int step, const DeviceBuffer<T> &field,
                           std::vector<float> &host, DeviceBuffer<T> &scratch,
                           DeviceFieldDownload &download, const SnapshotCallback &callback,
                           PackedField *initial_snapshot) {
    const auto mean = summarize(field.get(), true);
    FieldView output;
    if (config_.snapshot_fields) {
        if (step == 0 && std::is_same_v<T, float>) {
            // The original FP32 initialization is still available on the host.
            output = host;
        } else if (initial_snapshot && !initial_snapshot->words.empty()) {
            packed_snapshot_ = std::move(*initial_snapshot);
            output = packed_snapshot_;
        } else {
            const auto *source = cell_major_field(field, scratch, config_.cuda_layout == "soa",
                                                  config_.cells(), config_.q);
            output = download.copy(source, host, packed_snapshot_, config_.values(),
                                   std::isfinite(mean));
        }
    }
    callback(step, {mean, output, host_tags()});
}

template double DeviceSnapshots::summarize<float>(const float *, bool);

template void DeviceSnapshots::emit<float>(int, const DeviceBuffer<float> &, std::vector<float> &,
                                          DeviceBuffer<float> &, DeviceFieldDownload &,
                                          const SnapshotCallback &, PackedField *);
template void DeviceSnapshots::emit<__half>(int, const DeviceBuffer<__half> &, std::vector<float> &,
                                           DeviceBuffer<__half> &, DeviceFieldDownload &,
                                          const SnapshotCallback &, PackedField *);
template void DeviceSnapshots::emit<std::uint16_t>(int, const DeviceBuffer<std::uint16_t> &,
                                                  std::vector<float> &, DeviceBuffer<std::uint16_t> &,
                                                  DeviceFieldDownload &,
                                                  const SnapshotCallback &, PackedField *);

} // namespace phasefield::cuda_detail
