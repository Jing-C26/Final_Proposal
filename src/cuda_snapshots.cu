#include "cuda_snapshots.cuh"

#include <cmath>
#include <type_traits>
#include <utility>

namespace phasefield::cuda_detail {
namespace {

int snapshot_blocks(std::size_t cells) {
    return static_cast<int>(1 + (cells - 1) / snapshot_threads);
}

template <bool SoA, typename T> struct DenseSnapshotRows {
    static constexpr bool implicit_zeros = false;
    const T *values;
    std::size_t cells;
    int q;

    __device__ int begin(std::size_t) const { return 0; }
    __device__ int end(std::size_t, int) const { return q; }
    __device__ SnapshotSample sample(std::size_t cell, int orientation) const {
        const auto index = SoA ? orientation * cells + cell : cell * q + orientation;
        return {load(values[index]), orientation};
    }
};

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

SnapshotStatistics::SnapshotStatistics(const Config &config)
    : config_(config), blocks_(snapshot_blocks(config.cells())), partials_(blocks_), sum_(1) {
    if (config.snapshot_interval > 0 && config.snapshot_orientations) {
        tags_.emplace(config.cells());
        invalid_.emplace(1);
        host_tags_.resize(config.cells());
    }
}

std::size_t SnapshotStatistics::required_bytes(const Config &config) {
    return sizeof(double) * (snapshot_blocks(config.cells()) + 1ull) +
           (config.snapshot_interval > 0 && config.snapshot_orientations ? config.cells() + sizeof(int) : 0);
}

std::size_t SnapshotStatistics::download_bytes() const {
    return sum_.bytes() + (tags_ ? tags_->bytes() + invalid_->bytes() : 0);
}

SnapshotData SnapshotStatistics::finish(FieldView host_field, bool with_tags) {
    finish_snapshot_sum<<<1, snapshot_threads>>>(partials_.get(), blocks_, sum_.get());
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
    return {phi / static_cast<double>(config_.cells()), host_field, with_tags ? &host_tags_ : nullptr};
}

std::vector<std::int8_t> SnapshotStatistics::take_tags() {
    return std::move(host_tags_);
}

template <typename T>
SnapshotData DeviceSnapshots::collect(const T *field, bool include_tags) {
    const auto cells = config_.cells();
    return config_.cuda_layout == CudaLayout::Soa
        ? statistics_.collect(DenseSnapshotRows<true, T>{field, cells, config_.q}, {}, include_tags)
        : statistics_.collect(DenseSnapshotRows<false, T>{field, cells, config_.q}, {}, include_tags);
}

template SnapshotData DeviceSnapshots::collect<float>(const float *, bool);

template <typename T>
void DeviceSnapshots::emit(int step, const DeviceBuffer<T> &field,
                           std::vector<float> &host, DeviceBuffer<T> &scratch,
                           DeviceFieldDownload &download, const SnapshotCallback &callback,
                           PackedField *initial_snapshot) {
    auto data = collect(field.get(), true);
    if (config_.snapshot_fields) {
        if (step == 0 && std::is_same_v<T, float>) {
            // The original FP32 initialization is still available on the host.
            data.field = host;
        } else if (initial_snapshot && !initial_snapshot->words.empty()) {
            packed_snapshot_ = std::move(*initial_snapshot);
            data.field = packed_snapshot_;
        } else {
            const auto *source = cell_major_field(field, scratch, config_.cuda_layout == CudaLayout::Soa,
                                                  config_.cells(), config_.q);
            data.field = download.copy(source, host, packed_snapshot_, config_.values(),
                                   std::isfinite(data.mean_phi));
        }
    }
    callback(step, data);
}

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
