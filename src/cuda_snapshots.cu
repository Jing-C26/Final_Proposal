#include "cuda_snapshots.cuh"

namespace phasefield::cuda_detail {
namespace {

int snapshot_blocks(std::size_t cells) {
    return static_cast<int>(1 + (cells - 1) / snapshot_threads);
}

template <bool SoA> struct DenseSnapshotRows {
    static constexpr bool implicit_zeros = false;
    const float *values;
    std::size_t cells;
    int q;

    __device__ int begin(std::size_t) const { return 0; }
    __device__ int end(std::size_t, int) const { return q; }
    __device__ SnapshotSample sample(std::size_t cell, int orientation) const {
        const auto index = SoA ? orientation * cells + cell : cell * q + orientation;
        return {values[index], orientation};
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
    if (config.snapshot_orientations) {
        tags_.emplace(config.cells());
        invalid_.emplace(1);
        host_tags_.resize(config.cells());
    }
}

std::size_t SnapshotStatistics::required_bytes(const Config &config) {
    return sizeof(double) * (snapshot_blocks(config.cells()) + 1ull) +
           (config.snapshot_orientations ? config.cells() + sizeof(int) : 0);
}

std::size_t SnapshotStatistics::download_bytes() const {
    return sum_.bytes() + (tags_ ? tags_->bytes() + invalid_->bytes() : 0);
}

SnapshotData SnapshotStatistics::finish(const std::vector<float> *host_field) {
    finish_snapshot_sum<<<1, snapshot_threads>>>(partials_.get(), blocks_, sum_.get());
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
    return {phi / static_cast<double>(config_.cells()), host_field, tags_ ? &host_tags_ : nullptr};
}

void DeviceSnapshots::emit(int step, const DeviceBuffer<float> &field,
                           std::vector<float> &host, DeviceBuffer<float> &scratch,
                           const SnapshotCallback &callback) {
    const bool soa = config_.cuda_layout == CudaLayout::Soa;
    const auto *host_field = config_.snapshot_fields ? &host : nullptr;
    const auto data = soa ?
        statistics_.collect(DenseSnapshotRows<true>{field.get(), config_.cells(), config_.q}, host_field) :
        statistics_.collect(DenseSnapshotRows<false>{field.get(), config_.cells(), config_.q}, host_field);
    if (host_field && step != 0) {
        if (soa)
            transpose_field(field.get(), scratch.get(), config_.q, config_.cells());
        check(cudaMemcpy(host.data(), soa ? scratch.get() : field.get(), field.bytes(), cudaMemcpyDeviceToHost),
              "copy full snapshot field");
    }
    callback(step, data);
}

} // namespace phasefield::cuda_detail
