#include "cuda_snapshots.cuh"

#include <cub/block/block_reduce.cuh>

namespace phasefield::cuda_detail {
namespace {
constexpr int threads = 256;
using SnapshotReduction = cub::BlockReduce<double, threads>;
constexpr unsigned int tile = 32, tile_rows = 8;

__global__ void transpose(const float *input, float *output, std::size_t rows,
                          std::size_t columns, std::size_t column_tiles, std::size_t tiles) {
    __shared__ float values[tile][tile + 1];
    for (std::size_t block = blockIdx.x; block < tiles; block += gridDim.x) {
        const auto row = block / column_tiles * tile;
        const auto column = block % column_tiles * tile;
        for (unsigned int dy = threadIdx.y; dy < tile; dy += tile_rows)
            if (row + dy < rows && column + threadIdx.x < columns)
                values[dy][threadIdx.x] = input[(row + dy) * columns + column + threadIdx.x];
        __syncthreads();
        for (unsigned int dy = threadIdx.y; dy < tile; dy += tile_rows)
            if (column + dy < columns && row + threadIdx.x < rows)
                output[(column + dy) * rows + row + threadIdx.x] = values[threadIdx.x][dy];
        __syncthreads();
    }
}

template <bool WriteOrientations, bool SoA>
__global__ void snapshot_partials(const float *eta, std::size_t cells, int q,
                                  float min_eta, std::int8_t *orientations,
                                  int *invalid, double *partials) {
    const std::size_t cell = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    double sum = 0.0;
    if (cell < cells) {
        [[maybe_unused]] float largest = eta[SoA ? cell : cell * q];
        [[maybe_unused]] int winner = 0;
        [[maybe_unused]] bool valid = true;
        for (int orientation = 0; orientation < q; ++orientation) {
            const float value = eta[SoA ? orientation * cells + cell : cell * q + orientation];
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

void transpose_field(const float *input, float *output, std::size_t rows, std::size_t columns) {
    const auto column_tiles = (columns + tile - 1) / tile;
    const auto tiles = ((rows + tile - 1) / tile) * column_tiles;
    const auto blocks = static_cast<unsigned int>(tiles < 65535 ? tiles : 65535);
    transpose<<<blocks, dim3(tile, tile_rows)>>>(input, output, rows, columns, column_tiles, tiles);
    check(cudaGetLastError(), "transpose phase field");
}

DeviceSnapshots::DeviceSnapshots(const Config &config)
    : config_(config), blocks_(static_cast<int>((config.cells() + threads - 1) / threads)),
      partials_(blocks_), sum_(1) {
    if (config.snapshot_orientations) {
        tags_.emplace(config.cells());
        invalid_.emplace(1);
        host_tags_.resize(config.cells());
    }
}

std::size_t DeviceSnapshots::device_bytes() const {
    return partials_.bytes() + sum_.bytes() +
           (tags_ ? tags_->bytes() + invalid_->bytes() : 0);
}

void DeviceSnapshots::emit(int step, const DeviceBuffer<float> &field,
                           std::vector<float> &host, DeviceBuffer<float> &scratch,
                           const SnapshotCallback &callback) {
    const bool soa = config_.cuda_layout == "soa";
    if (tags_) {
        check(cudaMemset(invalid_->get(), 0, sizeof(int)), "clear invalid snapshot flag");
        if (soa)
            snapshot_partials<true, true><<<blocks_, threads>>>(field.get(), config_.cells(),
                config_.q, config_.orientation_min_eta, tags_->get(), invalid_->get(), partials_.get());
        else
            snapshot_partials<true, false><<<blocks_, threads>>>(field.get(), config_.cells(),
                config_.q, config_.orientation_min_eta, tags_->get(), invalid_->get(), partials_.get());
    } else if (soa) {
        snapshot_partials<false, true><<<blocks_, threads>>>(field.get(), config_.cells(),
            config_.q, 0.0f, nullptr, nullptr, partials_.get());
    } else {
        snapshot_partials<false, false><<<blocks_, threads>>>(field.get(), config_.cells(),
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
    if (config_.snapshot_fields && step != 0) {
        if (soa)
            transpose_field(field.get(), scratch.get(), config_.q, config_.cells());
        check(cudaMemcpy(host.data(), soa ? scratch.get() : field.get(), field.bytes(), cudaMemcpyDeviceToHost),
              "copy full snapshot field");
    }
    callback(step, {phi / static_cast<double>(config_.cells()),
                    config_.snapshot_fields ? &host : nullptr,
                    tags_ ? &host_tags_ : nullptr});
}

} // namespace phasefield::cuda_detail
