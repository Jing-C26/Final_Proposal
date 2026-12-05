#include "cuda_snapshots.cuh"

#include <type_traits>

#include <cub/block/block_reduce.cuh>

namespace phasefield::cuda_detail {
namespace {
constexpr int threads = 256;
using SnapshotReduction = cub::BlockReduce<double, threads>;
constexpr unsigned int tile = 32, tile_rows = 8;

template <typename T>
__global__ void transpose(const T *input, T *output, std::size_t rows,
                          std::size_t columns, std::size_t column_tiles, std::size_t tiles) {
    __shared__ T values[tile][tile + 1];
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

// Staging size for 16-bit conversions: 16 Mi values (64 MiB of FP32).
constexpr std::size_t staging_values = std::size_t{1} << 24;

template <typename T>
__global__ void float_to_storage(const float *input, T *output, std::size_t count) {
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += static_cast<std::size_t>(gridDim.x) * blockDim.x)
        output[i] = from_float<T>(input[i]);
}

template <typename T>
__global__ void storage_to_float(const T *input, float *output, std::size_t count) {
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += static_cast<std::size_t>(gridDim.x) * blockDim.x)
        output[i] = load(input[i]);
}

unsigned int conversion_blocks(std::size_t count) {
    const auto blocks = (count + threads - 1) / threads;
    return static_cast<unsigned int>(blocks < 65535 ? blocks : 65535);
}

template <typename T>
void transpose_any(const T *input, T *output, std::size_t rows, std::size_t columns) {
    const auto column_tiles = (columns + tile - 1) / tile;
    const auto tiles = ((rows + tile - 1) / tile) * column_tiles;
    const auto blocks = static_cast<unsigned int>(tiles < 65535 ? tiles : 65535);
    transpose<<<blocks, dim3(tile, tile_rows)>>>(input, output, rows, columns, column_tiles, tiles);
    check(cudaGetLastError(), "transpose phase field");
}

template <typename T>
void copy_converted_to_device(const float *host, T *device, std::size_t count) {
    DeviceBuffer<float> staging(count < staging_values ? count : staging_values);
    for (std::size_t offset = 0; offset < count; offset += staging_values) {
        const std::size_t chunk = count - offset < staging_values ? count - offset : staging_values;
        check(cudaMemcpy(staging.get(), host + offset, chunk * sizeof(float),
                         cudaMemcpyHostToDevice),
              "cudaMemcpy host to device");
        float_to_storage<<<conversion_blocks(chunk), threads>>>(staging.get(), device + offset, chunk);
        check(cudaGetLastError(), "convert field to storage type");
    }
    check(cudaDeviceSynchronize(), "convert field to storage type");
}

template <typename T>
void copy_converted_to_host(const T *device, float *host, std::size_t count) {
    DeviceBuffer<float> staging(count < staging_values ? count : staging_values);
    for (std::size_t offset = 0; offset < count; offset += staging_values) {
        const std::size_t chunk = count - offset < staging_values ? count - offset : staging_values;
        storage_to_float<<<conversion_blocks(chunk), threads>>>(device + offset, staging.get(), chunk);
        check(cudaGetLastError(), "convert field to FP32");
        check(cudaMemcpy(host + offset, staging.get(), chunk * sizeof(float),
                         cudaMemcpyDeviceToHost),
              "cudaMemcpy device to host");
    }
}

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

void transpose_field(const float *input, float *output, std::size_t rows, std::size_t columns) {
    transpose_any(input, output, rows, columns);
}

void transpose_field(const __half *input, __half *output, std::size_t rows, std::size_t columns) {
    transpose_any(input, output, rows, columns);
}

void transpose_field(const std::uint16_t *input, std::uint16_t *output, std::size_t rows,
                     std::size_t columns) {
    transpose_any(input, output, rows, columns);
}

void copy_field_to_device(const float *host, float *device, std::size_t count) {
    check(cudaMemcpy(device, host, count * sizeof(float), cudaMemcpyHostToDevice),
          "cudaMemcpy host to device");
}

void copy_field_to_device(const float *host, __half *device, std::size_t count) {
    copy_converted_to_device(host, device, count);
}

void copy_field_to_device(const float *host, std::uint16_t *device, std::size_t count) {
    copy_converted_to_device(host, device, count);
}

void copy_field_to_host(const float *device, float *host, std::size_t count) {
    check(cudaMemcpy(host, device, count * sizeof(float), cudaMemcpyDeviceToHost),
          "cudaMemcpy device to host");
}

void copy_field_to_host(const __half *device, float *host, std::size_t count) {
    copy_converted_to_host(device, host, count);
}

void copy_field_to_host(const std::uint16_t *device, float *host, std::size_t count) {
    copy_converted_to_host(device, host, count);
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

template <typename T>
void DeviceSnapshots::emit(int step, const DeviceBuffer<T> &field,
                           std::vector<float> &host, DeviceBuffer<T> &scratch,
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
    // Only FP32 can reuse the initial host field. A 16-bit snapshot must
    // report the same quantized values used to compute its statistics and tags.
    if (config_.snapshot_fields && (step != 0 || !std::is_same_v<T, float>)) {
        if (soa)
            transpose_field(field.get(), scratch.get(), config_.q, config_.cells());
        copy_field_to_host(soa ? scratch.get() : field.get(), host.data(), host.size());
    }
    callback(step, {phi / static_cast<double>(config_.cells()),
                    config_.snapshot_fields ? &host : nullptr,
                    tags_ ? &host_tags_ : nullptr});
}

template void DeviceSnapshots::emit<float>(int, const DeviceBuffer<float> &, std::vector<float> &,
                                          DeviceBuffer<float> &, const SnapshotCallback &);
template void DeviceSnapshots::emit<__half>(int, const DeviceBuffer<__half> &, std::vector<float> &,
                                           DeviceBuffer<__half> &, const SnapshotCallback &);
template void DeviceSnapshots::emit<std::uint16_t>(int, const DeviceBuffer<std::uint16_t> &,
                                                  std::vector<float> &, DeviceBuffer<std::uint16_t> &,
                                                  const SnapshotCallback &);

} // namespace phasefield::cuda_detail
