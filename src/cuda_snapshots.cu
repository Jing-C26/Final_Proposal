#include "cuda_snapshots.cuh"

#include "phasefield/postprocess.hpp"

#include <algorithm>
#include <cmath>
#include <type_traits>
#include <utility>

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

constexpr std::size_t packing_values = std::size_t{1} << 20;

template <bool Half>
__global__ void pack_field(const float *input, std::uint16_t *output, std::size_t count) {
    const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) {
        if constexpr (Half)
            output[i] = __half_as_ushort(from_float<__half>(input[i]));
        else
            output[i] = from_float<std::uint16_t>(input[i]);
    }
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
void upload_packed(const float *host, T *device, std::size_t count,
                   FieldEncoding encoding, PackedField *initial_snapshot) {
    static_assert(sizeof(T) == sizeof(std::uint16_t));
    std::vector<std::uint16_t> staging;
    auto &buffer = initial_snapshot ? initial_snapshot->words : staging;
    buffer.resize(initial_snapshot ? count : std::min(count, packing_values));
    if (initial_snapshot)
        initial_snapshot->encoding = encoding;
    for (std::size_t offset = 0; offset < count;) {
        const auto chunk = std::min(buffer.size(), count - offset);
        for (std::size_t i = 0; i < chunk; ++i)
            buffer[i] = encode_field_word(host[offset + i], encoding);
        check(cudaMemcpy(device + offset, buffer.data(), chunk * sizeof(T), cudaMemcpyHostToDevice),
              "copy packed phase field to device");
        offset += chunk;
    }
}

template <typename T>
void download_native(const T *device, PackedField &host, std::size_t count, FieldEncoding encoding) {
    static_assert(sizeof(T) == sizeof(std::uint16_t));
    host.encoding = encoding;
    host.words.resize(count);
    check(cudaMemcpy(host.words.data(), device, count * sizeof(T), cudaMemcpyDeviceToHost),
          "copy packed phase field to host");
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

void copy_field_to_device(const float *host, float *device, std::size_t count,
                          PackedField *) {
    check(cudaMemcpy(device, host, count * sizeof(float), cudaMemcpyHostToDevice),
          "cudaMemcpy host to device");
}

void copy_field_to_device(const float *host, __half *device, std::size_t count,
                          PackedField *initial_snapshot) {
    upload_packed(host, device, count, FieldEncoding::fp16, initial_snapshot);
}

void copy_field_to_device(const float *host, std::uint16_t *device, std::size_t count,
                          PackedField *initial_snapshot) {
    upload_packed(host, device, count, FieldEncoding::fixed16, initial_snapshot);
}

void download_field(const float *device, float *host, std::size_t count) {
    check(cudaMemcpy(host, device, count * sizeof(float), cudaMemcpyDeviceToHost),
          "copy FP32 phase field to host");
}

void download_field(const __half *device, PackedField &host, std::size_t count) {
    download_native(device, host, count, FieldEncoding::fp16);
}

void download_field(const std::uint16_t *device, PackedField &host, std::size_t count) {
    download_native(device, host, count, FieldEncoding::fixed16);
}

DeviceSnapshots::DeviceSnapshots(const Config &config)
    : config_(config), output_encoding_(field_encoding(config.field_output)), blocks_(static_cast<int>((config.cells() + threads - 1) / threads)),
      partials_(blocks_), sum_(1) {
    if (config.cuda_storage == "fp32" && output_encoding_ != FieldEncoding::fp32 &&
        (config.write_field || (config.snapshot_interval > 0 && config.snapshot_fields)))
        packing_.emplace(std::min(config.values(), packing_values));
    if (config.snapshot_interval > 0 && config.snapshot_orientations) {
        tags_.emplace(config.cells());
        invalid_.emplace(1);
        host_tags_.resize(config.cells());
    }
}

std::size_t DeviceSnapshots::device_bytes() const {
    return partials_.bytes() + sum_.bytes() + (packing_ ? packing_->bytes() : 0) +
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

void DeviceSnapshots::download_packed(const float *source, PackedField &host, double mean) {
    if (output_encoding_ == FieldEncoding::fixed16 && !std::isfinite(mean))
        throw std::runtime_error("fixed16 cannot encode a non-finite phase field value");
    host.encoding = output_encoding_;
    host.words.resize(config_.values());
    for (std::size_t offset = 0; offset < host.words.size();) {
        const auto count = std::min(packing_values, host.words.size() - offset);
        const auto blocks = static_cast<unsigned int>((count + threads - 1) / threads);
        if (output_encoding_ == FieldEncoding::fp16)
            pack_field<true><<<blocks, threads>>>(source + offset, packing_->get(), count);
        else
            pack_field<false><<<blocks, threads>>>(source + offset, packing_->get(), count);
        check(cudaGetLastError(), "pack phase field");
        check(cudaMemcpy(host.words.data() + offset, packing_->get(), count * sizeof(std::uint16_t),
                         cudaMemcpyDeviceToHost), "download packed phase field");
        offset += count;
    }
    field_download_bytes_ += host.words.size() * sizeof(std::uint16_t);
}

template <typename T>
void DeviceSnapshots::emit(int step, const DeviceBuffer<T> &field,
                           std::vector<float> &host, DeviceBuffer<T> &scratch,
                           const SnapshotCallback &callback, PackedField *initial_snapshot) {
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
            const bool soa = config_.cuda_layout == "soa";
            if (soa)
                transpose_field(field.get(), scratch.get(), config_.q, config_.cells());
            const auto *source = soa ? scratch.get() : field.get();
            if constexpr (std::is_same_v<T, float>) {
                if (packing_) {
                    download_packed(source, packed_snapshot_, mean);
                    output = packed_snapshot_;
                } else {
                    download_field(source, host.data(), host.size());
                    field_download_bytes_ += host.size() * sizeof(float);
                    output = host;
                }
            } else {
                download_field(source, packed_snapshot_, config_.values());
                field_download_bytes_ += config_.values() * sizeof(T);
                output = packed_snapshot_;
            }
        }
    }
    callback(step, {mean, output, host_tags()});
}

void DeviceSnapshots::finish_packed(const DeviceBuffer<float> &field, DeviceBuffer<float> &scratch,
                                    bool include_tags, RunResult &result) {
    const auto mean = summarize(field.get(), include_tags);
    const bool soa = config_.cuda_layout == "soa";
    if (soa)
        transpose_field(field.get(), scratch.get(), config_.q, config_.cells());
    const auto *source = soa ? scratch.get() : field.get();
    download_packed(source, result.packed_eta, mean);

    std::vector<float> midplane(static_cast<std::size_t>(config_.nx) * config_.ny * config_.q);
    download_field(source + (config_.nz / 2) * midplane.size(), midplane.data(), midplane.size());
    result.device_analysis = FieldAnalysis{mean, midplane_image(config_, midplane, 0)};
}

void DeviceSnapshots::emit_final(const SnapshotCallback &callback, const RunResult &result) const {
    callback(config_.steps, {result.device_analysis->mean_phi, result.field(), host_tags()});
}

template void DeviceSnapshots::emit<float>(int, const DeviceBuffer<float> &, std::vector<float> &,
                                          DeviceBuffer<float> &, const SnapshotCallback &, PackedField *);
template void DeviceSnapshots::emit<__half>(int, const DeviceBuffer<__half> &, std::vector<float> &,
                                           DeviceBuffer<__half> &, const SnapshotCallback &, PackedField *);
template void DeviceSnapshots::emit<std::uint16_t>(int, const DeviceBuffer<std::uint16_t> &,
                                                  std::vector<float> &, DeviceBuffer<std::uint16_t> &,
                                                  const SnapshotCallback &, PackedField *);

} // namespace phasefield::cuda_detail
