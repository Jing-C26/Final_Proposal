#include "cuda_field_transfer.cuh"

#include <algorithm>
#include <stdexcept>

namespace phasefield::cuda_detail {
namespace {

constexpr int threads = 256;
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

DeviceFieldDownload::DeviceFieldDownload(FieldEncoding packing, std::size_t values)
    : output_encoding_(packing) {
    if (packing != FieldEncoding::fp32)
        packing_.emplace(std::min(values, packing_values));
}

std::size_t DeviceFieldDownload::required_bytes(FieldEncoding packing, std::size_t values) {
    return packing == FieldEncoding::fp32 ? 0 :
        std::min(values, packing_values) * sizeof(std::uint16_t);
}

std::size_t DeviceFieldDownload::device_bytes() const {
    return packing_ ? packing_->bytes() : 0;
}

void DeviceFieldDownload::download_packed(const float *source, PackedField &host,
                                          std::size_t count_values, bool finite) {
    if (output_encoding_ == FieldEncoding::fixed16 && !finite)
        throw std::runtime_error("fixed16 cannot encode a non-finite phase field value");
    host.encoding = output_encoding_;
    host.words.resize(count_values);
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
}

FieldView DeviceFieldDownload::copy(const float *source, std::vector<float> &host,
                                    PackedField &packed, std::size_t count, bool finite) {
    if (packing_) {
        download_packed(source, packed, count, finite);
        transferred_bytes_ += count * sizeof(std::uint16_t);
        return packed;
    }
    return copy_native(source, host, packed, count);
}

FieldView DeviceFieldDownload::copy_native(const float *source, std::vector<float> &host,
                                           PackedField &, std::size_t count) {
    host.resize(count);
    download_field(source, host.data(), count);
    transferred_bytes_ += count * sizeof(float);
    return host;
}

} // namespace phasefield::cuda_detail
