#include "cuda_support.cuh"

namespace phasefield::cuda_detail {
namespace {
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

} // namespace

void transpose_field(const float *input, float *output, std::size_t rows, std::size_t columns) {
    const auto column_tiles = (columns + tile - 1) / tile;
    const auto tiles = ((rows + tile - 1) / tile) * column_tiles;
    const auto blocks = static_cast<unsigned int>(tiles < 65535 ? tiles : 65535);
    transpose<<<blocks, dim3(tile, tile_rows)>>>(input, output, rows, columns, column_tiles, tiles);
    check(cudaGetLastError(), "transpose phase field");
}

} // namespace phasefield::cuda_detail
