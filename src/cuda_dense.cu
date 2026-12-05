#include "cuda_dense.cuh"
#include "cuda_support.cuh"
#include "model_kernels.cuh"

#include <limits>
#include <stdexcept>

namespace phasefield::cuda_detail {
namespace {

template <bool SoA, typename Index, typename T>
void launch_two_pass(const StepLaunch<T> &step, const T *eta, T *next, float *sums) {
    cuda_detail::compute_sum_squares<SoA><<<step.sum_blocks, step.threads>>>(
        eta, sums, step.cells, step.grid.q);
    cuda_detail::check(cudaGetLastError(), "compute_sum_squares kernel launch");
    cuda_detail::evolve_step<SoA><<<step.blocks, step.threads>>>(
        eta, next, sums, static_cast<Index>(step.values), static_cast<Index>(step.cells),
        step.grid, step.model);
}

template <bool SoA, typename Index, typename T>
void launch_block_fused(const StepLaunch<T> &step, const T *eta, T *next, float *) {
    cuda_detail::evolve_with_local_sums<SoA><<<step.blocks, step.threads, step.shared_bytes>>>(
        eta, next, static_cast<Index>(step.cells), step.grid, step.model);
}

template <bool SoA, typename T>
void launch_cell_fused(const StepLaunch<T> &step, const T *eta, T *next, float *) {
    cuda_detail::evolve_fused<SoA><<<step.blocks, step.threads>>>(eta, next, step.grid, step.model);
}

template <bool SoA, typename T>
void launch_tiled(const StepLaunch<T> &step, const T *eta, T *next, float *) {
    cuda_detail::evolve_tiled<SoA><<<step.blocks, step.threads, step.shared_bytes>>>(
        eta, next, step.grid, step.model);
}

unsigned int blocks_for(std::size_t elements, unsigned int threads) {
    return static_cast<unsigned int>((elements + threads - 1) / threads);
}

template <bool SoA, typename T>
StepLaunch<T> prepare_step(const Config &config, CudaUpdate update, const cudaDeviceProp &device) {
    const unsigned int threads = config.cuda_threads;
    if (config.cuda_threads > device.maxThreadsPerBlock)
        throw std::invalid_argument("cuda_threads exceeds the device block limit");

    StepLaunch<T> step{{config.nx, config.ny, config.nz, config.q}, model_parameters(config),
                    config.cells(), config.values(), {}, {}};
    const bool use_32_bit_indices = step.values <= std::numeric_limits<unsigned int>::max();
    switch (update) {
    case CudaUpdate::TwoPass:
        step.threads = dim3(threads);
        step.blocks = dim3(blocks_for(step.values, threads));
        step.sum_blocks = blocks_for(step.cells, threads);
        step.kernel = use_32_bit_indices ? launch_two_pass<SoA, unsigned int, T>
                                         : launch_two_pass<SoA, std::size_t, T>;
        break;
    case CudaUpdate::BlockFused:
        // x indexes orientations, y indexes complete cells in the block.
        step.threads = dim3(config.q, threads / config.q);
        step.blocks = dim3(blocks_for(step.cells, step.threads.y));
        step.shared_bytes = (step.threads.x + 1) * step.threads.y * sizeof(float);
        step.kernel = use_32_bit_indices ? launch_block_fused<SoA, unsigned int, T>
                                         : launch_block_fused<SoA, std::size_t, T>;
        break;
    case CudaUpdate::CellFused:
    case CudaUpdate::Tiled:
        step.threads = dim3(32, threads / 32);
        step.blocks = dim3(blocks_for(config.nx, step.threads.x),
                           blocks_for(config.ny, step.threads.y), config.nz);
        if (step.blocks.y > static_cast<unsigned int>(device.maxGridSize[1]) ||
            config.nz > device.maxGridSize[2])
            throw std::invalid_argument("selected spatial CUDA strategy exceeds device grid dimensions");
        if (update == CudaUpdate::Tiled) {
            step.shared_bytes = (step.threads.x + 2) * (step.threads.y + 2) * sizeof(float);
            step.kernel = launch_tiled<SoA, T>;
        } else {
            step.kernel = launch_cell_fused<SoA, T>;
        }
        break;
    case CudaUpdate::Auto:
        throw std::logic_error("automatic CUDA strategy must be resolved before launch setup");
    }
    return step;
}

} // namespace

template <typename T>
void StepLaunch<T>::operator()(const T *eta, T *next, float *sums) const {
    kernel(*this, eta, next, sums);
    check(cudaGetLastError(), "evolution kernel launch");
}

template <typename T>
StepLaunch<T> prepare_dense_step(const Config &config, CudaUpdate update, const cudaDeviceProp &device) {
    return config.cuda_layout == CudaLayout::Soa ? prepare_step<true, T>(config, update, device) :
                                                 prepare_step<false, T>(config, update, device);
}

template struct StepLaunch<float>;
template struct StepLaunch<__half>;
template struct StepLaunch<std::uint16_t>;
template StepLaunch<float> prepare_dense_step<float>(const Config &, CudaUpdate, const cudaDeviceProp &);
template StepLaunch<__half> prepare_dense_step<__half>(const Config &, CudaUpdate, const cudaDeviceProp &);
template StepLaunch<std::uint16_t> prepare_dense_step<std::uint16_t>(
    const Config &, CudaUpdate, const cudaDeviceProp &);

} // namespace phasefield::cuda_detail
