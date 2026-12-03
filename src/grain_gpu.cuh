#pragma once

#include "cuda_support.cuh"
#include "grain_tracking.hpp"

namespace phasefield::grain_gpu {

using cuda_detail::DeviceBuffer;

struct Grid {
    int nx, ny, nz, q;
    int cells;
};

struct Slice {
    int width, height;
    int offset, column_stride, row_stride;
};

template <typename T>
void download(std::vector<T> &host, const DeviceBuffer<T> &device) {
    if (!host.empty())
        cuda_detail::check(cudaMemcpy(host.data(), device.get(), host.size() * sizeof(T),
                                      cudaMemcpyDeviceToHost), "copy result to host");
}

float classify_frame(const std::filesystem::path &path, Grid grid, float min_eta,
                     DeviceBuffer<int> &orientation);
float segment_frame(Grid grid, int min_voxels, const DeviceBuffer<int> &orientation,
                    DeviceBuffer<int> &parent, DeviceBuffer<int> &sizes, DeviceBuffer<int> &labels);
std::vector<tracking::Component> components_for(Grid grid, int min_voxels,
                                                const DeviceBuffer<int> &orientation,
                                                const DeviceBuffer<int> &sizes);
void download_slice(const DeviceBuffer<int> &labels, Slice slice, DeviceBuffer<int> &scratch,
                    std::vector<int> &host);

class OverlapCounter {
  public:
    explicit OverlapCounter(Grid grid);
    std::vector<tracking::Overlap> between(const DeviceBuffer<int> &old_labels,
                                           const DeviceBuffer<int> &new_labels,
                                           const DeviceBuffer<int> &old_orientation,
                                           const DeviceBuffer<int> &new_orientation,
                                           std::size_t max_overlap_voxels);

  private:
    Grid grid_;
    DeviceBuffer<std::uint64_t> keys_, distinct_;
    DeviceBuffer<int> totals_;
};

} // namespace phasefield::grain_gpu
