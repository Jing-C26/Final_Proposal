#pragma once

#include "cuda_support.cuh"
#include "grain_tracking.hpp"

#include <utility>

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

struct LabeledFrame {
    explicit LabeledFrame(std::size_t cells) : orientations(cells), labels(cells) {}

    DeviceBuffer<int> orientations, labels;
    std::size_t voxel_count = 0;

    void swap(LabeledFrame &other) noexcept {
        orientations.swap(other.orientations);
        labels.swap(other.labels);
        std::swap(voxel_count, other.voxel_count);
    }
};

template <typename T>
void download(std::vector<T> &host, const DeviceBuffer<T> &device) {
    if (!host.empty())
        cuda_detail::check(cudaMemcpy(host.data(), device.get(), host.size() * sizeof(T),
                                      cudaMemcpyDeviceToHost), "copy result to host");
}

float classify_frame(const tracking::SnapshotPayload &payload, Grid grid, float min_eta,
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
    std::vector<tracking::Overlap> between(const LabeledFrame &previous,
                                           const LabeledFrame &current);

  private:
    Grid grid_;
    DeviceBuffer<std::uint64_t> keys_, distinct_;
    DeviceBuffer<int> totals_;
};

} // namespace phasefield::grain_gpu
