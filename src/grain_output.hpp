#pragma once

#include "grain_gpu.cuh"

#include <filesystem>
#include <fstream>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace phasefield::tracking {

struct SliceRequest {
    std::string name;
    grain_gpu::Slice geometry;
};

void write_single_frame(const std::string &prefix, std::vector<Component> components,
                        const grain_gpu::DeviceBuffer<int> &labels, std::size_t cells);

class TrackingOutput {
  public:
    TrackingOutput(const std::filesystem::path &directory, const Run &run,
                   int min_voxels, int min_overlap, bool export_all,
                   const std::set<int> &export_steps, const std::vector<SliceRequest> &slices);

    void write(const Snapshot &frame, const FrameLineage &report, const GrainIds &ids,
               const grain_gpu::DeviceBuffer<int> &labels);
    void finish();

  private:
    struct SliceOutput {
        SliceOutput(const std::filesystem::path &directory, grain_gpu::Slice geometry);
        std::filesystem::path directory;
        grain_gpu::Slice geometry;
        std::ofstream frames;
    };

    void write_lineage(const Snapshot &frame, const FrameLineage &report);

    std::filesystem::path directory_, staging_;
    int nx_, ny_, nz_;
    double dx_;
    bool export_all_;
    std::set<int> export_steps_;
    std::ofstream grains_, events_, volume_frames_;
    std::vector<int> host_volume_, host_slice_;
    std::optional<grain_gpu::DeviceBuffer<int>> device_slice_;
    std::vector<SliceOutput> slices_;
};

} // namespace phasefield::tracking
