#pragma once

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <optional>
#include <unordered_map>
#include <variant>
#include <vector>

namespace phasefield::tracking {

struct Component {
    int label;
    int orientation;
    int voxels;
};

struct Overlap {
    int previous_label;
    int current_label;
    int voxels;
};

struct Snapshot {
    int step;
    double time;
    std::filesystem::path path;
};

using SnapshotPayload = std::variant<std::vector<float>, std::vector<std::int8_t>>;

SnapshotPayload load_snapshot(const std::filesystem::path &path, int nx, int ny, int nz, int q);

struct Run {
    int nx, ny, nz, q;
    double dx;
    std::vector<Snapshot> frames;
    float min_eta = 0.5f;
};

Run read_run(const std::filesystem::path &directory, std::optional<float> requested_min_eta);
void write_parameters(const std::filesystem::path &directory, const Run &run,
                      int min_voxels, int min_overlap);

// Input order is deterministic: orientation, then the smallest voxel index.
class Lineage {
  public:
    Lineage(const std::filesystem::path &directory, double dx);
    void advance(const Snapshot &frame, const std::vector<Component> &components,
                 const std::vector<Overlap> &overlaps, int min_overlap);
    const std::unordered_map<int, std::int64_t> &ids() const { return ids_; }
    void finish();

  private:
    std::ofstream grains_, events_;
    double dx_;
    int previous_step_ = -1;
    std::int64_t next_id_ = 1;
    std::vector<Component> previous_;
    std::unordered_map<int, std::int64_t> ids_;
};

} // namespace phasefield::tracking
