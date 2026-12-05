#pragma once

#include <cstdint>
#include <filesystem>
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
using GrainIds = std::unordered_map<int, std::int64_t>;

enum class EventKind { Initial, Appearance, Merge, Disappearance, Split };

struct LineageEvent {
    EventKind kind;
    std::vector<std::int64_t> predecessors, successors;
};

struct VoxelChange {
    int net, gained, lost;
};

struct GrainRecord {
    std::int64_t id;
    int orientation, voxels;
    std::optional<VoxelChange> change;
};

struct FrameLineage {
    int previous_step = -1;
    std::vector<GrainRecord> grains;
    std::vector<LineageEvent> events;
};

// Input order is deterministic: orientation, then the smallest voxel index.
class Lineage {
  public:
    FrameLineage advance(int step, const std::vector<Component> &components,
                         const std::vector<Overlap> &overlaps, int min_overlap);
    const GrainIds &ids() const { return ids_; }

  private:
    int previous_step_ = -1;
    std::int64_t next_id_ = 1;
    std::vector<Component> previous_;
    GrainIds ids_;
};

} // namespace phasefield::tracking
