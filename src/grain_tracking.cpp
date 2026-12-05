#include "grain_tracking.hpp"

#include <algorithm>
#include <utility>

namespace phasefield::tracking {
namespace {

using Matches = std::vector<std::pair<std::size_t, int>>;

void order_matches(std::vector<Matches> &lists) {
    for (auto &matches : lists)
        std::sort(matches.begin(), matches.end(), [](const auto &a, const auto &b) {
            return a.second != b.second ? a.second > b.second : a.first < b.first;
        });
}

template <typename Lookup>
std::vector<std::int64_t> related_ids(const Matches &matches, Lookup lookup) {
    std::vector<std::int64_t> ids;
    ids.reserve(matches.size());
    for (const auto &match : matches)
        ids.push_back(lookup(match.first));
    return ids;
}

} // namespace

FrameLineage Lineage::advance(int step, const std::vector<Component> &components,
                              const std::vector<Overlap> &overlaps, int min_overlap) {
    std::unordered_map<int, std::size_t> old_index, new_index;
    for (std::size_t i = 0; i < previous_.size(); ++i)
        old_index.emplace(previous_[i].label, i);
    for (std::size_t i = 0; i < components.size(); ++i)
        new_index.emplace(components[i].label, i);
    std::vector<Matches> parents(components.size()), children(previous_.size());
    for (const auto &overlap : overlaps) {
        if (overlap.voxels < min_overlap)
            continue;
        const auto old = old_index.at(overlap.previous_label);
        const auto now = new_index.at(overlap.current_label);
        parents[now].emplace_back(old, overlap.voxels);
        children[old].emplace_back(now, overlap.voxels);
    }
    order_matches(parents);
    order_matches(children);

    const auto old_id = [&](std::size_t i) { return ids_.at(previous_[i].label); };
    GrainIds current_ids;
    FrameLineage report;
    report.previous_step = previous_step_;
    report.grains.reserve(components.size());
    const auto new_id = [&](std::size_t i) { return current_ids.at(components[i].label); };
    for (std::size_t now = 0; now < components.size(); ++now) {
        const auto &grain = components[now];
        const auto &matches = parents[now];
        const bool inherits = !matches.empty() && children[matches.front().first].front().first == now;
        const auto id = inherits ? old_id(matches.front().first) : next_id_++;
        current_ids.emplace(grain.label, id);

        if (matches.empty() || matches.size() > 1) {
            const auto kind = matches.empty() ?
                (previous_step_ < 0 ? EventKind::Initial : EventKind::Appearance) : EventKind::Merge;
            report.events.push_back({kind, related_ids(matches, old_id), {id}});
        }
        GrainRecord record{id, grain.orientation, grain.voxels, std::nullopt};
        if (inherits) {
            const auto [old, shared] = matches.front();
            const int old_count = previous_[old].voxels;
            record.change = VoxelChange{grain.voxels - old_count, grain.voxels - shared, old_count - shared};
        }
        report.grains.push_back(record);
    }
    for (std::size_t old = 0; old < previous_.size(); ++old) {
        const auto &matches = children[old];
        if (matches.empty() || matches.size() > 1) {
            const auto kind = matches.empty() ? EventKind::Disappearance : EventKind::Split;
            report.events.push_back({kind, {old_id(old)}, related_ids(matches, new_id)});
        }
    }
    ids_.swap(current_ids);
    previous_ = components;
    previous_step_ = step;
    return report;
}

} // namespace phasefield::tracking
