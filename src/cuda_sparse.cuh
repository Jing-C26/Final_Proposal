#pragma once

#include "phasefield/types.hpp"

#include <limits>
#include <memory>
#include <optional>

namespace phasefield::cuda_detail {

struct SparseProbe {
    double work_fraction;
    double storage_fraction;
    std::uint32_t capacity;
    std::size_t extra_bytes;
    std::size_t steady_bytes;
    std::size_t conversion_bytes;
};

class SparseEvolution {
  public:
    virtual ~SparseEvolution() = default;
    virtual void convert(const float *dense, std::uint32_t capacity) = 0;
    virtual void upload(const std::vector<float> &host, std::uint32_t capacity) = 0;
    // Returns completed steps. A smaller number means the device budget prevented growth.
    virtual int advance(int steps) = 0;
    virtual void download(std::vector<float> &host) const = 0;
    virtual void snapshot(int step, std::vector<float> &host, const SnapshotCallback &callback) = 0;
    virtual std::size_t bytes() const = 0;
    virtual std::size_t peak_bytes() const = 0;
    virtual std::size_t growths() const = 0;
    virtual std::size_t compact_download_bytes() const = 0;
};

// The inactive dense field may be overwritten. It will be completely written by the next step.
std::optional<SparseProbe> probe_sparse(const Config &config, const float *dense,
                                       float *inactive, std::size_t inactive_bytes,
                                       std::size_t extra_budget);
SparseProbe probe_sparse_host(const Config &config, const std::vector<float> &host);
std::unique_ptr<SparseEvolution> make_sparse_evolution(const Config &config, std::size_t budget);

} // namespace phasefield::cuda_detail
