#pragma once

#include "phasefield/field_values.hpp"
#include "phasefield/cuda_options.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace phasefield {

struct Config {
    int nx = 32;
    int ny = 32;
    int nz = 32;
    int q = 20;
    int steps = 200;
    std::uint64_t seed = 1;

    // Krill and Chen (2002), Eq. (3) and Section 3 defaults.
    float alpha = 1.0f;
    float beta = 1.0f;
    float gamma = 1.0f;
    float kappa = 2.0f;
    float mobility = 1.0f;
    float dx = 2.0f;
    float dt = 0.1f;
    std::string output_dir = "output";

    // Snapshots: 0 disables them. Otherwise step 0 and every multiple of
    // snapshot_interval are logged to snapshots.csv, and the full field is also
    // written when snapshot_fields is true.
    int snapshot_interval = 0;
    bool snapshot_fields = true;
    bool snapshot_orientations = false;
    float orientation_min_eta = 0.5f;
    bool write_field = true;
    std::string field_output = "fp32";

    CudaLayout cuda_layout = CudaLayout::Aos;
    CudaUpdate cuda_update = CudaUpdate::Auto;
    int cuda_threads = 256;
    double cuda_memory_limit_mib = 0.0;
    CudaSparseOptions cuda_sparse;

    std::string cuda_storage = "fp32";

    std::size_t cells() const;
    std::size_t values() const;
    bool snapshot_at(int step) const {
        return snapshot_interval > 0 && step % snapshot_interval == 0;
    }
    bool needs_final_snapshot() const {
        return snapshot_interval > 0 && !write_field && !snapshot_at(steps) &&
               (snapshot_fields || snapshot_orientations);
    }
};

// Wall-clock cost of each stage of a run, in milliseconds. Solvers fill the
// solver-side entries; the program driver fills the rest.
struct Timing {
    double init_ms = 0.0;         // creating the initial field on the host
    double device_setup_ms = 0.0; // CUDA context creation and allocation
    double h2d_ms = 0.0;          // host-to-device copy of the initial field
    double evolution_ms = 0.0;    // time-step loop, excluding snapshots
    double snapshot_ms = 0.0;     // snapshot copies, analysis, and file writes
    double d2h_ms = 0.0;          // final layout conversion, packing and transfer
    double analysis_ms = 0.0;     // final mean-phi and mid-plane analysis
    double output_ms = 0.0;       // writing the final field and image
    double total_ms = 0.0;        // whole program after reading the input file
    bool has_device = false;      // true for GPU backends
};

struct FieldAnalysis {
    double mean_phi = 0.0;
    std::vector<unsigned char> midplane_phi;
};

struct RunResult {
    std::vector<float> eta;
    PackedField packed_eta;
    std::optional<FieldAnalysis> device_analysis;
    std::vector<std::int8_t> final_orientation_tags;

    FieldView field() const { return packed_eta.words.empty() ? FieldView(eta) : FieldView(packed_eta); }

    Timing timing;
    int threads = 0; // CPU threads used; 0 when not applicable
    struct {
        std::string name;
        CudaUpdate update = CudaUpdate::Auto;
        std::size_t total_bytes = 0;
        std::size_t allocated_bytes = 0;
        std::size_t free_bytes = 0;
        std::size_t field_upload_bytes = 0;
        std::size_t field_download_bytes = 0;
        std::size_t midplane_download_bytes = 0;
        double peak_bandwidth_gbs = 0.0;
        std::size_t memory_budget_bytes = 0;
        std::size_t streamed_bytes = 0;
        int streamed_steps = 0;
        int tile_nx = 0, tile_ny = 0, tile_nz = 0;
        struct {
            int checks = 0;
            int skipped_checks = 0;
            int switch_step = -1;
            double last_work_fraction = 0.0;
            double last_storage_fraction = 0.0;
            double probe_ms = 0.0;
            double conversion_ms = 0.0;
            double snapshot_ms = 0.0;
            double evolution_ms = 0.0;
            std::size_t allocated_bytes = 0;
            std::size_t sparse_peak_bytes = 0;
            std::size_t transition_peak_bytes = 0;
            std::size_t growths = 0;
            std::size_t probe_extra_bytes = 0;
            std::size_t compact_download_bytes = 0;
        } sparse;
    } device;
};

struct SnapshotData {
    double mean_phi;
    FieldView field;
    const std::vector<std::int8_t> *orientations = nullptr;
};

// Buffers are borrowed for the duration of the callback.
using SnapshotCallback = std::function<void(int step, const SnapshotData &data)>;

} // namespace phasefield
