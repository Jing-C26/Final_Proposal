#include "phasefield/driver.hpp"

#include "phasefield/initialization.hpp"
#include "phasefield/output.hpp"
#include "phasefield/postprocess.hpp"
#include "phasefield/read.hpp"

#include <chrono>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

namespace phasefield {
namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}


class SnapshotWriter {
  public:
    explicit SnapshotWriter(const Config &config) : config_(config) {
        const auto path = std::filesystem::path(config.output_dir) / "snapshots.csv";
        log_.open(path);
        if (!log_)
            throw std::runtime_error("cannot open " + path.string());
        log_ << "step,time,mean_phi\n" << std::setprecision(10);
    }

    void operator()(int step, const std::vector<float> &eta) {
        log_ << step << ',' << static_cast<double>(step) * config_.dt << ','
             << mean_phi(config_, eta) << '\n';
        if (!log_)
            throw std::runtime_error("failed while writing snapshots.csv");
        if (config_.snapshot_fields) {
            char name[32];
            std::snprintf(name, sizeof(name), "snapshot_%08d.f32", step);
            write_field((std::filesystem::path(config_.output_dir) / name).string(), eta);
        }
    }

  private:
    const Config &config_;
    std::ofstream log_;
};

} // namespace

int run_program(int argc, const char *backend, Solver solver) {
    try {
        if (argc != 1)
            throw std::invalid_argument(
                "This program takes no command-line parameters; edit phasefield.in in "
                "the working directory (and set OMP_NUM_THREADS for the OpenMP build).");
        const Config config = read_config();
        const auto total_start = Clock::now();
        std::filesystem::create_directories(config.output_dir);

        auto stage_start = Clock::now();
        std::vector<float> initial = initialize_field(config);
        const double init_ms = ms_since(stage_start);

        SnapshotCallback on_snapshot;
        if (config.snapshot_interval > 0) {
            auto writer = std::make_shared<SnapshotWriter>(config);
            on_snapshot = [writer](int step, const std::vector<float> &eta) {
                (*writer)(step, eta);
            };
        }
        RunResult result = solver(config, std::move(initial), on_snapshot);
        on_snapshot = nullptr; // closes snapshots.csv
        result.timing.init_ms = init_ms;

        stage_start = Clock::now();
        const FieldAnalysis analysis = analyze_field(config, result.eta);
        result.timing.analysis_ms = ms_since(stage_start);

        stage_start = Clock::now();
        write_field_outputs(config, result, analysis);
        result.timing.output_ms = ms_since(stage_start);

        result.timing.total_ms = ms_since(total_start);
        write_run_summary(config, backend, result, analysis);
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "ERROR: " << error.what() << '\n';
        return 1;
    }
}

}