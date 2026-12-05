// phasefield_compare: numerical difference between two full phase fields, such as
// final_eta.f32 from the CPU and CUDA programs, or two snapshot files.
//
// Usage: phasefield_compare REFERENCE CANDIDATE [--q Q] [--tol TOL]
//   --q Q      orientations per cell, used to report the cell/orientation of the
//              largest difference (otherwise only the flat index is reported)
//   --tol TOL  absolute tolerance (default 1e-5)
//
// Exit status: 0 if every value agrees within TOL and all values are finite,
//              1 if the tolerance is exceeded or a non-finite value is found,
//              2 for usage or file errors.

#include "phasefield/field_io.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

[[noreturn]] void usage(const char *program) {
    std::cerr << "Usage: " << program << " REFERENCE CANDIDATE [--q Q] [--tol TOL]\n";
    std::exit(2);
}

} // namespace

int main(int argc, char **argv) {
    std::string reference_path;
    std::string candidate_path;
    long q = 0;
    double tolerance = 1e-5;

    try {
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--q" && i + 1 < argc) {
                q = std::stol(argv[++i]);
                if (q <= 0)
                    throw std::invalid_argument("--q must be positive");
            } else if (arg == "--tol" && i + 1 < argc) {
                tolerance = std::stod(argv[++i]);
                if (!(tolerance >= 0.0))
                    throw std::invalid_argument("--tol must be nonnegative");
            } else if (!arg.empty() && arg[0] == '-') {
                usage(argv[0]);
            } else if (reference_path.empty()) {
                reference_path = arg;
            } else if (candidate_path.empty()) {
                candidate_path = arg;
            } else {
                usage(argv[0]);
            }
        }
        if (candidate_path.empty())
            usage(argv[0]);

        phasefield::PhaseFieldReader reference(reference_path), candidate(candidate_path);
        const auto count_values = reference.shape().values;
        if (count_values != candidate.shape().values)
            throw std::runtime_error("files hold different numbers of values (" +
                                     std::to_string(count_values) + " vs " +
                                     std::to_string(candidate.shape().values) + ")");
        const auto ref_dims = reference.shape().dimensions;
        const auto candidate_dims = candidate.shape().dimensions;
        if (ref_dims[0] && candidate_dims[0] && ref_dims != candidate_dims)
            throw std::runtime_error("phase field dimensions do not match");
        const auto file_q = ref_dims[0] ? ref_dims[3] : candidate_dims[3];
        if (q > 0 && file_q && static_cast<unsigned long>(q) != file_q)
            throw std::runtime_error("--q disagrees with the phase field header");
        if (q == 0)
            q = file_q;
        if (q > 0 && count_values % static_cast<std::size_t>(q) != 0)
            throw std::runtime_error("value count is not a multiple of --q");

        std::size_t nonfinite = 0;
        std::size_t above_tolerance = 0;
        std::size_t max_index = 0;
        double max_abs = 0.0;
        double sum_abs = 0.0;
        double sum_sq = 0.0;
        double reference_sum_sq = 0.0;
        double reference_max_abs = 0.0;
        constexpr std::size_t chunk_values = 65536;
        std::vector<float> a_values(std::min(count_values, chunk_values));
        std::vector<float> b_values(a_values.size());
        for (std::size_t offset = 0; offset < count_values;) {
            const auto chunk = std::min(chunk_values, count_values - offset);
            reference.read(a_values.data(), chunk);
            candidate.read(b_values.data(), chunk);
            for (std::size_t i = 0; i < chunk; ++i) {
                const double a = a_values[i];
                const double b = b_values[i];
                if (!std::isfinite(a) || !std::isfinite(b)) {
                    ++nonfinite;
                    continue;
                }
                const double diff = std::fabs(a - b);
                if (diff > max_abs) {
                    max_abs = diff;
                    max_index = offset + i;
                }
                if (diff > tolerance)
                    ++above_tolerance;
                sum_abs += diff;
                sum_sq += diff * diff;
                reference_sum_sq += a * a;
                reference_max_abs = std::max(reference_max_abs, std::fabs(a));
            }
            offset += chunk;
        }

        const double count = static_cast<double>(count_values);
        std::cout << std::setprecision(6) << "values=" << count_values << '\n'
                  << "max_abs_diff=" << max_abs << '\n'
                  << "max_abs_diff_index=" << max_index << '\n';
        if (q > 0)
            std::cout << "max_abs_diff_cell=" << max_index / static_cast<std::size_t>(q)
                      << '\n'
                      << "max_abs_diff_orientation="
                      << max_index % static_cast<std::size_t>(q) << '\n';
        std::cout << "mean_abs_diff=" << (count > 0 ? sum_abs / count : 0.0) << '\n'
                  << "rms_diff=" << (count > 0 ? std::sqrt(sum_sq / count) : 0.0) << '\n'
                  << "relative_l2_diff="
                  << (reference_sum_sq > 0 ? std::sqrt(sum_sq / reference_sum_sq) : 0.0)
                  << '\n'
                  << "reference_max_abs=" << reference_max_abs << '\n'
                  << "tolerance=" << tolerance << '\n'
                  << "values_above_tolerance=" << above_tolerance << '\n'
                  << "nonfinite_values=" << nonfinite << '\n';

        const bool pass = above_tolerance == 0 && nonfinite == 0;
        std::cout << "result=" << (pass ? "PASS" : "FAIL") << '\n';
        return pass ? 0 : 1;
    } catch (const std::exception &error) {
        std::cerr << "ERROR: " << error.what() << '\n';
        return 2;
    }
}
