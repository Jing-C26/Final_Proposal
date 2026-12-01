// phasefield_compare: numerical difference between two raw float32 fields, such as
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

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

std::vector<float> read_field(const std::string &path) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input)
        throw std::runtime_error("cannot open " + path);
    const std::streamsize bytes = input.tellg();
    if (bytes < 0 || bytes % static_cast<std::streamsize>(sizeof(float)) != 0)
        throw std::runtime_error(path + " is not a whole number of float32 values");
    std::vector<float> values(static_cast<std::size_t>(bytes) / sizeof(float));
    input.seekg(0);
    input.read(reinterpret_cast<char *>(values.data()), bytes);
    if (!input)
        throw std::runtime_error("failed while reading " + path);
    return values;
}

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

        const std::vector<float> reference = read_field(reference_path);
        const std::vector<float> candidate = read_field(candidate_path);
        if (reference.size() != candidate.size())
            throw std::runtime_error("files hold different numbers of values (" +
                                     std::to_string(reference.size()) + " vs " +
                                     std::to_string(candidate.size()) + ")");
        if (q > 0 && reference.size() % static_cast<std::size_t>(q) != 0)
            throw std::runtime_error("value count is not a multiple of --q");

        std::size_t nonfinite = 0;
        std::size_t above_tolerance = 0;
        std::size_t max_index = 0;
        double max_abs = 0.0;
        double sum_abs = 0.0;
        double sum_sq = 0.0;
        double reference_sum_sq = 0.0;
        double reference_max_abs = 0.0;
        for (std::size_t i = 0; i < reference.size(); ++i) {
            const double a = reference[i];
            const double b = candidate[i];
            if (!std::isfinite(a) || !std::isfinite(b)) {
                ++nonfinite;
                continue;
            }
            const double diff = std::fabs(a - b);
            if (diff > max_abs) {
                max_abs = diff;
                max_index = i;
            }
            if (diff > tolerance)
                ++above_tolerance;
            sum_abs += diff;
            sum_sq += diff * diff;
            reference_sum_sq += a * a;
            reference_max_abs = std::max(reference_max_abs, std::fabs(a));
        }

        const double count = static_cast<double>(reference.size());
        std::cout << std::setprecision(6) << "values=" << reference.size() << '\n'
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
