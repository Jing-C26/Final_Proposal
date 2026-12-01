#include "phasefield/initialization.hpp"
#include "phasefield/omp_solver.hpp"
#include "phasefield/output.hpp"
#include "phasefield/postprocess.hpp"
#include "phasefield/read.hpp"

#include <exception>
#include <iostream>
#include <stdexcept>

int main(int argc, char **) {
    try {
        if (argc != 1)
            throw std::invalid_argument(
                "This program takes no command-line parameters; edit phasefield.in in the working directory and set OMP_NUM_THREADS for the thread count.");
        const phasefield::Config config = phasefield::read_config();
        const phasefield::RunResult result =
            phasefield::evolve_omp(config, phasefield::initialize_field(config));
        const phasefield::FieldAnalysis analysis =
            phasefield::analyze_field(config, result.eta);
        phasefield::write_outputs(config, "openmp", result, analysis);
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "ERROR: " << error.what() << '\n';
        return 1;
    }
}
