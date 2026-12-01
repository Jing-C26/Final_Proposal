#include "phasefield/driver.hpp"
#include "phasefield/omp_solver.hpp"

int main(int argc, char **) {
    return phasefield::run_program(argc, "openmp", phasefield::evolve_omp);
}
