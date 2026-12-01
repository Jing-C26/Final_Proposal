#include "phasefield/cpu_solver.hpp"
#include "phasefield/driver.hpp"

int main(int argc, char **) { return phasefield::run_program(argc, "cpu", phasefield::evolve_cpu); }
