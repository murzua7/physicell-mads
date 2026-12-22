/*
 * Hardware-fair 14-day 2D spheroid benchmark linked directly against unmodified upstream
 * MathCancer/PhysiCell (v1.14.2) and BioFVM (v1.1.7) with OpenMP multi-threading.
 *
 * Mirrors Spheroid2DConfig geometry and substep counts exactly:
 * - 65x65 2D BioFVM oxygen grid (dx = 32 um, [-1040, 1040]^2 um, dz = 20 um)
 * - 576 PhysiCell Cell agents packed inside initial spheroid disc
 * - 112 macro steps (14 days at dt_macro = 180 min)
 *   - 20 BioFVM secretion/uptake + LOD diffusion-decay substeps per macro step (dt = 0.06 min)
 *   - 8 pairwise repulsion-adhesion mechanics substeps per macro step (dt = 1.0 min)
 */

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <omp.h>
#include <string>
#include <vector>

#include "core/PhysiCell.h"
#include "modules/PhysiCell_standard_modules.h"

using namespace BioFVM;
using namespace PhysiCell;

static double run_single_14d_rollout(int n_threads, double& out_min_o2) {
    omp_set_num_threads(n_threads);
    SeedRandom(0);

    const int nx = 65;
    const int ny = 65;
    const double dx = 32.0;
    const double x_min = -1040.0;
    const double x_max = 1040.0;
    const double y_min = -1040.0;
    const double y_max = 1040.0;
    const double z_min = -10.0;
    const double z_max = 10.0;
    const int n_cells = 576;
    const int n_macro = 112;
    const int n_bio = 20;
    const double dt_bio = 0.06;
    const int n_mech = 8;
    const double dt_mech = 1.0;

    Microenvironment M;
    M.name = "spheroid_bench_2d";
    M.set_density(0, "oxygen", "mmHg", 100000.0, 0.1);
    M.resize_space(x_min, x_max, y_min, y_max, z_min, z_max, dx, dx, 20.0);
    M.spatial_units = "microns";
    M.time_units = "minutes";
    M.mesh.units = "microns";
    M.diffusion_decay_solver = diffusion_decay_solver__constant_coefficients_LOD_2D;
    set_default_microenvironment(&M);

    for (unsigned int n = 0; n < M.number_of_voxels(); ++n) {
        M.density_vector(n)[0] = 38.0;
    }
    std::vector<double> dvals = {38.0};
    std::vector<bool> dact = {true};
    for (int i = 0; i < nx; ++i) {
        for (int j = 0; j < ny; ++j) {
            if (i == 0 || i == nx - 1 || j == 0 || j == ny - 1) {
                unsigned int v_idx = M.voxel_index(i, j, 0);
                M.add_dirichlet_node(v_idx, dvals);
                M.set_substrate_dirichlet_activation(v_idx, dact);
            }
        }
    }

    default_microenvironment_options.simulate_2D = true;
    Cell_Container* container = create_cell_container_for_microenvironment(M, 30.0);
    M.agent_container = (Agent_Container*)container;

    initialize_default_cell_definition();
    cell_defaults.type = 0;
    cell_defaults.name = "melanoma_bench";
    build_cell_definitions_maps();

    const double golden = 3.14159265358979323846 * (3.0 - std::sqrt(5.0));
    std::vector<Cell*> cells;
    cells.reserve(n_cells);
    for (int i = 0; i < n_cells; ++i) {
        double r = 217.34 * std::sqrt((i + 0.5) / double(n_cells));
        double a = i * golden;
        Cell* pC = create_cell(cell_defaults);
        pC->register_microenvironment(&M);
        pC->assign_position(r * std::cos(a), r * std::sin(a), 0.0);
        pC->set_total_volume(2494.0 * (18.0 / 8.412710547954228) * (18.0 / 8.412710547954228));
        pC->phenotype.geometry.radius = 18.0;
        pC->phenotype.mechanics.cell_cell_repulsion_strength = 10.0;
        pC->phenotype.mechanics.cell_cell_adhesion_strength = 0.4;
        pC->phenotype.mechanics.relative_maximum_adhesion_distance = 1.25;
        pC->phenotype.mechanics.cell_adhesion_affinities.assign(cell_definitions_by_index.size(), 1.0);
        (*pC->secretion_rates)[0] = 0.0;
        (*pC->uptake_rates)[0] = 18.92;
        (*pC->saturation_densities)[0] = 38.0;
        pC->set_internal_uptake_constants(dt_bio);
        pC->velocity = {0.0, 0.0, 0.0};
        pC->set_previous_velocity(0.0, 0.0, 0.0);
        cells.push_back(pC);
    }

    auto t0 = std::chrono::steady_clock::now();
    for (int step = 0; step < n_macro; ++step) {
        for (int b = 0; b < n_bio; ++b) {
            #pragma omp parallel for schedule(static)
            for (int i = 0; i < n_cells; ++i) {
                cells[i]->simulate_secretion_and_uptake(&M, dt_bio);
            }
            M.simulate_diffusion_decay(dt_bio);
        }
        for (int m = 0; m < n_mech; ++m) {
            #pragma omp parallel for schedule(static)
            for (int i = 0; i < n_cells; ++i) {
                cells[i]->velocity = {0.0, 0.0, 0.0};
                cells[i]->state.simple_pressure = 0.0;
                for (int j = 0; j < n_cells; ++j) {
                    if (i != j) {
                        cells[i]->add_potentials(cells[j]);
                    }
                }
            }
            #pragma omp parallel for schedule(static)
            for (int i = 0; i < n_cells; ++i) {
                cells[i]->update_position(dt_mech);
            }
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    double elapsed_s = std::chrono::duration<double>(t1 - t0).count();

    double min_o2 = 1e9;
    for (unsigned int n = 0; n < M.number_of_voxels(); ++n) {
        double v = M.density_vector(n)[0];
        if (v < min_o2) min_o2 = v;
    }
    out_min_o2 = min_o2;
    return elapsed_s;
}

int main(int argc, char* argv[]) {
    std::string out_path = "cpp_spheroid_bench.json";
    int n_threads = 8;
    for (int a = 1; a + 1 < argc; ++a) {
        if (std::string(argv[a]) == "--out") out_path = argv[a + 1];
        if (std::string(argv[a]) == "--threads") n_threads = std::atoi(argv[a + 1]);
    }
    double min_o2_1 = 0.0;
    double min_o2_n = 0.0;
    double t_1t = run_single_14d_rollout(1, min_o2_1);
    double t_nt = run_single_14d_rollout(n_threads, min_o2_n);

    std::ofstream out(out_path.c_str());
    out << "{\n";
    out << "  \"physicell_version\": \"" << PhysiCell_Version << "\",\n";
    out << "  \"biofvm_version\": \"" << BioFVM_Version << "\",\n";
    out << "  \"nx\": 65, \"ny\": 65, \"dx_um\": 32.0, \"n_cells\": 576,\n";
    out << "  \"n_macro_steps\": 112, \"n_biofvm_substeps\": 20, \"n_mech_substeps\": 8,\n";
    out << "  \"n_threads_multi\": " << n_threads << ",\n";
    out << "  \"cpp_1thread_14d_fwd_s\": " << std::setprecision(6) << t_1t << ",\n";
    out << "  \"cpp_omp_14d_fwd_s\": " << std::setprecision(6) << t_nt << ",\n";
    out << "  \"min_o2_mmhg_1thread\": " << std::setprecision(6) << min_o2_1 << ",\n";
    out << "  \"min_o2_mmhg_omp\": " << std::setprecision(6) << min_o2_n << "\n";
    out << "}\n";
    out.close();

    std::cout << "CPP_SPHEROID_BENCH_OK t_1t=" << t_1t
              << "s t_" << n_threads << "t=" << t_nt
              << "s min_o2=" << min_o2_n << std::endl;
    return 0;
}
