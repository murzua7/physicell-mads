/*
 * Deterministic C++ reference parity driver for physicell-mads.
 *
 * Links directly against unmodified upstream MathCancer/PhysiCell (v1.14.2) and BioFVM (v1.1.7)
 * without modifying a single upstream byte. Runs two deterministic 2D benchmarks and emits exact
 * IEEE-754 float64 JSON snapshots for voxel-by-voxel and cell-by-cell comparison against
 * physicell_mads/biofvm_2d.py and physicell_mads/mechanics_2d.py.
 */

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

static void write_2d_matrix(std::ofstream& out, const std::vector<std::vector<double>>& mat) {
    out << "[";
    for (size_t i = 0; i < mat.size(); ++i) {
        if (i > 0) out << ",";
        out << "[";
        for (size_t j = 0; j < mat[i].size(); ++j) {
            if (j > 0) out << ",";
            out << std::setprecision(17) << mat[i][j];
        }
        out << "]";
    }
    out << "]";
}

static void write_1d_vec(std::ofstream& out, const std::vector<double>& v) {
    out << "[";
    for (size_t i = 0; i < v.size(); ++i) {
        if (i > 0) out << ",";
        out << std::setprecision(17) << v[i];
    }
    out << "]";
}

int main(int argc, char* argv[]) {
    std::string out_path = "cpp_parity_reference.json";
    for (int a = 1; a + 1 < argc; ++a) {
        if (std::string(argv[a]) == "--out") {
            out_path = argv[a + 1];
        }
    }

    omp_set_num_threads(1);  // Deterministic summation order for bit-reproducible reference
    SeedRandom(0);  // Initialize PhysiCell per-thread PRNG vector (required before Cell::Cell)

    // =========================================================================
    // Benchmark A: BioFVM 2D LOD Diffusion-Decay + Cell Uptake/Secretion + Grad
    // =========================================================================
    const int nx = 15;
    const int ny = 15;
    const double dx = 20.0;
    const double x_min = -150.0;
    const double x_max = 150.0;
    const double y_min = -150.0;
    const double y_max = 150.0;
    const double z_min = -10.0;
    const double z_max = 10.0;
    const double dt_diff = 0.01;
    const int n_diff_steps = 100;

    Microenvironment M;
    M.name = "parity_2d";
    M.set_density(0, "oxygen", "mmHg", 100000.0, 0.1);
    M.add_density("immunostimulatory_factor", "dimensionless", 1000.0, 0.016);
    M.resize_space(x_min, x_max, y_min, y_max, z_min, z_max, dx, dx, dx);
    M.spatial_units = "microns";
    M.time_units = "minutes";
    M.mesh.units = "microns";
    M.diffusion_decay_solver = diffusion_decay_solver__constant_coefficients_LOD_2D;
    set_default_microenvironment(&M);

    // Initial conditions: oxygen = 38.0 mmHg, chemokine = 0.0 everywhere
    for (unsigned int n = 0; n < M.number_of_voxels(); ++n) {
        M.density_vector(n)[0] = 38.0;
        M.density_vector(n)[1] = 0.0;
    }

    // Outer Dirichlet on oxygen (38.0 mmHg), zero-flux Neumann on chemokine
    std::vector<double> dirichlet_vals = {38.0, 0.0};
    std::vector<bool> dirichlet_act = {true, false};
    for (int i = 0; i < nx; ++i) {
        for (int j = 0; j < ny; ++j) {
            if (i == 0 || i == nx - 1 || j == 0 || j == ny - 1) {
                unsigned int v_idx = M.voxel_index(i, j, 0);
                M.add_dirichlet_node(v_idx, dirichlet_vals);
                M.set_substrate_dirichlet_activation(v_idx, dirichlet_act);
            }
        }
    }

    // 5 stationary agents at distinct interior voxel centers
    const std::vector<std::vector<double>> agent_pos = {
        {-40.0, -20.0, 0.0},
        {0.0, 0.0, 0.0},
        {40.0, 20.0, 0.0},
        {-20.0, 60.0, 0.0},
        {60.0, -40.0, 0.0},
    };
    const std::vector<double> agent_o2_upt = {10.0, 10.0, 1.0, 10.0, 1.0};
    const std::vector<double> agent_chem_sec = {10.0, 10.0, 0.0, 10.0, 0.0};
    const double agent_vol = 2494.0;

    std::vector<Basic_Agent*> bio_agents;
    for (size_t k = 0; k < agent_pos.size(); ++k) {
        Basic_Agent* pA = new Basic_Agent();
        pA->register_microenvironment(&M);
        pA->assign_position(agent_pos[k]);
        pA->set_total_volume(agent_vol);
        (*pA->secretion_rates)[0] = 0.0;
        (*pA->uptake_rates)[0] = agent_o2_upt[k];
        (*pA->saturation_densities)[0] = 38.0;
        (*pA->secretion_rates)[1] = agent_chem_sec[k];
        (*pA->uptake_rates)[1] = 0.0;
        (*pA->saturation_densities)[1] = 1.0;
        pA->set_internal_uptake_constants(dt_diff);
        bio_agents.push_back(pA);
    }

    for (int step = 0; step < n_diff_steps; ++step) {
        for (size_t k = 0; k < bio_agents.size(); ++k) {
            bio_agents[k]->simulate_secretion_and_uptake(&M, dt_diff);
        }
        M.simulate_diffusion_decay(dt_diff);
    }
    M.reset_all_gradient_vectors();
    M.compute_all_gradient_vectors();
    std::cout << "BENCH_A_DONE o2_center=" << M.density_vector(M.voxel_index(7, 7, 0))[0] << std::endl;

    std::vector<std::vector<double>> o2_mat(nx, std::vector<double>(ny, 0.0));
    std::vector<std::vector<double>> chem_mat(nx, std::vector<double>(ny, 0.0));
    std::vector<std::vector<double>> go2_x(nx, std::vector<double>(ny, 0.0));
    std::vector<std::vector<double>> go2_y(nx, std::vector<double>(ny, 0.0));
    std::vector<std::vector<double>> gch_x(nx, std::vector<double>(ny, 0.0));
    std::vector<std::vector<double>> gch_y(nx, std::vector<double>(ny, 0.0));

    for (int i = 0; i < nx; ++i) {
        for (int j = 0; j < ny; ++j) {
            unsigned int idx = M.voxel_index(i, j, 0);
            o2_mat[i][j] = M.density_vector(idx)[0];
            chem_mat[i][j] = M.density_vector(idx)[1];
            go2_x[i][j] = M.gradient_vector(idx)[0][0];
            go2_y[i][j] = M.gradient_vector(idx)[0][1];
            gch_x[i][j] = M.gradient_vector(idx)[1][0];
            gch_y[i][j] = M.gradient_vector(idx)[1][1];
        }
    }

    std::cout << "BENCH_A_COPIED" << std::endl;

    // Leave bio_agents allocated until process exit to avoid dangling BioFVM::all_basic_agents entries.

    // =========================================================================
    // Benchmark B: PhysiCell 2D Pairwise Mechanics + Adams-Bashforth + Pressure
    // =========================================================================
    default_microenvironment_options.simulate_2D = true;
    default_microenvironment_options.X_range = {-500.0, 500.0};
    default_microenvironment_options.Y_range = {-500.0, 500.0};
    default_microenvironment_options.Z_range = {-10.0, 10.0};
    default_microenvironment_options.dx = 20.0;
    default_microenvironment_options.dy = 20.0;
    default_microenvironment_options.dz = 20.0;

    Microenvironment M_mech;
    M_mech.set_density(0, "oxygen", "mmHg", 100000.0, 0.1);
    M_mech.resize_space(-500.0, 500.0, -500.0, 500.0, -10.0, 10.0, 20.0, 20.0, 20.0);
    set_default_microenvironment(&M_mech);
    Cell_Container* mech_container = create_cell_container_for_microenvironment(M_mech, 30.0);
    M_mech.agent_container = (Agent_Container*)mech_container;

    initialize_default_cell_definition();
    cell_defaults.type = 0;
    cell_defaults.name = "tumor_parity";
    build_cell_definitions_maps();
    std::cout << "BENCH_B_INIT n_defs=" << cell_definitions_by_index.size() << std::endl;

    const int n_cells = 12;
    const double dt_mech = 0.1;
    const int n_mech_steps = 200;

    const std::vector<std::vector<double>> init_pos = {
        {-18.0, -10.0}, {-4.0, -12.0}, {10.0, -9.0},  {22.0, -6.0},
        {-15.0, 3.0},   {-2.0, 1.5},   {11.5, 4.0},   {24.0, 7.0},
        {-12.0, 15.0},  {1.0, 14.0},   {14.0, 16.5},  {-5.5, 25.0},
    };
    const std::vector<double> init_radii = {
        8.4127, 8.8, 7.9, 9.1, 8.2, 8.6, 8.0, 9.3, 8.5, 7.8, 8.9, 8.3
    };
    const std::vector<double> init_crep = {
        10.0, 11.0, 9.0, 10.5, 10.0, 8.5, 11.5, 10.0, 9.5, 10.2, 10.8, 9.2
    };
    const std::vector<double> init_cadh = {
        0.4, 0.5, 0.3, 0.45, 0.4, 0.35, 0.55, 0.4, 0.25, 0.5, 0.42, 0.38
    };

    std::vector<Cell*> cells;
    for (int i = 0; i < n_cells; ++i) {
        Cell* pC = create_cell(cell_defaults);
        pC->register_microenvironment(&M_mech);
        pC->assign_position(init_pos[i][0], init_pos[i][1], 0.0);
        pC->phenotype.geometry.radius = init_radii[i];
        pC->phenotype.mechanics.cell_cell_repulsion_strength = init_crep[i];
        pC->phenotype.mechanics.cell_cell_adhesion_strength = init_cadh[i];
        pC->phenotype.mechanics.relative_maximum_adhesion_distance = 1.25;
        pC->phenotype.mechanics.cell_adhesion_affinities.assign(cell_definitions_by_index.size(), 1.0);
        pC->velocity = {0.0, 0.0, 0.0};
        pC->set_previous_velocity(0.0, 0.0, 0.0);
        pC->state.simple_pressure = 0.0;
        cells.push_back(pC);
    }
    std::cout << "BENCH_B_CELLS_CREATED n=" << cells.size() << std::endl;

    for (int step = 0; step < n_mech_steps; ++step) {
        for (int i = 0; i < n_cells; ++i) {
            cells[i]->velocity = {0.0, 0.0, 0.0};
            cells[i]->state.simple_pressure = 0.0;
            cells[i]->state.neighbors.clear();
        }
        for (int i = 0; i < n_cells; ++i) {
            for (int j = 0; j < n_cells; ++j) {
                if (i != j) {
                    cells[i]->add_potentials(cells[j]);
                }
            }
        }
        for (int i = 0; i < n_cells; ++i) {
            cells[i]->update_position(dt_mech);
        }
        if (step == 0) {
            std::cout << "BENCH_B_STEP0_DONE cell0_x=" << cells[0]->position[0] << std::endl;
        }
    }
    std::cout << "BENCH_B_DONE" << std::endl;

    std::vector<std::vector<double>> final_pos(n_cells, std::vector<double>(2, 0.0));
    std::vector<std::vector<double>> final_prev_vel(n_cells, std::vector<double>(2, 0.0));
    std::vector<double> final_pressure(n_cells, 0.0);
    for (int i = 0; i < n_cells; ++i) {
        final_pos[i][0] = cells[i]->position[0];
        final_pos[i][1] = cells[i]->position[1];
        final_prev_vel[i][0] = cells[i]->get_previous_velocity()[0];
        final_prev_vel[i][1] = cells[i]->get_previous_velocity()[1];
        final_pressure[i] = cells[i]->state.simple_pressure;
    }

    // Write exact JSON output
    std::ofstream out(out_path.c_str());
    out << "{\n";
    out << "  \"physicell_version\": \"" << PhysiCell_Version << "\",\n";
    out << "  \"biofvm_version\": \"" << BioFVM_Version << "\",\n";
    out << "  \"biofvm_2d\": {\n";
    out << "    \"nx\": " << nx << ", \"ny\": " << ny << ", \"dx\": " << dx
        << ", \"x_min\": " << x_min << ", \"y_min\": " << y_min
        << ", \"dt\": " << dt_diff << ", \"steps\": " << n_diff_steps
        << ", \"voxel_volume\": " << M.voxels(0).volume << ",\n";
    out << "    \"oxygen\": "; write_2d_matrix(out, o2_mat); out << ",\n";
    out << "    \"chemokine\": "; write_2d_matrix(out, chem_mat); out << ",\n";
    out << "    \"grad_oxygen_x\": "; write_2d_matrix(out, go2_x); out << ",\n";
    out << "    \"grad_oxygen_y\": "; write_2d_matrix(out, go2_y); out << ",\n";
    out << "    \"grad_chemokine_x\": "; write_2d_matrix(out, gch_x); out << ",\n";
    out << "    \"grad_chemokine_y\": "; write_2d_matrix(out, gch_y); out << "\n";
    out << "  },\n";
    out << "  \"mechanics_2d\": {\n";
    out << "    \"n_cells\": " << n_cells << ", \"dt\": " << dt_mech
        << ", \"steps\": " << n_mech_steps << ",\n";
    out << "    \"init_pos\": "; write_2d_matrix(out, init_pos); out << ",\n";
    out << "    \"init_radii\": "; write_1d_vec(out, init_radii); out << ",\n";
    out << "    \"init_c_rep\": "; write_1d_vec(out, init_crep); out << ",\n";
    out << "    \"init_c_adh\": "; write_1d_vec(out, init_cadh); out << ",\n";
    out << "    \"final_pos\": "; write_2d_matrix(out, final_pos); out << ",\n";
    out << "    \"final_prev_vel\": "; write_2d_matrix(out, final_prev_vel); out << ",\n";
    out << "    \"final_pressure\": "; write_1d_vec(out, final_pressure); out << "\n";
    out << "  }\n";
    out << "}\n";
    out.close();

    std::cout << "CPP_PARITY_OK out=" << out_path
              << " o2_center=" << std::setprecision(10) << o2_mat[7][7]
              << " chem_center=" << chem_mat[7][7]
              << " cell0_x=" << final_pos[0][0] << std::endl;
    return 0;
}
