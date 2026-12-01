// Checks 1D hydro (uniform, conservation, determinism, inflow, Sod, Shu-Osher, wall cell supply) against exact and LUNA references.
// Drives FiniteVolume<1>::time_step, step, step_and_time_step, supply_cells, set_inflow_spacing (src/hydro/finite_volume_1d.hpp).

#include "build_info.hpp"
#include "check.hpp"
#include "exact_riemann.hpp"
#include "finite_volume_1d.hpp"
#include "luna_1d_values.hpp"
#include "problems_1d.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace {

using Exec = Kokkos::DefaultExecutionSpace;
using Memory = Exec::memory_space;
using Mesh = voronoi::Mesh<1, Exec>;
using State = hydro::State<1>;
template <class Riemann = hydro::HLLC>
using FV = hydro::FiniteVolume<1, Exec, Riemann>;
using Primitives = std::function<State(double)>;

// n cell centres on [0, L], each moved by up to jitter / 2 spacings. Used by: main.
std::vector<double> points(int n, double L, double jitter, unsigned seed) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> unit(-0.5, 0.5);
    std::vector<double> x(n);
    for (int i = 0; i < n; ++i) x[i] = L * (i + 0.5 + jitter * unit(rng)) / n;
    return x;
}

// Loads the points x into mesh. Used by: main.
void build(Mesh& mesh, const std::vector<double>& x) {
    Kokkos::View<double* [1], Memory> v("x", x.size());
    auto h = Kokkos::create_mirror_view(v);
    for (std::size_t i = 0; i < x.size(); ++i) h(i, 0) = x[i];
    Kokkos::deep_copy(v, h);
    mesh.update(v);
}

// Sets Q of each cell from extensive(a, b), its integral over the cell [a, b]. Used by: main.
template <class F>
void set(F& fv, Mesh& mesh, const std::function<State(double, double)>& extensive) {
    mesh.update_cells();
    const auto x = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, mesh.positions());
    const auto c = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, mesh.centroid());
    const auto V = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, mesh.volume());
    auto q = Kokkos::create_mirror_view(fv.state());
    for (int i = 0; i < mesh.particles(); ++i) {
        const State Q = extensive(x(i, 0) + c(i, 0) - 0.5 * V(i), x(i, 0) + c(i, 0) + 0.5 * V(i));
        for (int v = 0; v < 3; ++v) q(i, v) = Q[v];
    }
    Kokkos::deep_copy(fv.state(), q);
}
// Overload: Q from the primitive state W at each cell's midpoint. Used by: main.
template <class F>
void set(F& fv, Mesh& mesh, const Primitives& W, const hydro::Gas& gas) {
    set(fv, mesh, [&](double a, double b) {
        const State U = hydro::conserved(W(0.5 * (a + b)), gas);
        return State{U[0] * (b - a), U[1] * (b - a), U[2] * (b - a)};
    });
}

// A cell's centroid, volume and primitive state, as returned by cells().
struct Cell {
    double x, V;
    State W;
};
// The primitive state of every cell on the host. Used by: main.
template <class F>
std::vector<Cell> cells(const F& fv, Mesh& mesh) {
    mesh.update_cells();
    const auto x = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, mesh.positions());
    const auto c = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, mesh.centroid());
    const auto V = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, mesh.volume());
    const auto q = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, fv.state());
    std::vector<Cell> out;
    for (int i = 0; i < mesh.particles(); ++i)
        out.push_back({x(i, 0) + c(i, 0), V(i), hydro::primitive(State{q(i, 0) / V(i), q(i, 1) / V(i), q(i, 2) / V(i)}, fv.gas())});
    return out;
}
// Sums of mass, momentum and energy over all cells, in long double. Used by: main (conservation checks).
template <class F>
std::array<long double, 3> totals(const F& fv) {
    const auto q = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, fv.state());
    std::array<long double, 3> t{0, 0, 0};
    for (int i = 0; i < fv.cells(); ++i)
        for (int v = 0; v < 3; ++v) t[v] += q(i, v);
    return t;
}

// Runs to time t_end (the last step shortened to land on it); returns the step count. Used by: main.
template <class F>
int run(F& fv, double t_end, double courant, hydro::TimeStep rule) {
    double t = 0;
    int steps = 0;
    while (t < t_end * (1 - 1e-12)) {
        const double dt = std::min(fv.time_step(courant, rule), t_end - t);
        fv.step(dt);
        t += dt;
        ++steps;
    }
    return steps;
}

}  // namespace

int main(int argc, char* argv[]) {
    Kokkos::ScopeGuard kokkos(argc, argv);
    luna::print_build_info();
    Check check;
    const Exec exec;
    const hydro::Gas gas{1.4};
    using hydro::Motion;
    const Motion motions[] = {Motion::static_mesh, Motion::moving};

    // Uniform states stay uniform.
    for (const Motion motion : motions)
        for (int order : {0, 1}) {
            const std::string name = std::string(motion == Motion::moving ? "moving" : "static") + " order " + std::to_string(order);
            {
                Mesh mesh(exec, 1.0);
                build(mesh, points(200, 1.0, 0.8, 1));
                FV<> fv(exec, mesh, gas, order, hydro::Limiter::face_centroid, motion);
                const State W{1.3, 0.7, 0.4};
                set(fv, mesh, [&](double) { return W; }, gas);
                for (int s = 0; s < 20; ++s) fv.step(fv.time_step(0.3));
                double worst = 0;
                for (const Cell& c : cells(fv, mesh))
                    for (int v = 0; v < 3; ++v) worst = std::max(worst, std::abs(c.W[v] - W[v]) / std::abs(W[v]));
                check.expect(worst < 1e-13, "periodic, jittered, " + name + ": a uniform state with bulk velocity stays uniform (" +
                                                sci(worst) + ")");
            }
            {
                Mesh mesh(exec, 2.0, voronoi::Ends::walls);
                build(mesh, points(200, 2.0, 0.8, 2));
                const hydro::Walls walls{hydro::Wall::reflective, hydro::Wall::reflective};
                FV<hydro::HLL> fv(exec, mesh, gas, order, hydro::Limiter::face_centroid, motion, walls);
                const State W{0.8, 0.0, 2.0};
                set(fv, mesh, [&](double) { return W; }, gas);
                for (int s = 0; s < 20; ++s) fv.step(fv.time_step(0.3));
                double worst = 0;
                for (const Cell& c : cells(fv, mesh)) {
                    worst = std::max({worst, std::abs(c.W[0] - W[0]) / W[0], std::abs(c.W[2] - W[2]) / W[2]});
                    worst = std::max(worst, std::abs(c.W[1]) / std::sqrt(gas.gamma * W[2] / W[0]));
                }
                check.expect(worst < 1e-13, "reflective walls, HLL, " + name + ": a uniform state at rest stays at rest (" +
                                                sci(worst) + ")");
            }
        }

    // Conservation of a rough state, and the same bits twice.
    for (const Motion motion : motions)
        for (const bool periodic : {true, false}) {
            const std::string name = std::string(motion == Motion::moving ? "moving" : "static") +
                                     (periodic ? ", periodic" : ", reflective walls");
            auto make = [&](Mesh& mesh, FV<>& fv) {
                std::mt19937_64 rng(5);
                std::uniform_real_distribution<double> unit(-1.0, 1.0);
                std::vector<State> W(300);
                for (State& w : W) w = State{1 + 0.3 * unit(rng), 0.5 * unit(rng), 1 + 0.3 * unit(rng)};
                set(fv, mesh, [&](double a, double b) {
                    const int k = std::min(299, static_cast<int>(150 * (a + b)));  // a blast in the middle
                    State w = W[k];
                    if (std::abs(0.5 * (a + b) - 1.0) < 0.1) w[2] *= 100;
                    const State U = hydro::conserved(w, gas);
                    return State{U[0] * (b - a), U[1] * (b - a), U[2] * (b - a)};
                });
                (void)mesh;
            };
            const hydro::Walls walls{hydro::Wall::reflective, hydro::Wall::reflective};
            const auto ends = periodic ? voronoi::Ends::periodic : voronoi::Ends::walls;
            Mesh mesh(exec, 2.0, ends), again(exec, 2.0, ends);
            build(mesh, points(300, 2.0, 0.8, 3));
            build(again, points(300, 2.0, 0.8, 3));
            FV<> fv(exec, mesh, gas, 1, hydro::Limiter::face_centroid, motion, walls);
            FV<> fv2(exec, again, gas, 1, hydro::Limiter::face_centroid, motion, walls);
            make(mesh, fv);
            make(again, fv2);
            const auto before = totals(fv);
            for (int s = 0; s < 40; ++s) {
                fv.step(fv.time_step(0.3));
                fv2.step(fv2.time_step(0.3));
            }
            const auto after = totals(fv);
            const double mass = double(std::abs(after[0] - before[0]) / before[0]);
            const double energy = double(std::abs(after[2] - before[2]) / before[2]);
            const double momentum = double(std::abs(after[1] - before[1]) / std::sqrt(2 * before[0] * before[2]));
            const bool ok = mass < 1e-14 && energy < 1e-14 && (!periodic || momentum < 1e-14);
            check.expect(ok, name + ": mass " + sci(mass) + ", energy " + sci(energy) +
                                 (periodic ? ", momentum " + sci(momentum) : std::string()) + " conserved over 40 steps");
            const auto a = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, fv.state());
            const auto b = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, fv2.state());
            bool same = true;
            for (std::size_t i = 0; i < a.extent(0); ++i)
                for (int v = 0; v < 3; ++v) same = same && a(i, v) == b(i, v);
            if (motion == Motion::moving) {
                const auto xa = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, fv.positions());
                const auto xb = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, fv2.positions());
                for (std::size_t i = 0; i < xa.extent(0); ++i) same = same && xa(i, 0) == xb(i, 0);
            }
            check.expect(same, name + ": two identical runs give the same bits" +
                                   (motion == Motion::moving ? " (states and positions, " + std::to_string(fv.mesh_stats().rebuilds) +
                                                                   " re-sorts)"
                                                             : std::string()));
        }

    // Inflow: a supersonic state entering from the left stays itself.
    {
        Mesh mesh(exec, 1.0, voronoi::Ends::walls);
        build(mesh, points(100, 1.0, 0.0, 4));
        const State in{2.0, 3.0, 1.0};
        hydro::Walls walls{hydro::Wall::inflow, hydro::Wall::outflow};
        walls.left_inflow = in;
        FV<> fv(exec, mesh, gas, 1, hydro::Limiter::face_centroid, Motion::static_mesh, walls);
        set(fv, mesh, [&](double x) { return x < 0.5 ? in : State{0.5, 0.0, 0.2}; }, gas);
        for (int s = 0; s < 30; ++s) fv.step(fv.time_step(0.3));
        double worst = 0;
        const auto c = cells(fv, mesh);
        for (const Cell& cell : c)
            if (cell.x < 0.3)
                for (int v = 0; v < 3; ++v) worst = std::max(worst, std::abs(cell.W[v] - in[v]) / in[v]);
        check.expect(worst < 1e-12, "inflow wall: the state entering stays the inflow state (" + sci(worst) + ")");
    }

    // Sod (Toro 1) against the exact cell averages at t = 0.25.
    const exact_riemann::Solver sod({1.0, 0.0, 1.0}, {0.125, 0.0, 0.1}, 1.4);
    const double bounds[2][3] = {{0.0063, 0.0097, 0.0047}, {0.0034, 0.0046, 0.0023}};  // LUNA, N = 128, 256
    for (const Motion motion : motions)
        for (const double jitter : {0.0, 0.5})
            for (int k = 0; k < 2; ++k) {
                const int n = 128 << k;
                Mesh mesh(exec, 1.0, voronoi::Ends::walls);
                build(mesh, points(n, 1.0, jitter, 6));
                FV<> fv(exec, mesh, gas, 1, hydro::Limiter::face_centroid, motion, hydro::Walls{});
                set(fv, mesh, [&](double a, double b) {
                    const exact_riemann::Primitive w = sod.average(a, b, 0.5, 1e-12);
                    const State U = hydro::conserved(State{w.rho, w.u, w.p}, gas);
                    return State{U[0] * (b - a), U[1] * (b - a), U[2] * (b - a)};
                });
                const bool moving = motion == Motion::moving;
                const int steps = run(fv, 0.25, moving ? hydro::courant_moving_1d : hydro::courant_static_1d,
                                      moving ? hydro::TimeStep::arepo : hydro::TimeStep::luna);
                double l1[3] = {0, 0, 0};
                const auto c = cells(fv, mesh);
                for (const Cell& cell : c) {
                    const exact_riemann::Primitive e = sod.average(cell.x - 0.5 * cell.V, cell.x + 0.5 * cell.V, 0.5, 0.25);
                    l1[0] += cell.V * std::abs(cell.W[0] - e.rho);
                    l1[1] += cell.V * std::abs(cell.W[1] - e.u);
                    l1[2] += cell.V * std::abs(cell.W[2] - e.p);
                }
                bool ok = true;
                for (int v = 0; v < 3; ++v) ok = ok && l1[v] <= bounds[k][v];
                check.expect(ok, std::string("Sod ") + (moving ? "moving (AREPO dt, 0.4)" : "static (LUNA dt, 0.8)") +
                                     (jitter > 0 ? ", jittered" : ", uniform") + ", N=" + std::to_string(n) + ", " +
                                     std::to_string(steps) + " steps: L1 rho " + sci(l1[0]) + ", u " + sci(l1[1]) + ", p " +
                                     sci(l1[2]) + " within LUNA's bounds");
            }

    // LUNA's final states, MC limiter (our face limiter on a uniform line), HLLC, CFL 0.8.
    {
        struct Case {
            const char* name;
            const double (*values)[3];
            int steps;
        };
        const Case cases[] = {{"sod", luna_sod, luna_steps_sod},
                              {"shu-osher", luna_shu_osher, luna_steps_shu_osher},
                              {"woodward-colella", luna_woodward_colella, luna_steps_woodward_colella}};
        namespace pr = hydro::problems_1d;
        for (const Case& c : cases) {
            const pr::Problem problem = pr::problem(c.name);
            const hydro::Gas gamma14{problem.gamma};
            Mesh mesh(exec, problem.L, voronoi::Ends::walls);
            build(mesh, points(16, problem.L, 0.0, 1));
            FV<> fv(exec, mesh, gamma14, 1, hydro::Limiter::face_centroid, Motion::static_mesh, problem.walls);
            set(fv, mesh, [&](double a, double b) {
                const State U = problem.average(a + problem.origin, b + problem.origin);
                return State{U[0] * (b - a), U[1] * (b - a), U[2] * (b - a)};
            });
            const int steps = run(fv, problem.t_end, 0.8, hydro::TimeStep::luna);
            std::vector<Cell> line = cells(fv, mesh);
            std::sort(line.begin(), line.end(), [](const Cell& a, const Cell& b) { return a.x < b.x; });
            double worst = 0;
            for (int i = 0; i < 16; ++i)
                for (int v = 0; v < 3; ++v) worst = std::max(worst, std::abs(line[i].W[v] - c.values[i][v]) / (1e-3 + std::abs(c.values[i][v])));
            check.expect(steps == c.steps && worst < 1e-12, std::string(c.name) + " at N = 16 equals LUNA's final state over " +
                                                                std::to_string(steps) + " steps (" + sci(worst) + ")");
        }
    }

    // The fused step: static, equal to time_step() + step() to rounding; moving, conserving, the same bits twice, close to the separate kernels.
    for (const Motion motion : motions)
        for (const bool periodic : {true, false}) {
            const std::string name = std::string(motion == Motion::moving ? "moving" : "static") + (periodic ? ", periodic" : ", walls");
            const hydro::Walls walls{hydro::Wall::reflective, hydro::Wall::reflective};
            const auto ends = periodic ? voronoi::Ends::periodic : voronoi::Ends::walls;
            auto rough = [&](FV<>& fv, Mesh& mesh) {
                set(fv, mesh, [&](double a, double b) {
                    const double m = 0.5 * (a + b);
                    const State U = hydro::conserved(State{1.0 + 0.3 * std::sin(9 * m), 0.4 * std::cos(5 * m), std::abs(m - 1) < 0.1 ? 20.0 : 1.0}, gas);
                    return State{U[0] * (b - a), U[1] * (b - a), U[2] * (b - a)};
                });
            };
            Mesh m1(exec, 2.0, ends), m2(exec, 2.0, ends), m3(exec, 2.0, ends);
            build(m1, points(400, 2.0, 0.5, 8));
            build(m2, points(400, 2.0, 0.5, 8));
            build(m3, points(400, 2.0, 0.5, 8));
            FV<> split(exec, m1, gas, 1, hydro::Limiter::face_centroid, motion, walls);
            FV<> fused(exec, m2, gas, 1, hydro::Limiter::face_centroid, motion, walls);
            FV<> again(exec, m3, gas, 1, hydro::Limiter::face_centroid, motion, walls);
            // The kernels' equivalence, not the mesh's adaptation: with the default (Adapt::mass) the two paths adapt after different
            // dt (a split cell's next step is computed again in the fused path), so their meshes differ.
            for (FV<>* fv : {&split, &fused, &again}) fv->set_adapt(hydro::Adapt::off);
            rough(split, m1);
            rough(fused, m2);
            rough(again, m3);
            const auto before = totals(fused);
            for (int k = 0; k < 60; ++k) split.step(split.time_step(0.8, hydro::TimeStep::luna));
            for (FV<>* fv : {&fused, &again}) {
                double dt = fv->time_step(0.8, hydro::TimeStep::luna);
                for (int k = 0; k < 60; ++k) dt = fv->step_and_time_step(dt, 0.8);
            }
            const auto a = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, split.state());
            const auto b = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, fused.state());
            const auto c = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, again.state());
            double difference = 0;
            bool same = true;
            for (std::size_t i = 0; i < a.extent(0); ++i)
                for (int v = 0; v < 3; ++v) {
                    difference = std::max(difference, std::abs(a(i, v) - b(i, v)));
                    same = same && b(i, v) == c(i, v);
                }
            const auto after = totals(fused);
            const double mass = double(std::abs(after[0] - before[0]) / before[0]), energy = double(std::abs(after[2] - before[2]) / before[2]);
            // Moving: the fused next dt takes w - v of t^n, the separate one of t^n+1; w has the gas velocity at the generator (#25), measured 5.6e-4.
            check.expect(same && mass < 1e-14 && energy < 1e-14 && difference < (motion == Motion::moving ? 1.5e-3 : 1e-9),
                         "fused step, " + name + ": differs from time_step() + step() by " + sci(difference) + ", mass " + sci(mass) +
                             ", energy " + sci(energy) + ", the same bits twice");
        }

    // Shu-Osher on a moving mesh without a cell supply: no points cross, regularised or not (unregularised, the grown end cell's neighbour ran into it
    // while points moved with their cells' mean velocity; at the generator's velocity it no longer does, #25).
    {
        namespace pr = hydro::problems_1d;
        const pr::Problem problem = pr::problem("shu-osher");
        const hydro::Gas gamma14{problem.gamma};
        long long sorts[2];
        for (int regularise = 0; regularise < 2; ++regularise) {
            Mesh mesh(exec, problem.L, voronoi::Ends::walls);
            build(mesh, points(1024, problem.L, 0.0, 1));
            FV<> fv(exec, mesh, gamma14, 1, hydro::Limiter::face_centroid, Motion::moving, problem.walls, regularise == 1);
            fv.set_inflow_spacing(0.0);  // the wall supplies no cells, so the end cell grows
            set(fv, mesh, [&](double a, double b) {
                const State U = problem.average(a + problem.origin, b + problem.origin);
                return State{U[0] * (b - a), U[1] * (b - a), U[2] * (b - a)};
            });
            run(fv, problem.t_end, 0.8, hydro::TimeStep::luna);
            sorts[regularise] = mesh.sorts();
        }
        check.expect(sorts[1] == 0 && sorts[0] == 0, "Shu-Osher, moving, N = 1024: points crossed " + std::to_string(sorts[0]) +
                                                        " times unregularised, " + std::to_string(sorts[1]) + " regularised");
    }

    // A wall supplies cells: one split alone conserves and keeps the state.
    {
        Mesh mesh(exec, 1.0, voronoi::Ends::walls);
        std::vector<double> x;
        for (int i = 0; i < 16; ++i) x.push_back(0.4 + 0.02 * i);
        build(mesh, x);
        FV<> fv(exec, mesh, gas, 1, hydro::Limiter::face_centroid, Motion::moving, hydro::Walls{});
        fv.set_inflow_spacing(0.04);
        const Primitives rough = [](double y) { return State{1.0 + 0.5 * std::sin(9 * y), 0.3 - y, 2.0 + std::cos(7 * y)}; };
        set(fv, mesh, rough, gas);
        const auto before = cells(fv, mesh);
        const auto totals_before = totals(fv);
        const bool added = fv.supply_cells();
        const auto after = cells(fv, mesh);
        const auto totals_after = totals(fv);
        double moved = 0, state = 0;
        for (int v = 0; v < 3; ++v) moved = std::max(moved, static_cast<double>(std::abs(totals_after[v] - totals_before[v]) / std::abs(totals_before[v])));
        const std::size_t last_before = before.size() - 1, last_after = after.size() - 1;
        for (int v = 0; v < 3; ++v) {
            state = std::max(state, std::abs(after[before.size() + 0].W[v] / before[0].W[v] - 1));
            state = std::max(state, std::abs(after[0].W[v] / before[0].W[v] - 1));
            state = std::max(state, std::abs(after[last_after].W[v] / before[last_before].W[v] - 1));
            state = std::max(state, std::abs(after[last_before].W[v] / before[last_before].W[v] - 1));
        }
        check.expect(added && fv.cells() == 18 && moved < 1e-15 && state < 1e-14,
                     "a split at each wall: " + std::to_string(fv.cells()) + " cells, totals move by " + sci(moved) + ", both cells keep the old state to " + sci(state));
    }

    // Supersonic inflow from either wall into gas at rest: cells come out as a lattice of the set spacing, the gas behind the shock stays itself.
    for (const bool from_left : {true, false}) {
        const int n = 128;
        Mesh mesh(exec, 1.0, voronoi::Ends::walls);
        build(mesh, points(n, 1.0, 0.0, 4));
        const State in{2.0, from_left ? 3.0 : -3.0, 1.0}, rest{0.5, 0.0, 0.2};
        hydro::Walls walls{hydro::Wall::outflow, hydro::Wall::outflow};
        (from_left ? walls.left : walls.right) = hydro::Wall::inflow;
        (from_left ? walls.left_inflow : walls.right_inflow) = in;
        FV<> fv(exec, mesh, gas, 1, hydro::Limiter::face_centroid, Motion::moving, walls);
        fv.set_adapt(hydro::Adapt::off);  // the wall's own lattice: the default (Adapt::mass) adapts cells there (165 cells, spacing off by 3 %)
        const auto near_wall = [&](double x) { return from_left ? x : 1.0 - x; };
        set(fv, mesh, [&](double x) { return near_wall(x) < 0.5 ? in : rest; }, gas);
        run(fv, 0.1, 0.4, hydro::TimeStep::arepo);
        const auto c = cells(fv, mesh);
        double worst = 0, uneven = 0;
        std::vector<double> xs;
        for (const Cell& cell : c) {
            if (near_wall(cell.x) > 0.3) continue;
            xs.push_back(cell.x);
            for (int v = 0; v < 3; ++v) worst = std::max(worst, std::abs(cell.W[v] - in[v]) / std::abs(in[v]));
        }
        std::sort(xs.begin(), xs.end());
        const double spacing = 1.0 / n;
        for (std::size_t i = 2; i + 2 < xs.size(); ++i) uneven = std::max(uneven, std::abs(xs[i + 1] - xs[i] - spacing) / spacing);
        check.expect(fv.cells() > n + 30 && worst < 1e-12 && uneven < 1e-9 && mesh.sorts() == 0,
                     std::string("inflow from the ") + (from_left ? "left" : "right") + ": " + std::to_string(fv.cells()) + " cells from " + std::to_string(n) +
                         ", the state within " + sci(worst) + ", spacing within " + sci(uneven));
    }

    // Shu-Osher, moving: conservation with the known wall budget, same bits twice, both step paths, a mirrored run gives the mirrored result.
    {
        namespace pr = hydro::problems_1d;
        const pr::Problem problem = pr::problem("shu-osher");
        const hydro::Gas gamma14{pr::gamma_gas};
        const double rhoL = 3.857143, uL = 2.629369, pL = 10.33333, pR = 1.0;
        const double EL = pL / (pr::gamma_gas - 1) + 0.5 * rhoL * uL * uL;
        const int n = 512;
        std::vector<std::vector<Cell>> ends;
        std::vector<int> counts;
        for (int pass = 0; pass < 4; ++pass) {
            const bool mirrored = pass == 2, fixed = pass == 3;  // fixed: the wall holds the state, not the end cell
            Mesh mesh(exec, problem.L, voronoi::Ends::walls);
            build(mesh, points(n, problem.L, 0.0, 1));
            hydro::Walls walls = mirrored ? hydro::Walls{problem.walls.right, problem.walls.left} : fixed ? problem.moving_walls : problem.walls;
            FV<> fv(exec, mesh, gamma14, 1, hydro::Limiter::face_centroid, Motion::moving, walls);
            set(fv, mesh, [&](double a, double b) {
                const double l = mirrored ? problem.L - b : a, r = mirrored ? problem.L - a : b;
                State U = problem.average(l + problem.origin, r + problem.origin);
                if (mirrored) U[1] = -U[1];
                return State{U[0] * (b - a), U[1] * (b - a), U[2] * (b - a)};
            });
            const auto start = totals(fv);
            run(fv, problem.t_end, 0.4, hydro::TimeStep::arepo);
            const auto end = totals(fv);
            if (!mirrored) {
                const double t = problem.t_end;
                const double expected[3] = {rhoL * uL * t, (rhoL * uL * uL + pL - pR) * t, (EL + pL) * uL * t};
                double worst = 0;
                for (int v = 0; v < 3; ++v) worst = std::max(worst, static_cast<double>(std::abs((end[v] - start[v]) - expected[v]) / expected[v]));
                // Zero gradient: the wall's state is the end cell's, which has the rounding of every step.
                check.expect(worst < (fixed ? 1e-12 : 1e-11), std::string("Shu-Osher, moving, N = 512, ") + (fixed ? "fixed inflow" : "zero-gradient wall") +
                                                                  ": totals follow the budget through the walls to " + sci(worst));
                check.expect(fv.cells() > 1.4 * n && fv.cells() < 1.55 * n, "Shu-Osher, moving: " + std::to_string(fv.cells()) + " cells from " + std::to_string(n));
                check.expect(mesh.sorts() == 0, "Shu-Osher, moving: no points cross");
            }
            if (!fixed) {
                ends.push_back(cells(fv, mesh));
                counts.push_back(fv.cells());
            }
        }
        bool twice = counts[0] == counts[1];
        for (std::size_t i = 0; twice && i < ends[0].size(); ++i) twice = ends[0][i].V == ends[1][i].V && ends[0][i].W == ends[1][i].W;
        check.expect(twice, "Shu-Osher, moving: two runs give the same bits, cells added included");
        std::sort(ends[0].begin(), ends[0].end(), [](const Cell& a, const Cell& b) { return a.x < b.x; });
        std::sort(ends[2].begin(), ends[2].end(), [](const Cell& a, const Cell& b) { return a.x > b.x; });
        double worst = counts[0] == counts[2] ? 0 : 1;
        for (std::size_t i = 0; worst < 1 && i < ends[0].size(); ++i) {
            worst = std::max(worst, std::abs(ends[0][i].W[0] - ends[2][i].W[0]));
            worst = std::max(worst, std::abs(ends[0][i].W[1] + ends[2][i].W[1]));
            worst = std::max(worst, std::abs(ends[0][i].W[2] - ends[2][i].W[2]));
        }
        check.expect(worst < 1e-9, "Shu-Osher, moving: from the other wall, the mirror to " + sci(worst));
        // The fused path adds cells as well; its rule is LUNA's, at the head of the moving default.
        Mesh mesh(exec, problem.L, voronoi::Ends::walls);
        build(mesh, points(n, problem.L, 0.0, 1));
        FV<> fv(exec, mesh, gamma14, 1, hydro::Limiter::face_centroid, Motion::moving, problem.walls);
        set(fv, mesh, [&](double a, double b) {
            const State U = problem.average(a + problem.origin, b + problem.origin);
            return State{U[0] * (b - a), U[1] * (b - a), U[2] * (b - a)};
        });
        const auto start = totals(fv);
        double t = 0, next = fv.time_step(0.2, hydro::TimeStep::luna);
        while (t < problem.t_end * (1 - 1e-12)) {
            const double dt = std::min(next, problem.t_end - t);
            next = fv.step_and_time_step(dt, 0.2);
            t += dt;
        }
        const auto end = totals(fv);
        check.expect(std::abs(static_cast<double>(end[0] - start[0]) - rhoL * uL * problem.t_end) < 1e-11 * rhoL * uL && fv.cells() > 1.4 * n,
                     "Shu-Osher, moving, fused: " + std::to_string(fv.cells()) + " cells, mass by the budget");
    }

    // No flow through a wall, no cells: Sod and Woodward-Colella keep their count.
    for (const std::string name : {"sod", "woodward-colella"}) {
        namespace pr = hydro::problems_1d;
        const pr::Problem problem = pr::problem(name);
        const hydro::Gas gamma14{pr::gamma_gas};
        Mesh mesh(exec, problem.L, voronoi::Ends::walls);
        build(mesh, points(256, problem.L, 0.0, 1));
        FV<> fv(exec, mesh, gamma14, 1, hydro::Limiter::face_centroid, Motion::moving, problem.walls);
        set(fv, mesh, [&](double a, double b) {
            const State U = problem.average(a + problem.origin, b + problem.origin);
            return State{U[0] * (b - a), U[1] * (b - a), U[2] * (b - a)};
        });
        run(fv, problem.t_end, 0.4, hydro::TimeStep::arepo);
        check.expect(fv.cells_added() == 0 && fv.cells() == 256 + fv.cells_refined() - fv.cells_removed(),
                     name + ", moving: no cells from the walls (" + std::to_string(fv.cells_refined()) + " refined, " + std::to_string(fv.cells_removed()) +
                         " removed by the default mass criterion)");
    }

    // Derefinement (luna-cpp #30): a removed cell's mass, momentum and energy go to its neighbours; a uniform state stays
    // uniform; a threshold no cell crosses changes no bit.
    {
        const int n = 400;
        Mesh mesh(exec, 1.0);
        build(mesh, points(n, 1.0, 0.95, 7));  // jittered: some cells far narrower than 1 / n
        FV<> fv(exec, mesh, gas, 1, hydro::Limiter::face_centroid, Motion::moving);
        const State W{1.3, 0.7, 0.4};
        set(fv, mesh, [&](double) { return W; }, gas);
        const auto before = totals(fv);
        fv.set_adapt(hydro::Adapt::length);
        fv.set_derefine(0.6 / n);
        for (int s = 0; s < 20; ++s) fv.step(fv.time_step(0.3, hydro::TimeStep::arepo));
        const auto after = totals(fv);
        double drift = 0, worst = 0;
        for (int v = 0; v < 3; ++v) drift = std::max(drift, static_cast<double>(std::abs(after[v] - before[v]) / std::abs(before[v])));
        for (const Cell& c : cells(fv, mesh))
            for (int v = 0; v < 3; ++v) worst = std::max(worst, std::abs(c.W[v] - W[v]) / std::abs(W[v]));
        check.expect(fv.cells_removed() > 0 && fv.cells() == n - fv.cells_removed() && mesh.particles() == fv.cells() && drift < 1e-14 &&
                         worst < 1e-13,
                     "derefinement, periodic, uniform: " + std::to_string(fv.cells_removed()) + " cells removed, totals to " + sci(drift) +
                         ", state to " + sci(worst));
    }
    {
        namespace pr = hydro::problems_1d;
        const pr::Problem problem = pr::problem("sod");
        const hydro::Gas gamma14{pr::gamma_gas};
        // 0: off; 1, 2: length thresholds no cell crosses; 3: mass factors 1e3 and 1e-3, which no cell crosses.
        std::array<std::vector<double>, 4> q;
        for (int k = 0; k < 4; ++k) {
            Mesh mesh(exec, problem.L, voronoi::Ends::walls);
            build(mesh, points(256, problem.L, 0.0, 1));
            FV<> fv(exec, mesh, gamma14, 1, hydro::Limiter::face_centroid, Motion::moving, problem.walls);
            set(fv, mesh, [&](double a, double b) {
                const State U = problem.average(a + problem.origin, b + problem.origin);
                return State{U[0] * (b - a), U[1] * (b - a), U[2] * (b - a)};
            });
            fv.set_adapt(k == 0 ? hydro::Adapt::off : k == 3 ? hydro::Adapt::mass : hydro::Adapt::length);
            if (k == 1) fv.set_derefine(1e-3 * problem.L / 256);
            if (k == 2) fv.set_refine(20 * problem.L / 256);
            if (k == 3) {
                fv.set_adapt_mass(1e3, 1e-3);
                fv.set_mass_bounds(0.12 * problem.L / 256, problem.L / 256, 0, 0);  // no length bound: the default 2 h one splits in Sod
            }
            run(fv, problem.t_end, 0.4, hydro::TimeStep::arepo);
            const auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, fv.state());
            for (int i = 0; i < fv.cells(); ++i)
                for (int v = 0; v < 3; ++v) q[k].push_back(h(i, v));
            if (k == 1) check.expect(fv.cells_removed() == 0, "derefinement, Sod: no cell below 1e-3 h");
            if (k == 2) check.expect(fv.cells_refined() == 0, "refinement, Sod: no cell above 20 h");
            if (k == 3) check.expect(fv.cells_refined() + fv.cells_removed() == 0, "mass, Sod, no length bounds: no cell beyond 1e3 or 1e-3 times its target");
        }
        check.expect(q[0] == q[1], "derefinement, Sod: a threshold no cell crosses gives the same bits as off");
        check.expect(q[0] == q[2], "refinement, Sod: a threshold no cell crosses gives the same bits as off");
        check.expect(q[0] == q[3], "mass, Sod, no length bounds: factors no cell crosses give the same bits as off");
    }
    // Mass, refinement on (the default only removes). A uniform state moving with the mesh keeps each cell's mass, so the test changes it: one
    // step sets the targets, then the density goes to 3 times (every cell above twice its target: they split, the children inheriting
    // the target) and then to 1/9 (below half: cells go). Totals kept, the state uniform, the same cells changed in a second run.
    {
        const int n = 400;
        std::array<long long, 2> changes{};
        for (int run = 0; run < 2; ++run) {
            Mesh mesh(exec, 1.0);
            build(mesh, points(n, 1.0, 0.5, 7));
            FV<> fv(exec, mesh, gas, 1, hydro::Limiter::face_centroid, Motion::moving);
            State W{1.3, 0.7, 0.4};
            set(fv, mesh, [&](double) { return W; }, gas);
            fv.set_adapt_mass(hydro::refine_mass_arepo, hydro::derefine_mass_default);  // refinement on (off by default)
            fv.step(fv.time_step(0.3, hydro::TimeStep::arepo));  // the targets: the masses before this step
            double drift = 0, worst = 0;
            long long added = 0;
            for (const double scale : {3.0, 1.0 / 9.0}) {
                W = State{W[0] * scale, W[1], W[2] * scale};
                set(fv, mesh, [&](double) { return W; }, gas);
                const auto before = totals(fv);
                for (int s = 0; s < 10; ++s) fv.step(fv.time_step(0.3, hydro::TimeStep::arepo));
                const auto after = totals(fv);
                for (int v = 0; v < 3; ++v) drift = std::max(drift, static_cast<double>(std::abs(after[v] - before[v]) / std::abs(before[v])));
                for (const Cell& c : cells(fv, mesh))
                    for (int v = 0; v < 3; ++v) worst = std::max(worst, std::abs(c.W[v] - W[v]) / std::abs(W[v]));
                if (scale > 1) added = fv.cells_refined();
            }
            changes[run] = fv.cells_refined() * 100000 + fv.cells_removed();
            if (run == 0)
                check.expect(fv.adapt() == hydro::Adapt::mass && added > 0 && fv.cells_removed() > 0 &&
                                 fv.cells() == n + fv.cells_refined() - fv.cells_removed() && mesh.particles() == fv.cells() && drift < 1e-14 &&
                                 worst < 1e-13,
                             "mass, periodic, uniform: density x3 adds " + std::to_string(added) + ", then x1/9 removes " +
                                 std::to_string(fv.cells_removed()) + "; totals to " + sci(drift) + ", state to " + sci(worst));
        }
        check.expect(changes[0] == changes[1], "mass: two runs add and remove the same cells");
    }

    // Refinement: the new cells take what lies on their lengths, so the totals are kept and a uniform state stays uniform, with the
    // constant and the linear split; a sine wave, both splits, keeps its totals; refinement and derefinement need a gap.
    for (const bool linear : {false, true}) {
        const std::string split = linear ? "linear" : "constant";
        for (const bool uniform : {true, false}) {
            const int n = 400;
            Mesh mesh(exec, 1.0);
            build(mesh, points(n, 1.0, 0.95, 11));  // jittered: some cells far wider than 1 / n
            FV<> fv(exec, mesh, gas, 1, hydro::Limiter::face_centroid, Motion::moving);
            const State W{1.3, 0.7, 0.4};
            if (uniform)
                set(fv, mesh, [&](double) { return W; }, gas);
            else
                set(fv, mesh, [&](double x) { return State{1.0 + 0.5 * std::sin(2 * M_PI * x), 0.3, 1.0 + 0.2 * std::cos(2 * M_PI * x)}; }, gas);
            const auto before = totals(fv);
            fv.set_adapt(hydro::Adapt::length);
            fv.set_refine(1.3 / n);
            fv.set_split(linear);
            for (int s = 0; s < 20; ++s) fv.step(fv.time_step(0.3, hydro::TimeStep::arepo));
            const auto after = totals(fv);
            double drift = 0, worst = 0;
            for (int v = 0; v < 3; ++v) drift = std::max(drift, static_cast<double>(std::abs(after[v] - before[v]) / std::abs(before[v])));
            if (uniform)
                for (const Cell& c : cells(fv, mesh))
                    for (int v = 0; v < 3; ++v) worst = std::max(worst, std::abs(c.W[v] - W[v]) / std::abs(W[v]));
            check.expect(fv.cells_refined() > 0 && fv.cells() == n + fv.cells_refined() && mesh.particles() == fv.cells() && drift < 1e-14 &&
                             worst < 1e-13,
                         "refinement, periodic, " + split + ", " + (uniform ? "uniform" : "sine") + ": " + std::to_string(fv.cells_refined()) +
                             " cells added, totals to " + sci(drift) + (uniform ? ", state to " + sci(worst) : std::string()));
        }
    }
    {
        Mesh mesh(exec, 1.0);
        build(mesh, points(64, 1.0, 0.0, 1));
        FV<> fv(exec, mesh, gas, 1, hydro::Limiter::face_centroid, Motion::moving);
        fv.set_derefine(0.3 / 64);
        bool refused = false;
        try {
            fv.set_refine(1.0 / 64);
        } catch (const std::invalid_argument&) {
            refused = true;
        }
        check.expect(refused, "refinement: max_volume 1 h with min_volume 0.3 h is refused (no gap of 4)");
        refused = false;
        fv.set_refine(0);  // the refused length stays set; clear it, so only the mass factors are checked
        try {
            fv.set_adapt_mass(1.5, 0.5);
        } catch (const std::invalid_argument&) {
            refused = true;
        }
        check.expect(refused, "mass: refine 1.5 with derefine 0.5 times the target is refused (no gap of 4)");
        refused = false;
        fv.set_adapt_mass(2.0, 0.5);  // back to valid factors, so only the bounds are checked
        try {
            fv.set_mass_bounds(0.12 / 64, 1.5 / 64, 0.03 / 64, 2.0 / 64);
        } catch (const std::invalid_argument&) {
            refused = true;
        }
        check.expect(refused, "mass: removal below 1.5 h with splits above 2 h is refused (a split's children would be removed)");
    }
    return check.failed() != 0;
}
