// Toy for research_notes/moving_structure_2026-11-18.md, not a solver path: can the mesh update to new positions and the
// hydro's first-pass work (gradient sweep, fluxes and update on the old mesh) share one GPU on two streams?
// Usage: moving_overlap_toy <side> [--warm=20] [--trials=12]
//
// Mesh A carries a moving Sedov-like run (FiniteVolume on stream a); mesh B (stream b) is a second copy of the same
// mesh that toggles between the positions of t^n and t^n+1 of A's next step, so each of its updates does a real step's
// flips. Per trial, each timed after a fence of both streams: H alone on a; M (B's update + update_cells) alone on b;
// H then M; H launched on a and M driven on b right after, both fenced at the end. H restores Q afterwards.
// The pieces of FiniteVolume are reached by making its members public for this file only.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

#include <Kokkos_Core.hpp>

#include "euler.hpp"
#include "precision.hpp"
#include "voronoi_mesh.hpp"
#define private public
#include "finite_volume.hpp"
#undef private
#include "support.hpp"

namespace {

using namespace support;
using FV = hydro::FiniteVolume<3, Exec, hydro::HLLC, hydro::DefaultPrecision<3>>;
using MeshT = FV::Mesh;

std::string flag(int argc, char** argv, const std::string& name, const std::string& fallback) {
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg.rfind(name + "=", 0) == 0) return arg.substr(name.size() + 1);
    }
    return fallback;
}

// As hydro_sedov's morton_order (unit box).
Points morton_order(Points points) {
    auto spread = [](std::uint64_t v) {
        v &= 0x1fffff;
        v = (v | v << 32) & 0x1f00000000ffffULL;
        v = (v | v << 16) & 0x1f0000ff0000ffULL;
        v = (v | v << 8) & 0x100f00f00f00f00fULL;
        v = (v | v << 4) & 0x10c30c30c30c30c3ULL;
        v = (v | v << 2) & 0x1249249249249249ULL;
        return v;
    };
    std::vector<std::pair<std::uint64_t, std::size_t>> keys(points.size());
    for (std::size_t i = 0; i < points.size(); ++i) {
        std::uint64_t key = 0;
        for (int a = 0; a < 3; ++a) key |= spread(static_cast<std::uint64_t>(points[i][a] * (1 << 21))) << a;
        keys[i] = {key, i};
    }
    std::sort(keys.begin(), keys.end());
    Points sorted(points.size());
    for (std::size_t i = 0; i < points.size(); ++i) sorted[i] = points[keys[i].second];
    return sorted;
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

}  // namespace

int main(int argc, char** argv) {
    Kokkos::ScopeGuard kokkos(argc, argv);
    {
        const int side = std::stoi(argv[1]);
        const int warm = std::stoi(flag(argc, argv, "--warm", "20"));
        const int trials = std::stoi(flag(argc, argv, "--trials", "12"));
        const long long n = static_cast<long long>(side) * side * side;
        auto streams = Kokkos::Experimental::partition_space(Exec{}, 1, 1);
        const Exec a = streams[0], b = streams[1];
        const Box box(1.0);
        const Points points = morton_order(make_points_off_grid("jittered", static_cast<int>(n)));
        const auto layout = FV::fast_layout(hydro::Motion::moving);

        MeshT mesh_a(a, box), mesh_b(b, box);
        mesh_a.set_layout(layout);
        mesh_b.set_layout(layout);
        {
            const Positions x = to_device(points);
            mesh_a.update(x);
            mesh_a.update_cells();
            mesh_b.update(x);
            mesh_b.update_cells();
            Kokkos::fence();
        }
        const hydro::Gas gas{5.0 / 3.0};
        FV fv(a, mesh_a, gas, 1, hydro::Update::per_face, hydro::Limiter::face_centroid, hydro::Motion::moving);
        {  // a cold background, the blast in the cells within 2.5 spacings of the centre
            auto Q = Kokkos::create_mirror_view(fv.state());
            const auto x = to_host(mesh_a.positions());
            const auto volume = to_host(mesh_a.volume());
            const double radius = 2.5 / side;
            double deposited = 0;
            for (long long i = 0; i < n; ++i) {
                double r2 = 0;
                for (int c = 0; c < 3; ++c) r2 += (x(i, c) - 0.5) * (x(i, c) - 0.5);
                if (r2 < radius * radius) deposited += volume(i);
            }
            for (long long i = 0; i < n; ++i) {
                double r2 = 0;
                for (int c = 0; c < 3; ++c) r2 += (x(i, c) - 0.5) * (x(i, c) - 0.5);
                const double P = r2 < radius * radius ? (gas.gamma - 1) / deposited : 1e-6;
                const hydro::State<3> u = hydro::conserved(hydro::State<3>{1.0, 0, 0, 0, P}, gas);
                for (int v = 0; v < 5; ++v) Q(i, v) = u[v] * volume(i);
            }
            Kokkos::deep_copy(fv.state(), Q);
        }
        for (int k = 0; k < warm; ++k) fv.step(fv.time_step(0.3));
        a.fence();

        // The next step's start: sweep and dt (as time_step), the snapped w (as keep_centroids), and its positions.
        const double dt = fv.time_step(0.3);
        const FV::Points x0("x0", n), x1("x1", n);
        {
            const auto x = fv.x_, w = fv.w_;
            const auto old = fv.old_centroid_;
            const FV::Geometry geo = fv.geometry_;
            const exact_predicates::BoxN<3> sides = mesh_a.sides();
            Kokkos::parallel_for(
                "toy::targets", Kokkos::RangePolicy<Exec>(a, 0, n), KOKKOS_LAMBDA(int i) {
                    for (int c = 0; c < 3; ++c) {
                        old(i, c) = geo.centroid(i, c);
                        const int k0 = exact_predicates::snap(x(i, c), sides, c), k1 = exact_predicates::snap(x(i, c) + dt * w(i, c), sides, c);
                        x(i, c) = static_cast<double>(k0) * sides.step;
                        w(i, c) = static_cast<double>(exact_predicates::delta(k0, k1, sides.period[c])) * sides.step / dt;
                        x0(i, c) = x(i, c);
                        const double moved = x(i, c) + dt * w(i, c);
                        x1(i, c) = moved - sides.side[c] * Kokkos::floor(moved / sides.side[c]);
                    }
                });
            a.fence();
        }
        mesh_b.update(x0);
        mesh_b.update_cells();
        b.fence();
        const FV::Cells q_saved("q_saved", n);
        Kokkos::deep_copy(a, q_saved, fv.q_);
        a.fence();

        bool forward = true;
        long long flips = 0, updates = 0;
        auto mesh_step = [&] {  // M on stream b: toggles B between t^n and t^n+1
            const voronoi::Report r = mesh_b.update(forward ? x1 : x0);
            mesh_b.update_cells();
            flips += r.flips;
            ++updates;
            forward = !forward;
        };
        auto sweep = [&] {  // the gradient sweep of time_step, launch only
            Kokkos::parallel_for("hydro::sweep", Kokkos::RangePolicy<Exec>(a, 0, n),
                                 FV::Sweep<true, true>{fv.prims_, fv.w_, fv.gradients_, fv.exponents_, fv.geometry_, fv.gas_, fv.limiter_,
                                                       fv.magnitudes_valid_ ? fv.magnitudes_ : FV::Magnitudes()});
        };
        auto pass1 = [&] {  // step_moving's first pass: fluxes and update on the mesh of t^n, launch only
            fv.apply<1>(FV::MovingFlux<false>{{fv.q_, fv.prims_, fv.gradients_, fv.exponents_, fv.w_, fv.geometry_, fv.gas_, 0.0},
                                                       fv.old_centroid_},
                                 0.5 * dt, nullptr);
        };
        auto restore = [&] {
            Kokkos::deep_copy(a, fv.q_, q_saved);
            Kokkos::fence();
        };
        struct Case {
            const char* name;
            bool with_sweep;
        };
        for (const Case c : {Case{"pass1", false}, Case{"sweep+pass1", true}}) {
            auto hydro_work = [&] {
                if (c.with_sweep) sweep();
                pass1();
            };
            std::vector<double> th, tm, ts, tc;
            for (int t = 0; t < trials; ++t) {
                Kokkos::Timer timer;
                restore();
                timer.reset();
                hydro_work();
                a.fence();
                th.push_back(timer.seconds() * 1e3);
                restore();
                timer.reset();
                mesh_step();
                b.fence();
                tm.push_back(timer.seconds() * 1e3);
                restore();
                timer.reset();
                hydro_work();
                a.fence();
                mesh_step();
                b.fence();
                ts.push_back(timer.seconds() * 1e3);
                restore();
                timer.reset();
                hydro_work();
                mesh_step();
                a.fence();
                b.fence();
                tc.push_back(timer.seconds() * 1e3);
            }
            const double h = median(th), m = median(tm), s = median(ts), cc = median(tc);
            std::printf("toy: side=%d case=%s hydro_ms=%.3f mesh_ms=%.3f serial_ms=%.3f concurrent_ms=%.3f saved_ms=%.3f "
                        "saved_of_shorter=%.2f dt=%.3e flips_per_update=%.0f trials=%d\n",
                        side, c.name, h, m, s, cc, s - cc, (s - cc) / std::min(h, m), dt, double(flips) / updates, trials);
        }
    }
    return 0;
}
