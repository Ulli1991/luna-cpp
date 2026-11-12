// Probe, not a test: L1 of a 2D sound wave after one period, double against float geometry (--precision presets).
// Usage: hydro_wave2d_fp32 <n> <amplitude> <static|moving> <double|geo32|mixed|low> [--out=file.npy]
// wave_error and its helpers copied from src/test/hydro2d_test.cpp, templated on the precision.

#include "finite_volume.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace {

using Exec = Kokkos::DefaultExecutionSpace;
using Memory = Exec::memory_space;
using Box = exact_predicates::BoxN<2>;
using X = Kokkos::View<double* [2], Memory>;
using State = hydro::State<2>;

// Copy of a device view on the host. Used by: most checks below.
template <class V>
auto host(const V& v) {
    auto h = Kokkos::create_mirror_view(v);
    Kokkos::deep_copy(h, v);
    return h;
}

// nx x ny points on cell centres, moved by up to jitter / 2 spacings. Used by: every check below.
X lattice(int nx, int ny, const Box& box, double jitter) {
    X x("x", nx * ny);
    auto h = Kokkos::create_mirror_view(x);
    std::mt19937_64 rng(5);
    std::uniform_real_distribution<double> unit(-0.5, 0.5);
    for (int i = 0; i < nx; ++i)
        for (int j = 0; j < ny; ++j) {
            const double px = (i + 0.5 + jitter * unit(rng)) * box.side[0] / nx;
            const double py = (j + 0.5 + jitter * unit(rng)) * box.side[1] / ny;
            h(i * ny + j, 0) = px - box.side[0] * std::floor(px / box.side[0]);
            h(i * ny + j, 1) = py - box.side[1] * std::floor(py / box.side[1]);
        }
    Kokkos::deep_copy(x, h);
    return x;
}

// The average of f(x, y) over each cell's actual polygon: triangles from the generator to each face, midpoint rule (exact for quadratics).
template <class Mesh>
std::vector<double> cell_averages(const Mesh& mesh, const std::function<double(double, double)>& f) {
    const auto start = host(mesh.cell_face_start()), list = host(mesh.cell_face());
    const auto owner = host(mesh.owner()), neighbour = host(mesh.neighbour());
    const auto area = host(mesh.area()), centroid = host(mesh.face_centroid());
    const auto positions = host(mesh.positions());
    const Box box = mesh.sides();
    std::vector<double> averages(mesh.particles());
    for (int i = 0; i < mesh.particles(); ++i) {
        double sum = 0, total = 0;
        for (int k = start(i); k < start(i + 1); ++k) {
            const int e = list(k), o = owner(e);
            // The face's end points relative to generator i.
            double cx = centroid(e, 0), cy = centroid(e, 1);
            if (o != i)
                for (int a = 0; a < 2; ++a) {
                    const double d = positions(o, a) - positions(i, a);
                    (a ? cy : cx) += d - box.side[a] * std::nearbyint(d / box.side[a]);
                }
            const double hx = -0.5 * area(e, 1), hy = 0.5 * area(e, 0);
            const double ax = cx + hx, ay = cy + hy, bx = cx - hx, by = cy - hy;
            const double twice = std::abs(ax * by - ay * bx);
            const double px = positions(i, 0), py = positions(i, 1);
            sum += 0.5 * twice * (f(px + 0.5 * ax, py + 0.5 * ay) + f(px + 0.5 * bx, py + 0.5 * by) + f(px + cx, py + cy)) / 3;
            total += 0.5 * twice;
        }
        averages[i] = sum / total;
    }
    return averages;
}

template <class P>
int run(int n, double amplitude, hydro::Motion motion, const char* out) {
    using Fv = hydro::FiniteVolume<2, Exec, hydro::HLLC, P>;
    using Mesh = typename Fv::Mesh;
    const hydro::Gas gas{5.0 / 3.0};
    const Box box(1.0);
    const double rho0 = 1, c = 1, p0 = rho0 * c * c / gas.gamma;
    const auto wave = [=](double x, double) {
        const double s = amplitude * std::sin(2 * M_PI * x);
        return State{rho0 * (1 + s), c * s, 0.0, p0 * (1 + gas.gamma * s)};
    };
    Mesh mesh(Exec(), box);
    mesh.update(lattice(n, n, box, 0.0));
    mesh.update_cells();
    Fv fv(Exec(), mesh, gas, 1, hydro::Update::per_face, hydro::Limiter::face_centroid, motion);
    {
        auto q = Kokkos::create_mirror_view(fv.state());
        const auto volume = host(mesh.volume());
        std::vector<double> mean[4];
        for (int v = 0; v < 4; ++v)
            mean[v] = cell_averages(mesh, [&](double x, double y) { return hydro::conserved(wave(x, y), gas)[v]; });
        for (int i = 0; i < mesh.particles(); ++i)
            for (int v = 0; v < 4; ++v) q(i, v) = mean[v][i] * volume(i);
        Kokkos::deep_copy(fv.state(), q);
    }
    double t = 0;
    int steps = 0;
    while (t < 1 - 1e-12) {
        const double dt = std::min(fv.time_step(0.3), 1 - t);
        fv.step(dt);
        t += dt;
        ++steps;
    }
    mesh.update_cells();
    const auto q = host(fv.state());
    const auto volume = host(mesh.volume());
    const auto x = host(mesh.positions());
    const std::vector<double> exact = cell_averages(mesh, [&](double xx, double yy) { return wave(xx, yy)[0]; });
    double error = 0;
    for (int i = 0; i < mesh.particles(); ++i) error += std::abs(q(i, 0) / volume(i) - exact[i]) * volume(i);
    std::printf("wave2d: n=%d amplitude=%g motion=%s steps=%d L1_over_amplitude=%.6e\n", n, amplitude,
                motion == hydro::Motion::moving ? "moving" : "static", steps, error / amplitude);
    if (out[0]) {  // rows: x, y, V, rho, rho exact, Q (4)
        const int m = mesh.particles();
        std::vector<double> rows(static_cast<std::size_t>(m) * 9);
        for (int i = 0; i < m; ++i) {
            double* r = &rows[static_cast<std::size_t>(i) * 9];
            r[0] = x(i, 0), r[1] = x(i, 1), r[2] = volume(i), r[3] = q(i, 0) / volume(i), r[4] = exact[i];
            for (int v = 0; v < 4; ++v) r[5 + v] = q(i, v);
        }
        char header[128];
        int length = std::snprintf(header, sizeof header, "{'descr': '<f8', 'fortran_order': False, 'shape': (%d, 9), }", m);
        while ((10 + length + 1) % 64 != 0) header[length++] = ' ';
        header[length++] = '\n';
        std::ofstream file(out, std::ios::binary);
        file.write("\x93NUMPY\x01\x00", 8);
        const unsigned short size = static_cast<unsigned short>(length);
        file.write(reinterpret_cast<const char*>(&size), 2);
        file.write(header, length);
        file.write(reinterpret_cast<const char*>(rows.data()), static_cast<std::streamsize>(rows.size() * 8));
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    Kokkos::ScopeGuard guard(argc, argv);
    using hydro::Precision;
    const int n = std::stoi(argv[1]);
    const double amplitude = std::stod(argv[2]);
    const hydro::Motion motion = std::strcmp(argv[3], "moving") == 0 ? hydro::Motion::moving : hydro::Motion::static_mesh;
    const std::string p = argv[4];
    const char* out = argc > 5 && std::strncmp(argv[5], "--out=", 6) == 0 ? argv[5] + 6 : "";
    if (p == "double") return run<Precision<>>(n, amplitude, motion, out);
    if (p == "geo32") return run<Precision<float>>(n, amplitude, motion, out);
    if (p == "mixed") return run<Precision<float, void, float, float>>(n, amplitude, motion, out);
    if (p == "low") return run<Precision<float, void, hydro::Half, float, float>>(n, amplitude, motion, out);
    return 2;
}
