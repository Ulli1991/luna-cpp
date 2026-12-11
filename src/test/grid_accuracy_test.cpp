// LUNA's smooth 2D and 3D accuracy tests on the fixed grid (its tests/test_hydro_accuracy_{linear_waves,smooth,lw_smooth,advection_3d}.py).
// The two codes take the same steps, so each error must equal LUNA's to the digits it prints, far tighter than its bounds of 1.3x measured.
// `grid_accuracy_test`: N up to 128 in 1D and 2D, 32 in 3D (CTest); `grid_accuracy_test full`: every N LUNA lists, up to 256^3 (a GPU job).

#include "build_info.hpp"
#include "check.hpp"
#include "grid_finite_volume.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

namespace {

namespace g = hydro::grid;
using Exec = Kokkos::DefaultExecutionSpace;
using Point = std::array<double, 3>;
constexpr double pi = 3.14159265358979323846;

// LUNA prints three digits, so its value is known to 0.5 % at worst.
constexpr double agree = 0.006;

struct Norms {
    double L1 = 0, L2 = 0, Linf = 0;
};

std::string number(double v) {
    char b[32];
    std::snprintf(b, sizeof b, "%.3g", v);
    return b;
}

// numpy.sinc.
double sinc(double x) { return x == 0 ? 1.0 : std::sin(pi * x) / (pi * x); }

// The conserved state at time t from U0, as rows (variable, cell) with z fastest. Periodic; the last step is cut to land on t.
template <int D>
struct Run {
    std::array<int, D> n;
    std::array<double, D> length;
    double gamma;
    g::Limiter limiter;
    std::vector<double> before, after;
    bool reached = false;

    long cells() const { return static_cast<long>(before.size()) / (D + 2); }
};

template <int D, class Riemann>
Run<D> evolve(std::array<int, D> n, std::array<double, D> length, double gamma, g::Limiter limiter, double t_end,
              const std::function<hydro::State<D>(const Point&)>& U0) {
    g::Options o;
    o.limiter = limiter;
    o.boundary = g::Boundary::periodic;
#if defined(KOKKOS_ENABLE_CUDA)
    o.kernel = g::Kernel::cuda;
#endif
    g::GridFiniteVolume<D, Riemann> fv(Exec(), n, length, gamma, o);
    Run<D> r{n, length, gamma, limiter, {}, {}, false};
    r.before.resize((D + 2) * fv.cells());
    auto h = Kokkos::create_mirror_view(fv.state());
    const int n1 = fv.extent(1), n2 = fv.extent(2);
    for (long c = 0; c < fv.cells(); ++c) {
        const long index[3] = {c / (static_cast<long>(n1) * n2), (c / n2) % n1, c % n2};
        Point x{};
        for (int a = 0; a < D; ++a) x[a] = (index[a] + 0.5) * (length[a] / n[a]);
        const hydro::State<D> u = U0(x);
        for (int v = 0; v < D + 2; ++v) h(v, c) = r.before[v * fv.cells() + c] = u[v];
    }
    Kokkos::deep_copy(fv.state(), h);
    fv.refresh();
    double t = 0;
    for (long s = 0; t < t_end * (1 - 1e-13) && s < 1000000; ++s) {
        const double dt = std::min(fv.time_step(), t_end - t);
        if (!(dt > 0)) break;
        fv.step(dt);
        t += dt;
    }
    r.reached = t >= t_end * (1 - 1e-13);
    Kokkos::deep_copy(h, fv.state());
    r.after.assign(h.data(), h.data() + h.size());
    return r;
}

// evolve() with the solver chosen at run time.
template <int D>
Run<D> evolve(bool hll, std::array<int, D> n, std::array<double, D> length, double gamma, g::Limiter limiter, double t_end,
              const std::function<hydro::State<D>(const Point&)>& U0) {
    return hll ? evolve<D, hydro::HLL>(n, length, gamma, limiter, t_end, U0) : evolve<D, hydro::HLLC>(n, length, gamma, limiter, t_end, U0);
}

Norms norms(const std::vector<double>& e) {
    Norms r;
    for (double v : e) {
        r.L1 += std::abs(v);
        r.L2 += v * v;
        r.Linf = std::max(r.Linf, std::abs(v));
    }
    r.L1 /= e.size();
    r.L2 = std::sqrt(r.L2 / e.size());
    return r;
}

// Minus the slope of log(error) against log(N), LUNA's polyfit of degree 1.
double order(const std::vector<int>& n, const std::vector<double>& e) {
    double x = 0, y = 0, xx = 0, xy = 0;
    for (std::size_t i = 0; i < n.size(); ++i) {
        const double a = std::log(n[i]), b = std::log(e[i]);
        x += a, y += b, xx += a * a, xy += a * b;
    }
    const double m = n.size();
    return -(m * xy - x * y) / (m * xx - x * x);
}

// Mass, momentum and energy of a periodic run are conserved to rounding.
template <int D>
double conservation(const Run<D>& r) {
    const long cells = r.cells();
    double worst = 0, mass = 0;
    for (int v = 0; v < D + 2; ++v) {
        long double a = 0, b = 0;
        for (long c = 0; c < cells; ++c) a += r.before[v * cells + c], b += r.after[v * cells + c];
        if (v == 0) mass = std::abs(static_cast<double>(a));
        worst = std::max(worst, static_cast<double>(std::abs(b - a)) / std::max(std::abs(static_cast<double>(a)), mass));
    }
    return worst;
}

// LUNA's measured errors of one case: {N, {L1, L2, Linf}}; a norm LUNA does not give is 0.
using Ladder = std::vector<std::pair<int, Norms>>;

// Runs a ladder up to `top` cells and checks each norm, and the L1 order where three sizes ran, against LUNA's.
void ladder(Check& check, const std::string& name, const Ladder& luna, int top, const std::function<Norms(int)>& error) {
    std::vector<int> n;
    std::vector<double> ours, theirs;
    for (const auto& [size, want] : luna) {
        if (size > top) continue;
        const Norms e = error(size);
        double worst = 0;
        std::string text;
        const std::array<std::array<double, 2>, 3> pairs = {{{e.L1, want.L1}, {e.L2, want.L2}, {e.Linf, want.Linf}}};
        const char* label[3] = {"L1", "L2", "Linf"};
        for (int k = 0; k < 3; ++k) {
            if (pairs[k][1] == 0) continue;
            const double off = std::abs(pairs[k][0] / pairs[k][1] - 1);
            worst = std::isfinite(off) ? std::max(worst, off) : 1e300;
            text += std::string(" ") + label[k] + " " + number(pairs[k][0]) + " (" + number(pairs[k][1]) + ")";
        }
        check.expect(worst < agree, name + " N=" + std::to_string(size) + ", ours (LUNA):" + text + ", largest difference " + number(100 * worst) + " %");
        n.push_back(size);
        ours.push_back(e.L1);
        theirs.push_back(want.L1);
    }
    if (n.size() < 3) return;
    const double a = order(n, ours), b = order(n, theirs);
    check.expect(std::abs(a - b) < 0.01, name + " L1 order " + number(a) + " (LUNA " + number(b) + ")");
}

struct Scheme {
    const char* name;
    bool hll;
    g::Limiter limiter;
};
constexpr Scheme hllc_minmod{"hllc-minmod", false, g::Limiter::minmod}, hll_minmod{"hll-minmod", true, g::Limiter::minmod},
    hllc_mc{"hllc-mc", false, g::Limiter::mc}, hllc_van_leer{"hllc-vanleer", false, g::Limiter::van_leer};

// --- Linear waves: the conserved eigenvector of each mode as exact cell averages, one period; 1D, and oblique on 1 x 1/2 in 2D. ---

enum class Mode { sound_right, sound_left, entropy, shear };

// The state with the wave seeded at eps, after `periods`. Background rho 1, c 1; entropy and shear ride on |v| = 0.5 along the wave.
template <int D>
Run<D> linear_wave(int n, Mode mode, const Scheme& s, double eps, double periods = 1) {
    constexpr double G = 5.0 / 3.0, P0 = 1 / G;
    const bool sound = mode == Mode::sound_right || mode == Mode::sound_left;
    std::array<int, D> cells;
    std::array<double, D> length, k, hat;
    cells[0] = n, length[0] = 1, k[0] = 2 * pi;
    if constexpr (D == 2) cells[1] = n / 2, length[1] = 0.5, k[1] = 4 * pi;
    double kk = 0;
    for (double q : k) kk += q * q;
    kk = std::sqrt(kk);
    double average = 1;
    for (int a = 0; a < D; ++a) {
        hat[a] = k[a] / kk;
        average *= sinc(k[a] * (length[a] / cells[a]) / (2 * pi));
    }
    std::array<double, D> v0{}, dv{};
    double drho = 0, dp = 0;
    for (int a = 0; a < D; ++a) {
        if (!sound) v0[a] = 0.5 * hat[a];
        if (sound) dv[a] = (mode == Mode::sound_right ? 1 : -1) * hat[a];
    }
    if (mode != Mode::shear) drho = 1;
    if (sound) dp = 1;
    if constexpr (D == 2) {
        if (mode == Mode::shear) dv = {-hat[1], hat[0]};
    }
    double v0v0 = 0, v0dv = 0;
    for (int a = 0; a < D; ++a) v0v0 += v0[a] * v0[a], v0dv += v0[a] * dv[a];
    const double period = 2 * pi / kk / (sound ? 1.0 : 0.5);
    return evolve<D>(s.hll, cells, length, G, s.limiter, periods * period, [=](const Point& x) {
        double phase = 0;
        for (int a = 0; a < D; ++a) phase += k[a] * x[a];
        const double w = eps * average * std::sin(phase);
        hydro::State<D> U;
        U[0] = 1 + drho * w;
        for (int a = 0; a < D; ++a) U[1 + a] = v0[a] + (dv[a] + v0[a] * drho) * w;
        U[D + 1] = P0 / (G - 1) + 0.5 * v0v0 + (dp / (G - 1) + 0.5 * v0v0 * drho + v0dv) * w;
        return U;
    });
}

// The part of U(period) - U0 odd in eps, over eps: each norm the largest over the conserved variables.
template <int D>
Norms linear_wave_error(int n, Mode mode, const Scheme& s, double periods = 1) {
    constexpr double eps = 1e-6;
    const Run<D> p = linear_wave<D>(n, mode, s, eps, periods), m = linear_wave<D>(n, mode, s, -eps, periods);
    const long cells = p.cells();
    Norms worst;
    for (int v = 0; v < D + 2; ++v) {
        std::vector<double> e(cells);
        for (long c = 0; c < cells; ++c) {
            const long i = v * cells + c;
            e[c] = ((p.after[i] - p.before[i]) - (m.after[i] - m.before[i])) / (2 * eps);
        }
        const Norms q = norms(e);
        worst = {std::max(worst.L1, q.L1), std::max(worst.L2, q.L2), std::max(worst.Linf, q.Linf)};
    }
    return worst;
}

void linear_waves(Check& check, bool full) {
    const Ladder sound1 = {{32, {0.0225, 0.029, 0.0659}}, {64, {0.00644, 0.00944, 0.0281}}, {128, {0.00176, 0.00304, 0.0117}},
                           {256, {0.000472, 0.000973, 0.00483}}, {512, {0.000125, 0.000311, 0.00197}}};
    const Ladder sound1_mc = {{32, {0.00805, 0.0114, 0.0279}}, {64, {0.00194, 0.00324, 0.0104}}, {128, {0.000435, 0.000918, 0.0038}},
                              {256, {0.000104, 0.000257, 0.00136}}, {512, {2.41e-05, 7.26e-05, 0.000506}}};
    struct Case {
        const char* name;
        Mode mode;
        Scheme scheme;
        Ladder luna;
    };
    const std::vector<Case> one = {
        {"sound right", Mode::sound_right, hllc_minmod, sound1},
        {"sound left", Mode::sound_left, hllc_minmod, sound1},
        {"entropy", Mode::entropy, hllc_minmod,
         {{32, {0.0482, 0.0574, 0.109}}, {64, {0.0148, 0.0196, 0.047}}, {128, {0.00419, 0.0063, 0.0195}}, {256, {0.00115, 0.00201, 0.00798}}, {512, {0.000309, 0.000637, 0.00323}}}},
        {"sound right", Mode::sound_right, hll_minmod, sound1},
        {"sound left", Mode::sound_left, hll_minmod, sound1},
        {"entropy", Mode::entropy, hll_minmod,
         {{32, {0.0764, 0.0991, 0.187}}, {64, {0.0336, 0.0402, 0.0818}}, {128, {0.00941, 0.0129, 0.0345}}, {256, {0.00258, 0.00413, 0.0142}}, {512, {0.000709, 0.00131, 0.00574}}}},
        {"sound right", Mode::sound_right, hllc_mc, sound1_mc},
        {"sound left", Mode::sound_left, hllc_mc, sound1_mc},
        {"entropy", Mode::entropy, hllc_mc,
         {{32, {0.0129, 0.0171, 0.0398}}, {64, {0.00339, 0.0049, 0.0141}}, {128, {0.000797, 0.00137, 0.00496}}, {256, {0.000184, 0.000385, 0.00173}}, {512, {4.37e-05, 0.00011, 0.000651}}}},
    };
    for (const Case& c : one)
        ladder(check, std::string("1D ") + c.name + " " + c.scheme.name, c.luna, full ? 512 : 128,
               [&](int n) { return linear_wave_error<1>(n, c.mode, c.scheme); });

    const Ladder sound2 = {{32, {0.113, 0.148, 0.277}}, {64, {0.0506, 0.0605, 0.123}}, {128, {0.0146, 0.0198, 0.0523}}, {256, {0.00404, 0.00639, 0.0217}}};
    const Ladder sound2_hll = {{32, {0.133, 0.177, 0.321}}, {64, {0.0603, 0.072, 0.143}}, {128, {0.0182, 0.0242, 0.0611}}, {256, {0.00511, 0.00783, 0.0254}}};
    const Ladder sound2_mc = {{32, {0.0423, 0.0566, 0.126}}, {64, {0.0103, 0.0158, 0.0446}}, {128, {0.00231, 0.00437, 0.0156}}, {256, {0.000486, 0.00117, 0.00544}}};
    const std::vector<Case> two = {
        {"sound right", Mode::sound_right, hllc_minmod, sound2},
        {"sound left", Mode::sound_left, hllc_minmod, sound2},
        {"entropy", Mode::entropy, hllc_minmod, {{32, {0.105, 0.137, 0.246}}, {64, {0.047, 0.0556, 0.108}}, {128, {0.0142, 0.0188, 0.046}}, {256, {0.00405, 0.00606, 0.019}}}},
        {"shear", Mode::shear, hllc_minmod, {{32, {0.134, 0.168, 0.282}}, {64, {0.0523, 0.0635, 0.123}}, {128, {0.0185, 0.0234, 0.0532}}, {256, {0.0052, 0.00752, 0.0222}}}},
        {"sound right", Mode::sound_right, hll_minmod, sound2_hll},
        {"sound left", Mode::sound_left, hll_minmod, sound2_hll},
        {"entropy", Mode::entropy, hll_minmod, {{32, {0.255, 0.298, 0.46}}, {64, {0.0811, 0.105, 0.2}}, {128, {0.0361, 0.0429, 0.087}}, {256, {0.0101, 0.0138, 0.0366}}}},
        {"shear", Mode::shear, hll_minmod, {{32, {0.228, 0.266, 0.412}}, {64, {0.0726, 0.0941, 0.179}}, {128, {0.0323, 0.0384, 0.0779}}, {256, {0.00901, 0.0123, 0.0327}}}},
        {"sound right", Mode::sound_right, hllc_mc, sound2_mc},
        {"sound left", Mode::sound_left, hllc_mc, sound2_mc},
        {"entropy", Mode::entropy, hllc_mc, {{32, {0.0444, 0.0555, 0.114}}, {64, {0.0138, 0.017, 0.04}}, {128, {0.00362, 0.00501, 0.014}}, {256, {0.000899, 0.00145, 0.00507}}}},
        {"shear", Mode::shear, hllc_mc, {{32, {0.0302, 0.0447, 0.0964}}, {64, {0.00804, 0.0113, 0.0308}}, {128, {0.00204, 0.00312, 0.0102}}, {256, {0.000483, 0.000853, 0.00342}}}},
    };
    for (const Case& c : two)
        ladder(check, std::string("2D oblique ") + c.name + " " + c.scheme.name, c.luna, full ? 256 : 128,
               [&](int n) { return linear_wave_error<2>(n, c.mode, c.scheme); });

    // The gate can fail: a sound wave stopped at 0.98 of its period is far off LUNA's error.
    const double cut = linear_wave_error<1>(128, Mode::sound_right, hllc_minmod, 0.98).L1;
    check.expect(cut > 2 * 0.00176, "1D sound stopped at 0.98 of a period: L1 " + number(cut) + " (more than twice the 0.00176 of a full one)");
}

// --- Advection on the diagonal and the Gresho vortex, 2D unit box, gamma 5/3, minmod. ---

template <int D>
hydro::State<D> conserved(double rho, const std::array<double, D>& v, double P, double gamma) {
    hydro::State<D> U;
    double vv = 0;
    U[0] = rho;
    for (int a = 0; a < D; ++a) U[1 + a] = rho * v[a], vv += v[a] * v[a];
    U[D + 1] = P / (gamma - 1) + 0.5 * rho * vv;
    return U;
}

// rho(end) - rho(start), over `scale`.
template <int D>
std::vector<double> density_change(const Run<D>& r, double scale = 1) {
    std::vector<double> e(r.cells());
    for (long c = 0; c < r.cells(); ++c) e[c] = (r.after[c] - r.before[c]) / scale;
    return e;
}

void smooth(Check& check, bool full) {
    static constexpr double G = 5.0 / 3.0;  // static: nvcc lets a lambda use it without a capture
    double worst = 0;
    bool reached = true;
    const auto note = [&](const auto& r) {
        worst = std::max(worst, conservation(r));
        reached = reached && r.reached;
    };
    const int top = full ? 256 : 128;
    for (const Scheme& s : {hllc_minmod, hll_minmod}) {
        const std::string tag = std::string(" ") + s.name;
        const auto square = [&](int n) {
            const auto r = evolve<2>(s.hll, {n, n}, {1, 1}, G, s.limiter, 1, [](const Point& x) {
                const bool in = x[0] > 0.25 && x[0] < 0.75 && x[1] > 0.25 && x[1] < 0.75;
                return conserved<2>(in ? 2 : 1, {1, 1}, 1, G);
            });
            note(r);
            return norms(density_change(r));
        };
        const auto sine = [&](int n) {
            const double a = std::pow(std::sin(pi / n) / (pi / n), 2);  // rho as exact cell averages
            const auto r = evolve<2>(s.hll, {n, n}, {1, 1}, G, s.limiter, 1, [a](const Point& x) {
                return conserved<2>(1 + 0.5 * a * std::sin(2 * pi * x[0]) * std::sin(2 * pi * x[1]), {1, 1}, 1, G);
            });
            note(r);
            return norms(density_change(r));
        };
        // Steady; peak speed 1 at Mach 0.1; the error is |v - v(0)|.
        const auto gresho = [&](int n) {
            const auto r = evolve<2>(s.hll, {n, n}, {1, 1}, G, s.limiter, 1, [](const Point& p) {
                const double x = p[0] - 0.5, y = p[1] - 0.5, R = std::sqrt(x * x + y * y), safe = R > 0 ? R : 1, p0 = 1 / (G * 0.1 * 0.1);
                const double v = R < 0.2 ? 5 * R : R < 0.4 ? 2 - 5 * R : 0;
                const double P = R < 0.2 ? p0 + 12.5 * R * R : R < 0.4 ? p0 + 4 + 4 * std::log(5 * R) + 12.5 * R * R - 20 * R : p0 - 2 + 4 * std::log(2.0);
                return conserved<2>(1, {-v * y / safe, v * x / safe}, P, G);
            });
            note(r);
            const long m = r.cells();
            std::vector<double> e(m);
            for (long c = 0; c < m; ++c)
                e[c] = std::hypot(r.after[m + c] / r.after[c] - r.before[m + c] / r.before[c], r.after[2 * m + c] / r.after[c] - r.before[2 * m + c] / r.before[c]);
            return norms(e);
        };
        ladder(check, "2D square advected" + tag,
               s.hll ? Ladder{{64, {0.0786, 0.149, 0}}, {128, {0.0507, 0.119, 0}}} : Ladder{{64, {0.0757, 0.147, 0}}, {128, {0.0489, 0.117, 0}}, {256, {0.0314, 0, 0}}}, top, square);
        ladder(check, "2D sine advected" + tag,
               s.hll ? Ladder{{32, {0.03, 0.0449, 0.151}}, {64, {0.0101, 0.016, 0.0733}}, {128, {0.00315, 0.00514, 0.0325}}}
                     : Ladder{{32, {0.024, 0.035, 0.112}}, {64, {0.00735, 0.0116, 0.0506}}, {128, {0.00233, 0.00368, 0.0214}}, {256, {0.000686, 0, 0}}}, top, sine);
        ladder(check, "2D Gresho vortex, Mach 0.1," + tag,
               s.hll ? Ladder{{32, {0.205, 0.304, 0.792}}, {64, {0.125, 0.177, 0.526}}, {128, {0.0529, 0.0801, 0.292}}}
                     : Ladder{{32, {0.138, 0.166, 0.443}}, {64, {0.0538, 0.0687, 0.246}}, {128, {0.0229, 0.0318, 0.137}}, {256, {0.00955, 0, 0}}}, top, gresho);
    }

    // Liska & Wendroff 2003, sec. 4.1: rho = 1 + 0.2 sin(pi (x + y - t (u + v))) on [0, 2]^2, u = 1, v = -1/2, to t = 4.
    const auto liska = [&](const Scheme& s, int n) {
        const double h = 2.0 / n, a = 0.2 * std::pow(sinc(h / 2), 2);
        const auto r = evolve<2>(s.hll, {n, n}, {2, 2}, 1.4, s.limiter, 4, [a](const Point& x) {
            return conserved<2>(1 + a * std::sin(pi * (x[0] + x[1])), {1, -0.5}, 1, 1.4);
        });
        note(r);
        return norms(density_change(r));  // t (u + v) = 2: one wavelength, so the exact state is the first one
    };
    const std::pair<Scheme, Ladder> lw[] = {
        {hllc_minmod, {{32, {0.0226, 0.0298, 0.0536}}, {64, {0.0101, 0.0119, 0.0232}}, {128, {0.003, 0.00402, 0.00983}}, {256, {0.000843, 0.00129, 0.00404}}}},
        {hll_minmod, {{32, {0.0362, 0.0444, 0.076}}, {64, {0.0135, 0.0163, 0.0331}}, {128, {0.00487, 0.00613, 0.0143}}, {256, {0.00136, 0.00196, 0.00595}}}},
        {hllc_mc, {{32, {0.00252, 0.00402, 0.0103}}, {64, {0.00052, 0.000873, 0.00295}}, {128, {0.000119, 0.000216, 0.000898}}, {256, {2.58e-05, 5.49e-05, 0.00028}}}}};
    for (const auto& [s, luna] : lw)
        ladder(check, std::string("2D Liska-Wendroff smooth ") + s.name, luna, top, [&, &s = s](int n) { return liska(s, n); });
    check.expect(reached, "2D: every run reached its end time");
    check.expect(worst < 1e-12, "2D: largest change of mass, momentum or energy " + number(worst) + " (< 1e-12)");
}

// --- A density wave along the 3D diagonal, one period; p and v stay uniform and rho keeps its x, y, z symmetry. ---

void advection_3d(Check& check, bool full) {
    static constexpr double G = 5.0 / 3.0, amp = 0.2, P0 = 1 / G;
    // LUNA lists L1 to three digits, and L2 and Linf only as bounds.
    const std::pair<Scheme, Ladder> cases[] = {
        {hllc_minmod, {{32, {0.0836, 0, 0}}, {64, {0.0372, 0, 0}}, {128, {0.0102, 0, 0}}, {256, {0.00284, 0, 0}}}},
        {hllc_mc, {{32, {0.0226, 0, 0}}, {64, {0.00549, 0, 0}}, {128, {0.00127, 0, 0}}, {256, {0.000288, 0, 0}}}},
        {hllc_van_leer, {{32, {0.0455, 0, 0}}, {64, {0.0114, 0, 0}}, {128, {0.0027, 0, 0}}, {256, {0.00062, 0, 0}}}},
        {hll_minmod, {{32, {0.0876, 0, 0}}, {64, {0.0398, 0, 0}}, {128, {0.0111, 0, 0}}, {256, {0.00308, 0, 0}}}}};
    for (const auto& [s, luna] : cases) {
        double uniform = 0, symmetry = 0, totals = 0;
        ladder(check, std::string("3D diagonal advection ") + s.name, luna, full ? 256 : 32, [&, &s = s](int n) {
            const auto r = evolve<3>(s.hll, {n, n, n}, {1, 1, 1}, G, s.limiter, 1, [](const Point& x) {
                return conserved<3>(1 + amp * std::sin(2 * pi * (x[0] + x[1] + x[2])), {1, 1, 1}, P0, G);
            });
            totals = std::max(totals, conservation(r));
            const long m = r.cells();
            const double* U = r.after.data();
            for (long c = 0; c < m; ++c) {
                const double rho = U[c], u = U[m + c] / rho, v = U[2 * m + c] / rho, w = U[3 * m + c] / rho;
                const double P = (G - 1) * (U[4 * m + c] - 0.5 * rho * (u * u + v * v + w * w));
                uniform = std::max({uniform, std::abs(P / P0 - 1), std::abs(u - 1), std::abs(v - 1), std::abs(w - 1)});
                const long i = c / (static_cast<long>(n) * n), j = (c / n) % n, k = c % n;
                symmetry = std::max({symmetry, std::abs(rho - U[(j * n + i) * n + k]), std::abs(rho - U[(k * n + j) * n + i])});
            }
            return norms(density_change(r, amp));
        });
        check.expect(uniform < 1e-12 && symmetry < 1e-12 && totals < 1e-12,
                     std::string("3D diagonal advection ") + s.name + ": P and v off uniform by " + number(uniform) + ", rho off its axis symmetry by " +
                         number(symmetry) + ", totals by " + number(totals) + " (each < 1e-12)");
    }
}

}  // namespace

int main(int argc, char** argv) {
    Kokkos::ScopeGuard kokkos(argc, argv);
    luna::print_build_info();
    Check check;
    const bool full = argc > 1 && std::string(argv[1]) == "full";
    linear_waves(check, full);
    smooth(check, full);
    advection_3d(check, full);
    return check.failed() != 0;
}
