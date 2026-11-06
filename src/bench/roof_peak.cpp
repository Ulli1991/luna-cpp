// The A100's roofs, measured: what the roofline plot of hydro_sedov is drawn against.
//
//   roof_peak [fp|stream|chase|all] [--gb=<stream size>] [--chase-gb=<largest chase array>]
//
// fp: FP64 in registers, no memory: FMA, add, multiply, divide and square root on eight
// registers per thread, then the same in FP32. stream: read, copy, triad, write on arrays far larger than L2.
// chase: a random cycle (Sattolo, 256 byte stride, every load depends on the one before)
// on arrays from 64 KiB up: one thread gives the load-to-use latency by level, a million
// threads the random loads per second of the whole GPU. Fences around every kernel; the
// best of `rounds` is printed. Run under ncu it gives the SASS count per operation.
#include <Kokkos_Core.hpp>
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

using Exec = Kokkos::DefaultExecutionSpace;
using Memory = Exec::memory_space;
constexpr int rounds = 5;

template <class Kernel>
double best_seconds(const Kernel& kernel) {
    double best = 1e30;
    for (int r = 0; r < rounds; ++r) {
        Kokkos::fence();
        Kokkos::Timer timer;
        kernel();
        Kokkos::fence();
        best = std::min(best, timer.seconds());
    }
    return best;
}

// Eight accumulators, all live, written once per thread at the end.
template <class T = double, class Op>
void arithmetic(const char* name, long threads, int iterations, double flop_per_op, Op op) {
    Kokkos::View<T*, Memory> sink("roof::sink", threads);
    const double seconds = best_seconds([&] {
        Kokkos::parallel_for(
            name, Kokkos::RangePolicy<Exec>(0, threads), KOKKOS_LAMBDA(long t) {
                T a[8];
                for (int r = 0; r < 8; ++r) a[r] = T(1) + T(1e-6) * static_cast<T>(r) + T(1e-9) * static_cast<T>(t);
                for (int it = 0; it < iterations; ++it)
                    for (int r = 0; r < 8; ++r) a[r] = op(a[r]);
                T sum = 0;
                for (int r = 0; r < 8; ++r) sum += a[r];
                sink(t) = sum;
            });
    });
    const double ops = static_cast<double>(threads) * iterations * 8;
    std::cout << "roof_fp: op=" << name << " ops=" << ops << " s=" << seconds << " Gops_per_s=" << ops / seconds / 1e9
              << " GFLOP_per_s=" << flop_per_op * ops / seconds / 1e9 << "\n";
}

void fp() {
    const long threads = 1L << 22;
    const double m = 0.999999, c = 1e-7;
    arithmetic("roof::fma", threads, 4096, 2, KOKKOS_LAMBDA(double x) { return x * m + c; });
    arithmetic("roof::add", threads, 4096, 1, KOKKOS_LAMBDA(double x) { return x + c; });
    arithmetic("roof::mul", threads, 4096, 1, KOKKOS_LAMBDA(double x) { return x * m; });
    arithmetic("roof::div", threads, 256, 1, KOKKOS_LAMBDA(double x) { return c / x + m; });
    arithmetic("roof::sqrt", threads, 256, 1, KOKKOS_LAMBDA(double x) { return Kokkos::sqrt(x) + c; });
    const float mf = 0.999999f, cf = 1e-7f;
    arithmetic<float>("roof::fma32", threads, 4096, 2, KOKKOS_LAMBDA(float x) { return x * mf + cf; });
    arithmetic<float>("roof::add32", threads, 4096, 1, KOKKOS_LAMBDA(float x) { return x + cf; });
    arithmetic<float>("roof::mul32", threads, 4096, 1, KOKKOS_LAMBDA(float x) { return x * mf; });
}

void stream(double gb) {
    const long n = static_cast<long>(gb * 1e9 / 8) / 3;
    Kokkos::View<double*, Memory> a("roof::a", n), b("roof::b", n), c("roof::c", n);
    Kokkos::parallel_for("roof::init", Kokkos::RangePolicy<Exec>(0, n), KOKKOS_LAMBDA(long i) {
        a(i) = 1;
        b(i) = 2;
        c(i) = 3;
    });
    Kokkos::fence();
    auto print = [&](const char* name, double bytes, double seconds) {
        std::cout << "roof_stream: kernel=" << name << " GB=" << bytes / 1e9 << " s=" << seconds << " TB_per_s=" << bytes / seconds / 1e12 << "\n";
    };
    double sum = 0;
    print("read", 8.0 * n, best_seconds([&] {
        Kokkos::parallel_reduce("roof::read", Kokkos::RangePolicy<Exec>(0, n), KOKKOS_LAMBDA(long i, double& s) { s += a(i); }, sum);
    }));
    print("write", 8.0 * n, best_seconds([&] {
        Kokkos::parallel_for("roof::write", Kokkos::RangePolicy<Exec>(0, n), KOKKOS_LAMBDA(long i) { b(i) = 2.0; });
    }));
    print("copy", 16.0 * n, best_seconds([&] {
        Kokkos::parallel_for("roof::copy", Kokkos::RangePolicy<Exec>(0, n), KOKKOS_LAMBDA(long i) { b(i) = a(i); });
    }));
    const double s = 3.0;
    print("triad", 24.0 * n, best_seconds([&] {
        Kokkos::parallel_for("roof::triad", Kokkos::RangePolicy<Exec>(0, n), KOKKOS_LAMBDA(long i) { a(i) = b(i) + s * c(i); });
    }));
    std::cout << "roof_stream_sum: " << sum << "\n";
}

// Sattolo's shuffle: a single cycle through all slots.
void chase(double largest_gb) {
    constexpr long stride = 64;  // 4-byte slots: 256 bytes between entries
    std::mt19937_64 random(1);
    for (double bytes = 1 << 16; bytes <= largest_gb * 1e9; bytes *= 2) {
        const long slots = static_cast<long>(bytes) / 4, entries = slots / stride;
        Kokkos::View<std::uint32_t*, Memory> next("roof::next", slots);
        auto host = Kokkos::create_mirror_view(next);
        std::vector<std::uint32_t> order(entries);
        for (long e = 0; e < entries; ++e) order[e] = static_cast<std::uint32_t>(e);
        for (long e = entries - 1; e > 0; --e) std::swap(order[e], order[random() % e]);
        for (long e = 0; e < entries; ++e) host(order[e] * stride) = order[(e + 1) % entries] * stride;
        Kokkos::deep_copy(next, host);

        auto run = [&](const char* name, long threads, long hops) {
            Kokkos::View<std::uint32_t*, Memory> sink("roof::sink", threads);
            const double seconds = best_seconds([&] {
                Kokkos::parallel_for(
                    name, Kokkos::RangePolicy<Exec>(0, threads), KOKKOS_LAMBDA(long t) {
                        std::uint32_t p = static_cast<std::uint32_t>((t * 2654435761L) % entries) * stride;
                        for (long h = 0; h < hops; ++h) p = next(p);
                        sink(t) = p;
                    });
            });
            return seconds / (static_cast<double>(threads) * hops);
        };
        const double one = run("roof::chase1", 1, 200000), many = run("roof::chase_many", 1L << 20, 256);
        std::cout << "roof_chase: MiB=" << bytes / (1 << 20) << " ns_per_load_1thread=" << one * 1e9
                  << " G_loads_per_s_all=" << 1e-9 / many << "\n";
    }
}

}  // namespace

int main(int argc, char** argv) {
    Kokkos::ScopeGuard guard(argc, argv);
    std::string mode = "all";
    double gb = 24, chase_gb = 16;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a.rfind("--gb=", 0) == 0) gb = std::stod(a.substr(5));
        else if (a.rfind("--chase-gb=", 0) == 0) chase_gb = std::stod(a.substr(11));
        else mode = a;
    }
    if (mode == "fp" || mode == "all") fp();
    if (mode == "stream" || mode == "all") stream(gb);
    if (mode == "chase" || mode == "all") chase(chase_gb);
}
