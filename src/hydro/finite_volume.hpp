#pragma once

#include "euler.hpp"
#include "precision.hpp"
#include "voronoi_mesh.hpp"

#include <Kokkos_Core.hpp>

#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

// Solver stage (D = 2, 3): driver calls time_step() then step(); this class owns Q and turns the voronoi::Mesh<D> into updated Q.
// The state is the extensive Q per cell; the mesh (static or moving) is the only thing taken from voronoi-cpp. Design: docs/design.md.
namespace hydro {

enum class Update { per_cell, per_face };

// Used by: Sweep (limiter). Where the gradient limiter keeps the extrapolated values within the neighbours' range: face centroids, or nowhere.
// minmod and van_leer: the 1D hydro only, LUNA's limiters 0 and 2.
enum class Limiter { face_centroid, none, minmod, van_leer };

enum class Motion { static_mesh, moving };

// The time step rule: AREPO next generation's, or LUNA's (2D, RAMSES): the smallest of courant / sum_d (|v_d - w_d| + c) / dx.
enum class StepRule { arepo, luna };

// Used by: phase_end(), filled by time_step() and step(). Phase times in ms, summed over steps (fenced); per-cell loop: fluxes covers the update too.
struct Timings {
    double primitives = 0, sweep = 0, fluxes = 0, update = 0, drift = 0, mesh = 0, cells = 0;
};

// Used by: move(), mesh_stats(). What the mesh updates of a moving run did, summed over steps.
struct MeshStats {
    long long updates = 0, rebuilds = 0, stuck = 0, host_flips = 0, device_flips = 0, resorts = 0;
};

template <int D, class ExecSpace = Kokkos::DefaultExecutionSpace, class Riemann = HLLC,
          class Precision = hydro::DefaultPrecision<D>>
class FiniteVolume {
public:
    static_assert(D == 2 || D == 3, "hydro::FiniteVolume: D = 1 is finite_volume_1d.hpp");
    static constexpr int V = D + 2;
    using P = Precision;
    using Memory = typename ExecSpace::memory_space;
    using Mesh = voronoi::Mesh<D, ExecSpace, typename P::geometry>;
    using State = hydro::State<D>;
    using Vec = hydro::Vec<D>;
    using G = typename P::gradient;
    using GStore = typename P::gradient_store;
    using FluxStore = typename P::flux;
    static constexpr int gradient_width = row_width<GStore>(V * D);
    using Cells = Kokkos::View<double* [V], Kokkos::LayoutRight, Memory>;
    using Points = Kokkos::View<double* [D], Kokkos::LayoutRight, Memory>;
    using Unmanaged = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
    // Per cell and step, written by primitives(): W = primitive(Q / V), the sound speed, the radius.
    using Prims = Kokkos::View<double* [V + 2], Kokkos::LayoutRight, Memory, Unmanaged>;
    using Gradients = Kokkos::View<GStore* [gradient_width], Kokkos::LayoutRight, Memory, Unmanaged>;
    using Exponents = Kokkos::View<std::uint32_t*, Memory, Unmanaged>;  // FP16 gradients: one byte per group
    using FaceFluxes = Kokkos::View<FluxStore* [V], Kokkos::LayoutRight, Memory, Unmanaged>;

    // AREPO next generation's mesh regularisation, as its Sedov examples set it (docs/design.md).
    static constexpr double cell_shaping_speed = 0.5, cell_max_angle_factor = 2.25;

    // mesh: built, update_cells() done. Static: its geometry must not change. Moving: this object owns the positions.
    // Moving at order 1: MUSCL-Hancock on a moving mesh, step_moving().
    // owner_layout (3D): the lists carry the owner bit (voronoi::Layout::owner_bit), set here if the mesh lacks it. Same bits.
    FiniteVolume(const ExecSpace& exec, Mesh& mesh, const Gas& gas, int order, Update update,
                 Limiter limiter = Limiter::face_centroid, Motion motion = Motion::static_mesh, bool owner_layout = true)
        : exec_(exec), mesh_(&mesh), gas_(gas), order_(order), update_(update), limiter_(limiter), motion_(motion),
          both_meshes_(motion == Motion::moving && order == 1), n_(mesh.particles()) {
        if (order != 0 && order != 1) throw std::invalid_argument("hydro::FiniteVolume: order 0 or 1");
        if constexpr (D == 3) {
            if (owner_layout && !mesh.layout().owner_bit) {
                mesh.set_layout(fast_layout(motion, mesh.layout()));
                mesh.update_cells();
            }
        }
        q_ = Cells("hydro_Q", n_);
        if (order == 0)
            next_ = Cells(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string("hydro_Q_next")), n_);
        if (motion == Motion::moving) {
            x_ = Points(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string("hydro_x")), n_);
            w_ = Points("hydro_w", n_);
            copy_positions();
        }
        if (both_meshes_) {
            held_ = Kokkos::View<char*, Memory>(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string("hydro_cell_rows")), cell_row_bytes() + (fused_ ? prim_bytes() : 0));
            old_centroid_ = Points(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string("hydro_old_centroid")), n_);
        }
        refresh();
        list_others();
    }

    // The other cell of every list entry, so the sweep loads a neighbour's rows one load after its list. Used by: constructor, move().
    void list_others() {
        if (!std::getenv("LUNA_OTHERS")) return;
        const Geometry geo = geometry_;
        const int entries = 2 * faces_;
        if (static_cast<int>(others_.size()) < entries)
            others_ = Kokkos::View<int*, Memory>(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string("hydro_others")), entries + entries / 32);
        const auto others = others_;
        Kokkos::parallel_for(
            "hydro::others", Kokkos::RangePolicy<ExecSpace>(exec_, 0, n_), KOKKOS_LAMBDA(int i) {
                for (int k = geo.start(i); k < geo.start(i + 1); ++k) others(k) = geo.other_at(k, geo.face_at(k), i);
            });
    }

    // The mesh layout the hydro reads fastest: the owner bit, and on a static mesh faces numbered by owner (on a moving mesh
    // that renumbering costs the mesh more than it saves here). Set it before the mesh's first update (faces are numbered there).
    static voronoi::Layout fast_layout(Motion motion, voronoi::Layout layout = {}) {
        layout.owner_bit = true;
        layout.owner_faces = layout.owner_faces || motion == Motion::static_mesh;
        return layout;
    }

    // The extensive conserved state Q(i, v) = (mass, momentum, energy); set it before stepping.
    // A caller may change Q through it, so the primitive rows of the last update are not trusted after this call.
    Cells state() const {
        prims_ready_ = false;
        return q_;
    }
    // Moving: the positions of the mesh-generating points and their velocities.
    Points positions() const { return x_; }
    Points point_velocities() const { return w_; }
    int order() const { return order_; }
    Update update() const { return update_; }
    Motion motion() const { return motion_; }
    const Gas& gas() const { return gas_; }
    const MeshStats& mesh_stats() const { return mesh_stats_; }

    // Host copy of the limited density gradients of the last time_step(), one row per cell; for output.
    Kokkos::View<double**, Kokkos::HostSpace> density_gradients() const {
        Kokkos::View<double**, Kokkos::HostSpace> rows("density_gradients", n_, D);
        if constexpr (P::half) {
            throw std::invalid_argument("density_gradients: not with half-precision gradient rows");
        } else {
            const auto g = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, gradients_);
            for (std::ptrdiff_t i = 0; i < std::ptrdiff_t(n_); ++i)
                for (int a = 0; a < D; ++a) rows(i, a) = g(i, a);
        }
        return rows;
    }
    void set_step_rule(StepRule rule) { rule_ = rule; }

    // Call order of one step (driver):
    //  1. time_step(courant): refresh(), borrow_scratch(), primitives(), sweep() -> dt
    //  2. step(dt): reuses that sweep, then advance<Order>() -> apply() (fluxes, Q update)
    //     or step_moving() when moving at order 1
    //  3. moving only: move() drifts the points and updates the mesh, then refresh()
    // The global time step: the smallest of AREPO next generation's cell time steps, no power-of-two bins. Returns dt.
    // courant: safety factor; timings: if given, the phase times are added. Also runs the sweep the next step() uses.
    double time_step(double courant, Timings* timings = nullptr) {
        timer_.reset();
        refresh();
        borrow_scratch();
        if (!prims_ready_) primitives();
        prims_ready_ = false;
        phase_end(timings, &Timings::primitives);
        const double dt = sweep(courant);
        swept_ = true;
        phase_end(timings, &Timings::sweep);
        return dt;
    }

    // One step of length dt with the gradients of the last time_step() (swept again if there was none since the last step).
    // Used by: the driver after time_step(); calls advance(), step_moving(), move().
    void step(double dt, Timings* timings = nullptr) {
        timer_.reset();
        refresh();
        if (!swept_) {
            borrow_scratch();
            if (!prims_ready_) primitives();
            prims_ready_ = false;
            phase_end(timings, &Timings::primitives);
            sweep(1.0);
            phase_end(timings, &Timings::sweep);
        }
        swept_ = false;
        if (both_meshes_) {
            step_moving(dt, timings);
            return;
        }
        if (order_ == 1)
            advance<1>(dt, timings);
        else
            advance<0>(dt, timings);
        if (motion_ == Motion::moving) move(dt, timings);
    }

    // Face sides of the last step that took the cell's state because the extrapolated one was not physical.
    // Read back from the device here, so the flux passes need no fence of their own.
    long long fallbacks() const {
        long long first = 0, second = 0;
        Kokkos::deep_copy(exec_, first, fallbacks_[0]);
        Kokkos::deep_copy(exec_, second, fallbacks_[1]);
        exec_.fence();
        return first + second;
    }

    // The radius of a sphere (D = 3) or circle (D = 2) of volume v. Used by: primitives().
    KOKKOS_INLINE_FUNCTION static double radius(double v) {
        if constexpr (D == 3)
            return Kokkos::cbrt(v * (3.0 / (4.0 * M_PI)));
        else
            return Kokkos::sqrt(v * (1.0 / M_PI));
    }
    // The size of a face of area (2D: length) |A| in AREPO's face angle. Used by: Sweep (moving mesh regularisation).
    KOKKOS_INLINE_FUNCTION static double face_angle(double area) {
        if constexpr (D == 3)
            return Kokkos::sqrt(area / M_PI);
        else
            return 0.5 * area;
    }

    // Snapshot of the mesh arrays and per-face/per-cell accessors (float face rows are rounded once by the mesh, read as double).
    // Used by: Sweep, FaceStep, FaceFlux, apply(), primitives(); rebuilt by refresh().
    struct Geometry {
        static constexpr bool float_rows = Mesh::float_rows;
        Kokkos::View<const int*, Memory> owner, neighbour, start, face;
        typename Mesh::Rows area, face_centroid, centroid;
        typename Mesh::FaceRows rows;
        Kokkos::View<const double*, Memory> volume;
        typename Mesh::Positions positions;
        exact_predicates::BoxN<D> box;
        bool bit = false;  // list entries carry the owner bit (voronoi::Layout::owner_bit)

        template <class Rows>
        KOKKOS_INLINE_FUNCTION Vec row(const Rows& v, int i) const {
            return make_vec<D>([&](int a) { return v(i, a); });
        }
        // The conserved state of cell i per unit volume.
        KOKKOS_INLINE_FUNCTION State per_volume(const Cells& q, int i) const {
            const double inv = 1.0 / volume(i);
            return make_state<D>([&](int v) { return q(i, v) * inv; });
        }
        // Nearest image of generator j seen from generator i.
        KOKKOS_INLINE_FUNCTION Vec separation(int i, int j) const {
            return make_vec<D>(
                [&](int a) { return tet_mesh::wrap(positions(j, a) - positions(i, a), box.side[a], box.inverse[a]); });
        }
        KOKKOS_INLINE_FUNCTION int owner_of(int f) const {
            if constexpr (float_rows)
                return Kokkos::bit_cast<int>(rows(f, 6));
            else
                return owner(f);
        }
        KOKKOS_INLINE_FUNCTION int neighbour_of(int f) const {
            if constexpr (float_rows)
                return Kokkos::bit_cast<int>(rows(f, 7));
            else
                return neighbour(f);
        }
        KOKKOS_INLINE_FUNCTION Vec area_of(int f) const {
            if constexpr (float_rows)
                return make_vec<D>([&](int a) { return static_cast<double>(rows(f, a)); });
            else
                return row(area, f);
        }
        KOKKOS_INLINE_FUNCTION Vec face_centroid_of(int f) const {
            if constexpr (float_rows)
                return make_vec<D>([&](int a) { return static_cast<double>(rows(f, 3 + a)); });
            else
                return row(face_centroid, f);
        }
        // Both loads issued at once (no dependent second load).
        KOKKOS_INLINE_FUNCTION int other(int f, int i) const {
            const int o = owner_of(f), n = neighbour_of(f);
            return o == i ? n : o;
        }
        // List entry k of cell i: its face, whether i owns it, the other cell (one load with the mesh's owner bit).
        KOKKOS_INLINE_FUNCTION int face_at(int k) const { return tet_mesh::list_face(face(k)); }
        KOKKOS_INLINE_FUNCTION bool owned_at(int k, int f, int i) const { return bit ? face(k) >= 0 : owner_of(f) == i; }
        KOKKOS_INLINE_FUNCTION int other_at(int k, int f, int i) const {
            if (!bit) return other(f, i);
            return face(k) >= 0 ? neighbour_of(f) : owner_of(f);
        }
        // Face centroid of face f relative to the centroid of cell i (a side of f).
        KOKKOS_INLINE_FUNCTION Vec face_offset(int f, int i) const {
            const int o = owner_of(f);
            const Vec relative = o == i ? face_centroid_of(f) : face_centroid_of(f) + separation(i, o);
            return relative - row(centroid, i);
        }
    };

    // Public only because CUDA device lambdas may not be defined in private member functions.

    // Fences and adds the elapsed time to Timings::*part. Used by: time_step(), step(), move(), apply().
    void phase_end(Timings* timings, double Timings::*part) {
        if (!timings) return;
        exec_.fence();
        timings->*part += timer_.seconds() * 1e3;
        timer_.reset();
    }

    // The positions start from the mesh's snapped ones. Used by: the constructor (moving).
    void copy_positions() {
        const auto from = mesh_->positions();
        const auto x = x_;
        Kokkos::parallel_for(
            "hydro::positions", Kokkos::RangePolicy<ExecSpace>(exec_, 0, n_), KOKKOS_LAMBDA(int i) {
                for (int a = 0; a < D; ++a) x(i, a) = from(i, a);
            });
    }

    // The mesh's current arrays (an update may reallocate them). Used by: constructor, time_step(), step(), move().
    void refresh() {
        const Mesh& mesh = *mesh_;
        faces_ = mesh.faces();
        geometry_ = {mesh.owner(),     mesh.neighbour(), mesh.cell_face_start(), mesh.cell_face(),
                     mesh.area(),      mesh.face_centroid(), mesh.centroid(),    mesh.face_rows(),
                     mesh.volume(),    mesh.positions(),  mesh.sides()};
        if constexpr (D == 3) geometry_.bit = mesh.layout().owner_bit;
    }

    // Sizes of the per-cell rows, each part on a 32-byte boundary. Used by: borrow_scratch(), the constructor.
    static constexpr std::size_t sectors(std::size_t bytes) { return (bytes + 31) / 32 * 32; }
    std::size_t prim_bytes() const { return sectors(sizeof(double) * (V + 2) * static_cast<std::size_t>(n_)); }
    std::size_t gradient_bytes() const { return order_ == 1 ? sizeof(GStore) * gradient_width * static_cast<std::size_t>(n_) : 0; }
    std::size_t exponent_bytes() const { return order_ == 1 && P::half ? sectors(sizeof(std::uint32_t) * static_cast<std::size_t>(n_)) : 0; }
    std::size_t cell_row_bytes() const { return prim_bytes() + gradient_bytes() + exponent_bytes(); }

    // Primitive, gradient (and FP16 exponent), then face flux rows in the mesh's scratch, 32-byte aligned; a moving step keeps the cell rows in held_.
    // Used by: time_step(), step(), step_moving(); must precede primitives().
    void borrow_scratch() {
        const std::size_t flux_bytes =
            update_ == Update::per_face && !fused_ ? sizeof(FluxStore) * V * static_cast<std::size_t>(faces_) : 0;
        const bool held = both_meshes_;
        char* base = held ? held_.data() : mesh_->scratch(cell_row_bytes() + flux_bytes).data();
        char* fluxes = held ? mesh_->scratch(flux_bytes).data() : base + cell_row_bytes();
        prims_ = Prims(reinterpret_cast<double*>(held && prim_slot_ ? base + cell_row_bytes() : base), n_);
        base += prim_bytes();
        if (order_ == 1) gradients_ = Gradients(reinterpret_cast<GStore*>(base), n_);
        if (exponent_bytes() > 0) exponents_ = Exponents(reinterpret_cast<std::uint32_t*>(base + gradient_bytes()), n_);
        if (update_ == Update::per_face) flux_ = FaceFluxes(reinterpret_cast<FluxStore*>(fluxes), faces_);
    }

    // Stage 1 of a step: per-cell W, sound speed, radius into prims_. Used by: time_step(), step(); feeds sweep().
    void primitives() {
        const auto q = q_;
        const auto prim = prims_;
        const Geometry geo = geometry_;
        const Gas gas = gas_;
        Kokkos::parallel_for(
            "hydro::primitives", Kokkos::RangePolicy<ExecSpace>(exec_, 0, n_), KOKKOS_LAMBDA(int i) {
                const State W = primitive(geo.per_volume(q, i), gas);
                for (int v = 0; v < V; ++v) prim(i, v) = W[v];
                prim(i, V) = sound_speed(W, gas);
                prim(i, V + 1) = radius(geo.volume(i));
            });
    }
    // W of cell i from prims_. Used by: Sweep, FaceFlux::side(), MovingFlux.
    KOKKOS_INLINE_FUNCTION static State primitive_row(const Prims& prim, int i) {
        return make_state<D>([&](int v) { return prim(i, v); });
    }

    // The sweep of time_step(), one thread per cell: the point velocity (moving), then the limited least-squares gradients (order 1).
    // Reads prims_; writes gradients_/exponents_ (read by FaceFlux::gradient()) and w_ (read by face_velocity()). Used by: sweep().
    template <bool Moving, bool Grad>
    struct Sweep {
        Prims prim;
        Points w;
        Gradients g;
        Exponents exponents;
        Geometry geo;
        Gas gas;
        Limiter limiter;
        Kokkos::View<const int*, Memory> others;  // the other cell of each list entry, or empty

        KOKKOS_INLINE_FUNCTION void operator()(int i) const {
            constexpr bool exact = std::is_same_v<G, double>;
            const State Wi = primitive_row(prim, i);
            double surface = 0, smallest_face = Kokkos::Experimental::infinity_v<double>, max_angle = 0;
            Gradient<D, G> grad;
            // The neighbours' range: W_j, or W_j - W_i in reduced precision (rounded once).
            G lo[V], hi[V];
            for (int v = 0; v < V; ++v) {
                grad[v] = hydro::Vec<D, G>{};
                lo[v] = Kokkos::Experimental::finite_max_v<G>;
                hi[v] = -Kokkos::Experimental::finite_max_v<G>;
            }
            // The normal equations M x = b, summed here and solved after the loop.
            constexpr int U = D + 1;
            G M[U][U] = {};
            G b[V][U] = {};
            const Vec centroid = geo.row(geo.centroid, i);
            for (int k = geo.start(i); k < geo.start(i + 1); ++k) {
                const int f = geo.face_at(k), j = others.size() ? others(k) : geo.other_at(k, f, i);
                const State Wj = primitive_row(prim, j);
                const Vec d = geo.separation(i, j);
                const Vec a = geo.area_of(f);
                const double magnitude = Kokkos::sqrt(dot(a, a));
                surface += magnitude;
                smallest_face = Kokkos::fmin(smallest_face, magnitude);
                if constexpr (Moving) max_angle = Kokkos::fmax(max_angle, face_angle(magnitude) / (0.5 * Kokkos::sqrt(dot(d, d))));
                if constexpr (Grad) {
                    G X[U];
                    const Vec between = d + geo.row(geo.centroid, j) - centroid;
                    X[0] = 1;
                    for (int p = 1; p < U; ++p) X[p] = static_cast<G>(between[p - 1]);
                    const G w = static_cast<G>(magnitude);
                    for (int p = 0; p < U; ++p)
                        for (int s = p; s < U; ++s) M[p][s] += w * X[p] * X[s];
                    for (int v = 0; v < V; ++v) {
                        const double dW = Wj[v] - Wi[v];
                        for (int p = 0; p < U; ++p) b[v][p] += w * X[p] * static_cast<G>(dW);
                        const G value = exact ? static_cast<G>(Wj[v]) : static_cast<G>(dW);
                        lo[v] = Kokkos::fmin(lo[v], value);
                        hi[v] = Kokkos::fmax(hi[v], value);
                    }
                }
            }
            // Rare: a face below 1e-6 of the surface does not count for the range or the limiter.
            const double tiny = 1e-6 * surface;
            const bool any_tiny = smallest_face < tiny;
            if constexpr (Grad) {
                if (any_tiny) neighbour_range(i, Wi, tiny, lo, hi);
            }
            if constexpr (Grad) solve(M, b, grad);
            if constexpr (Moving) point_velocity(i, Wi, max_angle);
            if constexpr (Grad) {
                for (int k = geo.start(i); k < geo.start(i + 1); ++k) {
                    if (limiter == Limiter::none) break;
                    const int f = geo.face_at(k);
                    if (any_tiny) {
                        const Vec a = geo.area_of(f);
                        if (Kokkos::sqrt(dot(a, a)) < tiny) continue;
                    }
                    limit(Wi, cast<G>(geo.face_offset(f, i)), lo, hi, grad);
                }
                store(i, grad);
            }
        }

        // AREPO next generation's point velocity: the gas velocity plus a drift to the centroid when a face angle is large.
        KOKKOS_INLINE_FUNCTION void point_velocity(int i, const State& Wi, double max_angle) const {
            double fraction = 0;
            if (max_angle > 0.75 * cell_max_angle_factor)
                fraction = max_angle > cell_max_angle_factor
                               ? cell_shaping_speed
                               : cell_shaping_speed * (max_angle - 0.75 * cell_max_angle_factor) / (0.25 * cell_max_angle_factor);
            Vec wi = velocity(Wi);
            const Vec c = geo.row(geo.centroid, i);  // centroid - generator = -dx of AREPO
            const double cd = Kokkos::sqrt(dot(c, c));
            if (cd > 0 && fraction > 0) wi = wi + c * (fraction * prim(i, V) / cd);
            for (int a = 0; a < D; ++a) w(i, a) = wi[a];
        }
        // The limiter at one face point rg (offset from the centroid): scales grad so W_i + grad . rg stays in [lo, hi].
        KOKKOS_INLINE_FUNCTION static void limit(const State& Wi, const hydro::Vec<D, G>& rg, const G (&lo)[V], const G (&hi)[V],
                                                 Gradient<D, G>& grad) {
            for (int v = 0; v < V; ++v) limit_one(Wi[v], rg, lo[v], hi[v], grad[v]);
        }
        // The limiter of one variable: Wi, lo, hi and g are W_i, the bounds and the gradient of that variable.
        KOKKOS_INLINE_FUNCTION static void limit_one(double Wi, const hydro::Vec<D, G>& rg, G lo, G hi, hydro::Vec<D, G>& g) {
            constexpr bool exact = std::is_same_v<G, double>;
            const G dp = dot(g, rg);
            if constexpr (exact) {
                if (dp > 0 && Wi + dp > hi)
                    g = g * (hi > Wi ? (hi - Wi) / dp : 0.0);
                else if (dp < 0 && Wi + dp < lo)
                    g = g * (lo < Wi ? (lo - Wi) / dp : 0.0);
            } else {
                if (dp > 0 && dp > hi)
                    g = g * (hi > 0 ? hi / dp : G(0));
                else if (dp < 0 && dp < lo)
                    g = g * (lo < 0 ? lo / dp : G(0));
            }
        }

        // The neighbours' range without the faces below tiny.
        KOKKOS_FUNCTION void neighbour_range(int i, const State& Wi, double tiny, G (&lo)[V], G (&hi)[V]) const {
            constexpr bool exact = std::is_same_v<G, double>;
            for (int v = 0; v < V; ++v) {
                lo[v] = Kokkos::Experimental::finite_max_v<G>;
                hi[v] = -Kokkos::Experimental::finite_max_v<G>;
            }
            for (int k = geo.start(i); k < geo.start(i + 1); ++k) {
                const int f = geo.face_at(k), j = geo.other_at(k, f, i);
                const Vec a = geo.area_of(f);
                if (Kokkos::sqrt(dot(a, a)) < tiny) continue;
                const State Wj = primitive_row(prim, j);
                for (int v = 0; v < V; ++v) {
                    const G value = exact ? static_cast<G>(Wj[v]) : static_cast<G>(Wj[v] - Wi[v]);
                    lo[v] = Kokkos::fmin(lo[v], value);
                    hi[v] = Kokkos::fmax(hi[v], value);
                }
            }
        }

        // The gradient part of the fit: M x_v = b_v for every variable, M = L L^T by Cholesky once.
        template <int U>
        KOKKOS_INLINE_FUNCTION static void solve(const G (&M)[U][U], const G (&b)[V][U], Gradient<D, G>& grad) {
            G L[U][U] = {};
            for (int p = 0; p < U; ++p) {
                for (int s = 0; s <= p; ++s) {
                    G sum = M[s][p];
                    for (int m = 0; m < s; ++m) sum -= L[p][m] * L[s][m];
                    L[p][s] = p == s ? Kokkos::sqrt(sum) : sum / L[s][s];
                }
            }
            for (int v = 0; v < V; ++v) {
                G z[U], x[U];
                for (int p = 0; p < U; ++p) {
                    G sum = b[v][p];
                    for (int m = 0; m < p; ++m) sum -= L[p][m] * z[m];
                    z[p] = sum / L[p][p];
                }
                for (int p = U - 1; p >= 0; --p) {
                    G sum = z[p];
                    for (int m = p + 1; m < U; ++m) sum -= L[m][p] * x[m];
                    x[p] = sum / L[p][p];
                }
                for (int a = 0; a < D; ++a) grad[v][a] = x[1 + a];
            }
        }

        // The row of cell i; FP16: each group (rho, v, P) is scaled by 2^k to put its largest component in [2^14, 2^15).
        KOKKOS_INLINE_FUNCTION void store(int i, const Gradient<D, G>& grad) const {
            if constexpr (P::half) {
                float largest[3] = {0, 0, 0};
                for (int v = 0; v < V; ++v)
                    for (int a = 0; a < D; ++a) {
                        const int group = half::group<D>(D * v + a);
                        largest[group] = Kokkos::fmax(largest[group], Kokkos::fabs(grad[v][a]));
                    }
                int k[3];
                float scale[3];
                for (int s = 0; s < 3; ++s) {
                    k[s] = half::group_exponent(largest[s]);
                    scale[s] = half::power_of_two(k[s]);
                }
                for (int v = 0; v < V; ++v)
                    for (int a = 0; a < D; ++a) g(i, D * v + a) = half::from_float(grad[v][a] * scale[half::group<D>(D * v + a)]);
                exponents(i) = static_cast<std::uint32_t>(static_cast<std::uint8_t>(static_cast<std::int8_t>(k[0]))) |
                               static_cast<std::uint32_t>(static_cast<std::uint8_t>(static_cast<std::int8_t>(k[1]))) << 8 |
                               static_cast<std::uint32_t>(static_cast<std::uint8_t>(static_cast<std::int8_t>(k[2]))) << 16;
            } else {
                for (int v = 0; v < V; ++v)
                    for (int a = 0; a < D; ++a) g(i, D * v + a) = grad[v][a];
            }
        }
    };

    // Sweep at order 1 by teams: T threads gather T list entries at a time into shared slots, then each sum of the fit (an
    // entry of M or b, a bound) is one thread's loop over the cell's entries in list order, as in Sweep, so the bits are Sweep's.
    // Used by: sweep(); one thread walking its list waits on dependent loads.
    template <bool Moving>
    struct TeamSweep {
        using Team = typename Kokkos::TeamPolicy<ExecSpace>::member_type;
        using Shared = typename ExecSpace::scratch_memory_space;
        static constexpr int U = D + 1, NM = U * (U + 1) / 2, NG = NM + V * U + 2 * V, ND = 3;
        using Doubles = Kokkos::View<double*, Shared, Unmanaged>;
        using Rows = Kokkos::View<double* [V], Kokkos::LayoutRight, Shared, Unmanaged>;
        using GRows = Kokkos::View<G* [D], Kokkos::LayoutRight, Shared, Unmanaged>;
        using GSums = Kokkos::View<G**, Kokkos::LayoutRight, Shared, Unmanaged>;
        using DSums = Kokkos::View<double**, Kokkos::LayoutRight, Shared, Unmanaged>;
        using Ints = Kokkos::View<int*, Shared, Unmanaged>;
        Sweep<Moving, true> s;
        int T, C, n;

        static std::size_t shmem(int T, int C) {
            return 2 * Doubles::shmem_size(T) + Rows::shmem_size(T) + 2 * GRows::shmem_size(T) + GSums::shmem_size(C, NG) +
                   DSums::shmem_size(C, ND) + Ints::shmem_size(C + 1) + GSums::shmem_size(C, V * D);
        }
        // Row p and column q of the fit's sum a < NM (upper triangle of M, row by row).
        KOKKOS_INLINE_FUNCTION static void pair(int a, int& p, int& q) {
            p = 0;
            while (a >= U - p) a -= U - p++;
            q = p + a;
        }

        KOKKOS_INLINE_FUNCTION void operator()(const Team& team) const {
            constexpr bool exact = std::is_same_v<G, double>;
            constexpr G largest = Kokkos::Experimental::finite_max_v<G>;
            const Geometry& geo = s.geo;
            const Doubles mag(team.team_scratch(0), T), angle(team.team_scratch(0), T);
            const Rows Wj(team.team_scratch(0), T);
            const GRows between(team.team_scratch(0), T), offset(team.team_scratch(0), T);
            const int t = team.team_rank(), c0 = team.league_rank() * C, nc = Kokkos::min(C, n - c0);
            const GSums gs(team.team_scratch(0), C, NG), grads(team.team_scratch(0), C, V * D);
            const DSums ds(team.team_scratch(0), C, ND);
            const Ints start(team.team_scratch(0), C + 1);
            for (int c = t; c <= nc; c += T) start(c) = geo.start(c0 + c);
            for (int a = t; a < nc * NG; a += T) {
                const int r = a % NG - NM - V * U;
                gs(a / NG, a % NG) = r < 0 ? G(0) : r < V ? largest : -largest;
            }
            for (int a = t; a < nc * ND; a += T)
                ds(a / ND, a % ND) = a % ND == 1 ? Kokkos::Experimental::infinity_v<double> : 0.0;
            team.team_barrier();
            const int e0 = start(0), e1 = start(nc);
            const bool one_round = e1 - e0 <= T;
            // Entry k into slot t; fit: the fit's terms too, else only the limiter's.
            auto gather = [&](int k, bool fit) {
                int lo = 0, hi = nc;
                while (hi - lo > 1) {
                    const int mid = (lo + hi) / 2;
                    if (start(mid) <= k) lo = mid; else hi = mid;
                }
                const int c = c0 + lo, f = geo.face_at(k);
                const Vec a = geo.area_of(f);
                mag(t) = Kokkos::sqrt(dot(a, a));
                const Vec r = geo.face_offset(f, c);
                for (int p = 0; p < D; ++p) offset(t, p) = static_cast<G>(r[p]);
                if (!fit) return;
                const int j = geo.other_at(k, f, c);
                const Vec d = geo.separation(c, j);
                if constexpr (Moving) angle(t) = face_angle(mag(t)) / (0.5 * Kokkos::sqrt(dot(d, d)));
                const Vec b = d + geo.row(geo.centroid, j) - geo.row(geo.centroid, c);
                for (int p = 0; p < D; ++p) between(t, p) = static_cast<G>(b[p]);
                for (int v = 0; v < V; ++v) Wj(t, v) = s.prim(j, v);
            };
            for (int base = e0; base < e1; base += T) {
                if (base + t < e1) gather(base + t, true);
                team.team_barrier();
                for (int task = t; task < nc * (NG + ND); task += T) {
                    const int c = task / (NG + ND), a = task % (NG + ND);
                    const int from = Kokkos::max(start(c), base) - base, to = Kokkos::min(start(c + 1), base + T) - base;
                    if (a >= NG) {
                        double sum = ds(c, a - NG);
                        for (int e = from; e < to; ++e) {
                            if (a == NG) sum += mag(e);
                            else if (a == NG + 1) sum = Kokkos::fmin(sum, mag(e));
                            else if (Moving) sum = Kokkos::fmax(sum, angle(e));
                        }
                        ds(c, a - NG) = sum;
                        continue;
                    }
                    G sum = gs(c, a);
                    if (a < NM) {
                        int p, q;
                        pair(a, p, q);
                        for (int e = from; e < to; ++e) {
                            const G w = static_cast<G>(mag(e));
                            const G Xp = p == 0 ? G(1) : between(e, p - 1), Xq = q == 0 ? G(1) : between(e, q - 1);
                            sum += w * Xp * Xq;
                        }
                    } else {
                        const int r = a - NM, v = r < V * U ? r / U : (r - V * U) % V, p = r % U;
                        const double Wi = s.prim(c0 + c, v);
                        for (int e = from; e < to; ++e) {
                            const double dW = Wj(e, v) - Wi;
                            if (r < V * U) {
                                const G w = static_cast<G>(mag(e));
                                const G Xp = p == 0 ? G(1) : between(e, p - 1);
                                sum += w * Xp * static_cast<G>(dW);
                            } else {
                                const G value = exact ? static_cast<G>(Wj(e, v)) : static_cast<G>(dW);
                                sum = r < V * U + V ? Kokkos::fmin(sum, value) : Kokkos::fmax(sum, value);
                            }
                        }
                    }
                    gs(c, a) = sum;
                }
                team.team_barrier();
            }
            if (t < nc) {
                const int i = c0 + t;
                const State Wi = primitive_row(s.prim, i);
                G M[U][U] = {}, b[V][U], lo[V], hi[V];
                for (int a = 0; a < NM; ++a) {
                    int p, q;
                    pair(a, p, q);
                    M[p][q] = gs(t, a);
                }
                for (int v = 0; v < V; ++v) {
                    for (int p = 0; p < U; ++p) b[v][p] = gs(t, NM + v * U + p);
                    lo[v] = gs(t, NM + V * U + v);
                    hi[v] = gs(t, NM + V * U + V + v);
                }
                const double tiny = 1e-6 * ds(t, 0);
                if (ds(t, 1) < tiny) {
                    s.neighbour_range(i, Wi, tiny, lo, hi);
                    for (int v = 0; v < V; ++v) {
                        gs(t, NM + V * U + v) = lo[v];
                        gs(t, NM + V * U + V + v) = hi[v];
                    }
                }
                Gradient<D, G> grad;
                Sweep<Moving, true>::solve(M, b, grad);
                if constexpr (Moving) s.point_velocity(i, Wi, ds(t, 2));
                for (int v = 0; v < V; ++v)
                    for (int a = 0; a < D; ++a) grads(t, v * D + a) = grad[v][a];
            }
            team.team_barrier();
            if (s.limiter != Limiter::none) {
                for (int base = e0; base < e1; base += T) {
                    if (!one_round) {
                        if (base + t < e1) gather(base + t, false);
                        team.team_barrier();
                    }
                    for (int task = t; task < nc * V; task += T) {
                        const int c = task / V, v = task % V;
                        const int from = Kokkos::max(start(c), base) - base, to = Kokkos::min(start(c + 1), base + T) - base;
                        const double tiny = 1e-6 * ds(c, 0), Wi = s.prim(c0 + c, v);
                        const bool any_tiny = ds(c, 1) < tiny;
                        const G lo = gs(c, NM + V * U + v), hi = gs(c, NM + V * U + V + v);
                        hydro::Vec<D, G> g = make_vec<D, G>([&](int a) { return grads(c, v * D + a); });
                        for (int e = from; e < to; ++e) {
                            if (any_tiny && mag(e) < tiny) continue;
                            Sweep<Moving, true>::limit_one(Wi, make_vec<D, G>([&](int a) { return offset(e, a); }), lo, hi, g);
                        }
                        for (int a = 0; a < D; ++a) grads(c, v * D + a) = g[a];
                    }
                    team.team_barrier();
                }
            }
            if (t < nc) {
                Gradient<D, G> grad;
                for (int v = 0; v < V; ++v) grad[v] = make_vec<D, G>([&](int a) { return grads(t, v * D + a); });
                s.store(c0 + t, grad);
            }
        }
    };

    // The cell terms of the time step (AREPO rule). Used by: sweep().
    template <bool Moving>
    struct CellStep {
        Prims prim;
        Points w;
        double courant;

        KOKKOS_INLINE_FUNCTION void operator()(int i, double& smallest) const {
            Vec relative = make_vec<D>([&](int a) { return prim(i, 1 + a); });
            if constexpr (Moving) relative = relative - make_vec<D>([&](int a) { return w(i, a); });
            const double step = prim(i, V + 1) / (prim(i, V) + Kokkos::sqrt(dot(relative, relative)));
            smallest = Kokkos::fmin(smallest, courant * step);
        }
    };
    // LUNA's rule (StepRule::luna). Used by: sweep().
    template <bool Moving>
    struct LunaStep {
        static_assert(D == 2, "StepRule::luna: 2D");
        Prims prim;
        Points w;
        double courant;

        KOKKOS_INLINE_FUNCTION void operator()(int i, double& smallest) const {
            const double c = prim(i, V), dx = prim(i, V + 1) * Kokkos::sqrt(M_PI);
            double rate = 0;
            for (int a = 0; a < D; ++a) {
                double relative = prim(i, 1 + a);
                if constexpr (Moving) relative -= w(i, a);
                rate += (Kokkos::abs(relative) + c) / dx;
            }
            smallest = Kokkos::fmin(smallest, courant / rate);
        }
    };
    // The face terms of the time step (AREPO rule). vsig_ij and d_ij are the same from both sides, so each face gives both cells' terms.
    // Used by: sweep().
    struct FaceStep {
        Prims prim;
        Geometry geo;
        double courant;

        KOKKOS_INLINE_FUNCTION void operator()(int f, double& smallest) const {
            const int o = geo.owner_of(f), j = geo.neighbour_of(f);
            const Vec d = geo.separation(o, j);
            const double dist = Kokkos::sqrt(dot(d, d));
            const Vec dv = make_vec<D>([&](int a) { return prim(j, 1 + a) - prim(o, 1 + a); });
            const double vsig = prim(o, V) + prim(j, V) - dot(dv, d) / dist;
            if (vsig > 0) {
                smallest = Kokkos::fmin(smallest, courant * ((dist + prim(o, V + 1)) / vsig));
                smallest = Kokkos::fmin(smallest, courant * ((dist + prim(j, V + 1)) / vsig));
            }
        }
    };

    // Stage 2 of a step: runs Sweep, then the time-step reductions; returns dt. Used by: time_step(), step().
    double sweep(double courant) {
        const bool moving = motion_ == Motion::moving;
        if (order_ == 1)
            return moving ? sweep<true, 1>(courant) : sweep<false, 1>(courant);
        return moving ? sweep<true, 0>(courant) : sweep<false, 0>(courant);
    }
    template <bool Moving, int Order>
    double sweep(double courant) {
        const Kokkos::RangePolicy<ExecSpace> cells(exec_, 0, n_);
        const Sweep<Moving, Order == 1> per_cell{prims_, w_, gradients_, exponents_, geometry_, gas_, limiter_, others_};
        if constexpr (Order == 1) {
            if (team_sweep_) {
                const int T = team_threads(), C = team_cells(T);
                Kokkos::TeamPolicy<ExecSpace> policy(exec_, (n_ + C - 1) / C, T);
                policy.set_scratch_size(0, Kokkos::PerTeam(TeamSweep<Moving>::shmem(T, C)));
                Kokkos::parallel_for("hydro::sweep", policy, TeamSweep<Moving>{per_cell, T, C, n_});
            } else {
                Kokkos::parallel_for("hydro::sweep", cells, per_cell);
            }
        } else if constexpr (Moving) {
            Kokkos::parallel_for("hydro::sweep", cells, per_cell);
        }
        double by_cell = 0, by_face = 0;
        if constexpr (D == 2) {
            if (rule_ == StepRule::luna) {
                Kokkos::parallel_reduce("hydro::luna_step", cells, LunaStep<Moving>{prims_, w_, courant}, Kokkos::Min<double>(by_cell));
                return by_cell;
            }
        }
        Kokkos::parallel_reduce("hydro::cell_step", cells, CellStep<Moving>{prims_, w_, courant}, Kokkos::Min<double>(by_cell));
        Kokkos::parallel_reduce("hydro::face_step", Kokkos::RangePolicy<ExecSpace>(exec_, 0, faces_),
                                FaceStep{prims_, geometry_, courant}, Kokkos::Min<double>(by_face));
        return Kokkos::min(by_cell, by_face);
    }

    // The points drift by dt * w and stay in the box; the mesh is updated. Used by: step(), step_moving().
    void move(double dt, Timings* timings) {
        const auto x = x_;
        const auto w = w_;
        const exact_predicates::BoxN<D> box = mesh_->sides();
        const bool on_grid = both_meshes_;
        Kokkos::parallel_for(
            "hydro::drift", Kokkos::RangePolicy<ExecSpace>(exec_, 0, n_), KOKKOS_LAMBDA(int i) {
                for (int a = 0; a < D; ++a) {
                    if (on_grid) {  // whole grid steps, as step_moving() set them
                        const long long k = static_cast<long long>(Kokkos::round(x(i, a) * box.per_step)) + static_cast<long long>(Kokkos::round(w(i, a) * dt * box.per_step));
                        const long long p = box.period[a];
                        x(i, a) = static_cast<double>(((k % p) + p) % p) * box.step;
                        continue;
                    }
                    const double moved = x(i, a) + dt * w(i, a);
                    x(i, a) = moved - box.side[a] * Kokkos::floor(moved / box.side[a]);
                }
            });
        phase_end(timings, &Timings::drift);
        geometry_ = {};  // no reference to what the update may reallocate
        const voronoi::Report report = mesh_->update(x_);
        if (report.resorted) follow_resort();
        mesh_stats_.resorts += report.resorted;
        mesh_stats_.updates += 1;
        mesh_stats_.rebuilds += report.rebuilt;
        mesh_stats_.stuck += report.stuck;
        mesh_stats_.host_flips += report.host_flips;
        mesh_stats_.device_flips += report.flips;
        phase_end(timings, &Timings::mesh);
        mesh_->update_cells();
        phase_end(timings, &Timings::cells);
        refresh();
        list_others();
        phase_end(timings, &Timings::cells);
    }

    // The mesh renumbered its cells (voronoi::Layout): every per-cell array that outlives the update follows. Used by: move().
    void follow_resort() {
        if constexpr (D == 3) {
            mesh_->permute(q_);
            mesh_->permute(x_);
            mesh_->permute(w_);
            if (!both_meshes_) return;
            mesh_->permute(old_centroid_);
            // Pass 2 reads pass 1's cell rows (in held_) by cell: each gathered back from a copy.
            auto carry = [&](const auto& rows) {
                using Rows = std::decay_t<decltype(rows)>;
                Kokkos::View<typename Rows::data_type, typename Rows::array_layout, Memory> copy(
                    Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string("hydro_rows_copy")), rows.layout());
                Kokkos::deep_copy(exec_, copy, rows);
                mesh_->permute(copy, rows);
            };
            carry(prims_);
            if (order_ == 1) carry(gradients_);
            if (exponents_.data()) carry(exponents_);
        }
    }

    // The flux through face f (times its area, owner to neighbour); `fallbacks` counts the sides that took the cell's state.
    // Per face: side() x2 -> face_velocity() -> solve(). Reads what primitives() and Sweep wrote. Used by: apply().
    template <int Order, bool Moving>
    struct FaceFlux {
        Cells q;
        Prims prim;
        Gradients g;
        Exponents exponents;
        Points w;
        Geometry geo;
        Gas gas;
        double dt;

        // Cell i's gradient row, decoded from FP16 if needed. Used by: side(), MovingFlux::pass_side().
        KOKKOS_INLINE_FUNCTION Gradient<D, G> gradient(int i) const {
            Gradient<D, G> grad;
            if constexpr (P::half) {
                const std::uint32_t k = exponents(i);
                float scale[3];
                for (int s = 0; s < 3; ++s) scale[s] = half::power_of_two(-static_cast<int>(static_cast<std::int8_t>(k >> (8 * s))));
                for (int v = 0; v < V; ++v)
                    grad[v] = make_vec<D, G>(
                        [&](int a) { return half::to_float(g(i, D * v + a)) * scale[half::group<D>(D * v + a)]; });
            } else {
                for (int v = 0; v < V; ++v) grad[v] = make_vec<D, G>([&](int a) { return g(i, D * v + a); });
            }
            return grad;
        }
        // As AREPO's prepare_state: extrapolate in time and space only if rho and P stay positive, else the cell's state.
        // r: offset from the centroid to the face point. Used by: operator().
        // Order 0 computes W here from Q instead of loading it, or the bits change (docs/design.md).
        KOKKOS_INLINE_FUNCTION State side(int i, Vec r, int& fallbacks) const {
            if constexpr (Order == 0) {
                (void)r;
                (void)fallbacks;
                return primitive(geo.per_volume(q, i), gas);
            } else {
                const State W = primitive_row(prim, i);
                const Gradient<D, G> grad = gradient(i);
                State Wf;
                if constexpr (std::is_same_v<G, double>) {
                    Wf = half_step(W, grad, dt, gas);
                    for (int v = 0; v < V; ++v) Wf[v] += dot(grad[v], r);
                } else {
                    const StateT<D, G> Wg = make_state<D, G>([&](int v) { return static_cast<G>(W[v]); });
                    const StateT<D, G> rate = half_step_rate(Wg, grad, gas);
                    const hydro::Vec<D, G> rg = cast<G>(r);
                    const G h = G(0.5) * static_cast<G>(dt);
                    for (int v = 0; v < V; ++v) Wf[v] = W[v] + static_cast<double>(dot(grad[v], rg) - h * rate[v]);
                }
                if (Wf[0] > 0 && Wf[D + 1] > 0) return Wf;
                ++fallbacks;
                return W;
            }
        }
        // AREPO-ng's face velocity: the mean point velocity plus a correction along n, |c| limited to 0.9 |d|. Used by: operator().
        KOKKOS_INLINE_FUNCTION Vec face_velocity(int f, int o, int j) const {
            const Vec wL = geo.row(w, o), wR = geo.row(w, j);
            const Vec d = geo.separation(o, j);
            const double dist = Kokkos::sqrt(dot(d, d));
            const Vec c = geo.face_centroid_of(f) - d * 0.5;
            double facv = dot(c, wL - wR) / dist;
            const double cc = Kokkos::sqrt(dot(c, c));
            if (cc > 0.9 * dist) facv *= 0.9 * dist / cc;
            return (wL + wR) * 0.5 + d * (facv / dist);
        }
        // The Riemann solve along the unit normal n; float: in the face's frame, the flux back in the lab frame in double.
        // n: unit normal, wf: face velocity. Used by: operator().
        KOKKOS_INLINE_FUNCTION static State solve(const State& L, const State& R, Vec n, Vec wf, const Gas& gas) {
            if constexpr (std::is_same_v<typename P::riemann, double>) {
                return Riemann::flux(L, R, n, wf, gas);
            } else {
                using T = typename P::riemann;
                auto relative = [&](const State& S) {
                    return make_state<D, T>([&](int v) {
                        return static_cast<T>(v >= 1 && v <= D ? S[v] - wf[v - 1] : S[v]);
                    });
                };
                const StateT<D, T> F = Riemann::flux(relative(L), relative(R), cast<T>(n), hydro::Vec<D, T>{}, gas);
                return detail::to_lab(make_state<D>([&](int v) { return static_cast<double>(F[v]); }), wf);
            }
        }
        // fallbacks_o, fallbacks_j: the sides of owner and neighbour that took the cell's state. Used by: apply().
        KOKKOS_INLINE_FUNCTION State operator()(int f, int& fallbacks_o, int& fallbacks_j) const {
            const int o = geo.owner_of(f), j = geo.neighbour_of(f);
            const Vec a = geo.area_of(f);
            const double magnitude = Kokkos::sqrt(dot(a, a));
            if (magnitude == 0) return State{};  // cospherical or cocircular corners (an exact lattice): no normal, no flux
            Vec wf{};
            if constexpr (Moving) wf = face_velocity(f, o, j);
            State L, R;
            if constexpr (Order == 0) {
                L = side(o, Vec{}, fallbacks_o);
                R = side(j, Vec{}, fallbacks_j);
            } else {
                const Vec shift = wf * (0.5 * dt);
                L = side(o, geo.face_offset(f, o) + shift, fallbacks_o);
                R = side(j, geo.face_offset(f, j) + shift, fallbacks_j);
            }
            State F = solve(L, R, a * (1.0 / magnitude), wf, gas);
            for (int v = 0; v < V; ++v) F[v] *= magnitude;
            return F;
        }
    };

    // The fluxes of a moving step: first on the mesh of t^n with W^n + g (x_f^n - c^n); second on t^n+1 with W^n advanced a whole step.
    // Second: which mesh; old_centroid: centroids of t^n. Used by: step_moving() via apply().
    template <bool Second>
    struct MovingFlux : FaceFlux<1, true> {
        Points old_centroid;

        // Replaces FaceFlux::side() on both meshes. Used by: operator().
        KOKKOS_INLINE_FUNCTION State pass_side(int i, Vec r, int& fallbacks) const {
            if constexpr (Second) {
                const Vec moved = this->geo.row(this->w, i) * (0.5 * this->dt);
                return this->side(i, r + this->geo.row(this->geo.centroid, i) - this->geo.row(old_centroid, i) + moved, fallbacks);
            } else {
                const State W = primitive_row(this->prim, i);
                const Gradient<D, G> grad = this->gradient(i);
                const hydro::Vec<D, G> rg = cast<G>(r);
                State Wf;
                for (int v = 0; v < V; ++v) Wf[v] = W[v] + static_cast<double>(dot(grad[v], rg));
                if (Wf[0] > 0 && Wf[D + 1] > 0) return Wf;
                ++fallbacks;
                return W;
            }
        }
        KOKKOS_INLINE_FUNCTION State operator()(int f, int& fallbacks_o, int& fallbacks_j) const {
            const int o = this->geo.owner_of(f), j = this->geo.neighbour_of(f);
            const Vec a = this->geo.area_of(f);
            const double magnitude = Kokkos::sqrt(dot(a, a));
            if (magnitude == 0) return State{};
            const Vec wf = this->face_velocity(f, o, j);
            const State L = pass_side(o, this->geo.face_offset(f, o), fallbacks_o);
            const State R = pass_side(j, this->geo.face_offset(f, j), fallbacks_j);
            State F = this->solve(L, R, a * (1.0 / magnitude), wf, this->gas);
            for (int v = 0; v < V; ++v) F[v] *= magnitude;
            return F;
        }
    };

    // MUSCL-Hancock on a moving mesh, AREPO next generation's step, replacing advance()+move() in step():
    //  0. points to the mesh's grid, w to whole grid steps per dt, so each face moves as the snapped points do (luna-cpp #23)
    //  1. keep the centroids of t^n  2. apply() the fluxes of t^n (half dt)  3. move()  4. borrow_scratch()  5. apply() those of t^n+1 (half dt)
    // Used by: step().
    void step_moving(double dt, Timings* timings) {
        const auto old = old_centroid_;
        const Geometry geo = geometry_;
        const auto x = x_;
        const auto w = w_;
        const exact_predicates::BoxN<D> box = mesh_->sides();
        // The points go to the grid the mesh snaps them to, and w becomes their move between grid points over dt (#23).
        Kokkos::parallel_for(
            "hydro::keep_centroids", Kokkos::RangePolicy<ExecSpace>(exec_, 0, n_), KOKKOS_LAMBDA(int i) {
                for (int a = 0; a < D; ++a) {
                    old(i, a) = geo.centroid(i, a);
                    const int k0 = exact_predicates::snap(x(i, a), box, a), k1 = exact_predicates::snap(x(i, a) + dt * w(i, a), box, a);
                    x(i, a) = static_cast<double>(k0) * box.step;
                    w(i, a) = static_cast<double>(exact_predicates::delta(k0, k1, box.period[a])) * box.step / dt;
                }
            });
        apply<1>(MovingFlux<false>{{q_, prims_, gradients_, exponents_, w_, geometry_, gas_, 0.0}, old_centroid_}, 0.5 * dt, timings);
        move(dt, timings);
        borrow_scratch();
        apply<1>(MovingFlux<true>{{q_, prims_, gradients_, exponents_, w_, geometry_, gas_, 2 * dt}, old_centroid_}, 0.5 * dt, timings, 1);
    }

    // Picks the Moving instantiation. Used by: step().
    template <int Order>
    void advance(double dt, Timings* timings) {
        if (motion_ == Motion::moving)
            advance<Order, true>(dt, timings);
        else
            advance<Order, false>(dt, timings);
    }

    // Stage 3 of a step: one flux pass over the faces with FaceFlux. Used by: advance<Order>().
    template <int Order, bool Moving>
    void advance(double dt, Timings* timings) {
        apply<Order>(FaceFlux<Order, Moving>{q_, prims_, gradients_, exponents_, w_, geometry_, gas_, dt}, dt, timings);
    }

    // Q -= dt * sum over the cell's faces of the outgoing flux; flux: a FaceFlux or MovingFlux. Used by: advance(), step_moving().
    // pass: which fallback counter the flux pass writes (0, or 1 for a moving step's second pass).
    template <int Order, class Flux>
    void apply(const Flux& flux, double dt, Timings* timings, int pass = 0) {
        if (pass == 0) Kokkos::deep_copy(exec_, fallbacks_[1], 0LL);
        const Geometry geo = geometry_;
        const auto q = q_;
        if (update_ == Update::per_cell) {
            // In place at order 1 (the fluxes read only the primitive and gradient rows); order 0 reads Q, so into next_.
            const auto next = Order == 0 ? next_ : q_;
            Kokkos::parallel_reduce(
                "hydro::fluxes_and_update", Kokkos::RangePolicy<ExecSpace>(exec_, 0, n_),
                KOKKOS_LAMBDA(int i, long long& count) {
                    State sum{};
                    for (int k = geo.start(i); k < geo.start(i + 1); ++k) {
                        const int f = geo.face_at(k);
                        int fallbacks_o = 0, fallbacks_j = 0;
                        const State F = flux(f, fallbacks_o, fallbacks_j);
                        const bool owned = geo.owned_at(k, f, i);
                        count += owned ? fallbacks_o : fallbacks_j;
                        const double sign = owned ? 1.0 : -1.0;
                        for (int v = 0; v < V; ++v) sum[v] += sign * F[v];
                    }
                    for (int v = 0; v < V; ++v) next(i, v) = q(i, v) - dt * sum[v];
                },
                fallbacks_[pass]);
            phase_end(timings, &Timings::fluxes);
            if constexpr (Order == 0) std::swap(q_, next_);
            return;
        }
        if (fused_) {
            fused<Order>(flux, dt, timings, pass);
            return;
        }
        const auto F = flux_;
        // A moving step's second pass is on the next step's mesh: its update also writes the next primitive rows (as primitives()).
        const bool next_prims = pass == 1;
        const auto prim = prims_;
        const Gas gas = gas_;
        Kokkos::parallel_reduce(
            "hydro::fluxes", Kokkos::RangePolicy<ExecSpace>(exec_, 0, faces_),
            KOKKOS_LAMBDA(int f, long long& count) {
                int fallbacks = 0;
                const State value = flux(f, fallbacks, fallbacks);
                count += fallbacks;
                for (int v = 0; v < V; ++v) F(f, v) = static_cast<FluxStore>(value[v]);
            },
            fallbacks_[pass]);
        phase_end(timings, &Timings::fluxes);
        Kokkos::parallel_for(
            "hydro::update", Kokkos::RangePolicy<ExecSpace>(exec_, 0, n_), KOKKOS_LAMBDA(int i) {
                State sum{};
                for (int k = geo.start(i); k < geo.start(i + 1); ++k) {
                    const int f = geo.face_at(k);
                    const double sign = geo.owned_at(k, f, i) ? 1.0 : -1.0;
                    for (int v = 0; v < V; ++v) sum[v] += sign * static_cast<double>(F(f, v));
                }
                State next;
                for (int v = 0; v < V; ++v) q(i, v) = next[v] = q(i, v) - dt * sum[v];
                if (next_prims) {
                    const double inv = 1.0 / geo.volume(i);
                    const State W = primitive(make_state<D>([&](int v) { return next[v] * inv; }), gas);
                    for (int v = 0; v < V; ++v) prim(i, v) = W[v];
                    prim(i, V) = sound_speed(W, gas);
                    prim(i, V + 1) = radius(geo.volume(i));
                }
            });
        prims_ready_ = next_prims;
        phase_end(timings, &Timings::update);
    }

    // Per-face fluxes summed where computed: a team takes C whole cells and computes their list entries T at a time into
    // shared slots (each face twice, once per side); each cell adds its slots in list order, so the bits are apply()'s.
    // Used by: apply() (Update::per_face); no flux rows stored.
    template <int Order, class Flux>
    void fused(const Flux& flux, double dt, Timings* timings, int pass) {
        using Team = typename Kokkos::TeamPolicy<ExecSpace>::member_type;
        using Slots = Kokkos::View<double* [V], Kokkos::LayoutRight, typename ExecSpace::scratch_memory_space, Unmanaged>;
        const int T = team_threads(), C = team_cells(T), n = n_;
        Kokkos::TeamPolicy<ExecSpace> policy(exec_, (n_ + C - 1) / C, T);
        policy.set_scratch_size(0, Kokkos::PerTeam(Slots::shmem_size(T)));
        const Geometry geo = geometry_;
        const auto q = q_;
        const auto next = Order == 0 ? next_ : q_;  // order 0 reads Q in the fluxes
        // A moving step's second pass writes the next step's primitive rows into held_'s other slot (pass 2 still reads these).
        const bool next_prims = pass == 1 && both_meshes_;
        const Prims prim(reinterpret_cast<double*>(next_prims ? held_.data() + (prim_slot_ ? 0 : cell_row_bytes()) : nullptr), n_);
        const Gas gas = gas_;
        Kokkos::parallel_reduce(
            "hydro::fluxes_and_update", policy,
            KOKKOS_LAMBDA(const Team& team, long long& count) {
                const Slots slot(team.team_scratch(0), T);
                const int t = team.team_rank(), c0 = team.league_rank() * C, c1 = Kokkos::min(c0 + C, n);
                const int e0 = geo.start(c0), e1 = geo.start(c1), i = c0 + t;
                const bool mine = t < C && i < c1;
                const int k0 = mine ? geo.start(i) : 0, k1 = mine ? geo.start(i + 1) : 0;
                State sum{};
                for (int base = e0; base < e1; base += T) {
                    const int k = base + t;
                    if (k < e1) {
                        const int f = geo.face_at(k);
                        int fallbacks_o = 0, fallbacks_j = 0;
                        const State F = flux(f, fallbacks_o, fallbacks_j);
                        const bool owned = geo.bit ? geo.face(k) >= 0 : geo.owner_of(f) == cell_of(geo, k, c0, c1);
                        count += owned ? fallbacks_o : fallbacks_j;
                        for (int v = 0; v < V; ++v) {
                            const double value = static_cast<double>(static_cast<FluxStore>(F[v]));
                            slot(t, v) = owned ? value : -value;
                        }
                    }
                    team.team_barrier();
                    for (int e = Kokkos::max(k0, base); e < Kokkos::min(k1, base + T); ++e)
                        for (int v = 0; v < V; ++v) sum[v] += slot(e - base, v);
                    team.team_barrier();
                }
                if (!mine) return;
                State W;
                for (int v = 0; v < V; ++v) next(i, v) = W[v] = q(i, v) - dt * sum[v];
                if (next_prims) {
                    const double inv = 1.0 / geo.volume(i);
                    W = primitive(make_state<D>([&](int v) { return W[v] * inv; }), gas);
                    for (int v = 0; v < V; ++v) prim(i, v) = W[v];
                    prim(i, V) = sound_speed(W, gas);
                    prim(i, V + 1) = radius(geo.volume(i));
                }
            },
            fallbacks_[pass]);
        if constexpr (Order == 0) std::swap(q_, next_);
        if (next_prims) {
            prim_slot_ ^= 1;
            prims_ = prim;
        }
        prims_ready_ = next_prims;
        phase_end(timings, &Timings::fluxes);
    }
    // The cell in [c0, c1) whose list holds entry k. Used by: fused() without the owner bit.
    KOKKOS_INLINE_FUNCTION static int cell_of(const Geometry& geo, int k, int c0, int c1) {
        while (c1 - c0 > 1) {
            const int mid = (c0 + c1) / 2;
            if (geo.start(mid) <= k) c0 = mid; else c1 = mid;
        }
        return c0;
    }
    // Threads per team and cells per team of fused(): about 0.85 T list entries per team. Host: one cell per thread.
    static int team_threads() {
        if constexpr (Kokkos::SpaceAccessibility<Kokkos::HostSpace, Memory>::accessible) return 1;
        const char* env = std::getenv("LUNA_TEAM");
        return env ? std::atoi(env) : 128;
    }
    int team_cells(int T) const {
        const char* env = std::getenv("LUNA_FILL");
        const double fill = env ? std::atof(env) : 0.85;
        return Kokkos::max(1, static_cast<int>(fill * T * n_ / (2.0 * faces_)));
    }

private:
    bool fused_ = std::getenv("LUNA_FUSED") != nullptr;
    bool team_sweep_ = std::getenv("LUNA_OLDSWEEP") == nullptr;
    int prim_slot_ = 0;
    Kokkos::View<int*, Memory> others_;  // fused moving step: which of held_'s two primitive slots holds prims_
    ExecSpace exec_;
    Mesh* mesh_;
    Gas gas_;
    int order_;
    Update update_;
    Limiter limiter_;
    Motion motion_;
    bool both_meshes_;  // moving at order 1: step_moving()
    int n_, faces_ = 0;
    bool swept_ = false;
    mutable bool prims_ready_ = false;  // the last update wrote prims_ for the current Q and mesh
    StepRule rule_ = StepRule::arepo;
    Kokkos::View<long long, Memory> fallbacks_[2] = {Kokkos::View<long long, Memory>("hydro_fallbacks"),
                                                      Kokkos::View<long long, Memory>("hydro_fallbacks_second")};
    Kokkos::Timer timer_;
    Cells q_, next_;
    Prims prims_;
    Points x_, w_;
    Points old_centroid_;              // moving step: the centroids of t^n
    Kokkos::View<char*, Memory> held_;  // moving step: the rows of prims_, gradients_, exponents_
    Gradients gradients_;
    Exponents exponents_;
    FaceFluxes flux_;
    Geometry geometry_;
    MeshStats mesh_stats_;
};

}  // namespace hydro
