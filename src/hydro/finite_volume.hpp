#pragma once

#include "euler.hpp"
#include "precision.hpp"
#include "voronoi_mesh.hpp"

#include <Kokkos_Core.hpp>
#include <cstdlib>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

// Finite volumes on a voronoi::Mesh<D> (D = 2, 3 here; D = 1 has its own
// fused step, finite_volume_1d.hpp), static or moving with the flow:
// MUSCL-Hancock (order 1) or first-order Godunov (order 0), a Riemann
// solver on every face along its normal in the frame of the moving face
// (HLLC by default, as LUNA's riemann_solver; HLL; any type with their
// static flux() fits), one global time step. The state between steps is
// the extensive conserved Q = (mass, momentum, energy) of each cell, as
// AREPO next generation keeps it (mesh_fluxes.cc:162-164, density =
// mass / volume in mesh_update_primitives.cc:129-131); primitives are
// computed from Q / V where they are needed. Line references are in
// research_notes/hydro_stage1_2026-10-31.md and hydro_stage3_2026-10-31.md.
//
// A step (research_notes/hydro_speed_2026-11-04.md):
//   time_step(): W = primitive(Q / V), the sound speed and the cell's radius
//   once per cell, then one sweep over each cell's face list:
//     - (moving) the mesh-generating point velocity, fluid velocity plus
//       AREPO-ng's regularisation;
//     - (order 1) the least-squares gradients of W over the face
//       neighbours, limited at the face centroids (AREPO next generation),
//       stored for step();
//   then the global time step, a reduction over the cells and over the faces
//   (two small kernels: fusing them into the sweep costs warps and fills its
//   registers, research_notes/hydro_speed_2026-11-04.md);
//   step(dt):
//   1. per face: the face velocity from the two point velocities
//      (AREPO-ng); each side's W advanced half a step with the primitive
//      Jacobian and extrapolated to where the face centroid is at the half
//      step, or, if that leaves rho or P not positive, the cell's W
//      (AREPO next generation); the flux through the moving face along
//      n = A / |A|, times |A|, on the geometry at the start of the step;
//   2. Q -= dt * sum over the cell's faces of the outgoing flux;
//   3. (moving) the points drift by dt * w, the mesh is updated
//      (voronoi::Mesh::update, update_cells).
// That is the one-pass integrator, the default of static meshes and order 0.
// On a moving mesh at order 1 the default is Integrator::two_pass, AREPO next
// generation's step (see step_two_pass()); one_pass stays selectable there.
// Everything a cell sums is summed over the mesh's per-cell face list in
// its fixed order, without atomics: the same bits every run.
//
// Two update loops, measured against each other (research notes):
//   per_cell: one thread per cell computes the flux of each of its faces
//     (each face twice, once from each side, with the same arguments, so
//     both get the same bits) and updates its state, in place at order 1
//     (the fluxes read only the primitive and gradient rows); no face array;
//   per_face: one thread per face writes its flux into a face array, then
//     one thread per cell gathers them and updates in place.
// Per-cell and per-face data are rows (LayoutRight), so that a random
// access reads one or a few 32-byte sectors. The primitives and gradients
// (one row per cell) and the face fluxes (one row per face) live in the
// mesh's scratch memory, asked for in time_step() (scratch is valid until
// the mesh's next update(), rebuild() or update_cells(); nothing else may
// use the mesh's scratch between time_step() and step()). Two passes read the
// primitive and gradient rows after the mesh update, so there they live in an
// array of their own, allocated only then, and the scratch holds the fluxes.
//
// Precision (precision.hpp): the default is double throughout, the
// least-squares fit solved in the sweep (main's bits); reduced precision and
// stored weights are compile-time options of the weights, gradients, stored
// face fluxes, Riemann solve and face geometry rows.
namespace hydro {

enum class Update { per_cell, per_face };

// Where the gradient limiter keeps the extrapolated values within the
// neighbours' range (AREPO next generation, mesh_gradients.cc:84-94): at
// the face centroids (AREPO's default), at the neighbours' centroids
// (AREPO's USE_MINMOD_SLOPE_LIMITING), or nowhere (no limiter).
enum class Limiter { face_centroid, cell_centroid, none };

// A static mesh, or one whose points move with the flow.
enum class Motion { static_mesh, moving };

// One flux computation per step at the half step (MUSCL-Hancock on the mesh of
// the start of the step), or two, on the meshes of both ends (moving mesh,
// order 1 only; see step_two_pass()).
enum class Integrator { one_pass, two_pass };

// Two passes where they exist: on smooth flow one pass is first order on a
// moving 3D mesh (research_notes/two_pass_2026-11-05.md).
constexpr Integrator default_integrator(Motion motion, int order) {
    return motion == Motion::moving && order == 1 ? Integrator::two_pass : Integrator::one_pass;
}

// Times of the phases of a step, in ms, summed over steps (fenced).
// primitives and sweep (point velocities, time step and gradients): in
// time_step(); fluxes: with the per-cell loop the fluxes and the update.
struct Timings {
    double primitives = 0, sweep = 0, fluxes = 0, update = 0, drift = 0, mesh = 0, cells = 0;
};

// What the mesh updates of a moving run did, summed over steps.
struct MeshStats {
    long long updates = 0, rebuilds = 0, stuck = 0, host_flips = 0, device_flips = 0;
};

template <int D, class ExecSpace = Kokkos::DefaultExecutionSpace, class Riemann = HLLC,
          class Precision = hydro::Precision<>>
class FiniteVolume {
public:
    static_assert(D == 2 || D == 3, "hydro::FiniteVolume: D = 1 is finite_volume_1d.hpp");
    static constexpr int V = D + 2;  // variables
    using P = Precision;
    using Memory = typename ExecSpace::memory_space;
    using Mesh = voronoi::Mesh<D, ExecSpace, typename P::geometry, typename P::weight>;
    using State = hydro::State<D>;
    using Vec = hydro::Vec<D>;
    using G = typename P::gradient;            // gradient arithmetic
    using GStore = typename P::gradient_store;  // gradient storage
    using FluxStore = typename P::flux;
    static constexpr int gradient_width = row_width<GStore>(V * D);
    using Cells = Kokkos::View<double* [V], Kokkos::LayoutRight, Memory>;
    using Points = Kokkos::View<double* [D], Kokkos::LayoutRight, Memory>;
    using Unmanaged = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
    // Per cell and step: W = primitive(Q / V), the sound speed, the radius.
    using Prims = Kokkos::View<double* [V + 2], Kokkos::LayoutRight, Memory, Unmanaged>;
    using Gradients = Kokkos::View<GStore* [gradient_width], Kokkos::LayoutRight, Memory, Unmanaged>;
    using Exponents = Kokkos::View<std::uint32_t*, Memory, Unmanaged>;  // FP16 gradients: one byte per group
    using FaceFluxes = Kokkos::View<FluxStore* [V], Kokkos::LayoutRight, Memory, Unmanaged>;

    // AREPO next generation's mesh regularisation as its Sedov examples
    // configure it (examples/sedov_3d/sedov_globaltstp_3d/Config.sh:11-13:
    // REGULARIZE_MESH_CM_DRIFT, _USE_SOUNDSPEED, _FACE_ANGLE; param.txt:93-94).
    static constexpr double cell_shaping_speed = 0.5, cell_max_angle_factor = 2.25;

    // mesh: built, with update_cells() done. Static: its geometry must not
    // change while this object is used. Moving: this object owns the
    // positions (starting from the mesh's snapped ones) and updates the mesh.
    FiniteVolume(const ExecSpace& exec, Mesh& mesh, const Gas& gas, int order, Update update,
                 Limiter limiter = Limiter::face_centroid, Motion motion = Motion::static_mesh)
        : FiniteVolume(exec, mesh, gas, order, update, limiter, motion, default_integrator(motion, order)) {}
    FiniteVolume(const ExecSpace& exec, Mesh& mesh, const Gas& gas, int order, Update update, Limiter limiter, Motion motion,
                 Integrator integrator)
        : exec_(exec), mesh_(&mesh), gas_(gas), order_(order), update_(update), limiter_(limiter), motion_(motion),
          integrator_(integrator), n_(mesh.particles()) {
        if (order != 0 && order != 1) throw std::invalid_argument("hydro::FiniteVolume: order 0 or 1");
        if (integrator == Integrator::two_pass && (motion != Motion::moving || order != 1))
            throw std::invalid_argument("hydro::FiniteVolume: two passes need a moving mesh at order 1");
        q_ = Cells("hydro_Q", n_);
        if (order == 0 && update == Update::per_cell)
            next_ = Cells(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string("hydro_Q_next")), n_);
        if (motion == Motion::moving) {
            x_ = Points(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string("hydro_x")), n_);
            w_ = Points("hydro_w", n_);
            copy_positions();
        }
        if (integrator == Integrator::two_pass) {
            held_ = Kokkos::View<char*, Memory>(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string("hydro_cell_rows")), cell_row_bytes());
            old_centroid_ = Points(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string("hydro_old_centroid")), n_);
        }
        refresh();
    }

    // The extensive conserved state of each cell, Q(i, v) = (mass, momentum,
    // energy); set it before stepping.
    Cells state() const { return q_; }
    // Moving: the positions of the mesh-generating points and their velocities.
    Points positions() const { return x_; }
    Points point_velocities() const { return w_; }
    int order() const { return order_; }
    Update update() const { return update_; }
    Motion motion() const { return motion_; }
    Integrator integrator() const { return integrator_; }
    const Gas& gas() const { return gas_; }
    const MeshStats& mesh_stats() const { return mesh_stats_; }

    // The global time step: the smallest of AREPO next generation's cell
    // time steps (FORCE_EQUAL_TIMESTEPS, time_integration/timestep.cc:39-63)
    // without the rounding to a power-of-two time bin. Cell i:
    // courant * min(r_i / (c_i + |v_i - w_i|), min_j (d_ij + r_i) / vsig_ij),
    // w_i the point velocity (0 on a static mesh; timestep.cc:156-165,
    // sph_particle_data.h:305-334), r_i the radius of a sphere of the
    // cell's volume (sph_particle_data.h:280-287), and for every face
    // neighbour j with vsig_ij = c_i + c_j - (v_j - v_i).d_ij / d_ij > 0,
    // d_ij between the generators (timestep_treebased.cc:72-91; AREPO walks
    // every particle a signal can reach, here only the face neighbours).
    // The sweep before it sets the point velocities (moving; they do not
    // depend on dt) and the gradients that the next step() uses.
    double time_step(double courant, Timings* timings = nullptr) {
        timer_.reset();
        refresh();
        borrow_scratch();
        primitives();
        phase_end(timings, &Timings::primitives);
        const double dt = sweep(courant);
        swept_ = true;
        phase_end(timings, &Timings::sweep);
        return dt;
    }

    // One step of length dt with the gradients and point velocities of the
    // last time_step() (swept again if there was none since the last step;
    // the state must not change in between).
    void step(double dt, Timings* timings = nullptr) {
        timer_.reset();
        refresh();
        if (!swept_) {
            borrow_scratch();
            primitives();
            phase_end(timings, &Timings::primitives);
            sweep(1.0);
            phase_end(timings, &Timings::sweep);
        }
        swept_ = false;
        if (integrator_ == Integrator::two_pass) {
            step_two_pass(dt, timings);
            return;
        }
        if (order_ == 1)
            advance<1>(dt, timings);
        else
            advance<0>(dt, timings);
        if (motion_ == Motion::moving) move(dt, timings);
    }

    // Face sides of the last step whose extrapolated state was not
    // physical and which took the cell's state instead.
    long long fallbacks() const { return fallbacks_; }

    // The radius of a sphere (D = 3) or circle (D = 2) of volume v
    // (AREPO's get_cell_radius, voronoi.c:1053-1071).
    KOKKOS_INLINE_FUNCTION static double radius(double v) {
        if constexpr (D == 3)
            return Kokkos::cbrt(v * (3.0 / (4.0 * M_PI)));
        else
            return Kokkos::sqrt(v * (1.0 / M_PI));
    }
    // The size of a face of area (2D: length) |A| in AREPO's face angle.
    KOKKOS_INLINE_FUNCTION static double face_angle(double area) {
        if constexpr (D == 3)
            return Kokkos::sqrt(area / M_PI);
        else
            return 0.5 * area;
    }

    // Mesh arrays and the per-face and per-cell operations on them. With
    // float face rows (Precision geometry = float) the face's area vector,
    // centroid, owner and neighbour come from its row (one sector), rounded
    // to float once by the mesh and read back as double.
    struct Geometry {
        static constexpr bool float_rows = Mesh::float_rows;
        Kokkos::View<const int*, Memory> owner, neighbour, start, face;
        typename Mesh::Rows area, face_centroid, centroid;
        typename Mesh::FaceRows rows;
        typename Mesh::Weights weights;  // gradient weights of list entry k
        Kokkos::View<const double*, Memory> volume;
        typename Mesh::Positions positions;
        exact_predicates::BoxN<D> box;  // the periodic box, sides per axis (Mesh::sides())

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
        // Face centroid of face f relative to the centroid of cell i (a side of f).
        KOKKOS_INLINE_FUNCTION Vec face_offset(int f, int i) const {
            const int o = owner_of(f);
            const Vec relative = o == i ? face_centroid_of(f) : face_centroid_of(f) + separation(i, o);
            return relative - row(centroid, i);
        }
    };

    // The phases, public only because CUDA device lambdas may not be
    // defined in private member functions.

    // Ends a timed phase (fenced) when timings are wanted.
    void phase_end(Timings* timings, double Timings::*part) {
        if (!timings) return;
        exec_.fence();
        timings->*part += timer_.seconds() * 1e3;
        timer_.reset();
    }

    // The positions start from the mesh's snapped ones.
    void copy_positions() {
        const auto from = mesh_->positions();
        const auto x = x_;
        Kokkos::parallel_for(
            "hydro::positions", Kokkos::RangePolicy<ExecSpace>(exec_, 0, n_), KOKKOS_LAMBDA(int i) {
                for (int a = 0; a < D; ++a) x(i, a) = from(i, a);
            });
    }

    // The mesh's current arrays (an update may reallocate them).
    void refresh() {
        const Mesh& mesh = *mesh_;
        faces_ = mesh.faces();
        geometry_ = {mesh.owner(),     mesh.neighbour(), mesh.cell_face_start(), mesh.cell_face(),
                     mesh.area(),      mesh.face_centroid(), mesh.centroid(),    mesh.face_rows(),
                     mesh.gradient_weights(), mesh.volume(), mesh.positions(),   mesh.sides()};
        if (sort_faces_) apply_sorted_faces();
#ifdef ROOF_SIGMA
        if (order_stale_) build_order();
        order_stale_ = false;
#endif
    }

#ifdef ROOF_SIGMA
    // SCRATCH: cells visited in order of their list length within windows of sigma cells (ROOF_SIGMA, default 256),
    // so that the 32 threads of a warp have about as many faces; each thread stays with its cell's data.
    int sigma_ = std::getenv("ROOF_SIGMA") ? std::atoi(std::getenv("ROOF_SIGMA")) : 256;
    bool order_stale_ = true;
    Kokkos::View<int*, Memory> visit_;
    template <class Body>
    struct Ordered {
        Body body;
        Kokkos::View<int*, Memory> order;
        KOKKOS_INLINE_FUNCTION void operator()(int k) const { body(order(k)); }
    };
    void build_order() {
        if (visit_.extent(0) == 0) visit_ = Kokkos::View<int*, Memory>("visit_order", n_);
        const auto order = visit_;
        const auto start = geometry_.start;
        const int n = n_, sigma = sigma_;
        Kokkos::parallel_for(
            "roof::order", Kokkos::RangePolicy<ExecSpace>(exec_, 0, (n + sigma - 1) / sigma), KOKKOS_LAMBDA(int w) {
                const int first = w * sigma, last = Kokkos::min(n, first + sigma);
                int count[64] = {};
                for (int i = first; i < last; ++i) ++count[Kokkos::min(start(i + 1) - start(i), 63)];
                int at = first;
                for (int b = 0; b < 64; ++b) {
                    const int here = count[b];
                    count[b] = at;
                    at += here;
                }
                for (int i = first; i < last; ++i) order(count[Kokkos::min(start(i + 1) - start(i), 63)]++) = i;
            });
    }
#endif

    // SCRATCH (ROOF_SORT_FACES): faces in order of their owner, cell lists as they are, in arrays
    // of the hydro; the mesh's numbering untouched. Each list keeps its order, so the bits do not change.
    bool sort_faces_ = std::getenv("ROOF_SORT_FACES") != nullptr;
    bool faces_stale_ = true;
    Kokkos::View<int*, Memory> sorted_owner_, sorted_neighbour_, sorted_list_, sorted_new_;
    typename Mesh::Rows::non_const_type sorted_area_, sorted_centroid_;
    void apply_sorted_faces() {
        if (faces_stale_) build_sorted_faces();
        faces_stale_ = false;
        geometry_.owner = sorted_owner_;
        geometry_.neighbour = sorted_neighbour_;
        geometry_.face = sorted_list_;
        geometry_.area = sorted_area_;
        geometry_.face_centroid = sorted_centroid_;
    }
    void build_sorted_faces() {
        const Geometry geo = geometry_;
        const int faces = faces_, entries = static_cast<int>(geo.face.extent(0));
        if (static_cast<int>(sorted_new_.extent(0)) < faces) {
            const int capacity = faces + faces / 16;
            sorted_owner_ = Kokkos::View<int*, Memory>("sorted_owner", capacity);
            sorted_neighbour_ = Kokkos::View<int*, Memory>("sorted_neighbour", capacity);
            sorted_new_ = Kokkos::View<int*, Memory>("sorted_new", capacity);
            sorted_area_ = decltype(sorted_area_)("sorted_area", capacity);
            sorted_centroid_ = decltype(sorted_centroid_)("sorted_centroid", capacity);
        }
        if (static_cast<int>(sorted_list_.extent(0)) < entries)
            sorted_list_ = Kokkos::View<int*, Memory>("sorted_list", entries + entries / 16);
        const auto owner = sorted_owner_, neighbour = sorted_neighbour_, renumbered = sorted_new_, list = sorted_list_;
        const auto area = sorted_area_, centroid = sorted_centroid_;
        Kokkos::parallel_scan(
            "roof::sort_faces", Kokkos::RangePolicy<ExecSpace>(exec_, 0, n_), KOKKOS_LAMBDA(int i, int& sum, bool final) {
                for (int k = geo.start(i); k < geo.start(i + 1); ++k) {
                    const int f = geo.face(k);
                    if (geo.owner(f) != i) continue;
                    if (final) renumbered(f) = sum;
                    ++sum;
                }
            });
        Kokkos::parallel_for(
            "roof::copy_faces", Kokkos::RangePolicy<ExecSpace>(exec_, 0, faces), KOKKOS_LAMBDA(int f) {
                const int to = renumbered(f);
                owner(to) = geo.owner(f);
                neighbour(to) = geo.neighbour(f);
                for (int a = 0; a < D; ++a) {
                    area(to, a) = geo.area(f, a);
                    centroid(to, a) = geo.face_centroid(f, a);
                }
            });
        Kokkos::parallel_for(
            "roof::copy_list", Kokkos::RangePolicy<ExecSpace>(exec_, 0, entries), KOKKOS_LAMBDA(int k) { list(k) = renumbered(geo.face(k)); });
    }

    // Sizes of the per-cell rows, each part on a 32-byte boundary.
    static constexpr std::size_t sectors(std::size_t bytes) { return (bytes + 31) / 32 * 32; }
    std::size_t prim_bytes() const { return sectors(sizeof(double) * (V + 2) * static_cast<std::size_t>(n_)); }
    std::size_t gradient_bytes() const { return order_ == 1 ? sizeof(GStore) * gradient_width * static_cast<std::size_t>(n_) : 0; }
    std::size_t exponent_bytes() const { return order_ == 1 && P::half ? sectors(sizeof(std::uint32_t) * static_cast<std::size_t>(n_)) : 0; }
    std::size_t cell_row_bytes() const { return prim_bytes() + gradient_bytes() + exponent_bytes(); }

    // Primitive rows, gradient rows (and FP16 exponents), then face flux rows
    // (per-face loop), in the mesh's scratch memory, each part starting on a
    // 32-byte boundary; two passes: the cell rows in held_, the fluxes alone
    // in the scratch.
    void borrow_scratch() {
        const std::size_t flux_bytes =
            update_ == Update::per_face ? sizeof(FluxStore) * V * static_cast<std::size_t>(faces_) : 0;
        const bool held = integrator_ == Integrator::two_pass;
        char* base = held ? held_.data() : mesh_->scratch(cell_row_bytes() + flux_bytes).data();
        char* fluxes = held ? mesh_->scratch(flux_bytes).data() : base + cell_row_bytes();
        prims_ = Prims(reinterpret_cast<double*>(base), n_);
        base += prim_bytes();
        if (order_ == 1) gradients_ = Gradients(reinterpret_cast<GStore*>(base), n_);
        if (exponent_bytes() > 0) exponents_ = Exponents(reinterpret_cast<std::uint32_t*>(base + gradient_bytes()), n_);
        if (update_ == Update::per_face) flux_ = FaceFluxes(reinterpret_cast<FluxStore*>(fluxes), faces_);
    }

    // W = primitive(Q / V), the sound speed and the radius of every cell, once per step.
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
    // Row i of the primitives.
    KOKKOS_INLINE_FUNCTION static State primitive_row(const Prims& prim, int i) {
        return make_state<D>([&](int v) { return prim(i, v); });
    }

    // The sweep of time_step() over cell i's face list (one thread per cell):
    //   - (Moving) the point velocity, AREPO-ng's set_vertex_velocities
    //     (src/voronoi/voronoi_vertex_velocities.cc:26-139 with
    //     REGULARIZE_MESH_CM_DRIFT, _USE_SOUNDSPEED, _FACE_ANGLE): the fluid
    //     velocity (:31), plus, for a cell whose largest face angle
    //     sqrt(A / pi) / (d_ij / 2) (src/voronoi/cell.cc:563, 576-578; in 2D
    //     A / 2 / (d_ij / 2), A the face's length, AREPO voronoi_2d.c:1309)
    //     exceeds 0.75 cell_max_angle_factor, a drift towards the cell's
    //     centroid at fraction * c, fraction rising linearly from 0 to
    //     cell_shaping_speed at cell_max_angle_factor (:100-106, :109-137; no
    //     gravity);
    //   - (Grad) the gradients of the primitives as AREPO's next generation
    //     computes them (Arepo2-nextgeneration-SoA, src/mesh/mesh_gradients.cc:16-106):
    //     the area-weighted least-squares fit W_j - W_i = a + g.d_ij with an
    //     intercept, d_ij between the centroids, summed here and solved after
    //     the loop; with the weights option g = sum over the face neighbours
    //     j of weight_k (W_j - W_i), the mesh's weights of the list entry
    //     (:59; tet_mesh::gradient_weights); then, for each variable, the gradient
    //     is scaled down face by face (faces above 1e-6 of the cell's surface,
    //     in the cell's face order) until the value extrapolated to every face
    //     centroid stays within the range of the neighbours' values (:62-97,
    //     limit_gradient :120-148).
    // The point velocities are the arithmetic of main 3fd11aa's kernel (its bits).
    template <bool Moving, bool Grad>
    struct Sweep {
        Prims prim;
        Points w;
        Gradients g;
        Exponents exponents;
        Geometry geo;
        Gas gas;
        Limiter limiter;

        KOKKOS_INLINE_FUNCTION void operator()(int i) const {
            constexpr bool exact = std::is_same_v<G, double>;
            const State Wi = primitive_row(prim, i);
            double surface = 0, smallest_face = Kokkos::Experimental::infinity_v<double>, max_angle = 0;
            Gradient<D, G> grad;
            // The neighbours' range: values W_j (double), or differences
            // W_j - W_i (reduced precision: rounded once).
            G lo[V], hi[V];
            for (int v = 0; v < V; ++v) {
                grad[v] = hydro::Vec<D, G>{};
                lo[v] = Kokkos::Experimental::finite_max_v<G>;
                hi[v] = -Kokkos::Experimental::finite_max_v<G>;
            }
            // Without weights: the fit's normal equations M x = b, summed here
            // (main's arithmetic), solved after the loop.
            constexpr int U = D + 1;
            G M[U][U] = {};
            G b[V][U] = {};
            const Vec centroid = geo.row(geo.centroid, i);
            for (int k = geo.start(i); k < geo.start(i + 1); ++k) {
                const int f = geo.face(k), j = geo.other(f, i);
                const State Wj = primitive_row(prim, j);
                const Vec d = geo.separation(i, j);
                const Vec a = geo.area_of(f);
                const double magnitude = Kokkos::sqrt(dot(a, a));
                surface += magnitude;
                smallest_face = Kokkos::fmin(smallest_face, magnitude);
                if constexpr (Moving) max_angle = Kokkos::fmax(max_angle, face_angle(magnitude) / (0.5 * Kokkos::sqrt(dot(d, d))));
                if constexpr (Grad) {
                    G weight[D], X[U];
                    if constexpr (Mesh::with_weights) {
                        for (int c = 0; c < D; ++c) weight[c] = static_cast<G>(geo.weights(k, c));
                    } else {
                        const Vec between = d + geo.row(geo.centroid, j) - centroid;
                        X[0] = 1;  // the regressors (1, d), weighted by the area
                        for (int p = 1; p < U; ++p) X[p] = static_cast<G>(between[p - 1]);
                        const G w = static_cast<G>(magnitude);
                        for (int p = 0; p < U; ++p)
                            for (int s = p; s < U; ++s) M[p][s] += w * X[p] * X[s];
                    }
                    for (int v = 0; v < V; ++v) {
                        const double dW = Wj[v] - Wi[v];
                        if constexpr (Mesh::with_weights) {
                            for (int c = 0; c < D; ++c) grad[v][c] += weight[c] * static_cast<G>(dW);
                        } else {
                            const G w = static_cast<G>(magnitude);
                            for (int p = 0; p < U; ++p) b[v][p] += w * X[p] * static_cast<G>(dW);
                        }
                        const G value = exact ? static_cast<G>(Wj[v]) : static_cast<G>(dW);
                        lo[v] = Kokkos::fmin(lo[v], value);
                        hi[v] = Kokkos::fmax(hi[v], value);
                    }
                }
            }
            // Rare: a face below 1e-6 of the surface does not count for the
            // range or the limiter. The common case needs no loop for the
            // surface and no face area in the limiter's loop.
            const double tiny = 1e-6 * surface;
            const bool any_tiny = smallest_face < tiny;
            if constexpr (Grad) {
                if (any_tiny) neighbour_range(i, Wi, tiny, lo, hi);
            }
            if constexpr (Grad && !Mesh::with_weights) solve(M, b, grad);
            if constexpr (Moving) {
                double fraction = 0;
                if (max_angle > 0.75 * cell_max_angle_factor)
                    fraction = max_angle > cell_max_angle_factor
                                   ? cell_shaping_speed
                                   : cell_shaping_speed * (max_angle - 0.75 * cell_max_angle_factor) / (0.25 * cell_max_angle_factor);
                Vec wi = velocity(Wi);
                const Vec c = centroid;  // centroid - generator = -dx of AREPO
                const double cd = Kokkos::sqrt(dot(c, c));
                if (cd > 0 && fraction > 0) wi = wi + c * (fraction * prim(i, V) / cd);
                for (int a = 0; a < D; ++a) w(i, a) = wi[a];
            }
            if constexpr (Grad) {
                // limit_gradient (mesh_gradients.cc:120-148), face by face.
                for (int k = geo.start(i); k < geo.start(i + 1); ++k) {
                    if (limiter == Limiter::none) break;
                    const int f = geo.face(k);
                    if (any_tiny) {
                        const Vec a = geo.area_of(f);
                        if (Kokkos::sqrt(dot(a, a)) < tiny) continue;
                    }
                    const int j = geo.other(f, i);
                    const Vec offset = limiter == Limiter::face_centroid
                                           ? geo.face_offset(f, i)
                                           : geo.separation(i, j) + geo.row(geo.centroid, j) - centroid;
                    const hydro::Vec<D, G> rg = cast<G>(offset);
                    for (int v = 0; v < V; ++v) {
                        const G dp = dot(grad[v], rg);
                        if constexpr (exact) {
                            if (dp > 0 && Wi[v] + dp > hi[v])
                                grad[v] = grad[v] * (hi[v] > Wi[v] ? (hi[v] - Wi[v]) / dp : 0.0);
                            else if (dp < 0 && Wi[v] + dp < lo[v])
                                grad[v] = grad[v] * (lo[v] < Wi[v] ? (lo[v] - Wi[v]) / dp : 0.0);
                        } else {
                            if (dp > 0 && dp > hi[v])
                                grad[v] = grad[v] * (hi[v] > 0 ? hi[v] / dp : G(0));
                            else if (dp < 0 && dp < lo[v])
                                grad[v] = grad[v] * (lo[v] < 0 ? lo[v] / dp : G(0));
                        }
                    }
                }
                store(i, grad);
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
                const int f = geo.face(k), j = geo.other(f, i);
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

        // The gradient part of the fit's solution, M x_v = b_v for every
        // variable: M is symmetric positive definite, Cholesky M = L L^T once.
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

        // The row of cell i; FP16: each variable group (rho, v, P) scaled by
        // 2^k so that its largest component lies in [2^14, 2^15), k in
        // exponents(i) (one byte per group).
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

    // The cell terms of the time step (see time_step()).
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
    // The pair terms: vsig_ij and d_ij are the same from both sides, so each
    // face gives both cells' terms at once; only their minimum is wanted.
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

    // Runs the sweep; returns the global time step.
    double sweep(double courant) {
        const bool moving = motion_ == Motion::moving;
        if (order_ == 1)
            return moving ? sweep<true, 1>(courant) : sweep<false, 1>(courant);
        return moving ? sweep<true, 0>(courant) : sweep<false, 0>(courant);
    }
    template <bool Moving, int Order>
    double sweep(double courant) {
        const Kokkos::RangePolicy<ExecSpace> cells(exec_, 0, n_);
        if constexpr (Moving || Order == 1)
#ifdef ROOF_SIGMA
            Kokkos::parallel_for("hydro::sweep", cells,
                                 Ordered<Sweep<Moving, Order == 1>>{{prims_, w_, gradients_, exponents_, geometry_, gas_, limiter_}, visit_});
#else
            Kokkos::parallel_for("hydro::sweep", cells,
                                 Sweep<Moving, Order == 1>{prims_, w_, gradients_, exponents_, geometry_, gas_, limiter_});
#endif
        double by_cell = 0, by_face = 0;
        Kokkos::parallel_reduce("hydro::cell_step", cells, CellStep<Moving>{prims_, w_, courant}, Kokkos::Min<double>(by_cell));
        Kokkos::parallel_reduce("hydro::face_step", Kokkos::RangePolicy<ExecSpace>(exec_, 0, faces_),
                                FaceStep{prims_, geometry_, courant}, Kokkos::Min<double>(by_face));
        return Kokkos::min(by_cell, by_face);
    }

    // The points drift by dt * w and stay in the box; the mesh is updated.
    void move(double dt, Timings* timings) {
        const auto x = x_;
        const auto w = w_;
        const exact_predicates::BoxN<D> box = mesh_->sides();
        Kokkos::parallel_for(
            "hydro::drift", Kokkos::RangePolicy<ExecSpace>(exec_, 0, n_), KOKKOS_LAMBDA(int i) {
                for (int a = 0; a < D; ++a) {
                    const double moved = x(i, a) + dt * w(i, a);
                    x(i, a) = moved - box.side[a] * Kokkos::floor(moved / box.side[a]);
                }
            });
        phase_end(timings, &Timings::drift);
        geometry_ = {};  // no reference to what the update may reallocate
        const voronoi::Report report = mesh_->update(x_);
        mesh_stats_.updates += 1;
        mesh_stats_.rebuilds += report.rebuilt;
        mesh_stats_.stuck += report.stuck;
        mesh_stats_.host_flips += report.host_flips;
        mesh_stats_.device_flips += report.flips;
        phase_end(timings, &Timings::mesh);
        mesh_->update_cells();
        faces_stale_ = true;
#ifdef ROOF_SIGMA
        order_stale_ = true;
#endif
        refresh();
        phase_end(timings, &Timings::cells);
    }

    // The flux through face f (times its area, from owner to neighbour);
    // `fallbacks` counts the sides that took the cell's state.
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
        // As AREPO's prepare_state (mesh_fluxes.cc:451-479): the time and
        // space extrapolations are added only if rho and P stay positive;
        // otherwise the cell's own state is used. The space extrapolation
        // goes to where the face centroid is at the half step,
        // r + dt/2 w_face: the half step in the frame of the moving cell
        // (see the notes; AREPO-ng shifts its extrapolation the same way,
        // mesh_fluxes.cc:441). Reduced precision: the change of the state
        // (half step and extrapolation) in G, added to the double W.
        // Order 0: W straight into the Riemann solve, computed here from Q
        // and not read from the primitive rows: the compilers contract its
        // products into the solver's sums (euler.hpp), and with loads the
        // bits are not main's (research_notes/hydro_speed_2026-11-04.md).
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
        // The face velocity of AREPO-ng's prepare_face_velocity
        // (mesh_fluxes.cc:294-331): the mean of the two point velocities
        // plus, along the generator direction n, (c.(w_L - w_R)) / |d| with
        // c the face centroid relative to the generators' midpoint, |c|
        // limited to 0.9 |d|.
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
        // The Riemann solve along the unit normal n; float: in the face's
        // frame (velocities relative to wf in double, then rounded), the flux
        // back to the lab frame in double.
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
        // fallbacks_o, fallbacks_j: the sides of owner and neighbour that took the cell's state.
        KOKKOS_INLINE_FUNCTION State operator()(int f, int& fallbacks_o, int& fallbacks_j) const {
            const int o = geo.owner_of(f), j = geo.neighbour_of(f);
            const Vec a = geo.area_of(f);
            const double magnitude = Kokkos::sqrt(dot(a, a));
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

#ifdef ROOF_REUSE
    // SCRATCH: pass 2 per cell, once: row i = W - dt A(W) g (dt the whole step) and c - c_old + dt w / 2 ... see build_pass2_rows().
    using Pass2Rows = Kokkos::View<double* [V + D], Kokkos::LayoutRight, Memory>;
#endif
    // The fluxes of the two-pass integrator (step_two_pass()). First pass: the
    // mesh of t^n, W^n + g (x_f^n - c^n), no half step. Second pass: the mesh of
    // t^n+1, W^n - dt A(W^n) g + g (x_f^n+1 - c^n), which is FaceFlux::side with
    // twice the step as its dt and d = x_f^n+1 - c^n: the generator moved by
    // dt w^n, c holds the centroids relative to their generators.
    template <bool Second>
    struct TwoPassFlux : FaceFlux<1, true> {
        Points old_centroid;
#ifdef ROOF_REUSE
        Pass2Rows rows;
#endif

        KOKKOS_INLINE_FUNCTION State pass_side(int i, Vec r, int& fallbacks) const {
            if constexpr (Second) {
#ifdef ROOF_REUSE
                if constexpr (std::is_same_v<G, double>) {
                    const Gradient<D, G> grad = this->gradient(i);
                    const Vec shifted = r + make_vec<D>([&](int a) { return rows(i, V + a); });
                    State Wf;
                    for (int v = 0; v < V; ++v) Wf[v] = rows(i, v) + dot(grad[v], shifted);
                    if (Wf[0] > 0 && Wf[D + 1] > 0) return Wf;
                    ++fallbacks;
                    return primitive_row(this->prim, i);
                }
#endif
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
            const Vec wf = this->face_velocity(f, o, j);
            const State L = pass_side(o, this->geo.face_offset(f, o), fallbacks_o);
            const State R = pass_side(j, this->geo.face_offset(f, j), fallbacks_j);
            State F = this->solve(L, R, a * (1.0 / magnitude), wf, this->gas);
            for (int v = 0; v < V; ++v) F[v] *= magnitude;
            return F;
        }
    };

    // The two-pass integrator of AREPO next generation (Arepo2-nextgeneration,
    // src/main/run.cc, src/mesh/mesh_fluxes.cc). The fluxes at the start of the
    // step (run.cc:284, dtExtrapolation 0 at mesh_fluxes.cc:620), half applied
    // (fac, mesh_fluxes.cc:144); the points drift with w^n and the mesh is
    // updated; the fluxes on the new mesh, with its areas, normals and face
    // centroids and the face velocities of w^n (run.cc:165,
    // prepare_face_velocity at mesh_fluxes.cc:574), from the same W^n and g
    // advanced a whole step (mesh_fluxes.cc:640-712; AREPO's d -= dt v with the
    // convective derivative is -dt A here), half applied. The primitives from
    // the new volumes and the gradients follow at the next time_step()
    // (run.cc:210, 219). One mesh update per step, two flux sweeps. Extra
    // memory: held_ and the centroids of t^n; the scratch then needs only the
    // fluxes, so the cell rows are not paid for twice.
    void step_two_pass(double dt, Timings* timings) {
        const auto old = old_centroid_;
        const Geometry geo = geometry_;
        Kokkos::parallel_for(
            "hydro::keep_centroids", Kokkos::RangePolicy<ExecSpace>(exec_, 0, n_), KOKKOS_LAMBDA(int i) {
                for (int a = 0; a < D; ++a) old(i, a) = geo.centroid(i, a);
            });
#ifdef ROOF_REUSE
        apply<1>(TwoPassFlux<false>{{q_, prims_, gradients_, exponents_, w_, geometry_, gas_, 0.0}, old_centroid_, {}}, 0.5 * dt, timings);
#else
        apply<1>(TwoPassFlux<false>{{q_, prims_, gradients_, exponents_, w_, geometry_, gas_, 0.0}, old_centroid_}, 0.5 * dt, timings);
#endif
        const long long first = fallbacks_;
        move(dt, timings);
        borrow_scratch();
#ifdef ROOF_REUSE
        if (pass2_rows_.extent(0) == 0) pass2_rows_ = Pass2Rows("pass2_rows", n_);
        build_pass2_rows(dt);
        phase_end(timings, &Timings::fluxes);
        apply<1>(TwoPassFlux<true>{{q_, prims_, gradients_, exponents_, w_, geometry_, gas_, 2 * dt}, old_centroid_, pass2_rows_}, 0.5 * dt, timings);
#else
        apply<1>(TwoPassFlux<true>{{q_, prims_, gradients_, exponents_, w_, geometry_, gas_, 2 * dt}, old_centroid_}, 0.5 * dt, timings);
#endif
        fallbacks_ += first;
    }

#ifdef ROOF_REUSE
    Pass2Rows pass2_rows_;
    void build_pass2_rows(double dt) {
        const auto rows = pass2_rows_;
        const FaceFlux<1, true> f{q_, prims_, gradients_, exponents_, w_, geometry_, gas_, 2 * dt};
        const auto old = old_centroid_;
        const Geometry geo = geometry_;
        const Gas gas = gas_;
        const double h = dt;
        Kokkos::parallel_for(
            "roof::pass2_rows", Kokkos::RangePolicy<ExecSpace>(exec_, 0, n_), KOKKOS_LAMBDA(int i) {
                const State W = primitive_row(f.prim, i);
                (void)gas;
                (void)h;
                (void)rows;
                (void)W;
                if constexpr (std::is_same_v<G, double>) {
                    const State half = half_step(W, f.gradient(i), 2 * h, gas);
                    for (int v = 0; v < V; ++v) rows(i, v) = half[v];
                }
                const Vec moved = geo.row(f.w, i) * h;
                const Vec shift = geo.row(geo.centroid, i) - geo.row(old, i) + moved;
                for (int a = 0; a < D; ++a) rows(i, V + a) = shift[a];
            });
    }
#endif

    template <int Order>
    void advance(double dt, Timings* timings) {
        if (motion_ == Motion::moving)
            advance<Order, true>(dt, timings);
        else
            advance<Order, false>(dt, timings);
    }

    template <int Order, bool Moving>
    void advance(double dt, Timings* timings) {
        apply<Order>(FaceFlux<Order, Moving>{q_, prims_, gradients_, exponents_, w_, geometry_, gas_, dt}, dt, timings);
    }

    // Q -= dt * sum over the cell's faces of the outgoing flux.
    template <int Order, class Flux>
    void apply(const Flux& flux, double dt, Timings* timings) {
        const Geometry geo = geometry_;
        const auto q = q_;
        if (update_ == Update::per_cell) {
            // In place at order 1: the fluxes read only the primitive and
            // gradient rows; order 0 reads Q (FaceFlux::side), so into next_.
            // Each cell counts the fallbacks of its own sides.
            const auto next = Order == 0 ? next_ : q_;
            Kokkos::parallel_reduce(
                "hydro::fluxes_and_update", Kokkos::RangePolicy<ExecSpace>(exec_, 0, n_),
                KOKKOS_LAMBDA(int i, long long& count) {
                    State sum{};
                    for (int k = geo.start(i); k < geo.start(i + 1); ++k) {
                        const int f = geo.face(k);
                        int fallbacks_o = 0, fallbacks_j = 0;
                        const State F = flux(f, fallbacks_o, fallbacks_j);
                        const bool owned = geo.owner_of(f) == i;
                        count += owned ? fallbacks_o : fallbacks_j;
                        const double sign = owned ? 1.0 : -1.0;
                        for (int v = 0; v < V; ++v) sum[v] += sign * F[v];
                    }
                    for (int v = 0; v < V; ++v) next(i, v) = q(i, v) - dt * sum[v];
                },
                fallbacks_);
            phase_end(timings, &Timings::fluxes);
            if constexpr (Order == 0) std::swap(q_, next_);
            return;
        }
        const auto F = flux_;
#ifdef ROOF_SIGMA
        const auto order = visit_;
#endif
        Kokkos::parallel_reduce(
            "hydro::fluxes", Kokkos::RangePolicy<ExecSpace>(exec_, 0, faces_),
            KOKKOS_LAMBDA(int f, long long& count) {
                int fallbacks = 0;
                const State value = flux(f, fallbacks, fallbacks);
                count += fallbacks;
                for (int v = 0; v < V; ++v) F(f, v) = static_cast<FluxStore>(value[v]);
            },
            fallbacks_);
        phase_end(timings, &Timings::fluxes);
        Kokkos::parallel_for(
            "hydro::update", Kokkos::RangePolicy<ExecSpace>(exec_, 0, n_), KOKKOS_LAMBDA(int index) {
#ifdef ROOF_SIGMA
                const int i = order(index);
#else
                const int i = index;
#endif
                State sum{};
                for (int k = geo.start(i); k < geo.start(i + 1); ++k) {
                    const int f = geo.face(k);
                    const double sign = geo.owner_of(f) == i ? 1.0 : -1.0;
                    for (int v = 0; v < V; ++v) sum[v] += sign * static_cast<double>(F(f, v));
                }
                for (int v = 0; v < V; ++v) q(i, v) = q(i, v) - dt * sum[v];
            });
        phase_end(timings, &Timings::update);
    }

private:
    ExecSpace exec_;
    Mesh* mesh_;
    Gas gas_;
    int order_;
    Update update_;
    Limiter limiter_;
    Motion motion_;
    Integrator integrator_;
    int n_, faces_ = 0;
    bool swept_ = false;
    long long fallbacks_ = 0;
    Kokkos::Timer timer_;
    Cells q_, next_;
    Prims prims_;
    Points x_, w_;
    Points old_centroid_;              // two passes: the centroids of t^n
    Kokkos::View<char*, Memory> held_;  // two passes: the rows of prims_, gradients_, exponents_
    Gradients gradients_;
    Exponents exponents_;
    FaceFluxes flux_;
    Geometry geometry_;
    MeshStats mesh_stats_;
};

}  // namespace hydro
