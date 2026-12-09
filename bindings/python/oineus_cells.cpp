#include "oineus_persistence_bindings.h"

#include <algorithm>
#include <stdexcept>
#include <vector>

// Reject vertex lists that the C++ Simplex constructor would silently accept and
// then mis-encode: an empty list, negative indices, duplicates, or ids too large. The constructor
// sorts and dedups, so e.g. [0,0] and [0,1] would collide on the same uid, and a
// negative vertex is cast to size_t deep inside the combinatorial-number-system
// encoder. This runs only at the Python trust boundary -- bulk C++ filtration
// builders emit valid cells by construction and never take this path, so there is
// no hot-loop cost (see plan: validate at the boundary, not in the core).
static void validate_simplex_vertices(const oin::Simplex<oin_int>::IdxVector& vs)
{
    if (vs.empty())
        throw std::invalid_argument("Simplex: vertex list must be non-empty");
    // the combinatorial uid (simplex.h:simplex_uid) packs n_vertices+1 into the top
    // 4 bits of the 128-bit uid, so it can only distinguish up to 15 -> at most 14
    // vertices (dimension 13). Beyond that the field wraps and uids collide silently
    // (range(14) == range(30)); reject it rather than corrupt the topology.
    if (vs.size() > 14)
        throw std::invalid_argument(
            "Simplex: at most 14 vertices (dimension 13) are supported by the uid encoding");
    for (oin_int v : vs)
        if (v < 0)
            throw std::invalid_argument("Simplex: vertex indices must be non-negative");
    std::vector<oin_int> sorted_vs(vs.begin(), vs.end());
    std::sort(sorted_vs.begin(), sorted_vs.end());
    if (std::adjacent_find(sorted_vs.begin(), sorted_vs.end()) != sorted_vs.end())
        throw std::invalid_argument("Simplex: vertex indices must be distinct");
    // the rank sum_i C(v_i, i + 1) must fit below the size tag
    if (oin::simplex_uid<oin_int>(sorted_vs) == 0)
        throw std::invalid_argument(
            "Simplex: vertex ids too large for the uid encoding (sum_i C(v_i, i + 1) over the sorted vertices must be below 2^124)");
}

// join() adds one vertex to an existing simplex without going through the
// validating constructors, so it needs the same trust-boundary checks: the new
// vertex must be non-negative, not already present (else it collapses to a
// duplicate and mis-encodes the uid), and must not push the result past the
// 14-vertex uid limit.
static void validate_join_vertex(const oin::Simplex<oin_int>::IdxVector& vs, oin_int new_vertex)
{
    if (new_vertex < 0)
        throw std::invalid_argument("Simplex.join: new vertex must be non-negative");
    for (oin_int v : vs)
        if (v == new_vertex)
            throw std::invalid_argument("Simplex.join: new vertex is already present (would duplicate)");
    if (vs.size() + 1 > 14)
        throw std::invalid_argument("Simplex.join: result exceeds 14 vertices (dimension 13) supported by the uid encoding");
    std::vector<oin_int> joined(vs.begin(), vs.end());
    joined.insert(std::upper_bound(joined.begin(), joined.end(), new_vertex), new_vertex);
    if (oin::simplex_uid<oin_int>(joined) == 0)
        throw std::invalid_argument("Simplex.join: vertex ids too large for the uid encoding");
}

// A fat simplex materialized from a bit-packed or Freudenthal filtration can have more
// vertices, or larger ids, than its uid can encode (simplex_uid returns 0 then)
template<class S>
static auto checked_uid(const S& sigma)
{
    auto uid = sigma.get_uid();
    if (uid == 0)
        throw std::invalid_argument("Simplex.uid: this simplex has no uid (more than 14 vertices, or "
                "vertex ids too large for its dimension); use its filtration's raw uids instead");
    return uid;
}

// the ProdSimplex overloads that take cells skip validate_simplex_vertices, and a cell
// materialized from a bit-packed or Freudenthal filtration can be beyond the uid's limits
template<class P>
static P checked_product(P prod)
{
    if (oin::has_unencodable_uid(prod))
        throw std::invalid_argument("ProdSimplex: a factor has no uid (more than 14 vertices, or "
                "vertex ids too large for its dimension)");
    return std::move(prod);
}

template<class S>
static auto checked_boundary(const S& sigma)
{
    auto boundary = sigma.boundary();
    for(const auto& uid : boundary)
        if (uid == 0)
            throw std::invalid_argument("Simplex.boundary: the facets of this simplex have no uid (more than 14 "
                    "vertices, or vertex ids too large for their dimension)");
    return boundary;
}

// A cube uid packs (vertex_id << OINEUS_MAX_CUBE_DIM) | face-bits. Reject values the
// dense uid->sorted_id index (filtration.h:212) would OOB on: a negative uid casts to a
// huge size_t, and an out-of-domain vertex id blows up the flat-index allocation. Shared
// by both the combinatorial (CombinatorialCube_ND) and value (Cube_ND) constructors, so
// neither raw path can reach the unchecked C++ FatCube ctor.
template<int D, class Domain>
static void validate_cube_uid(oin_int x, const Domain& g)
{
    if (x < 0)
        throw std::invalid_argument("Cube: uid must be non-negative");
    if ((x >> OINEUS_MAX_CUBE_DIM) >= g.size())
        throw std::invalid_argument("Cube: uid out of range for this domain");
    const oin_int face_bits = x & ((oin_int(1) << OINEUS_MAX_CUBE_DIM) - 1);
    if (face_bits >> D)
        throw std::invalid_argument("Cube: uid spans a dimension outside the domain");
    // opposite corner must be in the domain (non-wrap): decode the anchor from the
    // vertex part of the uid and check each spanned dim has room.
    if (not g.wrap()) {
        auto anchor = g.id_to_point(x >> OINEUS_MAX_CUBE_DIM);
        auto dims = g.shape();
        for (int d = 0; d < D; ++d)
            if (((face_bits >> d) & 1) and anchor[d] + 1 >= dims[d])
                throw std::invalid_argument("Cube: uid spans past the domain boundary (opposite corner is outside the grid)");
    }
}

template<int D, class Point, class Domain>
static void validate_cube_anchor(const Point& anchor, const std::vector<oin_int>& spanning_dims, const Domain& g)
{
    if (not g.contains(anchor))
        throw std::invalid_argument("Cube: anchor_vertex is outside the domain");
    for (oin_int d : spanning_dims)
        if (d < 0 or d >= D)
            throw std::invalid_argument("Cube: spanning_dims must be in [0, ambient dim)");
    std::vector<oin_int> sd(spanning_dims);
    std::sort(sd.begin(), sd.end());
    if (std::adjacent_find(sd.begin(), sd.end()) != sd.end())
        throw std::invalid_argument("Cube: spanning_dims must be distinct");
    // The opposite corner (anchor + one step in each spanned dim) must also be in
    // the domain, else the cube has a vertex outside the grid and a malformed
    // boundary. On a wrapped grid the step wraps around and is always valid.
    if (not g.wrap()) {
        auto dims = g.shape();
        for (oin_int d : spanning_dims)
            if (anchor[d] + 1 >= dims[d])
                throw std::invalid_argument("Cube: spans past the domain boundary (opposite corner is outside the grid)");
    }
}

// Registered per Real (double on the top module, float32 in _f32). `using oin_real =
// Real` shadows the global alias so the body stays Real-generic. The Real-INDEPENDENT
// classes here (CombinatorialSimplex / CombinatorialProdSimplex / GridDomain /
// CombinatorialCube) are registered only when reg_indep is set; the Real-dependent
// value cells (Simplex / ProdSimplex / Grid / Cube_ND) are registered every time.
template<class Real>
void register_oineus_cells(nb::module_& m, bool reg_indep)
{
    using oin_real = Real;
    using Simplex = oin::Simplex<oin_int>;
    using SimplexValue = oin::CellWithValue<oin::Simplex<oin_int>, oin_real>;

    using ProdSimplex = oin::ProductCell<Simplex, Simplex>;
    using ProdSimplexValue = oin::CellWithValue<ProdSimplex, oin_real>;

    // Simplex and product of two simplices without value, vertices only
    const std::string pure_simplex_class_name = "CombinatorialSimplex";
    const std::string pure_prod_simplex_class_name = "CombinatorialProdSimplex";
    const std::string pure_cube_class_name = "CombinatorialCube";

    const std::string simplex_class_name = "Simplex";
    const std::string prod_simplex_class_name = "ProdSimplex";
    const std::string domain_class_name = "Grid";
    const std::string cube_class_name = "CubeValue";

    using SimplexStateTuple = std::tuple<decltype(Simplex::id_),
                                         Simplex::Uid,
                                         Simplex::IdxVector
                                         >;

    using SimplexValueStateTuple = std::tuple<decltype(SimplexValue::value_),
                                              decltype(SimplexValue::sorted_id_),
                                              decltype(SimplexValue::cell_)
                                             >;

    using ProdSimplexStateTuple = std::tuple<decltype(ProdSimplex::id_),
                                             decltype(ProdSimplex::cell_1_),
                                             decltype(ProdSimplex::cell_2_)
                                            >;

    using ProdSimplexValueStateTuple = std::tuple<decltype(ProdSimplexValue::value_),
                                                  decltype(ProdSimplexValue::sorted_id_),
                                                  decltype(ProdSimplexValue::cell_)
                                                 >;

    if (reg_indep)
    nb::class_<Simplex>(m, pure_simplex_class_name.c_str())
        .def("__init__", [](Simplex* p, const Simplex::IdxVector& vs) {
                validate_simplex_vertices(vs);
                new (p) Simplex(vs);
            }, nb::arg("vertices"))
        .def("__init__", [](Simplex* p, oin_int id, const Simplex::IdxVector& vs) {
                validate_simplex_vertices(vs);
                new (p) Simplex(id, vs);
            }, nb::arg("id"), nb::arg("vertices"))
        .def("__iter__", [](Simplex& sigma) { return nb::make_iterator(nb::type<Simplex>(), "vertices_iterator", sigma.get_vertices().begin(), sigma.get_vertices().end()); }, nb::keep_alive<0, 1>())
        .def("__getitem__", [](Simplex& sigma, Py_ssize_t i) {
                const auto& vs = sigma.get_vertices();
                Py_ssize_t n = static_cast<Py_ssize_t>(vs.size());
                if (i < 0)
                    i += n;
                if (i < 0 or i >= n)
                    throw std::out_of_range("Simplex vertex index out of range");
                return vs[i];
            })
        .def_prop_rw("id", &Simplex::get_id, &Simplex::set_id)
        // get_vertices / boundary are SFINAE-gated member templates on Simplex<Int,Enc>
        // (Fat-only), so they are bound via lambdas rather than &Simplex::method pointers.
        .def_prop_ro("vertices", [](const Simplex& s) { return s.get_vertices(); })
        .def_prop_ro("uid", &checked_uid<Simplex>)
        .def_prop_ro("dim", &Simplex::dim)
        .def("boundary", &checked_boundary<Simplex>)
        .def("join", [](const Simplex& sigma, oin_int new_vertex, oin_int new_id) {
                  validate_join_vertex(sigma.get_vertices(), new_vertex);
                  return sigma.join(new_id, new_vertex);
                },
                nb::arg("new_vertex"),
                nb::arg("new_id") = Simplex::k_invalid_id)
        .def(nb::self == nb::self)
        .def(nb::self != nb::self)
        .def(nb::hash(nb::self))
        .def("__getstate__", [](const Simplex& sigma) { return std::make_tuple(sigma.get_id(), sigma.get_uid(), sigma.get_vertices()); })
        .def("__setstate__", [](Simplex& sigma, const SimplexStateTuple& state) {
            // reconstruct from id + vertices; the cached uid (element 1) is recomputed
            // deterministically by the ctor, so it does not need to be restored
            new (&sigma) Simplex(std::get<0>(state), std::get<2>(state));
         })
        .def("__repr__", [](const Simplex& sigma) {
          std::stringstream ss;
          ss << sigma;
          return ss.str();
        });

    if (reg_indep)
    nb::class_<ProdSimplex>(m, pure_prod_simplex_class_name.c_str())
        .def("__init__", [](ProdSimplex* p, const Simplex::IdxVector& vertices_1, const Simplex::IdxVector& vertices_2) {
                validate_simplex_vertices(vertices_1);
                validate_simplex_vertices(vertices_2);
                new (p) ProdSimplex(Simplex(vertices_1), Simplex(vertices_2));
            }, nb::arg("vertices_1"), nb::arg("vertices_2"))
        .def_prop_rw("id", &ProdSimplex::get_id, &ProdSimplex::set_id)
        .def_prop_ro("factor_1", &ProdSimplex::get_factor_1)
        .def_prop_ro("factor_2", &ProdSimplex::get_factor_2)
        .def_prop_ro("uid", &ProdSimplex::get_uid)
        .def_prop_ro("dim", &ProdSimplex::dim)
        .def("boundary", &ProdSimplex::boundary)
        .def(nb::self == nb::self)
        .def(nb::self != nb::self)
        .def(nb::hash(nb::self))
        .def("__getstate__", [](const ProdSimplex& sigma) ->ProdSimplexStateTuple { return std::make_tuple(sigma.id_, sigma.get_factor_1(), sigma.get_factor_2()); })
        .def("__setstate__", [](ProdSimplex& sigma, const ProdSimplexStateTuple& state) {
            ProdSimplex local = checked_product(ProdSimplex(std::get<1>(state), std::get<2>(state)));
            local.id_ = std::get<0>(state);
            new (&sigma) ProdSimplex(std::move(local));
         })
        .def("__repr__", [](const ProdSimplex& sigma) {
          std::stringstream ss;
          ss << sigma;
          return ss.str();
        });

    nb::class_<SimplexValue>(m, simplex_class_name.c_str())
            .def("__init__", [](SimplexValue* p, const Simplex::IdxVector& vs, oin_real value) {
                    validate_simplex_vertices(vs);
                    new (p) SimplexValue(Simplex(vs), value);
                }, nb::arg("vertices"), nb::arg("value")=0.0)
            .def("__init__", [](SimplexValue * p, oin_int id, const Simplex::IdxVector& vs, oin_real value) {
                    validate_simplex_vertices(vs);
                    new (p) SimplexValue(Simplex(id, vs), value);
                }, nb::arg("id"), nb::arg("vertices"), nb::arg("value"))
            .def("__iter__", [](SimplexValue& sigma) { return nb::make_iterator(nb::type<SimplexValue>(), "vertex_iterator", sigma.cell_.get_vertices().begin(), sigma.cell_.get_vertices().end()); }, nb::keep_alive<0, 1>())
            .def("__getitem__", [](SimplexValue& sigma, Py_ssize_t i) {
                    const auto& vs = sigma.cell_.get_vertices();
                    Py_ssize_t n = static_cast<Py_ssize_t>(vs.size());
                    if (i < 0)
                        i += n;
                    if (i < 0 or i >= n)
                        throw std::out_of_range("Simplex vertex index out of range");
                    return vs[i];
                })
            .def_prop_rw("id", &SimplexValue::get_id, &SimplexValue::set_id)
            .def_rw("sorted_id", &SimplexValue::sorted_id_)
            .def_prop_ro("vertices", &SimplexValue::template get_vertices<Simplex>, "simplex vertices")
            .def_prop_ro("uid", &checked_uid<SimplexValue>)
            .def_rw("value", &SimplexValue::value_)
            .def_prop_ro("dim", &SimplexValue::dim)
            .def("boundary", &checked_boundary<SimplexValue>)
            .def_prop_ro("combinatorial_simplex", &SimplexValue::get_cell)
            .def_prop_ro("combinatorial_cell", &SimplexValue::get_cell)
            .def("join", [](const SimplexValue& sigma, oin_int new_vertex, oin_real value, oin_int new_id) {
                      validate_join_vertex(sigma.cell_.get_vertices(), new_vertex);
                      return sigma.join(new_id, new_vertex, value);
                    },
                    nb::arg("new_vertex"),
                    nb::arg("value"),
                    nb::arg("new_id") = SimplexValue::k_invalid_id)
            .def(nb::self == nb::self)
            .def(nb::self != nb::self)
            .def(nb::hash(nb::self))
            .def("__getstate__", [](const SimplexValue& sigma) { return std::make_tuple(sigma.value_, sigma.sorted_id_, sigma.cell_); })
            .def("__setstate__", [](SimplexValue& sigma, const SimplexValueStateTuple& state) {
                new (&sigma) SimplexValue();
                sigma.value_ = std::get<0>(state);
                sigma.sorted_id_ = std::get<1>(state);
                sigma.cell_ = std::get<2>(state);
             })
            .def("__repr__", [](const SimplexValue& sigma) {
                  std::stringstream ss;
                  ss << sigma;
                  return ss.str();
                });

    nb::class_<ProdSimplexValue>(m, prod_simplex_class_name.c_str())
             .def("__init__", [](ProdSimplexValue* p, const Simplex::IdxVector& vertices_1, const Simplex::IdxVector& vertices_2, oin_real value) {
                      validate_simplex_vertices(vertices_1);
                      validate_simplex_vertices(vertices_2);
                      new (p) ProdSimplexValue(ProdSimplex(Simplex(vertices_1), Simplex(vertices_2)), value);
                    },
                    nb::arg("vertices_1"),
                    nb::arg("vertices_2"),
                    nb::arg("value"))
            .def("__init__", [](ProdSimplexValue* p, const SimplexValue& sigma, const SimplexValue& tau, oin_real value) {
                      new (p) ProdSimplexValue(checked_product(ProdSimplex(sigma.get_cell(), tau.get_cell())), value);
                    },
                    nb::arg("cell_1"),
                    nb::arg("cell_2"),
                    nb::arg("value"))
            .def("__init__", [](ProdSimplexValue* p, const Simplex& sigma, const Simplex& tau, oin_real value) {
                      new (p) ProdSimplexValue(checked_product(ProdSimplex(sigma, tau)), value);
                    },
                    nb::arg("cell_1"),
                    nb::arg("cell_2"),
                    nb::arg("value"))
            .def_prop_rw("id", &ProdSimplexValue::get_id, &ProdSimplexValue::set_id)
            .def_rw("sorted_id", &ProdSimplexValue::sorted_id_)
            .def_prop_ro("factor_1", &ProdSimplexValue::get_factor_1)
            .def_prop_ro("factor_2", &ProdSimplexValue::get_factor_2)
            .def_prop_ro("cell_1", &ProdSimplexValue::get_factor_1)
            .def_prop_ro("cell_2", &ProdSimplexValue::get_factor_2)
            .def_prop_ro("uid", &ProdSimplexValue::get_uid)
            .def_rw("value", &ProdSimplexValue::value_)
            .def_prop_ro("dim", &ProdSimplexValue::dim)
            .def("boundary", [](const ProdSimplexValue& s) { return s.boundary(); })
            .def_prop_ro("combinatorial_cell", &ProdSimplexValue::get_cell)
            .def(nb::self == nb::self)
            .def(nb::self != nb::self)
            .def(nb::hash(nb::self))
            .def("__getstate__", [](const ProdSimplexValue& sigma) -> ProdSimplexValueStateTuple { return std::make_tuple(sigma.value_, sigma.sorted_id_, sigma.cell_); })
            .def("__setstate__", [](ProdSimplexValue& sigma, const ProdSimplexValueStateTuple& state) {
                new (&sigma) ProdSimplexValue(checked_product(std::get<2>(state)), std::get<0>(state));
                sigma.sorted_id_ = std::get<1>(state);
             })
            .def("__repr__", [](const ProdSimplexValue& sigma) {
                      std::stringstream ss;
                      ss << sigma;
                      return ss.str();
                    });

    using GridDomain_1D = oin::GridDomain<oin_int, 1>;
    using GridDomain_2D = oin::GridDomain<oin_int, 2>;
    using GridDomain_3D = oin::GridDomain<oin_int, 3>;
    using GridDomain_4D = oin::GridDomain<oin_int, 4>;

    using Grid_1D = oin::Grid<oin_int, oin_real, 1>;
    using Grid_2D = oin::Grid<oin_int, oin_real, 2>;
    using Grid_3D = oin::Grid<oin_int, oin_real, 3>;
    using Grid_4D = oin::Grid<oin_int, oin_real, 4>;

    // Python sees the FAT cube (carries its domain, self-contained API). The
    // filtration stores the slim oin::Cube; Python accessors materialize FatCube.
    using Cube_1D = oin::FatCube<oin_int, 1>;
    using Cube_2D = oin::FatCube<oin_int, 2>;
    using Cube_3D = oin::FatCube<oin_int, 3>;
    using Cube_4D = oin::FatCube<oin_int, 4>;


    using CubeValue_1D = oin::CellWithValue<oin::FatCube<oin_int, 1>, oin_real>;
    using CubeValue_2D = oin::CellWithValue<oin::FatCube<oin_int, 2>, oin_real>;
    using CubeValue_3D = oin::CellWithValue<oin::FatCube<oin_int, 3>, oin_real>;
    using CubeValue_4D = oin::CellWithValue<oin::FatCube<oin_int, 4>, oin_real>;

    // ============ GridDomain bindings ============
    #define BIND_GRID_DOMAIN(DIM) \
        using GridDomain_##DIM##DStateTuple = std::tuple<decltype(GridDomain_##DIM##D::dims_), \
                                                        decltype(GridDomain_##DIM##D::strides_), \
                                                        decltype(GridDomain_##DIM##D::c_order_), \
                                                        decltype(GridDomain_##DIM##D::wrap_) \
                                                        >; \
        nb::class_<GridDomain_##DIM##D>(m, "GridDomain_" #DIM "D", #DIM "D grid domain") \
            .def("__init__", ([](GridDomain_##DIM##D* p, nb::args args) { \
                    if (args.size() != DIM) \
                        throw std::runtime_error("Expected " #DIM " arguments"); \
                    GridDomain_##DIM##D::GridPoint shape; \
                    for (size_t i = 0; i < DIM; ++i) \
                        shape[i] = nb::cast<int>(args[i]); \
                    new (p) GridDomain_##DIM##D(shape, false); \
                })) \
            .def_prop_ro("shape", [](const GridDomain_##DIM##D& g) { return g.shape(); }) \
            .def(nb::self == nb::self) \
            .def(nb::self != nb::self) \
            .def(nb::hash(nb::self)) \
            .def("__getstate__", [](const GridDomain_##DIM##D& g) { return std::make_tuple(g.dims_, g.strides_, g.c_order_, g.wrap_); }) \
            .def("__setstate__", [](GridDomain_##DIM##D& g, const GridDomain_##DIM##DStateTuple& state) { \
                new (&g) GridDomain_##DIM##D(); \
                g.dims_ = std::get<0>(state); \
                g.strides_ = std::get<1>(state); \
                g.c_order_ = std::get<2>(state); \
                g.wrap_ = std::get<3>(state); \
             }) \

    // GridDomain is Real-independent -- register once (default real)
    if (reg_indep) {
        BIND_GRID_DOMAIN(1);
        BIND_GRID_DOMAIN(2);
        BIND_GRID_DOMAIN(3);
        BIND_GRID_DOMAIN(4);
    }

    #undef BIND_GRID_DOMAIN

    // ============ Grid bindings ============
    #define BIND_GRID(DIM) \
        nb::class_<Grid_##DIM##D>(m, "Grid_" #DIM "D", #DIM "D grid with data") \
            .def("__init__", ([](Grid_##DIM##D * p, nb::ndarray<oin_real, nb::c_contig, nb::device::cpu> data, bool wrap, std::string values_on) \
                { \
                    if (data.ndim() != DIM) \
                        throw std::runtime_error("Array must be " #DIM "D"); \
                    oin_real* pdata {static_cast<oin_real*>(data.data())}; \
                    typename Grid_##DIM##D::GridPoint shape; \
                    for (size_t i = 0; i < DIM; ++i) \
                        shape[i] = data.shape(i); \
                    typename Grid_##DIM##D::DataLocation data_loc; \
                    if (values_on == "cells") \
                        data_loc = Grid_##DIM##D::DataLocation::CELL ; \
                    else if (values_on == "vertices") \
                        data_loc = Grid_##DIM##D::DataLocation::VERTEX ; \
                    else \
                        throw std::runtime_error("values_on must be either 'vertices' or 'cells'"); \
                    new (p) Grid_##DIM##D(shape, wrap, pdata, data_loc); \
                }), nb::arg("data"), nb::arg("wrap") = false, nb::arg("values_on") = "vertices", \
                    /* Grid borrows data.data() (it stores a non-owning const Real*), and the slim \
                       builders read it in a SECOND call after __init__ returns. Pin the array (the \
                       converted temporary, when a dtype conversion happens) to the Grid's lifetime so \
                       it cannot be freed between Grid(data) and grid.freudenthal_filtration_slim(). */ \
                    nb::keep_alive<1, 2>()) \
            /*.def_prop_ro("shape", [](const Grid_##DIM##D& g) { return g.domain().shape(); }) */ \
            .def_prop_ro("data_location", &Grid_##DIM##D::data_location_as_string) \
            .def("__repr__", [](const Grid_##DIM##D& g) { std::stringstream ss; ss << g; return ss.str(); }) \
            .def("__str__", [](const Grid_##DIM##D& g) { std::stringstream ss; ss << g; return ss.str(); }) \
            .def("cube_filtration", &Grid_##DIM##D::cube_filtration, \
                  nb::arg("max_dim") = DIM, nb::arg("negate") = false, nb::arg("n_threads") = 1, \
                  nb::call_guard<nb::gil_scoped_release, oineus_python::SignalGuard>()) \
            .def("cube_filtration_and_critical_indices", &Grid_##DIM##D::cube_filtration_and_critical_indices, \
                  nb::arg("max_dim") = DIM, nb::arg("negate") = false, nb::arg("n_threads") = 1, \
                  nb::call_guard<nb::gil_scoped_release, oineus_python::SignalGuard>()) \
            .def("freudenthal_filtration", &Grid_##DIM##D::freudenthal_filtration, \
                  nb::arg("max_dim") = DIM, nb::arg("negate") = false, nb::arg("n_threads") = 1, \
                  nb::call_guard<nb::gil_scoped_release, oineus_python::SignalGuard>()) \
            .def("freudenthal_filtration_and_critical_vertices", &Grid_##DIM##D::freudenthal_filtration_and_critical_vertices, \
                  nb::arg("max_dim") = DIM, nb::arg("negate") = false, nb::arg("n_threads") = 1, \
                  nb::call_guard<nb::gil_scoped_release, oineus_python::SignalGuard>()) \
            .def("freudenthal_filtration_slim", &Grid_##DIM##D::freudenthal_filtration_slim, \
                  nb::arg("max_dim") = DIM, nb::arg("negate") = false, nb::arg("n_threads") = 1, \
                  nb::call_guard<nb::gil_scoped_release, oineus_python::SignalGuard>()) \
            .def("freudenthal_filtration_and_critical_vertices_slim", &Grid_##DIM##D::freudenthal_filtration_and_critical_vertices_slim, \
                  nb::arg("max_dim") = DIM, nb::arg("negate") = false, nb::arg("n_threads") = 1, \
                  nb::call_guard<nb::gil_scoped_release, oineus_python::SignalGuard>()) \


    BIND_GRID(1);
    BIND_GRID(2);
    BIND_GRID(3);
    BIND_GRID(4);

    #undef BIND_GRID

    // ============ Cube bindings ============
    #define BIND_CUBE(DIM) \
        using Cube_##DIM##DStateTuple = std::tuple<oin_int, oin_int, GridDomain_##DIM##D>; \
        nb::class_<Cube_##DIM##D>(m, "CombinatorialCube_" #DIM "D") \
            .def("__init__", [](Cube_##DIM##D * p, const GridDomain_##DIM##D& g, oin_int x) { \
                    validate_cube_uid<DIM>(x, g); \
                    new (p) Cube_##DIM##D(x, g); \
                }, nb::arg("domain"), nb::arg("x")) \
            .def("__init__", [](Cube_##DIM##D * p, const Cube_##DIM##D::Point& anchor, const std::vector<oin_int>& spanning_dims, const GridDomain_##DIM##D& g) { \
                    validate_cube_anchor<DIM>(anchor, spanning_dims, g); \
                    new (p) Cube_##DIM##D(anchor, spanning_dims, g); \
                }, nb::arg("anchor_vertex"), nb::arg("spanning_dims"), nb::arg("domain")) \
            .def_prop_ro("dim", &Cube_##DIM##D::dim) \
            .def_prop_ro("uid", &Cube_##DIM##D::get_uid, "Get UID of a cube") \
            .def_prop_ro("vertices", &Cube_##DIM##D::get_vertices, "Get all vertices of a cube") \
            .def_prop_ro("anchor_vertex", &Cube_##DIM##D::anchor_vertex, "Get anchor vertex of a cube") \
            .def_prop_rw("id", &Cube_##DIM##D::get_id, &Cube_##DIM##D::set_id, "User ID of a cube") \
            .def_prop_ro("domain", &Cube_##DIM##D::global_domain) \
            .def("boundary", &Cube_##DIM##D::boundary_cubes, "boundary of a cube") \
            .def("coboundary", &Cube_##DIM##D::coboundary_cubes, "coboundary of a cube") \
            .def("top_cofaces", &Cube_##DIM##D::top_cofaces_cubes, "top cofaces of a cube") \
            .def("__repr__", &Cube_##DIM##D::pretty_print) \
            .def("__str__", &Cube_##DIM##D::pretty_print) \
            .def(nb::self == nb::self) \
            .def(nb::self != nb::self) \
            .def(nb::hash(nb::self)) \
            .def("__getstate__", [](const Cube_##DIM##D& c) -> Cube_##DIM##DStateTuple { return std::make_tuple(c.get_uid(), c.get_id(), c.global_domain()); }) \
            .def("__setstate__", [](Cube_##DIM##D& c, const Cube_##DIM##DStateTuple& state) { \
                    new (&c) Cube_##DIM##D(std::get<0>(state), std::get<2>(state)); \
                    c.set_id(std::get<1>(state)); \
                }) \

    // CombinatorialCube (FatCube) is Real-independent -- register once (default real)
    if (reg_indep) {
        BIND_CUBE(1);
        BIND_CUBE(2);
        BIND_CUBE(3);
        BIND_CUBE(4);
    }

    #undef BIND_CUBE

    #define BIND_CUBE_VALUE(DIM) \
         using CubeValue_##DIM##DStateTuple = std::tuple<decltype(CubeValue_##DIM##D::value_), \
                                                  decltype(CubeValue_##DIM##D::sorted_id_), \
                                                  decltype(CubeValue_##DIM##D::cell_) \
                                                 >; \
        nb::class_<CubeValue_##DIM##D>(m, "Cube_" #DIM "D") \
            .def("__init__", [](CubeValue_##DIM##D * p, const GridDomain_##DIM##D& g, oin_int x, oin_real value) { \
                    validate_cube_uid<DIM>(x, g); \
                    new (p) CubeValue_##DIM##D(Cube_##DIM##D(x, g), value); \
                }, nb::arg("domain"), nb::arg("x"), nb::arg("value")) \
            .def("__init__", [](CubeValue_##DIM##D * p, const typename Cube_##DIM##D::Point& anchor, const std::vector<oin_int>& spanning_dims, const GridDomain_##DIM##D& domain, oin_real value) { \
                    validate_cube_anchor<DIM>(anchor, spanning_dims, domain); \
                    new (p) CubeValue_##DIM##D(Cube_##DIM##D(anchor, spanning_dims, domain), value); \
                }, nb::arg("anchor_vertex"), nb::arg("spanning_dims"), nb::arg("domain"), nb::arg("value")) \
            .def_prop_rw("id", &CubeValue_##DIM##D::get_id, &CubeValue_##DIM##D::set_id, "User ID of a cube") \
            .def_rw("sorted_id", &CubeValue_##DIM##D::sorted_id_) \
            .def_prop_ro("dim", &CubeValue_##DIM##D::dim) \
            .def_prop_ro("uid", &CubeValue_##DIM##D::get_uid, "Get UID of a cube") \
            .def_rw("value", &CubeValue_##DIM##D::value_) \
            .def_prop_ro("combinatorial_cell", &CubeValue_##DIM##D::get_cell) \
            .def_prop_ro("vertices", &CubeValue_##DIM##D::template get_vertices<Cube_##DIM##D>, "Get all vertices of a cube") \
            .def("boundary", [](const CubeValue_##DIM##D& c) { return c.boundary(); }, "boundary of a cube") \
            .def("coboundary", &CubeValue_##DIM##D::template coboundary_cubes<Cube_##DIM##D>, "coboundary of a cube") \
            .def("top_cofaces", &CubeValue_##DIM##D::template top_cofaces<Cube_##DIM##D>, "top-dim cofaces of a cube") \
            .def("__repr__", &CubeValue_##DIM##D::pretty_print) \
            .def("__str__", &CubeValue_##DIM##D::pretty_print) \
            .def(nb::self == nb::self) \
            .def(nb::self != nb::self) \
            .def(nb::hash(nb::self)) \
            .def("__getstate__", [](const CubeValue_##DIM##D& c) -> CubeValue_##DIM##DStateTuple { return std::make_tuple(c.value_, c.sorted_id_, c.cell_); }) \
            .def("__setstate__", [](CubeValue_##DIM##D& c, const CubeValue_##DIM##DStateTuple & state) { \
                new (&c) CubeValue_##DIM##D(); \
                c.value_ = std::get<0>(state); \
                c.sorted_id_ = std::get<1>(state); \
                c.cell_ = std::get<2>(state); \
             }) \

    BIND_CUBE_VALUE(1);
    BIND_CUBE_VALUE(2);
    BIND_CUBE_VALUE(3);
    BIND_CUBE_VALUE(4);

    #undef BIND_CUBE_VALUE
}

// double pass on the top module (registers the Real-independent combinatorial cells too)
void init_oineus_cells(nb::module_& m) { register_oineus_cells<double>(m, true); }

// float pass is compiled here; the driver calls it into the _f32 submodule
template void register_oineus_cells<float>(nb::module_&, bool);
