#include "oineus_persistence_bindings.h"
#include "oineus_type_list.h"
#include <Eigen/SparseCore>
#include <optional>
#include "nanobind/stl/optional.h"
#include "nanobind/eigen/sparse.h"
#include "nanobind/stl/set.h"
#include "nanobind/stl/list.h"

// VRUDecomposition<Int> is Real-independent, so its nanobind class is created
// exactly once (in the reg_indep / double pass) and the per-Real passes add their
// Real-dependent ctor/diagram overloads to it. Shared across the passes here rather
// than threaded through the header; module init is single-threaded so this static is
// safe. (Distinct from a function-local static, which is per template instantiation.)
static std::optional<nb::class_<oin::VRUDecomposition<oin_int>>> g_dcmp_cls;

// Raise a clear error when R was not materialized. The fused diagram-only
// reduce (oin.reduce with n_threads > 1 and compute_v=False) frees the reduced
// columns after extracting pivots, so r_data is empty even though the diagram
// is available; returning an empty matrix silently would look like an empty R.
template<class Decomposition>
static void require_r_materialized(const Decomposition& self, const char* what)
{
    if (self.is_pivots_only())
        throw std::runtime_error(
                std::string(what) + " is not available: this decomposition came from the "
                "fused diagram-only reduce (oin.reduce with n_threads > 1 and "
                "compute_v=False), which frees the reduced columns after extracting "
                "pivots. The persistence diagram is available via diagram(fil); to obtain "
                "the reduced R matrix, reduce with compute_v=True or use the classic "
                "Decomposition(fil) + reduce() path.");
}

// The fused reduce builds the working matrix straight from the filtration and
// never stores the boundary matrix D; returning an empty matrix silently would
// look like an empty D.
template<class Decomposition>
static void require_d_data(const Decomposition& self, const char* what)
{
    if (not self.has_d_data_)
        throw std::runtime_error(
                std::string(what) + " is not available: this decomposition came from the "
                "fused reduce (oin.reduce), which does not retain the boundary matrix D. "
                "Use fil.boundary_matrix() to get D, or the classic "
                "Decomposition(fil, dualize) constructor, which stores it.");
}

template<class Decomposition>
static void require_u_matrix(const Decomposition& self, const char* what)
{
    if (not self.has_matrix_u())
        throw std::runtime_error(
                std::string(what) + " is not available: U was not computed. Reduce with "
                "compute_u=True, or call compute_u_from_v / compute_full_u_rows first.");
}

Eigen::SparseMatrix<oin_int, Eigen::ColMajor>  z2_col_matrix_to_csc(const oin::VRUDecomposition<oin_int>::MatrixData& col_matrix, size_t num_rows)
{
    const size_t num_cols = col_matrix.size();
    Eigen::SparseMatrix<oin_int, Eigen::ColMajor> result(num_rows, num_cols);

    if (col_matrix.empty()) {
        result.makeCompressed();
        return result;
    }

    std::vector<size_t> col_sizes(num_cols, 0);

    // First pass: count non-zeros from all columns
    for (size_t col_idx = 0; col_idx < col_matrix.size(); ++col_idx) {
        col_sizes[col_idx] = col_matrix[col_idx].size();
    }

    result.reserve(col_sizes);

    // Process each column
    for (size_t col_idx = 0; col_idx < col_matrix.size(); ++col_idx) {
       for (auto row_idx : col_matrix[col_idx]) {
            result.insert(row_idx, col_idx) = 1;
        }
    }

    result.makeCompressed();

    return result;
}


Eigen::SparseMatrix<oin_int, Eigen::RowMajor>  z2_row_matrix_to_csr(const oin::VRUDecomposition<oin_int>::MatrixData& row_matrix, size_t num_cols)
{
    const size_t num_rows = row_matrix.size();
    Eigen::SparseMatrix<oin_int, Eigen::RowMajor> result(num_rows, num_cols);

    if (row_matrix.empty()) {
        result.makeCompressed();
        return result;
    }

    std::vector<size_t> row_sizes(num_rows, 0);

    // First pass: count non-zeros from all columns
    for (size_t col_idx = 0; col_idx < row_matrix.size(); ++col_idx) {
        row_sizes[col_idx] = row_matrix[col_idx].size();
    }

    result.reserve(row_sizes);

    // Process each column
    for (size_t row_idx = 0; row_idx < row_matrix.size(); ++row_idx) {
        for (auto col_idx : row_matrix[row_idx]) {
            result.insert(row_idx, col_idx) = 1;
        }
    }

    result.makeCompressed();

    return result;
}


template<class Real>
Eigen::SparseMatrix<Real, Eigen::RowMajor> densify_v_for_selinv_1(
    const oin::VRUDecomposition<oin_int>& dcmp,
    const oin::Filtration<oin::Simplex<oin_int>, Real>& fil,
    const std::vector<oin_int>& rows_to_invert,
    const std::vector<Real>& u_targets,
    int num_rows_)
{
    using oin_real = Real;
    if (not dcmp.has_matrix_v())
        throw std::runtime_error("densify_v_for_selinv called on matrix without V");
    if (not dcmp.is_reduced)
        throw std::runtime_error("densify_v_for_selinv called on unreduced decomposition");

    if (rows_to_invert.size() != u_targets.size())
        throw std::runtime_error("rows_to_invert and u_targets must have the same size");

    const size_t num_rows = num_rows_;

    // Helper lambda to find dimension index for a given row
    auto get_dim = [&dcmp](oin_int idx) -> dim_type {
        auto it = std::upper_bound(dcmp.dim_last.begin(), dcmp.dim_last.end(), idx);
        return static_cast<dim_type>(it - dcmp.dim_last.begin());
    };

    Eigen::SparseMatrix<oin_real, Eigen::RowMajor> densified_v(num_rows, num_rows);

    if (dcmp.v_data.empty()) {
        return densified_v;
    }

    std::unordered_map<oin_int, oin_real> u_targets_map;
    for (size_t i = 0; i < u_targets.size(); ++i) {
        u_targets_map[rows_to_invert[i]] = u_targets[i];
    }

    // count non-zeros per row
    std::vector<int> row_sizes(num_rows, 0);

    // First pass: count non-zeros from all columns
    for (size_t col_idx = 0; col_idx < dcmp.v_data.size(); ++col_idx) {
        for (auto row_idx : dcmp.v_data[col_idx]) {
            row_sizes[row_idx]++;
        }
    }

    // Second pass: override for densified rows
    for (auto row_idx : rows_to_invert) {
        dim_type d = get_dim(row_idx);
        // From diagonal (row_idx) to dim_last[d], inclusive
        row_sizes[row_idx] = dcmp.dim_last[d] - row_idx + 1;
    }

    densified_v.reserve(row_sizes);

    // Process each column
    for (size_t col_idx = 0; col_idx < dcmp.v_data.size(); ++col_idx) {
        const auto& column = dcmp.v_data[col_idx];

        // For each row entry in this column, decide how to insert
        std::set<oin_int> column_set(column.begin(), column.end());

        for (oin_int row_idx : column) {
            if (u_targets_map.find(row_idx) == u_targets_map.end()) {
                // Normal row: just insert 1
                densified_v.insert(row_idx, col_idx) = 1.0;
            }
            // If row is in rows_to_invert, we handle it separately below
        }

        // Handle densified rows: for each row in rows_to_invert that could have
        // entries in this column (i.e., col_idx is within [row_idx, dim_last[d]])
        for (auto row_idx : rows_to_invert) {
            dim_type d = get_dim(row_idx);
            // Only process if col_idx is in the range [row_idx, dim_last[d]]
            bool reached_target = false;
            if (col_idx >= static_cast<size_t>(row_idx) && col_idx <= static_cast<size_t>(dcmp.dim_last[d])) {
                reached_target = fil.negate() ? fil.get_cell_value(col_idx) >= u_targets_map[row_idx] : fil.get_cell_value(col_idx) <= u_targets_map[row_idx];
                if (column_set.find(row_idx) != column_set.end()) {
                    densified_v.insert(row_idx, col_idx) = 1.0;
                } else {
                    if (not reached_target)
                        densified_v.insert(row_idx, col_idx) = 2.0;  // Explicit zero placeholder
                }
            }
        }
    }

    densified_v.makeCompressed();

    // Replace all 2s with 0s in compressed storage
    auto* values = densified_v.valuePtr();
    for (int k = 0; k < densified_v.nonZeros(); ++k) {
        if (values[k] == 2.0) {
            values[k] = 0.0;
        }
    }

    return densified_v;
}


template<class Real>
Eigen::SparseMatrix<Real, Eigen::RowMajor> densify_v_for_selinv(
    const oin::VRUDecomposition<oin_int>& dcmp,
    const std::set<oin_int>& rows_to_invert,
    int num_rows_, int n_threads=1, bool print_time=false)
{
    using oin_real = Real;
    (void)n_threads;
    Timer timer;
    if (not dcmp.has_matrix_v())
        throw std::runtime_error("densify_v_for_selinv called on matrix without V");
    if (not dcmp.is_reduced)
        throw std::runtime_error("densify_v_for_selinv called on unreduced decomposition");

    const size_t num_rows = num_rows_;

    // Helper lambda to find dimension index for a given row
    auto get_dim = [&dcmp](oin_int idx) -> dim_type {
        auto it = std::upper_bound(dcmp.dim_last.begin(), dcmp.dim_last.end(), idx);
        return static_cast<dim_type>(it - dcmp.dim_last.begin());
    };

    Eigen::SparseMatrix<oin_real, Eigen::RowMajor> densified_v(num_rows, num_rows);

    if (dcmp.v_data.empty()) {
        return densified_v;
    }

    // count non-zeros per row
    std::vector<int> row_sizes(num_rows, 0);

    // First pass: count non-zeros from all columns
    for (size_t col_idx = 0; col_idx < dcmp.v_data.size(); ++col_idx) {
        for (auto row_idx : dcmp.v_data[col_idx]) {
            row_sizes[row_idx]++;
        }
    }

    // Second pass: override for densified rows
    for (auto row_idx : rows_to_invert) {
        dim_type d = get_dim(row_idx);
        // From diagonal (row_idx) to dim_last[d], inclusive
        row_sizes[row_idx] = dcmp.dim_last[d] - row_idx + 1;
    }

    densified_v.reserve(row_sizes);

    // Process each column
    for (size_t col_idx = 0; col_idx < dcmp.v_data.size(); ++col_idx) {
        const auto& column = dcmp.v_data[col_idx];

        // For each row entry in this column, decide how to insert
        std::set<oin_int> column_set(column.begin(), column.end());

        for (int row_idx : column) {
            if (rows_to_invert.find(row_idx) == rows_to_invert.end()) {
                // Normal row: just insert 1
                densified_v.insert(row_idx, col_idx) = 1.0;
            }
            // If row is in rows_to_invert, we handle it separately below
        }

        // Handle densified rows: for each row in rows_to_invert that could have
        // entries in this column (i.e., col_idx is within [row_idx, dim_last[d]])
        for (auto row_idx : rows_to_invert) {
            dim_type d = get_dim(row_idx);
            // Only process if col_idx is in the range [row_idx, dim_last[d]]
            if (col_idx >= static_cast<size_t>(row_idx) && col_idx <= static_cast<size_t>(dcmp.dim_last[d])) {
                if (column_set.find(row_idx) != column_set.end()) {
                    densified_v.insert(row_idx, col_idx) = 1.0;
                } else {
                    densified_v.insert(row_idx, col_idx) = 2.0;  // Explicit zero placeholder
                }
            }
        }
    }

    densified_v.makeCompressed();

    // Replace all 2s with 0s in compressed storage
    auto* values = densified_v.valuePtr();
    for (int k = 0; k < densified_v.nonZeros(); ++k) {
        if (values[k] == 2.0) {
            values[k] = 0.0;
        }
    }

    if (print_time) std::cerr << "Densifying V took " << timer.elapsed() << " seconds" << std::endl;

    return densified_v;
}

template<class Real>
void register_oineus_decomposition(nb::module_& m, bool reg_indep)
{
    using oin_real = Real;
    using Decomposition = oin::VRUDecomposition<oin_int>;
    using Stats = oin::DecompositionManipStats;
    using DecompositionStateTuple = std::tuple<decltype(Decomposition::d_data),
                                               decltype(Decomposition::r_data),
                                               decltype(Decomposition::v_data),
                                               decltype(Decomposition::u_data_t),
                                               decltype(Decomposition::is_reduced),
                                               decltype(Decomposition::dualize_),
                                               decltype(Decomposition::_pivots),
                                               decltype(Decomposition::dim_first),
                                               decltype(Decomposition::dim_last),
                                               decltype(Decomposition::_dim_first),
                                               decltype(Decomposition::_dim_last),
                                               decltype(Decomposition::is_elz_in_dim_),
                                               decltype(Decomposition::n_rows),
                                               decltype(Decomposition::has_d_data_),
                                               int,    // col_repr_ (ColumnRepr as int, matching the RPAdvanced pickle)
                                               decltype(Decomposition::timings_),
                                               decltype(Decomposition::u_timings_),
                                               decltype(Decomposition::dbg_restore_thread_times_),
                                               decltype(Decomposition::is_deleted_)>;
    using PreviousDecompositionStateTuple = std::tuple<
            decltype(Decomposition::d_data),
            decltype(Decomposition::r_data),
            decltype(Decomposition::v_data),
            decltype(Decomposition::u_data_t),
            decltype(Decomposition::is_reduced),
            decltype(Decomposition::dualize_),
            decltype(Decomposition::_pivots),
            decltype(Decomposition::dim_first),
            decltype(Decomposition::dim_last),
            decltype(Decomposition::_dim_first),
            decltype(Decomposition::_dim_last),
            decltype(Decomposition::is_elz_in_dim_),
            decltype(Decomposition::n_rows),
            decltype(Decomposition::has_d_data_),
            int,
            decltype(Decomposition::timings_),
            decltype(Decomposition::u_timings_),
            decltype(Decomposition::dbg_restore_thread_times_)>;
    using Simplex = oin::Simplex<oin_int>;
    using SimplexFiltration = oin::Filtration<Simplex, oin_real>;
    using ProdSimplex = oin::ProductCell<Simplex, Simplex>;
    using ProdSimplexFiltration = oin::Filtration<ProdSimplex, oin_real>;
    using CubeFiltration_1D = oin::Filtration<oin::Cube<oin_int, 1>, oin_real>;
    using CubeFiltration_2D = oin::Filtration<oin::Cube<oin_int, 2>, oin_real>;
    using CubeFiltration_3D = oin::Filtration<oin::Cube<oin_int, 3>, oin_real>;
    using CubeFiltration_4D = oin::Filtration<oin::Cube<oin_int, 4>, oin_real>;
    // Slim Freudenthal filtrations (compact (anchor,type) simplex cells, per-dim type).
    using FreudenthalFiltration_1D = oin::Filtration<oin::Simplex<oin_int, oin::FreudenthalAnchorType<oin_int, 1>>, oin_real>;
    using FreudenthalFiltration_2D = oin::Filtration<oin::Simplex<oin_int, oin::FreudenthalAnchorType<oin_int, 2>>, oin_real>;
    using FreudenthalFiltration_3D = oin::Filtration<oin::Simplex<oin_int, oin::FreudenthalAnchorType<oin_int, 3>>, oin_real>;
    using FreudenthalFiltration_4D = oin::Filtration<oin::Simplex<oin_int, oin::FreudenthalAnchorType<oin_int, 4>>, oin_real>;
    // Bit-packed VR/alpha filtrations (two word tiers, shared by VR and alpha).
    using PackedFiltration_64 = oin::Filtration<oin::Simplex<oin_int, oin::BitPacked<oin_int, std::uint64_t>>, oin_real>;
    using PackedFiltration_128 = oin::Filtration<oin::Simplex<oin_int, oin::BitPacked<oin_int, unsigned __int128>>, oin_real>;

    // Fold the per-filtration-type bindings (reduce / ctor / diagram / ...) over the cell
    // types instead of writing each ~10 times. The reduction core is cell-agnostic; only the
    // strongly-typed entry points vary by Filtration<Cell>.
    using DecompFilList = oineus_python::TypeList<
        SimplexFiltration, ProdSimplexFiltration,
        CubeFiltration_1D, CubeFiltration_2D, CubeFiltration_3D, CubeFiltration_4D,
        FreudenthalFiltration_1D, FreudenthalFiltration_2D, FreudenthalFiltration_3D, FreudenthalFiltration_4D,
        PackedFiltration_64, PackedFiltration_128>;
    // slim self-materializing filtrations: the lean apparent form defers a resolver that closes
    // over the filtration, so the returned decomposition must keep it alive (keep_alive<0,1>).
    using SlimFilList = oineus_python::TypeList<
        CubeFiltration_1D, CubeFiltration_2D, CubeFiltration_3D, CubeFiltration_4D,
        FreudenthalFiltration_1D, FreudenthalFiltration_2D, FreudenthalFiltration_3D, FreudenthalFiltration_4D,
        PackedFiltration_64, PackedFiltration_128>;
    using FatFilList = oineus_python::TypeList<SimplexFiltration, ProdSimplexFiltration>;

    {
        auto reduce_fil = [](const auto& fil, const oin::ReductionParams& params, bool dualize) {
            return Decomposition::reduce_from_filtration_fused(fil, params, dualize);
        };
        // fat Simplex / product: no keep_alive (no deferred resolver over the filtration)
        oineus_python::for_each_type(FatFilList{}, [&m, reduce_fil]<class Fil>() {
            m.def("reduce", [reduce_fil](const Fil& fil, const oin::ReductionParams& params, bool dualize)
                    { return reduce_fil(fil, params, dualize); },
                    nb::arg("filtration"), nb::arg("params")=oin::ReductionParams(), nb::arg("dualize")=false,
                    nb::call_guard<nb::gil_scoped_release, oineus_python::SignalGuard>());
        });
        // slim cube / Freudenthal / packed: keep_alive<0, 1> (see SlimFilList note above)
        oineus_python::for_each_type(SlimFilList{}, [&m, reduce_fil]<class Fil>() {
            m.def("reduce", [reduce_fil](const Fil& fil, const oin::ReductionParams& params, bool dualize)
                    { return reduce_fil(fil, params, dualize); },
                    nb::arg("filtration"), nb::arg("params")=oin::ReductionParams(), nb::arg("dualize")=false,
                    nb::call_guard<nb::gil_scoped_release, oineus_python::SignalGuard>(),
                    nb::keep_alive<0, 1>());
        });
    }

    // create the (Real-independent) class once, on the top module; later passes add
    // their Real-dependent overloads to the same handle
    if (reg_indep)
        g_dcmp_cls.emplace(m, "Decomposition");
    auto& dcmp_cls = *g_dcmp_cls;
    // per-filtration-type constructors, folded over the cell types (Decomposition itself is
    // cell-agnostic; only this strongly-typed ctor varies by Filtration<Cell>). Real-dependent.
    oineus_python::for_each_type(DecompFilList{}, [&dcmp_cls]<class Fil>() {
        dcmp_cls.def(nb::init<const Fil&, bool, int>(), nb::arg("filtration"), nb::arg("dualize"), nb::arg("n_threads")=4);
    });
    if (reg_indep)
    dcmp_cls
            .def(nb::init<const typename Decomposition::MatrixData&, size_t, bool, bool>(),
                    nb::arg("d"), nb::arg("n_rows"), nb::arg("dualize")=false, nb::arg("skip_check")=false)
            // Fast deep copy at C++ speed (the copy constructor), unlike a
            // pickle-backed copy.deepcopy that round-trips through Python lists.
            .def("clone", [](const Decomposition& self) { return Decomposition(self); },
                    nb::call_guard<nb::gil_scoped_release>())
            .def_prop_rw("r_data",
                    [](Decomposition& self) -> const typename Decomposition::MatrixData& {
                        self.materialize_from_working_();
                        require_r_materialized(self, "r_data");
                        return self.r_data;
                    },
                    [](Decomposition& self, const typename Decomposition::MatrixData& value) { self.r_data = value; })
            .def_prop_rw("v_data",
                    [](Decomposition& self) -> const typename Decomposition::MatrixData& {
                        self.materialize_from_working_();
                        return self.v_data;
                    },
                    [](Decomposition& self, const typename Decomposition::MatrixData& value) { self.v_data = value; })
            .def_rw("u_data_t", &Decomposition::u_data_t)
            .def_ro("timings", &Decomposition::timings_,
                    "Per-phase wall-clock breakdown of the last reduce() call (ReductionTimings).")
            .def_ro("u_timings", &Decomposition::u_timings_,
                    "Per-phase wall-clock breakdown of the last compute_u_* call (UComputeTimings).")
            .def_ro("restore_thread_times", &Decomposition::dbg_restore_thread_times_,
                    "Diagnostic: per-worker wall-clock (seconds) of the last parallel ELZ-restore "
                    "pass, to measure load imbalance of the equal-column-count split.")
            .def_ro("d_data", &Decomposition::d_data)
            .def_ro("is_reduced", &Decomposition::is_reduced)
            .def("has_tombstones", &Decomposition::has_tombstones)
            .def("n_deleted", &Decomposition::n_deleted)
            .def("is_deleted", &Decomposition::is_deleted,
                    nb::arg("index"))
            .def("has_matrix_v", &Decomposition::has_matrix_v)
            .def("has_matrix_u", &Decomposition::has_matrix_u)
            .def("n_apparent_pairs", &Decomposition::n_apparent_pairs,
                    "Number of apparent pairs detected by the lean (use_apparent_pairs) "
                    "reduction; 0 if the apparent path was not taken or the lean state "
                    "was already dropped by a materializing access.")
            // R and D live in the boundary row space (n_rows x n_cols); V is the
            // column change-of-basis and is square (n_cols x n_cols), so its row
            // dimension is v_data.size(), not n_rows.
            .def("r_as_csc", [](Decomposition& self) -> Eigen::SparseMatrix<oin_int, Eigen::ColMajor> { self.materialize_from_working_(); require_r_materialized(self, "r_as_csc"); return z2_col_matrix_to_csc(self.r_data, self.n_rows); })
            .def("v_as_csc", [](Decomposition& self) -> Eigen::SparseMatrix<oin_int, Eigen::ColMajor> { self.materialize_from_working_(); return z2_col_matrix_to_csc(self.v_data, self.v_data.size()); })
            .def("d_as_csc", [](Decomposition& self) -> Eigen::SparseMatrix<oin_int, Eigen::ColMajor> { require_d_data(self, "d_as_csc"); return z2_col_matrix_to_csc(self.d_data, self.n_rows); })
            .def("u_as_csr", [](Decomposition& self) -> Eigen::SparseMatrix<oin_int, Eigen::RowMajor> { require_u_matrix(self, "u_as_csr"); return z2_row_matrix_to_csr(self.u_data_t, self.u_data_t.size()); })
            // .def("u_as_csc", [](Decomposition& self) -> Eigen::SparseMatrix<oin_int, Eigen::ColMajor> { return z2_col_matrix_to_csc(self.u_data, self.u_data_t.size()); })
            .def_prop_ro("dualize", &Decomposition::dualize)
            .def_ro("dim_first", &Decomposition::dim_first)
            .def_ro("dim_last", &Decomposition::dim_last)
            .def("reduce", &Decomposition::reduce, nb::arg("params")=oin::ReductionParams(), nb::call_guard<nb::gil_scoped_release, oineus_python::SignalGuard>())
            // -- decomposition manipulation (vineyards / moves / warm starts) --
            // Pure reorders support homology and cohomology; edit/removal
            // operations are homology only. Method-specific ReductionParams
            // sections can override the representation recorded by reduce().
            // The optional `stats` collects per-phase times and operation
            // counts. Permutations are
            // `new_to_old`: new_to_old[k] is the old matrix index at position k.
            .def("make_dynamic", &Decomposition::make_dynamic,
                    nb::arg("n_threads") = 1,
                    nb::arg("transpose_strategy")
                            = oin::MatrixTransposeStrategy::Auto,
                    nb::call_guard<nb::gil_scoped_release, oineus_python::SignalGuard>(),
                    "Build row-incidence indices with the selected transpose strategy so "
                    "subsequent manipulations cost O(changed support); optional, built on "
                    "first use otherwise. Dropped by reduce().")
            .def("is_dynamic", &Decomposition::is_dynamic)
            .def("transpose",
                    [](Decomposition& self, size_t i, Stats* stats,
                       const oin::ReductionParams& params) {
                        Stats placeholder_stats;
                        placeholder_stats.collect_nnz = false;
                        self.transpose(
                                i, stats ? *stats : placeholder_stats, params);
                    },
                    nb::arg("i"), nb::arg("stats").none() = nullptr,
                    nb::arg("params") = oin::ReductionParams(),
                    nb::call_guard<nb::gil_scoped_release, oineus_python::SignalGuard>(),
                    "Vineyards: transpose adjacent filtration positions i and i+1.")
            .def("transpose_to",
                    [](Decomposition& self,
                       const std::vector<size_t>& new_to_old, Stats* stats,
                       const oin::ReductionParams& params) {
                        Stats placeholder_stats;
                        placeholder_stats.collect_nnz = false;
                        return self.transpose_to(
                                new_to_old,
                                stats ? *stats : placeholder_stats, params);
                    },
                    nb::arg("new_to_old"), nb::arg("stats").none() = nullptr,
                    nb::arg("params") = oin::ReductionParams(),
                    nb::call_guard<nb::gil_scoped_release, oineus_python::SignalGuard>(),
                    "Vineyards: realize a target order as adjacent transpositions; returns the count.")
            .def("move",
                    [](Decomposition& self, size_t i, size_t j, Stats* stats,
                       const oin::ReductionParams& params) {
                        Stats placeholder_stats;
                        placeholder_stats.collect_nnz = false;
                        self.move(i, j, stats ? *stats : placeholder_stats,
                                  params);
                    },
                    nb::arg("i"), nb::arg("j"), nb::arg("stats").none() = nullptr,
                    nb::arg("params") = oin::ReductionParams(),
                    nb::call_guard<nb::gil_scoped_release, oineus_python::SignalGuard>(),
                    "Move the cell at position i to position j.")
            .def("move_right",
                    [](Decomposition& self, size_t i, size_t j, Stats* stats,
                       const oin::ReductionParams& params) {
                        Stats placeholder_stats;
                        placeholder_stats.collect_nnz = false;
                        self.move_right(
                                i, j, stats ? *stats : placeholder_stats,
                                params);
                    },
                    nb::arg("i"), nb::arg("j"), nb::arg("stats").none() = nullptr,
                    nb::arg("params") = oin::ReductionParams(),
                    nb::call_guard<nb::gil_scoped_release, oineus_python::SignalGuard>())
            .def("move_left",
                    [](Decomposition& self, size_t i, size_t j, Stats* stats,
                       const oin::ReductionParams& params) {
                        Stats placeholder_stats;
                        placeholder_stats.collect_nnz = false;
                        self.move_left(
                                i, j, stats ? *stats : placeholder_stats,
                                params);
                    },
                    nb::arg("i"), nb::arg("j"), nb::arg("stats").none() = nullptr,
                    nb::arg("params") = oin::ReductionParams(),
                    nb::call_guard<nb::gil_scoped_release, oineus_python::SignalGuard>())
            .def("apply_move_schedule",
                    [](Decomposition& self,
                       const std::vector<size_t>& new_to_old, Stats* stats,
                       const oin::ReductionParams& params) {
                        Stats placeholder_stats;
                        placeholder_stats.collect_nnz = false;
                        return self.apply_move_schedule(
                                new_to_old,
                                stats ? *stats : placeholder_stats, params);
                    },
                    nb::arg("new_to_old"), nb::arg("stats").none() = nullptr,
                    nb::arg("params") = oin::ReductionParams(),
                    nb::call_guard<nb::gil_scoped_release, oineus_python::SignalGuard>(),
                    "Move schedule: realize a target order as a sequence of moves; returns the move count. "
                    "params.move_schedules selects the direct kernel, cost heuristic, working-column "
                    "representation, and row-index transpose strategy.")
            .def("update_with_permutation",
                    [](Decomposition& self,
                       const std::vector<size_t>& new_to_old, Stats* stats,
                       const oin::ReductionParams& params) {
                        Stats placeholder_stats;
                        placeholder_stats.collect_nnz = false;
                        self.update_with_permutation(
                                new_to_old,
                                stats ? *stats : placeholder_stats, params);
                    },
                    nb::arg("new_to_old"), nb::arg("stats").none() = nullptr,
                    nb::arg("params") = oin::ReductionParams(),
                    nb::call_guard<nb::gil_scoped_release, oineus_python::SignalGuard>(),
                    "Luo-Nelson Algorithm 3: warm-start update under a pure reorder. "
                    "params.warm_starts selects clearing, V triangularization, and "
                    "the working-column representation. Incompatible combinations "
                    "raise before mutation.")
            .def("update_with_edits",
                    [](Decomposition& self,
                       const std::vector<long long>& new_to_old,
                       const Decomposition::MatrixData& new_boundary,
                       const std::vector<oin_int>& new_dim_first,
                       const std::vector<oin_int>& new_dim_last, Stats* stats,
                       const oin::ReductionParams& params) {
                        Stats placeholder_stats;
                        placeholder_stats.collect_nnz = false;
                        self.update_with_edits(
                                new_to_old, new_boundary, new_dim_first,
                                new_dim_last,
                                stats ? *stats : placeholder_stats, params);
                    },
                    nb::arg("new_to_old"), nb::arg("new_boundary"),
                    nb::arg("new_dim_first"), nb::arg("new_dim_last"),
                    nb::arg("stats").none() = nullptr,
                    nb::arg("params") = oin::ReductionParams(),
                    nb::call_guard<nb::gil_scoped_release, oineus_python::SignalGuard>(),
                    "Luo-Nelson Algorithm 4: warm-start update with cell insertion/deletion "
                    "and reorder. An unsafe non-triangular survivor reorder raises "
                    "instead of silently enabling triangularization; controls are in "
                    "params.warm_starts.")
            .def("remove_simplices",
                    [](Decomposition& self,
                       const std::vector<size_t>& cells_to_remove,
                       Stats* stats, int n_threads,
                       const oin::ReductionParams& params) {
                        Stats placeholder_stats;
                        placeholder_stats.collect_nnz = false;
                        self.remove_simplices(
                                cells_to_remove,
                                stats ? *stats : placeholder_stats, n_threads,
                                params);
                    },
                    nb::arg("cells_to_remove"), nb::arg("stats").none() = nullptr, nb::arg("n_threads") = 1,
                    nb::arg("params") = oin::ReductionParams(),
                    nb::call_guard<nb::gil_scoped_release, oineus_python::SignalGuard>(),
                    "SiRUP (Giunti-Lazovskis): update the reduced R = D V decomposition in place "
                    "after removing a coface-closed set of cells (sorted_ids; a union of stars, "
                    "e.g. from Filtration.star_closure). Updates the barcode and representative "
                    "cycles minimally; survivors keep filtration order, matching "
                    "Filtration.without_cells. params.sirup selects the working-column "
                    "representation and transpose strategy. keep_tombstones is a "
                    "one-shot benchmark mode with generic decomposition consumers "
                    "disabled. Homology only.")
            .def_static("from_reduced_coboundary",
                    &Decomposition::from_reduced_coboundary,
                    nb::arg("r_data"), nb::arg("dimension_sizes") = std::vector<size_t>{},
                    nb::call_guard<nb::gil_scoped_release, oineus_python::SignalGuard>(),
                    "Prepare materialized, reduced R-only input in reverse filtration order. "
                    "Validates sparse structure and unique pivots, not R = D V. "
                    "Dimension sizes are in ascending geometric order.")
            .def("remove_simplices_cohomology",
                    &Decomposition::remove_simplices_cohomology,
                    nb::arg("cells_to_remove"), nb::arg("assume_triangular") = false,
                    nb::arg("assume_coface_closed") = false,
                    nb::arg("col_repr").none() = nb::none(),
                    nb::call_guard<nb::gil_scoped_release, oineus_python::SignalGuard>(),
                    "Corrected CoF-SiRUP: locally repair pivot losses after coface-closed "
                    "deletion in reverse-filtration matrix indices. Mutates to a compact "
                    "state and returns timing and work counters. Omission of V or D "
                    "requires explicit provenance or closure assumptions respectively.")
            .def("is_reduced_consistent", &Decomposition::is_reduced_consistent,
                    nb::call_guard<nb::gil_scoped_release, oineus_python::SignalGuard>(),
                    "True if R is reduced and D V == R. Without upper-triangular V, "
                    "this does not certify the persistence pairing.")
            .def("is_elz", &Decomposition::is_elz, nb::arg("n_threads")=8)
            .def("n_elz_violators", &Decomposition::n_elz_violators, nb::arg("n_threads")=8)
            .def("n_elz_violators_in_dim", &Decomposition::n_elz_violators_in_dim, nb::arg("dim"), nb::arg("n_threads")=8)
            .def("is_column_elz", &Decomposition::is_column_elz, nb::arg("column_idx"))
            .def("restore_elz", &Decomposition::restore_elz, nb::arg("dim")=oin::k_invalid_index, nb::arg("v_only")=false, nb::arg("verbose")=false, nb::arg("n_threads")=1,
                    nb::call_guard<nb::gil_scoped_release, oineus_python::SignalGuard>())
            .def("compute_u_from_v", &Decomposition::compute_u_from_v, nb::arg("dim")=oin::k_invalid_index, nb::arg("n_threads")=1, nb::arg("verbose")=false)
            .def("compute_u_from_v_1", &Decomposition::compute_u_from_v_1, nb::arg("dim")=oin::k_invalid_index, nb::arg("n_threads")=1, nb::arg("verbose")=false);

    // Real-DEPENDENT row-form U + densify methods: value_at reads the filtration's
    // Real-typed values, so these are added on every pass (not under reg_indep).
    dcmp_cls
            // Row-form U drivers. cmp direction picks the truncation:
            //   "above" -> hom-side increase_death on non-negate
            //              (matrix order = filtration order; values
            //              ascend along the row solve, stop when piv
            //              passes target_death)
            //   "below" -> coh-side decrease_birth on non-negate
            //              (matrix order = reverse filtration; values
            //              descend, stop when piv falls below
            //              target_birth)
            // Negate flips both; not yet supported.
            // compute_partial_u_rows / compute_full_u_rows are folded over every
            // filtration cell type in the for_each_type(DecompFilList) block below
            // (so grids/cubes/packed get the row-form path, not just fat simplices).
            .def("densify_v_for_selinv", [](Decomposition& self, const std::set<oin_int>& rows_to_invert, int n_threads) -> Eigen::SparseMatrix<oin_real, Eigen::RowMajor> {
                     // fused keep-working state: r_data/v_data are empty until
                     // materialized, and the densify would silently return a (0, 0) matrix
                     self.materialize_from_working_();
                     int num_rows = self.r_data.size();
                     return densify_v_for_selinv<oin_real>(self, rows_to_invert, num_rows, n_threads);
                 },
                 nb::arg("rows_to_invert"), nb::arg("n_threads")=1,
                 nb::call_guard<nb::gil_scoped_release, oineus_python::SignalGuard>())
            .def("densify_v_for_selinv_with_targets", [](Decomposition& self, const SimplexFiltration& fil, const std::vector<oin_int>& rows_to_invert, const std::vector<oin_real>& targets) -> Eigen::SparseMatrix<oin_real, Eigen::RowMajor> {
                     self.materialize_from_working_();   // see densify_v_for_selinv above
                     int num_rows = self.r_data.size();
                     return densify_v_for_selinv_1(self, fil, rows_to_invert, targets, num_rows);
                 },
                 nb::arg("filtration"), nb::arg("rows_to_invert"), nb::arg("targets"),
                 nb::call_guard<nb::gil_scoped_release, oineus_python::SignalGuard>());
    // sanity_check is Real-independent
    if (reg_indep)
    dcmp_cls
            .def("sanity_check", [](Decomposition& self, const typename Decomposition::MatrixData& d) { return self.sanity_check(d); },
                    nb::arg("d") = typename Decomposition::MatrixData{},
                    nb::call_guard<nb::gil_scoped_release, oineus_python::SignalGuard>());
    // diagram / diagram_serial / zero_pers_diagram: one strongly-typed binding per filtration
    // type, folded. The heavy extraction is already cell-erased (FiltrationValues POD); these
    // just dispatch nanobind overload resolution to the right Filtration<Cell>.
    oineus_python::for_each_type(DecompFilList{}, [&dcmp_cls]<class Fil>() {
        dcmp_cls.def("diagram", [](const Decomposition& self, const Fil& fil, bool include_inf_points, int n_threads)
                        { return PyOineusDiagrams<oin_real>(self.diagram(fil, include_inf_points, n_threads)); },
                nb::arg("fil"), nb::arg("include_inf_points") = true, nb::arg("n_threads") = 1,
                nb::call_guard<nb::gil_scoped_release, oineus_python::SignalGuard>());
        dcmp_cls.def("diagram_serial", [](const Decomposition& self, const Fil& fil, bool include_inf_points)
                        { return PyOineusDiagrams<oin_real>(self.diagram_serial(fil, include_inf_points)); },
                nb::arg("fil"), nb::arg("include_inf_points") = true,
                nb::call_guard<nb::gil_scoped_release, oineus_python::SignalGuard>());
        dcmp_cls.def("zero_pers_diagram", [](const Decomposition& self, const Fil& fil, int n_threads)
                        { return PyOineusDiagrams<oin_real>(self.zero_persistence_diagram(fil, n_threads)); },
                nb::arg("fil"), nb::arg("n_threads") = 1,
                nb::call_guard<nb::gil_scoped_release, oineus_python::SignalGuard>());
        // Row-form U drivers (V^T U^T = Id). cmp picks the truncation direction:
        //   "above" -> hom-side increase_death (values ascend along the solve)
        //   "below" -> coh-side decrease_birth (values descend). Negate not yet supported.
        // value_at only uses generic Filtration members, so this works for every cell type.
        dcmp_cls.def("compute_partial_u_rows",
                [](Decomposition& self, const Fil& fil,
                   const std::vector<size_t>& rows,
                   const std::vector<oin_real>& bounds,
                   int dim, const std::string& cmp,
                   int n_threads, bool verbose) {
                    const bool dualize = self.dualize();
                    auto value_at = [&fil, dualize](oin_int matrix_idx) -> oin_real {
                        return fil.get_cell_value(fil.index_in_filtration(static_cast<size_t>(matrix_idx), dualize));
                    };
                    if (cmp == "below") {
                        auto cmp_op = [](oin_real piv_value, oin_real value_bound) { return piv_value < value_bound; };
                        self.compute_partial_u_rows(rows, bounds, dim, value_at, cmp_op,
                                                    static_cast<size_t>(n_threads), verbose);
                    } else if (cmp == "above") {
                        auto cmp_op = [](oin_real piv_value, oin_real value_bound) { return piv_value > value_bound; };
                        self.compute_partial_u_rows(rows, bounds, dim, value_at, cmp_op,
                                                    static_cast<size_t>(n_threads), verbose);
                    } else {
                        throw std::runtime_error("compute_partial_u_rows: cmp must be 'below' or 'above'");
                    }
                },
                nb::arg("filtration"), nb::arg("rows"), nb::arg("bounds"),
                nb::arg("dim"), nb::arg("cmp")="above",
                nb::arg("n_threads")=1, nb::arg("verbose")=false,
                nb::call_guard<nb::gil_scoped_release, oineus_python::SignalGuard>());
        dcmp_cls.def("compute_full_u_rows",
                [](Decomposition& self, const Fil& fil,
                   int dim, int n_threads, bool verbose) {
                    const bool dualize = self.dualize();
                    auto value_at = [&fil, dualize](oin_int matrix_idx) -> oin_real {
                        return fil.get_cell_value(fil.index_in_filtration(static_cast<size_t>(matrix_idx), dualize));
                    };
                    self.compute_full_u_rows<oin_real>(dim, value_at,
                                                       static_cast<size_t>(n_threads), verbose);
                },
                nb::arg("filtration"), nb::arg("dim"),
                nb::arg("n_threads")=1, nb::arg("verbose")=false,
                nb::call_guard<nb::gil_scoped_release, oineus_python::SignalGuard>());
    });
    // Real-independent tail (filtration_index / repr / equality / pickle)
    if (reg_indep)
    dcmp_cls
            .def("filtration_index", &Decomposition::filtration_index, nb::arg("matrix_index"))
            .def("__repr__", [](const Decomposition& self) {
                std::stringstream ss;
                ss << self;
                return ss.str();
            })
            .def("__str__", [](const Decomposition& self) {
                std::stringstream ss;
                ss << self;
                return ss.str();
            })
            .def("to_str_debug", [](const Decomposition& self) {
                return to_str_debug(self);
            }, "Full per-entry dump of the stored D, R, V, U matrices. Unbounded -- "
               "for debugging small decompositions only; repr() shows a bounded summary.")
            .def(nb::self == nb::self)
            .def(nb::self != nb::self)
            .def("__getstate__", [](const Decomposition& self) -> DecompositionStateTuple {
                self.ensure_materialized_();   // keep-working -> at-rest before pickling
                return std::make_tuple(self.d_data, self.r_data, self.v_data, self.u_data_t, self.is_reduced,
                        self.dualize_, self._pivots, self.dim_first, self.dim_last,
                        self._dim_first, self._dim_last, self.is_elz_in_dim_, self.n_rows, self.has_d_data_,
                        static_cast<int>(self.col_repr_), self.timings_, self.u_timings_,
                        self.dbg_restore_thread_times_, self.is_deleted_);
            })
            .def("__setstate__", [](Decomposition& self, const DecompositionStateTuple& t) {
                new (&self) Decomposition();
                self.d_data = std::get<0>(t);
                self.r_data = std::get<1>(t);
                self.v_data = std::get<2>(t);
                self.u_data_t = std::get<3>(t);
                self.is_reduced = std::get<4>(t);
                self.dualize_ = std::get<5>(t);
                self._pivots = std::get<6>(t);
                self.dim_first = std::get<7>(t);
                self.dim_last = std::get<8>(t);
                self._dim_first = std::get<9>(t);
                self._dim_last = std::get<10>(t);
                self.is_elz_in_dim_ = std::get<11>(t);
                self.n_rows = std::get<12>(t);
                self.has_d_data_ = std::get<13>(t);
                self.col_repr_ = static_cast<oin::ColumnRepr>(std::get<14>(t));
                self.timings_ = std::get<15>(t);
                self.u_timings_ = std::get<16>(t);
                self.dbg_restore_thread_times_ = std::get<17>(t);
                self.is_deleted_ = std::get<18>(t);
            })
            .def("__setstate__", [](Decomposition& self,
                                    const PreviousDecompositionStateTuple& t) {
                new (&self) Decomposition();
                self.d_data = std::get<0>(t);
                self.r_data = std::get<1>(t);
                self.v_data = std::get<2>(t);
                self.u_data_t = std::get<3>(t);
                self.is_reduced = std::get<4>(t);
                self.dualize_ = std::get<5>(t);
                self._pivots = std::get<6>(t);
                self.dim_first = std::get<7>(t);
                self.dim_last = std::get<8>(t);
                self._dim_first = std::get<9>(t);
                self._dim_last = std::get<10>(t);
                self.is_elz_in_dim_ = std::get<11>(t);
                self.n_rows = std::get<12>(t);
                self.has_d_data_ = std::get<13>(t);
                self.col_repr_ = static_cast<oin::ColumnRepr>(
                        std::get<14>(t));
                self.timings_ = std::get<15>(t);
                self.u_timings_ = std::get<16>(t);
                self.dbg_restore_thread_times_ = std::get<17>(t);
            })
                    ;

}

// double pass: creates the (Real-independent) Decomposition class + its Real-independent
// methods on the top module, plus the double ctor/diagram/reduce overloads
void init_oineus_common_decomposition(nb::module_& m) { register_oineus_decomposition<double>(m, true); }

// float pass is compiled here; the driver calls it (reg_indep=false) into the _f32 submodule
template void register_oineus_decomposition<float>(nb::module_&, bool);

// Release the shared class handle once both passes are done (end of module init). The
// Decomposition type stays alive (owned by the module); this just drops the extra ref
// the static held, so nanobind's shutdown leak check does not flag it.
void finalize_oineus_decomposition() { g_dcmp_cls.reset(); }
