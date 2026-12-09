#pragma once

#include <vector>
#include <map>
#include <unordered_map>
#include <iterator>
#include <ostream>
#include <atomic>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>

#include <algorithm>

#include <taskflow/taskflow.hpp>
#include <taskflow/core/flow_builder.hpp>
#include <taskflow/algorithm/sort.hpp>
#include <taskflow/algorithm/for_each.hpp>

#include "timer.h"
#include "decomposition.h"
#include "filtration_kind.h"
#include "apparent.h"
#include "interrupt.h"
namespace oineus {

    template<typename Int_, typename Real_, size_t D>
    class Grid;

    // filtration + vector of locations of critical value for each simplex
    // L = int: vertex id in grid for lower-star
    // L = VREdge: edge for Vietoris--Rips
    template<typename Cell, typename Real, typename L>
    struct FiltrationCritValLocs {
        Filtration<Cell, Real> filtration;
        std::vector<L> critical_value_locations;
    };

    // The presorted_t tag (declared in common_defs.h) marks ctors that
    // accept already-sorted input and skip the implicit ordering step.
    // The Filtration overload below uses it to bypass the global sort
    // when cells arrive in (dim, value) order -- e.g. from the in-order
    // (VRE) Vietoris-Rips construction.

    template<class UnderCell_, class Real_>
    class Filtration {
    public:
        using Real = Real_;
        using Cell = CellWithValue<UnderCell_, Real>;
        using UidHasher = typename UnderCell_::UidHasher;
        using Int = typename Cell::Int;
        static_assert(std::is_signed_v<Int>, "Filtration: Int must be signed (-1 marks an absent cell)");
        // Cell storage routed through jemalloc when the build links it (see
        // JeAllocator in common_defs.h). Type/ABI identical whether jemalloc is
        // ON or OFF -- the flag only changes the malloc backend. This is the
        // hot allocation in filtration construction (the vector grows by
        // reallocating a large buffer; jemalloc reuses dirty pages instead of
        // re-mmap+refaulting on every regrowth).
        using CellVector = std::vector<Cell, JeAllocator<Cell>>;
        using BoundaryMatrix = typename VRUDecomposition<Int>::MatrixData;

        // Working-column arrays consumed directly by the parallel reduction core
        // (no intermediate at-rest MatrixData, no prepare-copy). RWorkingMatrix is
        // for R-only reduction (compute_v == false), RVWorkingMatrix for the fused
        // R+V columns. Both are col_repr-independent: the stored column type is the
        // sorted-vector form; col_repr only selects the per-thread reduction scratch.
        using RWorkingMatrix  = std::vector<std::atomic<SparseColumn<Int>*>>;
        using RVWorkingMatrix = std::vector<std::atomic<RVColumn<Int, 2>*>>;

        using CellUid = typename Cell::Uid;
        // Shared geometry the cells need to compute their (co)boundary. Owned once
        // by the filtration instead of being copied into every cell: NoGeometry for
        // self-contained cells (Simplex), the GridDomain for the slim Cube. Set by
        // the builder that knows it (Grid::cube_filtration) via set_geometry; the
        // (co)boundary builders below thread it into boundary(geometry_).
        using Geometry = typename Cell::Geometry;
        // uid -> sorted_id map, built once per filtration with one node per cell
        // (millions of small allocations). Routing it through jemalloc is the
        // dominant construction speedup -- the small-node churn is exactly the
        // pattern jemalloc's thread cache beats the system allocator on.
        using UidMap = std::unordered_map<CellUid, Int, UidHasher,
                std::equal_to<CellUid>, JeAllocator<std::pair<const CellUid, Int>>>;

        Filtration() = default;
        Filtration(const Filtration&) = default;
        Filtration(Filtration&&) = default;
        Filtration& operator=(const Filtration&) = default;
        Filtration& operator=(Filtration&&) = default;

        // use move constructor to move cells
        Filtration(CellVector&& _simplices, bool _negate, int n_threads = 1, bool _is_subfiltration = false)
                :
                negate_(_negate),
                cells_(std::move(_simplices)),
                is_subfiltration_(_is_subfiltration),
                id_to_sorted_id_(cells_.size()),
                sorted_id_to_id_(cells_.size())
        {
            CALI_CXX_MARK_FUNCTION;
            init(n_threads);
        }

        // Caller promises that `_cells` is already in canonical
        // (dim, value, emission-index) order. Skips the parallel sort and
        // assigns identity permutations directly. Only the sequential
        // uid_to_sorted_id map population (which sort_and_set also has to
        // run sequentially) remains.
        Filtration(presorted_t, CellVector&& _cells, bool _negate)
                :
                negate_(_negate),
                cells_(std::move(_cells)),
                id_to_sorted_id_(cells_.size()),
                sorted_id_to_id_(cells_.size())
        {
            CALI_CXX_MARK_FUNCTION;
            init_presorted();
        }

        void init(int n_threads)
        {
            CALI_CXX_MARK_FUNCTION;

            sort_and_set(n_threads);
            if (is_subfiltration_ and not cells_.empty()) {
                std::set<dim_type> dims;
                for (const auto& cell : cells_)
                    dims.insert(cell.dim());
                set_dim_info(cells_.back().dim(), dims);
            } else {
                set_dim_info();
            }

            assert(std::all_of(cells_.begin(), cells_.end(),
                    [](const Cell& sigma) { return sigma.is_valid_filtration_simplex(); }));
        }

        void init_presorted()
        {
            CALI_CXX_MARK_FUNCTION;

            for (size_t i = 0; i < cells_.size(); ++i) {
                auto& sigma = cells_[i];
                sigma.set_id(static_cast<Int>(i));
                sigma.set_sorted_id(static_cast<Int>(i));
                id_to_sorted_id_[i] = static_cast<Int>(i);
                sorted_id_to_id_[i] = static_cast<Int>(i);
            }
            rebuild_uid_index_();
            set_dim_info();

            assert(std::all_of(cells_.begin(), cells_.end(),
                    [](const Cell& sigma) { return sigma.is_valid_filtration_simplex(); }));
        }

        void reset_ids_to_sorted_ids()
        {
            CALI_CXX_MARK_FUNCTION;
            const size_t n = cells_.size();
            id_to_sorted_id_.resize(n);
            sorted_id_to_id_.resize(n);
            for(size_t i = 0; i < n; ++i) {
                cells_[i].set_id(static_cast<Int>(i));
                cells_[i].set_sorted_id(static_cast<Int>(i));
                id_to_sorted_id_[i] = static_cast<Int>(i);
                sorted_id_to_id_[i] = static_cast<Int>(i);
            }
        }

        // copy cells
        Filtration(const CellVector& cells, bool _negate, int n_threads = 1, bool _is_subfiltration = false)
                :
                negate_(_negate),
                cells_(cells),
                is_subfiltration_(_is_subfiltration),
                id_to_sorted_id_(cells.size()),
                sorted_id_to_id_(cells.size())
        {
            init(n_threads);
        }

        size_t size() const { return cells_.size(); }

        FiltrationKind kind() const { return kind_; }
        void set_kind(FiltrationKind k) { kind_ = k; }

        const Geometry& geometry() const { return geometry_; }
        void set_geometry(const Geometry& geom) { geometry_ = geom; }

        auto dim_first(dim_type d) const { return dim_first_.at(d); }
        auto dim_last(dim_type d) const { return dim_last_.at(d); }

        auto dims_first() const { return dim_first_; }
        auto dims_last() const { return dim_last_; }

        Real get_cell_value(size_t i) const { return cells_[i].get_value(); }

        size_t size_in_dimension(dim_type d) const
        {
            if (d > max_dim())
                return 0;
            Int result = dim_last(d) - dim_first(d) + 1;
            if (result < 0)
                throw std::runtime_error("dim_last less than dim_first");
            return static_cast<size_t>(result);
        }

        size_t n_vertices() const { return size_in_dimension(0); }

        dim_type max_dim() const { return dim_last_.size() - 1; }

        // Populate the uid -> sorted_id index from the (already ordered) cells_:
        // the dense flat array for packed cells (Cube), the hash map otherwise.
        // Call after cells_ are in their final order; rerun whenever the order
        // changes (set_values re-sort). Independent of geometry_ (sized from the
        // cell uids), so it is safe to run in the constructor before the cube
        // filtration's geometry is set. Sequential -- the flat array writes are to
        // distinct slots but the hash map is not thread-safe.
        void rebuild_uid_index_()
        {
            if constexpr (UsesDenseUidIndex<UnderCell_>::value) {
                // Dense integer uid: size the flat array to (max uid + 1), derived
                // from the cells themselves -- independent of the (possibly not-yet-
                // set) geometry, and tighter than the geometry's full uid space. Every
                // (co)facet looked up on the hot path is a present cell, so its uid is
                // <= max uid and in range.
                size_t flat_size = 0;
                for (size_t s = 0; s < size(); ++s)
                    flat_size = std::max(flat_size, static_cast<size_t>(cells_[s].get_uid()) + 1);
                flat_uid_to_sorted_id_.assign(flat_size, Int(-1));
                for (size_t s = 0; s < size(); ++s) {
                    Int& slot = flat_uid_to_sorted_id_[static_cast<size_t>(cells_[s].get_uid())];
                    if (slot >= 0)
                        throw_duplicate_uid_(slot, s);
                    slot = static_cast<Int>(s);
                }
            } else {
                uid_to_sorted_id.clear();
                uid_to_sorted_id.reserve(size());
                for (size_t s = 0; s < size(); ++s) {
                    if (has_unencodable_uid(cells_[s].get_cell())) {
                        std::stringstream ss;
                        ss << "Filtration: cannot encode the uid of " << cells_[s]
                           << ": a simplex (each factor of a product cell) needs non-negative vertex ids,"
                           << " at most 14 vertices, and sum_i C(v_i, i + 1) < 2^124 over its sorted vertices v_i";
                        throw std::runtime_error(ss.str());
                    }
                    auto [iter, inserted] = uid_to_sorted_id.try_emplace(cells_[s].get_uid(), static_cast<Int>(s));
                    if (not inserted)
                        throw_duplicate_uid_(iter->second, s);
                }
            }
        }

        // distinct cells have distinct uids; two equal ones are a duplicated cell
        [[noreturn]] void throw_duplicate_uid_(size_t first, size_t second) const
        {
            std::stringstream ss;
            ss << "Filtration: two cells have the same uid: " << cells_[first] << " (sorted_id " << first
               << ") and " << cells_[second] << " (sorted_id " << second << ")";
            throw std::runtime_error(ss.str());
        }

        // sorted_id for a uid, or -1 if absent. The bounds-checked primitive: dense
        // flat index for packed cells (Cube), hash lookup otherwise. Used directly by
        // missing_ok (subfiltration) builds, the robust cohomology emit, and
        // contains_cell_with_uid; sorted_id_by_uid_at_ wraps it with a throw.
        Int sorted_id_by_uid_or_neg_(const CellUid& uid) const
        {
            if constexpr (UsesDenseUidIndex<UnderCell_>::value) {
                size_t idx = static_cast<size_t>(uid);
                return idx < flat_uid_to_sorted_id_.size() ? flat_uid_to_sorted_id_[idx] : Int(-1);
            } else {
                auto iter = uid_to_sorted_id.find(uid);
                return iter != uid_to_sorted_id.end() ? iter->second : Int(-1);
            }
        }

        // sorted_id for a uid required to be present; throws std::out_of_range if not
        // (the historical uid_to_sorted_id.at semantics). Used on the boundary hot
        // path -- every facet of a valid, face-closed filtration is present -- and by
        // the public uid accessors. The flat array still gives the O(1) lookup; the
        // bounds + sentinel checks are predictable branches that also turn a malformed
        // (non-closed) filtration into a clean throw instead of a silent -1 / OOB read.
        Int sorted_id_by_uid_at_(const CellUid& uid) const
        {
            Int s = sorted_id_by_uid_or_neg_(uid);
            if (s < 0)
                throw std::out_of_range("Filtration: uid not present in filtration");
            return s;
        }

        // Fill `col` with the sorted boundary of `sigma` in sorted_id space. Two
        // compile-time paths: for cells advertising a packed buffer (co)boundary
        // (HasPackedBoundary, e.g. Cube) the facet uids are emitted straight into
        // the column with the sorted_id lookup applied inline -- no per-cell
        // std::vector<Int> allocation (the Stage 1b win); other cells (Simplex) use
        // the vector-returning boundary(). `missing_ok` (subfiltration) drops facets
        // absent from this filtration. The discarded `if constexpr` branch is never
        // instantiated, so non-packed cells never need boundary_into.
        template<class Col>
        void emit_boundary_col_(const Cell& sigma, bool missing_ok, Col& col) const
        {
            // missing_ok is loop-invariant (predictable branch); the lookups go
            // through the flat array for packed cells, the hash map otherwise.
            auto emit = [this, missing_ok, &col](const CellUid& fuid) {
                if (missing_ok) {
                    Int s = sorted_id_by_uid_or_neg_(fuid);
                    if (s >= 0)
                        col.push_back(s);
                } else {
                    col.push_back(sorted_id_by_uid_at_(fuid));
                }
            };
            if constexpr (HasPackedBoundary<UnderCell_>::value) {
                col.reserve(2 * sigma.dim());
                sigma.get_cell().boundary_into(geometry_, emit);
            } else {
                col.reserve(sigma.dim() + 1);
                for(const auto& fuid: sigma.boundary(geometry_))
                    emit(fuid);
            }
            std::sort(col.begin(), col.end());
        }

        // Fill `col` with the direct cohomology coboundary column for matrix index
        // `m`: the cell with sorted_id N-1-m, its cofacets reindexed into the
        // antitransposed row space {N-1-sorted_id(cofacet)}, sorted. This is the
        // single source of the direct cohomology build (regular + apparent),
        // column-for-column identical to antitranspose(boundary_matrix(...)). Packed
        // cells only (calls coboundary_into). coboundary_into emits every cofacet
        // present in the GEOMETRY; cofacets absent from this filtration are skipped,
        // so the result matches antitranspose even on a face-closed-but-not-
        // coface-closed complex (a hand-built cube subcomplex) -- the find is the
        // same cost as .at() on a complete complex, where nothing is ever skipped.
        template<class Col>
        void emit_cohomology_col_(size_t m, Col& col) const
        {
            const size_t n = size();
            const auto& sigma = cells_[n - 1 - m];
            sigma.get_cell().coboundary_into(geometry_, [this, n, &col](const CellUid& cuid) {
                Int s = sorted_id_by_uid_or_neg_(cuid);
                if (s >= 0)
                    col.push_back(static_cast<Int>(n - 1 - static_cast<size_t>(s)));
            });
            std::sort(col.begin(), col.end());
        }

        BoundaryMatrix boundary_matrix(int n_threads=1) const
        {
            CALI_CXX_MARK_FUNCTION;
            BoundaryMatrix result(size());

            bool missing_ok = is_subfiltration();

            // boundary of vertex is empty, need to do something in positive dimension only
            tf::Executor executor(n_threads);
            tf::Taskflow taskflow;
            taskflow.for_each_index((size_t)0, size(), (size_t)1,
                    [this, missing_ok, &result](size_t col_idx) {
                        // skip 0-dim simplices
                        if (static_cast<Int>(col_idx) <= dim_last(0))
                            return;
                        emit_boundary_col_(cells_[col_idx], missing_ok, result[col_idx]);
                    });
            executor.run(taskflow).get();
            return result;
        }

        BoundaryMatrix boundary_matrix_in_dimension(dim_type d, int n_threads) const
        {
            CALI_CXX_MARK_FUNCTION;
            bool missing_ok = is_subfiltration();

            BoundaryMatrix result(size_in_dimension(d));
            // fill D with empty vectors

            // boundary of vertex is empty, need to do something in positive dimension only
            if (d > 0) {
                if (n_threads > 1) {
                    tf::Executor executor(n_threads);
                    tf::Taskflow taskflow;
                    taskflow.for_each_index((size_t)0, size_in_dimension(d), (size_t)1,
                            [this, d, missing_ok, &result](size_t col_idx) {
                                emit_boundary_col_(cells_[col_idx + dim_first(d)], missing_ok, result[col_idx]);
                            });
                    executor.run(taskflow).get();
                } else {
                    for(size_t col_idx = 0; col_idx < size_in_dimension(d); ++col_idx) {
                        emit_boundary_col_(cells_[col_idx + dim_first(d)], missing_ok, result[col_idx]);
                    }
                }
            }
            return result;
        }

        BoundaryMatrix boundary_matrix_rel(const typename Cell::UidSet& relative) const
        {
            CALI_CXX_MARK_FUNCTION;

            BoundaryMatrix result;
            result.reserve(size());

            for(dim_type d = 0; d <= max_dim(); ++d) {
                auto m = boundary_matrix_in_dimension_rel(d, relative);
                result.insert(result.end(), std::make_move_iterator(m.begin()), std::make_move_iterator(m.end()));
            }

            return result;
        }

        BoundaryMatrix boundary_matrix_in_dimension_rel(dim_type d, const typename Cell::UidSet& relative) const
        {
            CALI_CXX_MARK_FUNCTION;
            BoundaryMatrix result(size_in_dimension(d));
            // fill D with empty vectors

            // boundary of vertex is empty, need to do something in positive dimension only
            if (d > 0)
                for(size_t col_idx = 0; col_idx < size_in_dimension(d); ++col_idx) {

                    const auto& sigma = cells_[col_idx + dim_first(d)];

                    if (relative.find(sigma.get_uid()) != relative.end())
                        continue;

                    auto& col = result[col_idx];
                    col.reserve(d + 1);

                    // Emit each facet's sorted_id, skipping facets that are in `relative`.
                    // Mirror emit_boundary_col_'s dispatch: packed/slim cells (Freudenthal,
                    // bit-packed) expose only boundary_into; fat cells the uid-returning
                    // boundary(geometry_). Both yield facet uids (Cell::UidSet keys on uids).
                    auto emit_rel = [this, &relative, &col](const CellUid& fuid) {
                        if (relative.find(fuid) == relative.end())
                            col.push_back(sorted_id_by_uid_at_(fuid));
                    };
                    if constexpr (HasPackedBoundary<UnderCell_>::value) {
                        sigma.get_cell().boundary_into(geometry_, emit_rel);
                    } else {
                        for(const auto& fuid: sigma.boundary(geometry_))
                            emit_rel(fuid);
                    }

                    if (col_idx % 100 == 0 && oineus::interrupted())
                        throw oineus::interrupted_exception{};

                    std::sort(col.begin(), col.end());

#ifndef NDEBUG
                    // verify that there are no duplicates
                    std::set<Int> col_check {col.begin(), col.end()};
                    if (col_check.size() != col.size())
                        throw std::runtime_error("Bad uid computation");
#endif

                }

            return result;
        }

        BoundaryMatrix coboundary_matrix(int n_threads=1) const
        {
            CALI_CXX_MARK_FUNCTION;
            // For packed cells, build the cohomology matrix DIRECTLY from each cell's
            // coboundary (no global antitranspose scatter): column m holds
            // {N-1-sorted_id(cofacet)} of the cell at sorted_id N-1-m, column-for-
            // column identical to antitranspose(boundary_matrix(...)) but per-column
            // independent (lock-free) and alloc-elided. emit_cohomology_col_ skips
            // cofacets absent from the filtration, so this is robust to incomplete
            // complexes. Subfiltrations keep the proven antitranspose (conservative;
            // that path is exercised by kernel/image/cokernel); non-packed cells
            // (Simplex) have no direct coboundary and also fall back.
            if constexpr (HasDirectCoboundary<UnderCell_>::value) {
                if (not is_subfiltration()) {
                    const size_t n = size();
                    BoundaryMatrix result(n);
                    tf::Executor executor(n_threads);
                    tf::Taskflow taskflow;
                    taskflow.for_each_index((size_t)0, n, (size_t)1,
                            [this, &result](size_t col_idx) {
                                emit_cohomology_col_(col_idx, result[col_idx]);
                            });
                    executor.run(taskflow).get();
                    return result;
                }
            }
            return antitranspose(boundary_matrix(n_threads), size(), n_threads);
        }

        // SiRUP support (Giunti-Lazovskis). Coface up-closure ("union of stars")
        // of a set of cells given by sorted_id, in sorted_id (matrix-index)
        // space: the smallest superset that is closed under taking cofaces. Pass
        // the result to VRUDecomposition::remove_simplices, so that F minus the
        // result is again a filtration. Cost is O(nnz of the boundary) to build
        // the cofacet adjacency, plus the BFS. Returns indices in increasing
        // order.
        std::vector<size_t> star_closure(const std::vector<size_t>& seed_sorted_ids, int n_threads=1) const
        {
            const size_t n = size();
            // cofacet adjacency: cofacets[c] lists the cells having c as a facet
            auto bm = boundary_matrix(n_threads);
            std::vector<std::vector<Int>> cofacets(n);
            for(size_t col = 0; col < n; ++col)
                for(Int f: bm[col])
                    cofacets[static_cast<size_t>(f)].push_back(static_cast<Int>(col));

            std::vector<char> in_closure(n, 0);
            std::vector<size_t> stack;
            for(size_t s: seed_sorted_ids) {
                if (s >= n)
                    throw std::runtime_error("star_closure: seed index out of range");
                if (not in_closure[s]) {
                    in_closure[s] = 1;
                    stack.push_back(s);
                }
            }
            while(not stack.empty()) {
                size_t c = stack.back();
                stack.pop_back();
                for(Int cof: cofacets[c]) {
                    size_t u = static_cast<size_t>(cof);
                    if (not in_closure[u]) {
                        in_closure[u] = 1;
                        stack.push_back(u);
                    }
                }
            }

            std::vector<size_t> result;
            for(size_t c = 0; c < n; ++c)
                if (in_closure[c])
                    result.push_back(c);
            return result;
        }

        // True iff the given set of cells (sorted_ids) is closed under cofaces,
        // i.e. removing it leaves a valid filtration. Equivalent to: no cell
        // outside the set has a facet inside it. O(nnz of the boundary).
        bool is_up_closed(const std::vector<size_t>& cells, int n_threads=1) const
        {
            const size_t n = size();
            std::vector<char> in_set(n, 0);
            for(size_t c: cells) {
                if (c >= n)
                    throw std::runtime_error("is_up_closed: index out of range");
                in_set[c] = 1;
            }
            auto bm = boundary_matrix(n_threads);
            for(size_t col = 0; col < n; ++col) {
                if (in_set[col])
                    continue;
                for(Int f: bm[col])
                    if (in_set[static_cast<size_t>(f)])
                        return false;       // a survivor has a removed face
            }
            return true;
        }

        // Build the R-only working-column array straight from the boundary, ready
        // for the parallel reduction core: each column is a heap-allocated sorted
        // SparseColumn (the same form the classic prepare produces via
        // `new Column(...)`), but fused with the boundary computation -- no
        // intermediate at-rest MatrixData, no prepare-copy. Every column is
        // non-null, including dimension-0 cells (empty boundary), because the core
        // dereferences a pointer for every index.
        RWorkingMatrix boundary_matrix_for_par(int n_threads=1) const
        {
            CALI_CXX_MARK_FUNCTION;
            RWorkingMatrix result(size());

            bool missing_ok = is_subfiltration();

            tf::Executor executor(n_threads);
            tf::Taskflow taskflow;
            taskflow.for_each_index((size_t)0, size(), (size_t)1,
                    [this, missing_ok, &result](size_t col_idx) {
                        auto* col = new SparseColumn<Int>();
                        // boundary of a vertex is empty; only positive dim needs work
                        if (static_cast<Int>(col_idx) > dim_last(0))
                            emit_boundary_col_(cells_[col_idx], missing_ok, *col);
                        result[col_idx].store(col, std::memory_order_relaxed);
                    });
            executor.run(taskflow).get();
            return result;
        }

        // Same as boundary_matrix_for_par, but each column is a fused RV working
        // column: r_column = boundary, v_column = identity {col_idx}. This is the
        // input reduce_parallel_rv_core_ consumes with no prepare-copy.
        RVWorkingMatrix boundary_matrix_for_par_with_v(int n_threads=1) const
        {
            CALI_CXX_MARK_FUNCTION;
            RVWorkingMatrix result(size());

            bool missing_ok = is_subfiltration();

            tf::Executor executor(n_threads);
            tf::Taskflow taskflow;
            taskflow.for_each_index((size_t)0, size(), (size_t)1,
                    [this, missing_ok, &result](size_t col_idx) {
                        SparseColumn<Int> col;
                        if (static_cast<Int>(col_idx) > dim_last(0))
                            emit_boundary_col_(cells_[col_idx], missing_ok, col);
                        SparseColumn<Int> v_column = {static_cast<Int>(col_idx)};
                        result[col_idx].store(
                                new RVColumn<Int, 2>(std::move(col), std::move(v_column)),
                                std::memory_order_relaxed);
                    });
            executor.run(taskflow).get();
            return result;
        }

        // Apparent (decorated-matrix) homology variant of boundary_matrix_for_par_with_v:
        // detect the apparent pairs (Bauer) and LEAVE THEIR COLUMNS NULL instead of
        // building them. `out` receives the matching in matrix-index space (here ==
        // sorted_id space) so the caller can pre-seed _pivots. Only the non-apparent
        // (typically the minority of) columns are materialized. Requires a complete
        // complex (all cofacets present): callers gate on !is_subfiltration().
        RVWorkingMatrix boundary_matrix_for_par_with_v_apparent(int n_threads, ApparentMatching<Int>& out) const
        {
            CALI_CXX_MARK_FUNCTION;
            out = detect_apparent_matrix(*this, /*dualize=*/false, n_threads);

            RVWorkingMatrix result(size());
            bool missing_ok = is_subfiltration();

            tf::Executor executor(n_threads);
            tf::Taskflow taskflow;
            taskflow.for_each_index((size_t)0, size(), (size_t)1,
                    [this, missing_ok, &result, &out](size_t col_idx) {
                        if (out.is_apparent_col[col_idx]) {
                            result[col_idx].store(nullptr, std::memory_order_relaxed);
                            return;
                        }
                        SparseColumn<Int> col;
                        if (static_cast<Int>(col_idx) > dim_last(0))
                            emit_boundary_col_(cells_[col_idx], missing_ok, col);
                        SparseColumn<Int> v_column = {static_cast<Int>(col_idx)};
                        result[col_idx].store(
                                new RVColumn<Int, 2>(std::move(col), std::move(v_column)),
                                std::memory_order_relaxed);
                    });
            executor.run(taskflow).get();
            return result;
        }

        // R-only (no V) apparent variant of boundary_matrix_for_par: the same
        // null-marked build as boundary_matrix_for_par_with_v_apparent, but each
        // materialized column is a plain heap SparseColumn (the working-column
        // type reduce_parallel_r_only_core_ consumes). An apparent column's V is
        // the identity, so nothing is lost by not carrying V. `out` receives the
        // matching in matrix-index space (== sorted_id space) for the _pivots
        // pre-seed. Requires a complete complex: callers gate on
        // !is_subfiltration().
        RWorkingMatrix boundary_matrix_for_par_apparent(int n_threads, ApparentMatching<Int>& out) const
        {
            CALI_CXX_MARK_FUNCTION;
            out = detect_apparent_matrix(*this, /*dualize=*/false, n_threads);

            RWorkingMatrix result(size());
            bool missing_ok = is_subfiltration();

            tf::Executor executor(n_threads);
            tf::Taskflow taskflow;
            taskflow.for_each_index((size_t)0, size(), (size_t)1,
                    [this, missing_ok, &result, &out](size_t col_idx) {
                        if (out.is_apparent_col[col_idx]) {
                            result[col_idx].store(nullptr, std::memory_order_relaxed);
                            return;
                        }
                        auto* col = new SparseColumn<Int>();
                        if (static_cast<Int>(col_idx) > dim_last(0))
                            emit_boundary_col_(cells_[col_idx], missing_ok, *col);
                        result[col_idx].store(col, std::memory_order_relaxed);
                    });
            executor.run(taskflow).get();
            return result;
        }

        // Coboundary variants. coboundary_matrix() builds the at-rest cohomology
        // matrix -- directly for packed cells on a complete complex, else via the
        // antitranspose scatter -- and we then move each column into a heap working
        // column (eliminating the prepare deep-copy; the temporary is drained by
        // moves). The fused apparent variant below avoids the at-rest temporary
        // entirely by skipping the apparent columns.
        RWorkingMatrix coboundary_matrix_for_par(int n_threads=1) const
        {
            CALI_CXX_MARK_FUNCTION;
            // Packed cells: emit each working column straight from the cell's
            // coboundary in a single pass -- no at-rest coboundary matrix held and
            // no second move pass (the homology builder's direct shape, mirrored).
            if constexpr (HasDirectCoboundary<UnderCell_>::value) {
                if (not is_subfiltration()) {
                    const size_t n = size();
                    RWorkingMatrix result(n);
                    tf::Executor executor(n_threads);
                    tf::Taskflow taskflow;
                    taskflow.for_each_index((size_t)0, n, (size_t)1,
                            [this, &result](size_t col_idx) {
                                auto* col = new SparseColumn<Int>();
                                emit_cohomology_col_(col_idx, *col);
                                result[col_idx].store(col, std::memory_order_relaxed);
                            });
                    executor.run(taskflow).get();
                    return result;
                }
            }
            auto cb = coboundary_matrix(n_threads);
            RWorkingMatrix result(cb.size());
            tf::Executor executor(n_threads);
            tf::Taskflow taskflow;
            taskflow.for_each_index((size_t)0, cb.size(), (size_t)1,
                    [&cb, &result](size_t col_idx) {
                        result[col_idx].store(
                                new SparseColumn<Int>(std::move(cb[col_idx])),
                                std::memory_order_relaxed);
                    });
            executor.run(taskflow).get();
            return result;
        }

        RVWorkingMatrix coboundary_matrix_for_par_with_v(int n_threads=1) const
        {
            CALI_CXX_MARK_FUNCTION;
            // Packed cells: fused single-pass direct build (see coboundary_matrix_for_par).
            if constexpr (HasDirectCoboundary<UnderCell_>::value) {
                if (not is_subfiltration()) {
                    const size_t n = size();
                    RVWorkingMatrix result(n);
                    tf::Executor executor(n_threads);
                    tf::Taskflow taskflow;
                    taskflow.for_each_index((size_t)0, n, (size_t)1,
                            [this, &result](size_t col_idx) {
                                SparseColumn<Int> col;
                                emit_cohomology_col_(col_idx, col);
                                SparseColumn<Int> v_column = {static_cast<Int>(col_idx)};
                                result[col_idx].store(
                                        new RVColumn<Int, 2>(std::move(col), std::move(v_column)),
                                        std::memory_order_relaxed);
                            });
                    executor.run(taskflow).get();
                    return result;
                }
            }
            auto cb = coboundary_matrix(n_threads);
            RVWorkingMatrix result(cb.size());
            tf::Executor executor(n_threads);
            tf::Taskflow taskflow;
            taskflow.for_each_index((size_t)0, cb.size(), (size_t)1,
                    [&cb, &result](size_t col_idx) {
                        SparseColumn<Int> v_column = {static_cast<Int>(col_idx)};
                        result[col_idx].store(
                                new RVColumn<Int, 2>(std::move(cb[col_idx]), std::move(v_column)),
                                std::memory_order_relaxed);
                    });
            executor.run(taskflow).get();
            return result;
        }

        // Apparent (decorated-matrix) cohomology variant of
        // coboundary_matrix_for_par_with_v. Builds the cohomology (antitransposed)
        // matrix DIRECTLY, one column at a time, from each cell's coboundary() -- no
        // antitranspose of the full boundary -- and LEAVES THE APPARENT COLUMNS NULL
        // instead of building them. This is the cohomology build-time + peak-memory
        // win: only the non-apparent (typically a small minority of) columns are ever
        // allocated, and the full antitransposed matrix is never formed.
        //
        // Matrix column col_idx corresponds to the cell with sorted_id s = N-1-col_idx;
        // its rows are {N-1-sorted_id(cofacet)} over that cell's cofacets. Because the
        // coboundary is the adjoint of the boundary, this is column-for-column
        // identical to antitranspose(boundary_matrix(...)). It uses the same direct-
        // coboundary mapping as apparent_resolve_fn_ (decomposition.h), so the
        // materialize/diagram paths see a consistent matrix. `out` is in cohomology
        // matrix-index space (birth/death swapped), ready for a _pivots pre-seed.
        // Requires a complete complex (all cofacets present): callers gate on
        // !is_subfiltration(), so every cofacet uid is in uid_to_sorted_id.
        RVWorkingMatrix coboundary_matrix_for_par_with_v_apparent(int n_threads, ApparentMatching<Int>& out) const
        {
            CALI_CXX_MARK_FUNCTION;
            out = detect_apparent_matrix(*this, /*dualize=*/true, n_threads);

            const size_t n = size();
            RVWorkingMatrix result(n);
            tf::Executor executor(n_threads);
            tf::Taskflow taskflow;
            taskflow.for_each_index((size_t)0, n, (size_t)1,
                    [this, &result, &out](size_t col_idx) {
                        if (out.is_apparent_col[col_idx]) {
                            result[col_idx].store(nullptr, std::memory_order_relaxed);
                            return;
                        }
                        // matrix column col_idx == cell with sorted_id N-1-col_idx;
                        // emit its coboundary, reindexed into antitranspose row space
                        SparseColumn<Int> col;
                        emit_cohomology_col_(col_idx, col);
                        SparseColumn<Int> v_column = {static_cast<Int>(col_idx)};
                        result[col_idx].store(
                                new RVColumn<Int, 2>(std::move(col), std::move(v_column)),
                                std::memory_order_relaxed);
                    });
            executor.run(taskflow).get();
            return result;
        }

        // R-only (no V) apparent variant of coboundary_matrix_for_par_with_v_apparent:
        // same direct null-marked cohomology build (no antitranspose of the full
        // boundary), plain heap SparseColumn working columns. `out` is in cohomology
        // matrix-index space (birth/death swapped), ready for a _pivots pre-seed.
        // Requires a complete complex: callers gate on !is_subfiltration().
        RWorkingMatrix coboundary_matrix_for_par_apparent(int n_threads, ApparentMatching<Int>& out) const
        {
            CALI_CXX_MARK_FUNCTION;
            out = detect_apparent_matrix(*this, /*dualize=*/true, n_threads);

            const size_t n = size();
            RWorkingMatrix result(n);
            tf::Executor executor(n_threads);
            tf::Taskflow taskflow;
            taskflow.for_each_index((size_t)0, n, (size_t)1,
                    [this, &result, &out](size_t col_idx) {
                        if (out.is_apparent_col[col_idx]) {
                            result[col_idx].store(nullptr, std::memory_order_relaxed);
                            return;
                        }
                        // matrix column col_idx == cell with sorted_id N-1-col_idx;
                        // emit its coboundary, reindexed into antitranspose row space
                        auto* col = new SparseColumn<Int>();
                        emit_cohomology_col_(col_idx, *col);
                        result[col_idx].store(col, std::memory_order_relaxed);
                    });
            executor.run(taskflow).get();
            return result;
        }

        template<typename I, typename R, size_t D>
        friend class Grid;

        dim_type dim_by_id(Int id) const
        {
            for(dim_type dim = 0; dim <= max_dim(); ++dim) {
                if (static_cast<Int>(dim_first(dim)) <= id and static_cast<Int>(dim_last(dim)) >= id)
                    return dim;
            }
            throw std::runtime_error("Error in dim_by_id");
        }

        // ranges of id and sorted id are the same, since dimension is preserved in sorting
        dim_type dim_by_sorted_id(Int sorted_id) const { return dim_by_id(sorted_id); }

        Real value_by_sorted_id(Int sorted_id) const
        {
            return cells_.at(sorted_id).get_value();
        }

        Real value_by_uid(const CellUid& vs) const
        {
            return cells_.at(get_sorted_id_by_uid(vs)).get_value();
        }

        Int get_sorted_id_by_uid(const CellUid& uid) const
        {
            return sorted_id_by_uid_at_(uid);
        }

        Cell get_cell_by_uid(const CellUid& uid) const
        {
            return cells_[get_sorted_id_by_uid(uid)];
        }

        bool contains_cell_with_uid(const CellUid& uid) const
        {
            return sorted_id_by_uid_or_neg_(uid) >= 0;
        }

        // Raw uid of every cell, in filtration order: the key of this filtration's uid index.
        // It is internal to the encoding and geometry, so it identifies cells only within this
        // filtration and filtrations sharing both (e.g. its subfiltrations).
        std::vector<CellUid> raw_uids() const
        {
            std::vector<CellUid> result;
            result.reserve(size());
            for(const auto& cell : cells_)
                result.push_back(cell.get_uid());
            return result;
        }

        // sorted_id of the cell with each raw uid, or -1 if there is none
        std::vector<Int> sorted_ids_by_raw_uids(const std::vector<CellUid>& uids) const
        {
            std::vector<Int> result;
            result.reserve(uids.size());
            for(const auto& uid : uids)
                result.push_back(sorted_id_by_uid_or_neg_(uid));
            return result;
        }

        Real min_value() const
        {
            if (cells_.empty())
                return negate_ ? std::numeric_limits<Real>::max() : -std::numeric_limits<Real>::max();
            else
                return cells_[0].get_value();
        }

        Real min_value(dim_type d) const
        {
            return cells_.at(dim_first(d)).get_value();
        }

        const CellVector& cells() const { return cells_; }
        CellVector& cells() { return cells_; }
        CellVector cells_copy() const { return cells_; }

        Cell get_cell(size_t i)  const { return cells_.at(i); }
        Cell get_simplex(size_t i) const { return cells_.at(i); }

        auto get_sorted_id(int i) const
        {
            return id_to_sorted_id_.at(i);
        }

        auto get_id_by_sorted_id(int sorted_id) const
        {
            return sorted_id_to_id_.at(sorted_id);
        }

        auto get_sorting_permutation() const
        {
            return id_to_sorted_id_;
        }

        auto get_inv_sorting_permutation() const
        {
            return sorted_id_to_id_;
        }

        bool negate() const { return negate_; }

        bool cmp(Real a, Real b) const { return negate() ? (a > b) : (a < b); }

        // Filtration-order minimum: the value that enters earlier in the
        // filtration. Lower-star (negate=false): std::min. Upper-star
        // (negate=true): std::max.
        Real fil_min(Real a, Real b) const { return cmp(a, b) ? a : b; }

        // Filtration-order maximum: the value that enters later in the
        // filtration. Lower-star: std::max. Upper-star: std::min.
        Real fil_max(Real a, Real b) const { return cmp(a, b) ? b : a; }

        Real infinity() const
        {
            static_assert(std::numeric_limits<Real>::has_infinity, "Real does not have inf");
            return negate() ? -std::numeric_limits<Real>::infinity() : std::numeric_limits<Real>::infinity();
        }

        // Filtration-order minus infinity: a value strictly earlier than
        // every representable filtration value. Lower-star: -inf. Upper-star:
        // +inf. Use as the value of an auxiliary cell whose presence must
        // not perturb the filtration order of any real cell (e.g. the
        // vertices added when building a mapping cylinder).
        Real neg_infinity() const
        {
            static_assert(std::numeric_limits<Real>::has_infinity, "Real does not have inf");
            return negate() ? std::numeric_limits<Real>::infinity() : -std::numeric_limits<Real>::infinity();
        }

        // without cohomology, index in D == index in filtration. For cohomology, indexation is reversed
        // these two functions convert
        [[nodiscard]] size_t index_in_matrix(size_t cell_idx, bool dualize) const { return dualize ? size() - cell_idx - 1 : cell_idx; }
        [[nodiscard]] size_t index_in_filtration(size_t matrix_idx, bool dualize) const { return dualize ? size() - matrix_idx - 1 : matrix_idx; }

        // Cell-type-erased snapshot for the non-relative diagram extraction (see
        // FiltrationValues in diagram.h): copies the per-sorted_id values out of the cell
        // objects, borrows the already-contiguous sorted_id_to_id_ map, and copies the tiny
        // dimension-range arrays. Lets VRUDecomposition::diagram_general* compile once
        // (Real/Int only) rather than once per cell type. The borrowed pointer is valid for
        // the lifetime of this filtration, which outlives the synchronous diagram call.
        FiltrationValues<Real, Int> values_view() const
        {
            FiltrationValues<Real, Int> fv;
            fv.n = cells_.size();
            fv.max_dim_ = max_dim();
            fv.infinity_ = infinity();
            fv.values_.resize(cells_.size());
            for(size_t i = 0; i < cells_.size(); ++i)
                fv.values_[i] = cells_[i].get_value();
            fv.sorted_id_to_id_ = &sorted_id_to_id_;
            fv.dim_first_ = dim_first_;
            fv.dim_last_ = dim_last_;
            return fv;
        }

        // Bulk-assign every cell value from a contiguous buffer of length cells_.size(),
        // then re-sort. The buffer is consumed synchronously -- values are copied into the
        // cells and the pointer is not retained -- so a borrowed buffer (e.g. a numpy array
        // kept alive only for the duration of a binding call) is safe to pass. The numeric
        // type of the buffer must already be Real; the Python ndarray overload of set_values
        // routes here so no per-element conversion or intermediate vector is built.
        void set_values_from_buffer(const Real* new_values, size_t n, int n_threads=1)
        {
            if (n != cells_.size())
                throw std::runtime_error("new_values.size() != cells_.size()");

            for(size_t i = 0; i < n; ++i)
                cells_[i].value_ = new_values[i];

            sort_and_set(n_threads);
        }

        void set_values(const std::vector<Real>& new_values, int n_threads=1)
        {
            set_values_from_buffer(new_values.data(), new_values.size(), n_threads);
        }

        // Put the cells into a new order: new_to_old[s] is the current sorted_id of the cell
        // that gets sorted_id s. Ids and values are kept; sorted_ids and the uid / id indices
        // follow the cells. The caller guarantees that the new order is a valid filtration
        // order with the same number of cells in each dimension (KICR uses this to put its
        // copy of L into K's order restricted to L).
        void permute_cells(const std::vector<size_t>& new_to_old)
        {
            if (new_to_old.size() != size())
                throw std::runtime_error("permute_cells: permutation size != number of cells");
            CellVector new_cells;
            new_cells.reserve(size());
            for(size_t s = 0; s < new_to_old.size(); ++s) {
                new_cells.push_back(cells_[new_to_old[s]]);
                Cell& cell = new_cells.back();
                cell.sorted_id_ = static_cast<Int>(s);
                id_to_sorted_id_[cell.get_id()] = static_cast<Int>(s);
                sorted_id_to_id_[s] = cell.get_id();
            }
            cells_ = std::move(new_cells);
            rebuild_uid_index_();
        }

        // return true, if it's a subfiltration (subset) of a true filtration
        bool is_subfiltration() const { return is_subfiltration_; }

        // True iff this filtration holds the complete grid complex of its geometry up to max_dim().
        // Apparent-pair detection enumerates cofacets from geometry_ and requires every cofacet of
        // dimension <= max_dim() to be present, which fails on crops converted into a larger grid
        // or combined via min_filtration even when is_subfiltration_ is false.
        bool has_complete_grid_geometry() const
        {
            if (is_subfiltration_ or size() == 0)
                return false;
            if constexpr (requires { geometry_.total_cubes(max_dim()); })
                return size() == geometry_.total_cubes(max_dim());
            else if constexpr (requires { geometry_.total_simplices(max_dim()); })
                return size() == geometry_.total_simplices(max_dim());
            else
                return false;
        }

        // SiRUP support: the subfiltration with the given cells (by sorted_id)
        // removed. The removed set should be coface-closed (use star_closure) so
        // the result is a valid filtration; survivors keep their relative order,
        // so the i-th survivor here is the i-th surviving column of a
        // VRUDecomposition::remove_simplices update -- the two stay in lockstep
        // for diagram extraction.
        Filtration without_cells(const std::vector<size_t>& cells_to_remove)
        {
            std::vector<char> dead(size(), 0);
            for(size_t c: cells_to_remove) {
                if (c >= size())
                    throw std::runtime_error("without_cells: index out of range");
                dead[c] = 1;
            }
            return subfiltration([&](const Cell& cell) {
                return not dead[static_cast<size_t>(cell.get_sorted_id())];
            });
        }

        template<class P>
        Filtration subfiltration(const P& pred)
        {
            Filtration result;

            result.is_subfiltration_ = true;
            // negate_ has no default initializer, so it must be copied explicitly
            // (otherwise infinity()/neg_infinity() -- used for essential-point
            // death values -- get an indeterminate sign). kind_ is inherited too.
            result.negate_ = negate_;
            result.kind_ = kind_;
            result.geometry_ = geometry_;
            result.id_to_sorted_id_ = decltype(result.id_to_sorted_id_)(id_to_sorted_id_.size(), -1);

            std::set<dim_type> dims;

            Int sorted_id = 0;
            for(const auto& cell : cells_) {
                if (pred(cell)) {
                    dims.insert(cell.dim());
                    result.cells_.push_back(cell);
                    result.id_to_sorted_id_[cell.get_id()] = sorted_id;
                    result.sorted_id_to_id_.push_back(cell.get_id());
                    result.cells_.back().sorted_id_ = sorted_id;
                    sorted_id++;
                }
            }
            result.rebuild_uid_index_();

            if (result.size() == 0) {
                // the dimension ranges of an empty filtration, as the constructor sets them
                result.set_dim_info();
                return result;
            }

            dim_type max_dim = result.cells_.back().dim();

            result.set_dim_info(max_dim, dims);

            return result;
        }

        // The subfiltration induced by a vertex set: the cells all of whose vertices v have
        // vertex_mask[v] set, with this filtration's order, values and encoding, so it pairs
        // with this filtration without any re-encoding (e.g. as L in KICR). For Vietoris-Rips
        // this is the VR filtration of the masked points (in this vertex numbering) when both
        // use the same threshold; it is not the alpha filtration of the masked points, which
        // depends on all of them. Simplicial and cubical cells only.
        Filtration induced_subfiltration(const std::vector<bool>& vertex_mask, int n_threads = 1)
        {
            std::vector<char> keep(size(), 0);
            std::atomic<bool> outside {false};
            std::atomic<Int> outside_vertex {0};
            auto in_mask = [&](Int v) {
                if (v < 0 or static_cast<size_t>(v) >= vertex_mask.size()) {
                    bool expected = false;
                    if (outside.compare_exchange_strong(expected, true))
                        outside_vertex.store(v);
                    return false;
                }
                return static_cast<bool>(vertex_mask[static_cast<size_t>(v)]);
            };
            auto test_cell = [&](size_t s) {
                const UnderCell_& cell = cells_[s].get_cell();
                bool all_in = true;
                if constexpr (requires { cell.vertices(geometry_); }) {
                    for(Int v : cell.vertices(geometry_))
                        all_in = in_mask(v) and all_in;
                } else if constexpr (requires { cell.get_vertices(geometry_); }) {
                    // cubes: corner grid points
                    for(const auto& p : cell.get_vertices(geometry_))
                        all_in = in_mask(geometry_.point_to_id(p)) and all_in;
                } else {
                    static_assert(sizeof(UnderCell_) == 0, "induced_subfiltration: cells have no vertices");
                }
                keep[s] = all_in;
            };

            if (n_threads <= 1) {
                for(size_t s = 0; s < size(); ++s) {
                    if (s % 4096 == 0 and oineus::interrupted())
                        throw oineus::interrupted_exception{};
                    test_cell(s);
                }
            } else {
                tf::Executor executor(n_threads);
                tf::Taskflow taskflow;
                taskflow.for_each_index(static_cast<size_t>(0), size(), static_cast<size_t>(1), [&](size_t s) {
                    if (not oineus::interrupted())
                        test_cell(s);
                });
                executor.run(taskflow).get();
                if (oineus::interrupted())
                    throw oineus::interrupted_exception{};
            }
            if (outside.load())
                throw std::invalid_argument("vertex_mask has no entry for vertex " + std::to_string(outside_vertex.load())
                        + " (it has " + std::to_string(vertex_mask.size()) + " entries; it needs one per vertex id)");

            return subfiltration([&keep](const Cell& cell) { return keep[static_cast<size_t>(cell.get_sorted_id())] != 0; });
        }

        auto begin() { return cells_.begin(); }
        auto end()   { return cells_.end(); }

    // private:
        // data
        bool negate_;
        CellVector cells_;
        bool is_subfiltration_ {false};
        FiltrationKind kind_ {FiltrationKind::User};
        Geometry geometry_ {};

        // uid -> sorted_id index. Two representations, chosen at compile time by
        // UsesDenseUidIndex<UnderCell_>: dense-uid cells (Cube, Freudenthal) use the
        // flat direct-address array flat_uid_to_sorted_id_ (entry uid -> sorted_id, -1 if
        // absent), which is both faster and far smaller than a hash map; all other
        // cells use the uid_to_sorted_id hash map. Exactly one is populated per
        // instantiation; the other stays empty (zero cost). Go through
        // rebuild_uid_index_ to populate and the sorted_id_by_uid_* accessors to
        // read, so the choice lives in one place.
        UidMap uid_to_sorted_id;
        std::vector<Int> flat_uid_to_sorted_id_;
        std::vector<Int> id_to_sorted_id_;
        std::vector<Int> sorted_id_to_id_;

        std::vector<Int> dim_first_;
        std::vector<Int> dim_last_;

        void set_dim_info()
        {
            dim_type curr_dim = 0;
            dim_first_.push_back(0);
            for(size_t i = 0; i < size(); ++i)
                if (cells_[i].dim() != curr_dim) {
                    if (cells_[i].dim() != curr_dim + 1)
                        throw std::runtime_error("Wrong dimension");
                    assert(i >= 1 and cells_[i].dim() == curr_dim + 1);
                    dim_last_.push_back(static_cast<Int>(i) - 1);
                    dim_first_.push_back(i);
                    curr_dim = cells_[i].dim();
                }
            dim_last_.push_back(size() - 1);
        }

        // for subfiltration case only:
        // some dimensions might be missing, present_dims contains the dimensions
        // for which there are cells in subfiltration
        void set_dim_info(dim_type max_dim, const std::set<dim_type>& present_dims)
        {
            dim_first_ = std::vector<Int>(max_dim + 1, 0);
            dim_last_ = std::vector<Int>(max_dim + 1, 0);

            // for missing dimensions set dim_last to be smaller
            // than dim_first so that we skip it when looping over
            // dimensions
            for(dim_type d = 0; d < max_dim; ++d) {
                if (present_dims.find(d) == present_dims.end()) {
                    dim_last_[d] = -1;
                }
            }

            if (cells_.empty()) {
                return;
            }

            dim_type curr_dim = cells_[0].dim();
            dim_first_[curr_dim] = 0;
            for(size_t i = 0; i < size(); ++i) {
                dim_type new_dim = cells_[i].dim();
                if (new_dim != curr_dim) {
                    dim_last_[curr_dim] = i - 1;
                    dim_first_[new_dim] = i;
                    curr_dim = new_dim;
                }
            }

            dim_last_[curr_dim] = size() - 1;
        }

        // sort cells and assign sorted_ids
        void sort_dim_only()
        {
            CALI_CXX_MARK_FUNCTION;

            std::map<dim_type, CellVector> dim_to_cells;

            for(auto cell : cells_) {
                dim_to_cells[cell.dim()].push_back(cell);
            }

            size_t sorted_id = 0;

            cells_.clear();

            for(auto& [dim, cells_in_dim] : dim_to_cells) {
                for(auto& cell : cells_in_dim) {
                    id_to_sorted_id_[cell.get_id()] = sorted_id;
                    sorted_id_to_id_.at(sorted_id) = cell.get_id();
                    cell.sorted_id_ = sorted_id;

                    cells_.push_back(cell);

                    sorted_id++;
                }
            }
            rebuild_uid_index_();
        }

        // sort cells and assign sorted_ids
        void sort_and_set(int n_threads)
        {
            CALI_CXX_MARK_FUNCTION;

            auto cmp = [this](const Cell& sigma, const Cell& tau)
                {
                      Real v_sigma = negate() ? -sigma.get_value() : sigma.get_value();
                      Real v_tau = negate() ? -tau.get_value() : tau.get_value();
                      dim_type d_sigma = sigma.dim(), d_tau = tau.dim();
                      auto sigma_id = sigma.get_id(), tau_id = tau.get_id();
                      return std::tie(d_sigma, v_sigma, sigma_id) < std::tie(d_tau, v_tau, tau_id);
                };

            CALI_MARK_BEGIN("TF_SORT_AND_SET");
            tf::Executor executor(n_threads);
            tf::Taskflow taskflow;
            tf::Task set_id_and_uid = taskflow.for_each_index(static_cast<Int>(0), static_cast<Int>(size()), static_cast<Int>(1),
                    [this](Int sorted_id){
                    auto& sigma = this->cells_[sorted_id];
                    sigma.set_id(sorted_id);
                    });
            tf::Task sort_task = taskflow.sort(cells_.begin(), cells_.end(), cmp);
            tf::Task post_sort = taskflow.for_each_index(static_cast<Int>(0), static_cast<Int>(size()), static_cast<Int>(1),
                    [this](Int sorted_id){
                    auto& sigma = this->cells_[sorted_id];
                    this->id_to_sorted_id_[sigma.get_id()] = sorted_id;
                    this->sorted_id_to_id_[sorted_id] = sigma.get_id();
                    sigma.sorted_id_ = sorted_id;
                    });
            sort_task.succeed(set_id_and_uid);
            post_sort.succeed(sort_task);
            executor.run(taskflow).get();
            CALI_MARK_END("TF_SORT_AND_SET");

            // build the uid -> sorted_id index (flat array for Cube, hash otherwise)
            CALI_MARK_BEGIN("filtration_init_housekeeping-uid");
            rebuild_uid_index_();
            CALI_MARK_END("filtration_init_housekeeping-uid");
        }

        bool operator==(const Filtration& other) const
        {
            // ignore id_ ?
            // only one of uid_to_sorted_id / flat_uid_to_sorted_id_ is populated per
            // cell type; comparing both covers either representation (the other is
            // empty on both sides)
            return negate_ == other.negate_ and is_subfiltration_ == other.is_subfiltration_
                   and kind_ == other.kind_ and geometry_ == other.geometry_
                   and dim_first_ == other.dim_first_ and dim_last_ == other.dim_last_
                   and uid_to_sorted_id == other.uid_to_sorted_id
                   and flat_uid_to_sorted_id_ == other.flat_uid_to_sorted_id_
                   and id_to_sorted_id_ == other.id_to_sorted_id_
                   and sorted_id_to_id_ == other.sorted_id_to_id_
                   and cells_ == other.cells_;
        }

        bool operator!=(const Filtration& other) const { return not(*this == other); }

        template<typename C, typename R>
        friend std::ostream& operator<<(std::ostream&, const Filtration<C, R>&);
    };

    template<typename C, typename R>
    // Concise, bounded summary (the __str__/__repr__ form): size and the
    // per-dimension index boundaries, never the cells themselves -- a filtration
    // can hold millions of cells, so dumping them all would hang a REPL/notebook.
    // For the full per-cell dump use to_str_debug (opt-in) below.
    std::ostream& operator<<(std::ostream& out, const Filtration<C, R>& fil)
    {
        out << "Filtration(size=" << fil.size() << ", dim_first=[";
        for(auto x : fil.dims_first())
            out << x << ",";
        out << "], dim_last=[";
        for(auto x : fil.dims_last())
            out << x << ",";
        out << "])";
        return out;
    }

    // Full per-cell dump grouped by dimension. Unbounded -- for debugging small
    // filtrations only; the pretty operator<< above omits the cells.
    template<class C, class R>
    std::string to_str_debug(const Filtration<C, R>& fil)
    {
        std::stringstream out;
        out << "Filtration(size = " << fil.size() << ", " << "\ncells = [";
        dim_type d = 0;
        for(const auto& sigma : fil.cells()) {
            if (sigma.dim() == d) {
                out << "\n# Dimension: " << d++ << "\n";
            }
            out << sigma << ",\n";
        }
        if (fil.size() == 0)
            out << "\n";
        out << ", dim_first = [";
        for(auto x : fil.dims_first())
            out << x << ",";
        out << "]\n";
        out << ", dim_last = [";
        for(auto x : fil.dims_last())
            out << x << ",";
        out << "]\n";
        out << ");";
        return out.str();
    }

    // ---- matching the cells of two filtrations ----

    // True for cell types whose cells can be matched across filtrations by vertex ids: they
    // decode to their vertex ids (vertices(geometry)) and encode a vertex set into a given
    // geometry (try_encode). The simplicial encodings (fat, bit-packed, Freudenthal) can;
    // cubes and product cells cannot.
    template<class C, class = void>
    struct SupportsVertexTranslation : std::false_type {};

    template<class C>
    struct SupportsVertexTranslation<C, std::void_t<
            decltype(std::declval<const C&>().vertices(std::declval<const typename C::Geometry&>())),
            decltype(C::try_encode(std::declval<const std::vector<typename C::Int>&>(),
                                   std::declval<const typename C::Geometry&>()))>>
            : std::true_type {};

    // "cell [v0, v1, ...] (sorted_id i, dim d)" for error messages; the vertex list only for
    // cell types that can decode it
    template<class UnderCell, class Real>
    std::string describe_cell(const Filtration<UnderCell, Real>& fil, size_t sorted_id)
    {
        const auto& cell = fil.cells()[sorted_id];
        std::stringstream ss;
        ss << "cell";
        if constexpr (SupportsVertexTranslation<UnderCell>::value) {
            ss << " [";
            const auto vs = cell.get_cell().vertices(fil.geometry());
            for(size_t j = 0; j < vs.size(); ++j)
                ss << (j ? ", " : "") << vs[j];
            ss << "]";
        }
        ss << " (sorted_id " << sorted_id << ", dim " << cell.dim() << ")";
        return ss.str();
    }

    namespace detail {
        // problems relabelling a cell's vertex ids through a vertex_map
        enum : int { vertex_map_ok = 0, vertex_map_no_entry, vertex_map_negative, vertex_map_merged };

        // Relabel vertex ids through vertex_map (v -> vertex_map[v]) and sort them. Returns
        // vertex_map_ok, or the first problem, with the offending vertex in bad_vertex.
        template<class Int>
        int relabel_vertices(std::vector<Int>& vs, const std::vector<Int>& vertex_map, Int& bad_vertex)
        {
            for(Int& v : vs) {
                if (v < 0 or static_cast<size_t>(v) >= vertex_map.size()) {
                    bad_vertex = v;
                    return vertex_map_no_entry;
                }
                const Int image = vertex_map[static_cast<size_t>(v)];
                if (image < 0) {
                    bad_vertex = v;
                    return vertex_map_negative;
                }
                v = image;
            }
            std::sort(vs.begin(), vs.end());
            auto dup = std::adjacent_find(vs.begin(), vs.end());
            if (dup != vs.end()) {
                bad_vertex = *dup;
                return vertex_map_merged;
            }
            return vertex_map_ok;
        }

        // throws std::invalid_argument for a relabel_vertices problem, returns for vertex_map_ok
        template<class Int>
        void throw_vertex_map_error(int problem, Int vertex, size_t map_size)
        {
            const std::string v = std::to_string(vertex);
            switch (problem) {
                case vertex_map_no_entry:
                    throw std::invalid_argument("vertex_map has no entry for vertex " + v + " (it has "
                            + std::to_string(map_size) + " entries)");
                case vertex_map_negative:
                    throw std::invalid_argument("vertex_map sends vertex " + v + " to a negative id");
                case vertex_map_merged:
                    throw std::invalid_argument("vertex_map is not injective: it sends two vertices of one cell to vertex " + v);
                default:
                    return;
            }
        }
    } // namespace detail

    // For each cell of `src`, its sorted_id in `dst`: result[i] is the sorted_id in dst of
    // the cell with sorted_id i in src, or -1 if dst has no such cell. Callers decide what a
    // -1 means ("not a subcomplex" for KICR and relative diagrams, "not the same complex"
    // for min_filtration and the induced matching).
    //
    // Raw uids are compared directly when both filtrations share a geometry and vertex_map
    // is empty. Otherwise each src cell is decoded with src's geometry, its vertex ids are
    // relabelled through vertex_map (src vertex v is dst vertex vertex_map[v]; empty means
    // the identity), and the vertex set is encoded with dst's geometry. This is what makes
    // bit-packed filtrations with different field widths comparable (a different max_dim,
    // or a filtration pickled before the builders filled the word): their raw uids pack
    // vertex ids differently, so a direct comparison aliases cells.
    //
    // Throws std::invalid_argument for a vertex_map on cells that cannot be decoded (cubes,
    // product cells), for a vertex id with no entry in vertex_map or mapped to a negative id,
    // and for a vertex_map that sends two vertices of one cell to the same vertex. Throws
    // std::runtime_error for grid filtrations on different grids without a vertex_map: their
    // vertex ids are positions in different grids, so equal ids are not the same vertex.
    template<class UnderCell, class Real>
    std::vector<typename UnderCell::Int> map_sorted_ids(const Filtration<UnderCell, Real>& src,
            const Filtration<UnderCell, Real>& dst,
            const std::vector<typename UnderCell::Int>& vertex_map = {},
            int n_threads = 1)
    {
        using Int = typename UnderCell::Int;
        constexpr bool decodable = SupportsVertexTranslation<UnderCell>::value;
        const bool raw = vertex_map.empty() and src.geometry() == dst.geometry();

        if (not raw) {
            if (not decodable and not vertex_map.empty())
                throw std::invalid_argument("vertex_map is supported only for simplicial filtrations");
            if (vertex_map.empty() and not VertexIdsIndependentOfGeometry<UnderCell>::value)
                throw std::runtime_error("cannot match the cells of two filtrations built on different grids: "
                                         "their vertex ids are positions in different grids");
        }

        std::vector<Int> result(src.size(), Int(-1));

        // Workers must not throw; they record the first error, reported after the join
        std::atomic<int> error {detail::vertex_map_ok};
        std::atomic<Int> error_vertex {0};
        auto record = [&error, &error_vertex](int kind, Int v) {
            int expected = detail::vertex_map_ok;
            if (error.compare_exchange_strong(expected, kind))
                error_vertex.store(v);
        };

        auto map_cell = [&](size_t i) {
            const auto& cell = src.cells()[i].get_cell();
            if (raw) {
                result[i] = dst.sorted_id_by_uid_or_neg_(cell.get_uid());
                return;
            }
            if constexpr (decodable) {
                std::vector<Int> vs = cell.vertices(src.geometry());
                if (not vertex_map.empty()) {
                    Int bad_vertex = 0;
                    const int problem = detail::relabel_vertices(vs, vertex_map, bad_vertex);
                    if (problem != detail::vertex_map_ok) {
                        record(problem, bad_vertex);
                        return;
                    }
                }
                auto uid = UnderCell::try_encode(vs, dst.geometry());
                result[i] = uid ? dst.sorted_id_by_uid_or_neg_(*uid) : Int(-1);
            }
        };

        const size_t n = src.size();
        if (n_threads <= 1) {
            for(size_t i = 0; i < n and error.load(std::memory_order_relaxed) == detail::vertex_map_ok; ++i) {
                if (i % 4096 == 0 and oineus::interrupted())
                    throw oineus::interrupted_exception{};
                map_cell(i);
            }
        } else {
            tf::Executor executor(n_threads);
            tf::Taskflow taskflow;
            taskflow.for_each_index(static_cast<size_t>(0), n, static_cast<size_t>(1), [&](size_t i) {
                if (oineus::interrupted() or error.load(std::memory_order_relaxed) != detail::vertex_map_ok)
                    return;
                map_cell(i);
            });
            executor.run(taskflow).get();
            if (oineus::interrupted())
                throw oineus::interrupted_exception{};
        }

        detail::throw_vertex_map_error(error.load(), error_vertex.load(), vertex_map.size());
        return result;
    }

    // Validate a vertex_map for map_sorted_ids up front: it must be injective and send every
    // vertex to a vertex of dst. map_sorted_ids itself checks only the entries it reads and
    // injectivity within each cell.
    template<class UnderCell, class Real>
    void check_vertex_map(const std::vector<typename UnderCell::Int>& vertex_map, const Filtration<UnderCell, Real>& dst)
    {
        using Int = typename UnderCell::Int;
        if constexpr (not SupportsVertexTranslation<UnderCell>::value) {
            if (not vertex_map.empty())
                throw std::invalid_argument("vertex_map is supported only for simplicial filtrations");
        } else {
            std::vector<Int> sorted_images = vertex_map;
            std::sort(sorted_images.begin(), sorted_images.end());
            auto dup = std::adjacent_find(sorted_images.begin(), sorted_images.end());
            if (dup != sorted_images.end())
                throw std::invalid_argument("vertex_map is not injective: two vertices are sent to vertex "
                        + std::to_string(*dup));
            for(size_t v = 0; v < vertex_map.size(); ++v) {
                auto uid = UnderCell::try_encode(std::vector<Int>{vertex_map[v]}, dst.geometry());
                if (not uid or dst.sorted_id_by_uid_or_neg_(*uid) < 0)
                    throw std::invalid_argument("vertex_map sends vertex " + std::to_string(v) + " to "
                            + std::to_string(vertex_map[v]) + ", which is not a vertex of the target filtration");
            }
        }
    }

    // The same filtration with its cells in another simplicial encoding, CellTo with geometry
    // geom (e.g. bit-packed into a fat filtration, or fat into another filtration's packing):
    // every cell is decoded to its vertex ids, relabelled through vertex_map (empty means the
    // identity; with a map the result is in the target's vertex numbering), and re-encoded,
    // keeping its id, sorted_id and value, so the order, ids and values are those of src.
    // Used to pair two filtrations of different cell types; the copy is what the caller would
    // hold anyway (KICR's copy of L). Throws std::runtime_error if a cell does not fit the
    // target encoding (vertex ids too wide for its packing, not a Freudenthal simplex of its
    // grid, or more vertices than a fat uid records), std::invalid_argument for vertex_map
    // problems as in map_sorted_ids.
    template<class CellTo, class CellFrom, class Real>
    Filtration<CellTo, Real> convert_filtration(const Filtration<CellFrom, Real>& src,
            const typename CellTo::Geometry& geom, int n_threads = 1,
            const std::vector<typename CellTo::Int>& vertex_map = {})
    {
        static_assert(SupportsVertexTranslation<CellFrom>::value and SupportsVertexTranslation<CellTo>::value,
                "convert_filtration: simplicial encodings only");
        using Int = typename CellTo::Int;
        using To = Filtration<CellTo, Real>;

        typename To::CellVector cells(src.size());
        // workers record the first problem (a vertex_map problem, or a cell that does not fit)
        constexpr int does_not_fit = -1;
        std::atomic<int> failed {detail::vertex_map_ok};
        std::atomic<size_t> failed_cell {0};
        std::atomic<Int> failed_vertex {0};
        auto record = [&](int problem, size_t s, Int v) {
            int expected = detail::vertex_map_ok;
            if (failed.compare_exchange_strong(expected, problem)) {
                failed_cell.store(s);
                failed_vertex.store(v);
            }
        };
        auto convert_cell = [&](size_t s) {
            const auto& sc = src.cells()[s];
            std::vector<Int> vs = sc.get_cell().vertices(src.geometry());
            if (not vertex_map.empty()) {
                Int bad_vertex = 0;
                const int problem = detail::relabel_vertices(vs, vertex_map, bad_vertex);
                if (problem != detail::vertex_map_ok) {
                    record(problem, s, bad_vertex);
                    return;
                }
            }
            auto uid = CellTo::try_encode(vs, geom);
            if (not uid) {
                record(does_not_fit, s, 0);
                return;
            }
            CellTo cell;
            if constexpr (std::is_same_v<typename CellTo::Geometry, NoGeometry>)
                cell = CellTo(sc.get_cell().get_id(), typename CellTo::IdxVector(vs.begin(), vs.end()));
            else
                cell = CellTo(typename CellTo::Enc(*uid, static_cast<dim_type>(vs.size() - 1)), sc.get_cell().get_id());
            CellWithValue<CellTo, Real> cv(cell, sc.get_value());
            cv.set_sorted_id(sc.get_sorted_id());
            cells[s] = std::move(cv);
        };

        if (n_threads <= 1) {
            for(size_t s = 0; s < src.size() and failed.load(std::memory_order_relaxed) == detail::vertex_map_ok; ++s) {
                if (s % 4096 == 0 and oineus::interrupted())
                    throw oineus::interrupted_exception{};
                convert_cell(s);
            }
        } else {
            tf::Executor executor(n_threads);
            tf::Taskflow taskflow;
            taskflow.for_each_index(static_cast<size_t>(0), src.size(), static_cast<size_t>(1), [&](size_t s) {
                if (not oineus::interrupted() and failed.load(std::memory_order_relaxed) == detail::vertex_map_ok)
                    convert_cell(s);
            });
            executor.run(taskflow).get();
            if (oineus::interrupted())
                throw oineus::interrupted_exception{};
        }
        if (failed.load() == does_not_fit)
            throw std::runtime_error("cannot convert " + describe_cell(src, failed_cell.load())
                    + " of the filtration being converted to the other filtration's encoding: its vertex ids "
                      "(after vertex_map, if any) do not fit that encoding (its bit packing, grid, or fat uid), so it cannot be one of that "
                      "filtration's cells");
        detail::throw_vertex_map_error(failed.load(), failed_vertex.load(), vertex_map.size());

        To result;
        result.negate_ = src.negate_;
        result.cells_ = std::move(cells);
        result.is_subfiltration_ = src.is_subfiltration_;
        result.kind_ = src.kind_;
        result.geometry_ = geom;
        result.id_to_sorted_id_ = src.id_to_sorted_id_;
        result.sorted_id_to_id_ = src.sorted_id_to_id_;
        result.dim_first_ = src.dim_first_;
        result.dim_last_ = src.dim_last_;
        result.rebuild_uid_index_();
        return result;
    }

    template<class C, class R>
    Filtration<C, R> min_filtration(const Filtration<C, R>& fil_1, const Filtration<C, R>& fil_2)
    {
        if (fil_1.negate() != fil_2.negate())
            throw std::runtime_error("Cannot construct min filtration from two filtrations with opposite order");

        if (fil_1.size() != fil_2.size())
            throw std::runtime_error("Refuse to construct min filtration from two filtrations of different sizes");

        auto cells = fil_1.cells_copy();
        const auto index_in_2 = map_sorted_ids(fil_1, fil_2);

        for(size_t i = 0; i < cells.size(); ++i) {
            CellWithValue<C, R>& cell = cells[i];
            if (index_in_2[i] < 0)
                throw std::runtime_error("min_filtration: fil_1 and fil_2 must be filtrations of the same complex, but "
                        + describe_cell(fil_1, i) + " of fil_1 is not in fil_2");
            auto cell_index_2 = index_in_2[i];
            R value_2 = fil_2.get_cell_value(cell_index_2);
            if (fil_1.cmp(value_2, cell.get_value())) {
                cell.set_value(value_2);
            }
        }

        // retain ids from fil_1; preserve subfiltration status (missing facets / dimensions)
        const bool is_sub = fil_1.is_subfiltration() or fil_2.is_subfiltration();
        Filtration<C, R> result(std::move(cells), fil_1.negate(), 1, is_sub);
        result.set_geometry(fil_1.geometry());
        return result;
    }


    template<class C, class R>
    std::tuple<Filtration<C, R>, std::vector<size_t>, std::vector<size_t>> min_filtration_with_indices(const Filtration<C, R>& fil_1, const Filtration<C, R>& fil_2)
    {
        using Real = R;

        // throw (not assert): this is reachable from the public oineus.diff.min_filtration /
        // oin.min_filtration(..., with_indices=True) API, so a release build must reject
        // mismatched inputs cleanly rather than produce silent garbage. Mirrors min_filtration.
        if (fil_1.negate() != fil_2.negate())
            throw std::runtime_error("Cannot construct min filtration from two filtrations with opposite order");
        if (fil_1.size() != fil_2.size())
            throw std::runtime_error("Refuse to construct min filtration from two filtrations of different sizes");

        bool negate = fil_1.negate();

        const auto& cells = fil_1.cells();
        const auto index_in_2 = map_sorted_ids(fil_1, fil_2);

        std::vector<std::tuple<Real, dim_type, size_t, size_t>> to_sort;

        to_sort.reserve(fil_1.size());

        for(size_t idx_1 = 0; idx_1 < fil_1.size(); ++idx_1) {
            if (index_in_2[idx_1] < 0)
                throw std::runtime_error("min_filtration: fil_1 and fil_2 must be filtrations of the same complex, but "
                        + describe_cell(fil_1, idx_1) + " of fil_1 is not in fil_2");
            size_t idx_2 = static_cast<size_t>(index_in_2[idx_1]);

            Real value_1 = fil_1.get_cell_value(idx_1);
            Real value_2 = fil_2.get_cell_value(idx_2);

            Real min_value = negate ? std::min(-value_1, -value_2) : std::min(value_1, value_2);
            to_sort.emplace_back(min_value, cells[idx_1].dim(), idx_1, idx_2);
        }

        // lexicographic comparison: first by value, then by dimension
        std::sort(to_sort.begin(), to_sort.end());

        typename Filtration<C, R>::CellVector min_cells;

        min_cells.reserve(fil_1.size());

        for(const auto& [value, dim, index_1, index_2] : to_sort) {
            min_cells.emplace_back(cells[index_1]);
            min_cells.back().set_value(negate ? -value : value);
        }

        const bool is_sub = fil_1.is_subfiltration() or fil_2.is_subfiltration();
        Filtration<C, R> new_fil(std::move(min_cells), negate, 1, is_sub);
        new_fil.set_geometry(fil_1.geometry());

        // The Filtration ctor re-sorts the cells into (dim, value, id) order, which is NOT
        // the (value, dim, index) order in which min_cells (and to_sort) were built. Derive
        // the source-index permutations from new_fil's FINAL order via uid, so that perm_k[i]
        // is the sorted_id, in fil_k, of new_fil's cell at sorted_id i. Building perm_k in the
        // pre-sort loop above instead returns indices aligned with the pre-sort order, which
        // the constructor then permutes away -- the with_indices=True misalignment bug.
        std::vector<size_t> perm_1, perm_2;
        perm_1.reserve(new_fil.size());
        perm_2.reserve(new_fil.size());
        // new_fil's cells are copies of fil_1's, so their uids are in fil_1's encoding; fil_2's
        // index goes through the cross-filtration map
        for(const auto& cell : new_fil.cells()) {
            const size_t idx_1 = fil_1.get_sorted_id_by_uid(cell.get_uid());
            perm_1.push_back(idx_1);
            perm_2.push_back(static_cast<size_t>(index_in_2[idx_1]));
        }

        return { new_fil, perm_1, perm_2 };
    }


} // namespace oineus
