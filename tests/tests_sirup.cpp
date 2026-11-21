#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <iterator>
#include <numeric>
#include <random>
#include <set>
#include <vector>

#include <oineus/oineus.h>

// Tests for VRUDecomposition::remove_simplices (SiRUP, Giunti-Lazovskis):
// update R = D V after removing a coface-closed set of cells, checked against a
// from-scratch reduction of the restricted boundary matrix.

using Int = int;
using Decomp = oineus::VRUDecomposition<Int>;
using MatrixData = Decomp::MatrixData;
using Col = MatrixData::value_type;

// index-level pairing { (low(R[c]), c) : R[c] != 0 } -- the invariant SiRUP must
// preserve relative to a from-scratch reduction (R itself is not unique).
static std::set<std::pair<Int, Int>> pairing(const MatrixData& R)
{
    std::set<std::pair<Int, Int>> s;
    for(size_t c = 0; c < R.size(); ++c)
        if (not R[c].empty())
            s.emplace(R[c].back(), static_cast<Int>(c));
    return s;
}

// coface up-closure of `seeds` under the facet relation encoded in D.
static std::vector<size_t> coface_closure(const MatrixData& D, const std::vector<size_t>& seeds)
{
    const size_t n = D.size();
    std::vector<std::vector<size_t>> cofacets(n);
    for(size_t c = 0; c < n; ++c)
        for(Int f : D[c])
            cofacets[static_cast<size_t>(f)].push_back(c);
    std::vector<char> in(n, 0);
    std::vector<size_t> stack;
    for(size_t s : seeds)
        if (not in[s]) { in[s] = 1; stack.push_back(s); }
    while(not stack.empty()) {
        size_t c = stack.back(); stack.pop_back();
        for(size_t u : cofacets[c])
            if (not in[u]) { in[u] = 1; stack.push_back(u); }
    }
    std::vector<size_t> out;
    for(size_t c = 0; c < n; ++c)
        if (in[c]) out.push_back(c);
    return out;
}

// boundary of the survivors, with rows/columns renumbered to the compacted order
static MatrixData compact_boundary(const MatrixData& D, const std::vector<size_t>& removed)
{
    const size_t n = D.size();
    std::set<size_t> dead(removed.begin(), removed.end());
    std::vector<size_t> remap(n, n);
    size_t p = 0;
    for(size_t c = 0; c < n; ++c)
        if (not dead.count(c))
            remap[c] = p++;
    MatrixData out(p);
    for(size_t c = 0; c < n; ++c) {
        if (dead.count(c)) continue;
        Col col;
        for(Int r : D[c])
            col.push_back(static_cast<Int>(remap[static_cast<size_t>(r)]));
        std::sort(col.begin(), col.end());
        out[remap[c]] = std::move(col);
    }
    return out;
}

static MatrixData reduce_pairing_only(const MatrixData& D)
{
    Decomp dc(D);
    oineus::ReductionParams p;
    p.compute_v = true;
    p.use_clearing = false;
    p.n_threads = 1;
    dc.reduce(p);
    return dc.r_data;
}

static Decomp reduced(const MatrixData& D, bool clearing,
                      oineus::ColumnRepr repr = oineus::ColumnRepr::BitTree)
{
    Decomp dc(D);
    oineus::ReductionParams p;
    p.compute_v = true;
    p.use_clearing = clearing;
    p.n_threads = 1;
    p.advanced.col_repr = repr;
    dc.reduce(p);
    return dc;
}

static bool is_matrix_reduced(const MatrixData& R)
{
    std::set<Int> lows;
    for (const auto& col: R)
        if (not col.empty())
            if (not lows.insert(col.back()).second) return false;
    return true;
}

// Triangle: vertices 0,1,2; edges 3={0,1},4={0,2},5={1,2}; triangle 6={3,4,5}.
static MatrixData triangle_boundary()
{
    MatrixData d(7);
    d[3] = {0, 1};
    d[4] = {0, 2};
    d[5] = {1, 2};
    d[6] = {3, 4, 5};
    return d;
}

using Fil = oineus::Filtration<oineus::Simplex<Int>, double>;

static Fil grid_filtration(size_t side, unsigned seed)
{
    using Grid = oineus::Grid<Int, double, 2>;
    using GridPoint = typename Grid::GridPoint;
    std::mt19937 gen(seed);
    std::uniform_real_distribution<double> dist(0.0, 1.0);
    std::vector<double> data(side * side);
    for (auto& x: data) x = dist(gen);
    GridPoint dims{static_cast<Int>(side), static_cast<Int>(side)};
    Grid grid(dims, false, data.data(), Grid::DataLocation::VERTEX);
    return grid.freudenthal_filtration(2, false, 1);
}

static Decomp reduced_fil(const Fil& fil, bool clearing,
                          oineus::ColumnRepr repr = oineus::ColumnRepr::BitTree)
{
    Decomp dc(fil, false); // per-dimension blocks, like real usage
    oineus::ReductionParams p;
    p.compute_v = true;
    p.use_clearing = clearing;
    p.n_threads = 1;
    p.advanced.col_repr = repr;
    dc.reduce(p);
    return dc;
}

// the core check: SiRUP pairing == from-scratch pairing of the survivor
// filtration; reduced; and R = D V for the clearing-off case. Built from a
// filtration so the decomposition carries real per-dimension blocks.
static void check_removal_fil(Fil fil, const std::vector<size_t>& seeds,
                              bool clearing)
{
    auto D = fil.boundary_matrix(1);
    auto L = coface_closure(D, seeds);
    auto expected = pairing(reduce_pairing_only(compact_boundary(D, L)));

    Decomp dc = reduced_fil(fil, clearing);
    oineus::DecompositionManipStats stats;
    dc.remove_simplices(L, stats, 1);

    REQUIRE(dc.r_data.size() == D.size() - L.size());
    REQUIRE(is_matrix_reduced(dc.r_data));
    REQUIRE(pairing(dc.r_data) == expected);
    if (not clearing)
        REQUIRE(dc.is_reduced_consistent()); // R = D V, V need not be upper-tri
}

// boundary-matrix path (single dimension block) -- kept for the triangle case.
static void check_removal(const MatrixData& D, const std::vector<size_t>& seeds,
                          bool clearing)
{
    auto L = coface_closure(D, seeds);
    auto expected = pairing(reduce_pairing_only(compact_boundary(D, L)));

    Decomp dc = reduced(D, clearing);
    oineus::DecompositionManipStats stats;
    dc.remove_simplices(L, stats, 1);

    REQUIRE(dc.r_data.size() == D.size() - L.size());
    REQUIRE(is_matrix_reduced(dc.r_data));
    REQUIRE(pairing(dc.r_data) == expected);
    if (not clearing) REQUIRE(dc.is_reduced_consistent());
}

TEST_CASE("remove_simplices: triangle, every single-cell star")
{
    auto D = triangle_boundary();
    for(size_t c = 0; c < D.size(); ++c)
        for(bool clearing : {false, true})
            check_removal(D, {c}, clearing);
}

TEST_CASE("remove_simplices: grid filtration, random coface-closed removals")
{
    for(unsigned seed = 1; seed <= 12; ++seed) {
        auto fil = grid_filtration(5, seed);
        std::mt19937 gen(100 + seed);
        std::uniform_int_distribution<size_t> pick(0, fil.size() - 1);
        for(int trial = 0; trial < 6; ++trial) {
            std::vector<size_t> seeds{pick(gen), pick(gen), pick(gen)};
            for(bool clearing : {false, true})
                check_removal_fil(fil, seeds, clearing);
        }
    }
}

TEST_CASE("remove_simplices: in-place compaction matches rebuild")
{
    auto fil = grid_filtration(6, 94);
    auto D = fil.boundary_matrix(1);
    std::vector<size_t> seeds{0, D.size() / 3, D.size() / 2};
    auto L = coface_closure(D, seeds);

    for(bool clearing : {false, true}) {
        Decomp base = reduced_fil(fil, clearing);
        Decomp rebuild = base;
        Decomp in_place = base;
        oineus::DecompositionManipStats rebuild_stats, in_place_stats;
        oineus::ReductionParams params;

        params.sirup.in_place_compaction = false;
        rebuild.remove_simplices(L, rebuild_stats, 1, params);
        params.sirup.in_place_compaction = true;
        in_place.remove_simplices(L, in_place_stats, 1, params);

        REQUIRE(in_place == rebuild);
        REQUIRE(in_place_stats.sirup.n_removed
                == static_cast<long long>(L.size()));
        REQUIRE(rebuild_stats.sirup.n_removed
                == static_cast<long long>(L.size()));
        const auto n_survivors =
                static_cast<long long>(D.size() - L.size());
        REQUIRE(rebuild_stats.sirup.n_compaction_survivor_columns
                == n_survivors);
        REQUIRE(in_place_stats.sirup.n_compaction_survivor_columns
                == n_survivors);
        REQUIRE(in_place_stats.sirup.n_compaction_entries_r
                == rebuild_stats.sirup.n_compaction_entries_r);
        REQUIRE(in_place_stats.sirup.n_compaction_entries_v
                == rebuild_stats.sirup.n_compaction_entries_v);
        REQUIRE(in_place_stats.sirup.n_compaction_entries_d
                == rebuild_stats.sirup.n_compaction_entries_d);
        REQUIRE(rebuild_stats.sirup.n_compaction_column_moves == 0);
        REQUIRE(rebuild_stats.sirup.n_compaction_column_copies
                == 3 * n_survivors);
        REQUIRE(in_place_stats.sirup.n_compaction_column_moves
                == 3 * n_survivors);
        REQUIRE(in_place_stats.sirup.n_compaction_column_copies == 0);
        if (not clearing)
            REQUIRE(in_place.is_reduced_consistent());
    }
}

TEST_CASE("remove_simplices: repeated successive removals stay correct")
{
    // Keep a parallel boundary matrix D_cur compacted in lockstep with the
    // decomposition; each round picks a seed in the *current* matrix order, so
    // the two stay aligned and the from-scratch oracle is always D_cur reduced.
    Fil fil = grid_filtration(5, 42);
    MatrixData D_cur = fil.boundary_matrix(1);
    Decomp dc = reduced_fil(fil, false);
    std::mt19937 gen(7);
    oineus::DecompositionManipStats stats;
    stats.collect_nnz = false;
    long long expected_survivor_columns = 0;
    long long expected_column_moves = 0;

    for(int round = 0; round < 4 and D_cur.size() > 2; ++round) {
        std::uniform_int_distribution<size_t> pick(0, D_cur.size() - 1);
        std::vector<size_t> seeds{pick(gen)};
        auto L = coface_closure(D_cur, seeds);
        auto n_survivors =
                static_cast<long long>(D_cur.size() - L.size());
        expected_survivor_columns += n_survivors;
        std::vector<char> removed(D_cur.size(), 0);
        for(size_t c : L)
            removed[c] = 1;
        bool after_first_removal = false;
        long long n_shifted = 0;
        for(size_t c = 0; c < D_cur.size(); ++c) {
            if (removed[c])
                after_first_removal = true;
            else if (after_first_removal)
                ++n_shifted;
        }
        expected_column_moves += 3 * n_shifted;

        dc.remove_simplices(L, stats, 1);
        D_cur = compact_boundary(D_cur, L);

        REQUIRE(dc.r_data.size() == D_cur.size());
        REQUIRE(stats.sirup.n_compaction_survivor_columns
                == expected_survivor_columns);
        REQUIRE(stats.sirup.n_compaction_column_moves
                == expected_column_moves);
        REQUIRE(stats.sirup.n_compaction_column_copies == 0);
        REQUIRE(is_matrix_reduced(dc.r_data));
        REQUIRE(pairing(dc.r_data) == pairing(reduce_pairing_only(D_cur)));
        REQUIRE(dc.is_reduced_consistent());
    }
}

TEST_CASE("remove_simplices: batched non-triangular V removal")
{
    // Two triangles sharing edge {0,3}. Starting from a standard reduction,
    // V[5] += V[7] is an invertible basis change with R[7] = 0, so R = D V
    // stays reduced while V becomes non-upper-triangular. Removing star(0)
    // exercises a pending lower-index removed column as a donor in a later
    // SiRUP step.
    MatrixData D(11);
    D[4] = {0, 1};
    D[5] = {0, 2};
    D[6] = {0, 3};
    D[7] = {1, 3};
    D[8] = {2, 3};
    D[9] = {4, 6, 7};
    D[10] = {5, 6, 8};
    const std::vector<size_t> L{0, 4, 5, 6, 9, 10};
    const auto expected = pairing(reduce_pairing_only(compact_boundary(D, L)));

    for (oineus::ColumnRepr repr:
         {oineus::ColumnRepr::Set, oineus::ColumnRepr::Heap,
          oineus::ColumnRepr::Full, oineus::ColumnRepr::BitTree}) {
        CAPTURE(oineus::to_string(repr));
        Decomp dc = reduced(D, false, repr);
        REQUIRE(dc.r_data[7].empty());
        Col changed_v;
        std::set_symmetric_difference(dc.v_data[5].begin(), dc.v_data[5].end(),
                                      dc.v_data[7].begin(), dc.v_data[7].end(),
                                      std::back_inserter(changed_v));
        dc.v_data[5] = std::move(changed_v);
        REQUIRE(dc.v_data[5].back() > 5);
        REQUIRE(dc.is_reduced_consistent());

        oineus::DecompositionManipStats stats;
        dc.remove_simplices(L, stats, 1);

        REQUIRE(is_matrix_reduced(dc.r_data));
        REQUIRE(pairing(dc.r_data) == expected);
        REQUIRE(dc.is_reduced_consistent());
        REQUIRE(stats.sirup.n_queries > 0);
        REQUIRE(stats.sirup.n_columns_scanned > 0);
    }
}

TEST_CASE("remove_simplices: rejects a non-coface-closed set")
{
    auto D = triangle_boundary();
    Decomp dc = reduced(D, false);
    // {edge 3} alone is not coface-closed: the triangle 6 has it as a face.
    oineus::DecompositionManipStats stats;
    REQUIRE_THROWS(
            dc.remove_simplices(std::vector<size_t>{3}, stats, 1));
}


TEST_CASE("Corrected cohomological deletion follows a full pivot cascade")
{
    // Coboundary-order path bc,ab,az,a,b,c,z. Deleting az moves
    // the repair target from a to b and then to c, not just to the left.
    MatrixData d{{}, {}, {}, {1, 2}, {0, 1}, {0}, {2}};
    Decomp dc(d, d.size(), true);
    oineus::ReductionParams p;
    p.n_threads = 1;
    p.use_clearing = false;
    p.compute_v = true;
    dc.reduce(p);

    auto r_only = Decomp::from_reduced_coboundary(dc.r_data, {4, 3});
    auto s = dc.remove_simplices_cohomology({2});
    auto t = r_only.remove_simplices_cohomology({2}, true, true);
    MatrixData expected{{}, {}, {1}, {0}, {}, {}};
    REQUIRE(dc.r_data == expected);
    REQUIRE(r_only.r_data == dc.r_data);
    REQUIRE(r_only._pivots == dc._pivots);
    REQUIRE(r_only.v_data.empty());
    REQUIRE(r_only.d_data.empty());
    REQUIRE(s.max_repair_chain == 2);
    REQUIRE(s.n_column_additions_r == 2);
    REQUIRE(s.n_column_additions_v == 2);
    REQUIRE(t.n_column_additions_r == 2);
    REQUIRE(t.n_column_additions_v == 0);
    REQUIRE(dc.is_reduced_consistent());
}
