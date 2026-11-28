// Times the col->row transpose strategies (column scatter, row scatter,
// row-bucket radix) on the matrices of real reductions, replicating the
// production call patterns:
//   - full-matrix R, V, D transposes (make_dynamic / ensure_ri_v_, the
//     critical-set path),
//   - per-dimension U transpose (compute_u / compute_u_from_v_1),
//   - per-dimension V transpose (compute_u_from_v, the VTUT solve), and
//   - the anti-transpose of D (cohomology without a direct coboundary).
//
// The strategy choice is architecture-sensitive (the transpose literature
// reports large CPU-dependent differences), so this benchmark exists to
// re-characterize the routing on new machines. The default route of
// col_to_row_format_parallel (sparse_matrix.h) compares nnz / num_rows with a
// threshold; every timed matrix is reported with that density.
//
// Usage:
//   bench_transpose KIND ARG MODE [threads_csv] [reps] [key=value ...]
//
// KIND ARG:
//   fr    N         N^3 Freudenthal grid (fat simplices)
//   fr2   N         N^2 Freudenthal grid (slim simplices, the Python default)
//   cube2 N         N^2 cubical grid, values on vertices
//   cube3 N         N^3 cubical grid, values on vertices
//   vr    N_POINTS  full VR 2-skeleton (max_dim 2, no diameter cutoff)
//   load  FILE      dumped simplicial filtration (format below)
//
// MODE:
//   col | row | default   time that col_to_row_format_parallel route and the
//                         bucket transpose; default is the production routing,
//                         including the row-scatter preference of the
//                         cohomology dim-1 U and V^T transposes; with one
//                         thread, row runs the column scatter
//   all                   time col, row and bucket
//   survey                time nothing, only list the matrices
//
// key=value options [defaults]:
//   field=uniform|trig|trig-smooth|gauss|gauss-smooth   grid values [uniform]:
//                           i.i.d. U(0,1); a random trigonometric polynomial or
//                           a sum of 8 Gaussian bumps, plus Gaussian noise of 5%
//                           of the range unless -smooth
//   points=cube|circles     VR points [cube]: uniform in [0,1]^3, or two noisy
//                           planar circles (radii 1 and 0.5, noise 0.1)
//   generator=inorder|bk    VR builder [inorder]: get_vr_filtration_inorder (what
//                           the Python vr_filtration uses) or the Bron-Kerbosch
//                           get_vr_filtration. They order the simplices of equal
//                           diameter differently, which changes R, V and U.
//   seed=S                  [1 for grids, 2 for VR]
//   reduction=par|exact     [par] 8 threads with clearing; or serial without
//                           clearing (the exact ELZ decomposition)
//   sides=hom,coh           [hom,coh]
//   matrices=LIST           subset of antitrans,D,R,V,U,Vt [antitrans,V,U,Vt]
//   min_nnz=X               time only matrices with nnz / num_rows >= X [0];
//                           the others are still listed on stderr
//   check=1                 also compare the first repetition of every mode and
//                           thread count with the serial transpose (exit 2 on a
//                           mismatch); holds one more row-form copy in memory.
//                           Whatever check= says, a timed bucket-emulated
//                           antitranspose is compared once, at 8 threads,
//                           with the production one.
//   warm=0|1                [1] precede every timed transpose by an untimed
//                           one of the same strategy. A transpose reuses the
//                           row buffers the previous one freed, and how well
//                           depends on which strategy ran before: on
//                           freudenthal 512^2 gauss-smooth V the column scatter
//                           timed right after the bucket ran 1.3x (8 threads)
//                           and 1.7x (16) slower than right after itself.
//                           (Purging jemalloc before every transpose instead
//                           added a strategy-independent 0.17 s there.) The
//                           antitranspose timings have no warm-up runs.
//   threads=CSV reps=K      same as the positional arguments [1,2,4,8,16 and 3]
//
// load FILE format (little-endian): int64 n_dims, then per dim:
// int64 n, int64 k(=dim+1), n*k int64 vertex ids, n float64 values.
//
// The Gaussian noise of field=trig|gauss and points=circles comes from
// std::normal_distribution, whose output depends on the C++ standard library:
// libc++ and libstdc++ build different matrices from the same seed (the
// uniform and -smooth inputs agree). reduction=par is nondeterministic: its
// V and U vary from run to run.
//
// Densities (nnz/row) at the default seeds with libc++ (macOS),
// reduction=exact, homology unless noted; all of these have more than 2^20
// rows, and each ran (timed at 1, 8 and 16 threads, the listed matrices only)
// within 8 GB:
//   fr2 1024    field=trig|gauss|uniform    V 15.1|19.5|21.9 (coh V alike)
//   cube2 1200  field=trig                  V 16.5, V^T dim 1 15.6
//   fr 50       field=trig|uniform          V 18.5|24.7, V^T dims 1-2 7-13
//   cube3 72    field=uniform               V 36.4, V^T dim 1 23.9
//   fr2 512     field=trig-smooth           V 27.5, U and V^T dim 1 26-27
//   fr2 512     field=gauss-smooth          V 55.1, U dim 1 53.8
//   fr2 512     field=trig reduction=par    U dim 1 40-42 (hom), 27-45 (coh)
//   vr 185-200  (in-order)                  V 82-87 (91 with reduction=par),
//                                           U dim 2 70-78
//   vr 200-220  points=circles generator=bk V 19.8-20.7, U dim 2 21.8
//   vr 200      generator=bk                V 63.2, U dim 2 52.2
// R and D stay below 3.1. fr2 1024 with field=trig-smooth (V 52) or
// gauss-smooth (V 107) peaked at 14 and 16 GB in a survey of both sides and
// all matrices.
//
// Output: CSV on stdout, with a header line:
//   input,reduction,matrix,side,dim,rows,nnz_per_row,mode,threads,seconds
// dim = -1 for full-matrix transposes; rows is the num_rows passed to the
// transpose and nnz_per_row = (nonzeros in the column range) / rows, the
// quantity the default route compares with its threshold; seconds is the
// median over reps, with the modes interleaved within each repetition (each
// after a warm-up run, see warm=).
// stderr lists every matrix (columns, rows, nonzeros, nnz/row, occupied row
// span; for the timed ones also hot50, col_imbalance and row_imbalance, see
// row_stats) and the reduction times.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numbers>
#include <optional>
#include <random>
#include <set>
#include <string>
#include <vector>

#include <oineus/oineus.h>

using Int = long;
using Real = double;
using Simp = oineus::Simplex<Int>;
using Fil = oineus::Filtration<Simp, Real>;
using ST = oineus::SimpleSparseMatrixTraits<Int, 2>;
using MatrixData = typename ST::Matrix;

struct Options {
    std::string kind, arg, mode;
    std::vector<int> threads{1, 2, 4, 8, 16};
    int reps{3};
    std::string field{"uniform"};
    std::string points{"cube"};
    std::string generator{"inorder"};
    std::optional<std::uint64_t> seed;
    std::string reduction{"par"};
    std::vector<std::string> sides{"hom", "coh"};
    std::set<std::string> matrices{"antitrans", "V", "U", "Vt"};
    double min_nnz{0.0};
    bool check{false};
    bool warm{true};
};

static std::vector<std::string> split_csv(const std::string& s)
{
    std::vector<std::string> result;
    size_t start = 0;
    while (start <= s.size()) {
        size_t end = s.find(',', start);
        if (end == std::string::npos)
            end = s.size();
        if (end > start)
            result.push_back(s.substr(start, end - start));
        start = end + 1;
    }
    return result;
}

static std::vector<int> parse_threads(const std::string& s)
{
    std::vector<int> result;
    for (const auto& t : split_csv(s))
        result.push_back(std::atoi(t.c_str()));
    return result;
}

[[noreturn]] static void fail(const std::string& msg)
{
    std::fprintf(stderr, "%s\n", msg.c_str());
    std::exit(1);
}

static double median(std::vector<double> v)
{
    std::sort(v.begin(), v.end());
    return v[(v.size() - 1) / 2];
}

// one timed call of a transpose strategy; given `expected`, the result is
// compared with it after the clock stops and a mismatch is fatal
static double time_mode(const MatrixData& m, int threads, size_t cs, size_t ce, Int n_rows,
        const std::string& mode, bool production_prefers_row,
        const MatrixData* expected = nullptr)
{
    Timer t;
    MatrixData r;
    if (mode == "col")
        r = ST::col_to_row_format_parallel(
                m, threads, cs, ce, n_rows, /*prefer_row_scatter=*/false,
                /*allow_bucket=*/false);
    else if (mode == "row")
        r = ST::col_to_row_format_parallel(
                m, threads, cs, ce, n_rows, /*prefer_row_scatter=*/true,
                /*allow_bucket=*/false);
    else if (mode == "bucket")
        r = ST::col_to_row_format_bucket(m, threads, cs, ce, n_rows);
    else
        r = ST::col_to_row_format_parallel(m, threads, cs, ce, n_rows, production_prefers_row);
    double el = t.elapsed();
    if (expected && r != *expected) {
        std::fprintf(stderr, "FATAL: %s transpose at %d threads differs from the serial one\n",
                mode.c_str(), threads);
        std::exit(2);
    }
    return el;
}

struct Job {
    std::string matrix;     // D, R, V, U or Vt
    const MatrixData* m;
    int dim;                // -1: the full matrix
    size_t cs, ce;
    bool prefers_row;       // the row-scatter preference production passes
};

// Structure that nnz / num_rows does not capture. hot50: the smallest fraction
// of rows holding half of the nonzeros -- the set of rows the column scatter's
// random writes keep returning to. col_imbalance and row_imbalance: the
// largest per-worker nonzero count over the mean at `threads` workers, for the
// nnz-balanced column split of the count pass, the column scatter and the
// bucket (above 1 only when single columns are long), and for an equal-row
// split, which the scatters' prefix pass uses to size and allocate the output
// rows (the row scatter itself splits rows by entries).
struct RowStats {
    double hot50{0.0};
    double imbalance{1.0};
    double row_imbalance{1.0};
};

static RowStats row_stats(const MatrixData& m, size_t cs, size_t ce, size_t n_rows, size_t nnz,
                          int threads)
{
    RowStats s;
    if (nnz == 0 || cs >= ce)
        return s;
    std::vector<std::uint32_t> count(n_rows, 0);
    for (size_t c = cs; c < ce; ++c)
        for (Int r : m[c])
            ++count[static_cast<size_t>(r)];
    const std::uint32_t max_count = *std::max_element(count.begin(), count.end());
    std::vector<size_t> rows_with(size_t(max_count) + 1, 0);
    for (std::uint32_t k : count)
        ++rows_with[k];
    size_t covered = 0, hot = 0;
    for (size_t k = max_count; k > 0; --k) {
        if (2 * (covered + k * rows_with[k]) >= nnz) {
            hot += (nnz - 2 * covered + 2 * k - 1) / (2 * k);   // ceil((nnz / 2 - covered) / k)
            break;
        }
        covered += k * rows_with[k];
        hot += rows_with[k];
    }
    s.hot50 = double(hot) / double(n_rows);

    const size_t n_cols = ce - cs;
    const size_t workers = std::min(static_cast<size_t>(std::max(threads, 1)), n_cols);
    std::vector<size_t> range;
    ST::nnz_balanced_ranges(m, cs, n_cols, workers, range);
    size_t worst = 0, worst_rows = 0;
    for (size_t w = 0; w < workers; ++w) {
        size_t load = 0, row_load = 0;
        for (size_t c = cs + range[w]; c < cs + range[w + 1]; ++c)
            load += m[c].size();
        for (size_t r = (w * n_rows) / workers; r < ((w + 1) * n_rows) / workers; ++r)
            row_load += count[r];
        worst = std::max(worst, load);
        worst_rows = std::max(worst_rows, row_load);
    }
    s.imbalance = double(worst) * double(workers) / double(nnz);
    s.row_imbalance = double(worst_rows) * double(workers) / double(nnz);
    return s;
}

static void bench_jobs(const std::string& input, const Options& opt, const std::string& side,
                       const std::vector<Job>& jobs, Int n_rows)
{
    std::vector<std::string> modes;
    if (opt.mode == "all")
        modes = {"col", "row", "bucket"};
    else if (opt.mode != "survey")
        modes = {opt.mode, "bucket"};

    for (const auto& job : jobs) {
        const MatrixData& m = *job.m;
        size_t nnz = 0, lo = std::numeric_limits<size_t>::max(), hi = 0;
        for (size_t c = job.cs; c < job.ce; ++c) {
            if (m[c].empty())
                continue;
            nnz += m[c].size();
            lo = std::min(lo, static_cast<size_t>(m[c].front()));
            hi = std::max(hi, static_cast<size_t>(m[c].back()));
        }
        const double density = double(nnz) / double(n_rows);
        const bool timed = !modes.empty() && density >= opt.min_nnz;
        std::string structure;
        if (timed || opt.mode == "survey") {
            const int max_threads = *std::max_element(opt.threads.begin(), opt.threads.end());
            const RowStats s = row_stats(m, job.cs, job.ce, static_cast<size_t>(n_rows), nnz,
                    max_threads);
            char buf[128];
            std::snprintf(buf, sizeof(buf), " hot50=%.4f col_imbalance@%d=%.2f row_imbalance@%d=%.2f",
                    s.hot50, max_threads, s.imbalance, max_threads, s.row_imbalance);
            structure = buf;
        }
        std::fprintf(stderr, "# %s %s %s dim=%d cols=%zu rows=%ld nnz=%zu nnz/row=%.2f span=%zu%s%s\n",
                input.c_str(), side.c_str(), job.matrix.c_str(), job.dim, job.ce - job.cs,
                static_cast<long>(n_rows), nnz, density, nnz ? hi - lo + 1 : size_t(0),
                structure.c_str(), timed ? "" : " (not timed)");
        if (!timed)
            continue;
        // serial reference for check=1; the first repetition of every mode
        // and thread count is compared with it
        std::optional<MatrixData> expected;
        if (opt.check)
            expected = ST::col_to_row_format(m, job.cs, job.ce, n_rows);
        for (int threads : opt.threads) {
            std::vector<std::vector<double>> t(modes.size());
            for (int rep = 0; rep < opt.reps; ++rep)
                for (size_t k = 0; k < modes.size(); ++k) {
                    if (opt.warm)
                        time_mode(m, threads, job.cs, job.ce, n_rows, modes[k], job.prefers_row);
                    t[k].push_back(time_mode(m, threads, job.cs, job.ce, n_rows, modes[k],
                            job.prefers_row, rep == 0 && expected ? &*expected : nullptr));
                }
            for (size_t k = 0; k < modes.size(); ++k)
                std::printf("%s,%s,%s,%s,%d,%ld,%.3f,%s,%d,%.6f\n", input.c_str(),
                        opt.reduction.c_str(), job.matrix.c_str(), side.c_str(), job.dim,
                        static_cast<long>(n_rows), density, modes[k].c_str(), threads,
                        median(t[k]));
            std::fflush(stdout);
        }
        if (expected)
            std::fprintf(stderr, "# %s %s %s dim=%d: every mode and thread count matches the "
                    "serial transpose\n", input.c_str(), side.c_str(), job.matrix.c_str(), job.dim);
    }
}

// Anti-transpose via the bucket transpose plus a parallel per-column
// reverse-complement remap: antitranspose(a)[j] = { n-1-k : k in
// transpose(a)[n-1-j] } in ascending order. The remap is one extra
// sequential O(nnz) pass, so this is an UPPER bound on a native
// reverse-indexed bucket anti-transpose.
static MatrixData antitranspose_bucket_emulated(const MatrixData& a, size_t n, int threads)
{
    auto t = ST::col_to_row_format_bucket(a, threads, 0, a.size(), static_cast<Int>(n));
    t.resize(n);
    MatrixData result(n);
    const size_t nw = threads > 0 ? static_cast<size_t>(threads) : 1;
    std::vector<std::thread> ws;
    ws.reserve(nw);
    for (size_t w = 0; w < nw; ++w) {
        ws.emplace_back([&, w]() {
            for (size_t j = w; j < n; j += nw) {
                const auto& src = t[n - 1 - j];
                auto& dst = result[j];
                dst.resize(src.size());
                for (size_t p = 0; p < src.size(); ++p)
                    dst[p] = static_cast<Int>(n - 1 - static_cast<size_t>(src[src.size() - 1 - p]));
            }
        });
    }
    for (auto& t_ : ws) t_.join();
    return result;
}

static void bench_antitranspose(const std::string& input, const Options& opt,
                                const MatrixData& bdry, size_t n)
{
    size_t nnz = 0;
    for (const auto& col : bdry)
        nnz += col.size();
    const double density = double(nnz) / double(n);
    std::fprintf(stderr, "# %s D antitranspose cols=%zu nnz=%zu nnz/row=%.2f\n", input.c_str(), n,
            nnz, density);
    if (opt.mode == "survey" || density < opt.min_nnz)
        return;

    // one-time correctness check of the emulation against production
    {
        auto prod = oineus::antitranspose(bdry, n, 8);
        auto emu = antitranspose_bucket_emulated(bdry, n, 8);
        if (prod != emu) {
            std::fprintf(stderr, "FATAL: bucket-emulated antitranspose differs from production\n");
            std::exit(2);
        }
    }
    for (int threads : opt.threads) {
        std::vector<double> t_prod, t_emu;
        for (int rep = 0; rep < opt.reps; ++rep) {
            {
                Timer t;
                auto r = oineus::antitranspose(bdry, n, threads);
                t_prod.push_back(t.elapsed());
            }
            {
                Timer t;
                auto r = antitranspose_bucket_emulated(bdry, n, threads);
                t_emu.push_back(t.elapsed());
            }
        }
        std::printf("%s,-,D,both,-1,%zu,%.3f,antitrans,%d,%.6f\n", input.c_str(), n, density,
                threads, median(t_prod));
        std::printf("%s,-,D,both,-1,%zu,%.3f,antitrans_bucket,%d,%.6f\n", input.c_str(), n,
                density, threads, median(t_emu));
        std::fflush(stdout);
    }
}

// Everything after the filtration is built: reductions and timed transposes
template<class FilT>
static void run(const FilT& fil, const std::string& input, const Options& opt)
{
    std::fprintf(stderr, "# %s: %ld cells, max_dim %d, mode %s, reduction %s\n", input.c_str(),
            static_cast<long>(fil.size()), int(fil.max_dim()), opt.mode.c_str(),
            opt.reduction.c_str());

    if (opt.matrices.count("antitrans")) {
        auto bdry = fil.boundary_matrix(8);
        bench_antitranspose(input, opt, bdry, bdry.size());
    }

    const bool want_u = opt.matrices.count("U") > 0;
    for (const auto& side : opt.sides) {
        const bool dualize = side == "coh";
        Timer timer;
        oineus::VRUDecomposition<Int> dcmp(fil, dualize);
        oineus::ReductionParams params;
        params.compute_v = true;
        if (opt.reduction == "exact") {
            params.use_clearing = false;
            params.n_threads = 1;
        } else {
            params.use_clearing = true;
            params.n_threads = 8;
        }
        dcmp.reduce(params);
        std::fprintf(stderr, "# %s %s: built and reduced in %.2f s\n", input.c_str(), side.c_str(),
                timer.elapsed_reset());

        const size_t n = dcmp.get_V().size();
        const Int n_rows = static_cast<Int>(n);

        // Column range of each dimension in matrix space; cohomology stores
        // filtration index f in column n - 1 - f, so the blocks are reversed
        std::vector<std::pair<size_t, size_t>> dim_range;
        for (oineus::dim_type d = 0; d <= fil.max_dim(); ++d) {
            const size_t first = static_cast<size_t>(fil.dim_first(d));
            const size_t last = static_cast<size_t>(fil.dim_last(d));
            if (dualize)
                dim_range.emplace_back(n - 1 - last, n - first);
            else
                dim_range.emplace_back(first, last + 1);
        }

        // U per dimension through the production solve (the in-reduce
        // compute_u path is serial-only). Each call replaces u_data_t with
        // the rows of its own dimension (U is block-diagonal), so the rows
        // are collected per call; the column form is recovered by
        // transposing the collected row form once.
        MatrixData u_cols;
        if (want_u) {
            MatrixData u_rows(n);
            for (oineus::dim_type d = 0; d <= fil.max_dim(); ++d) {
                dcmp.compute_u_from_v_1(d, 8, false);
                for (size_t r = dim_range[d].first; r < dim_range[d].second; ++r)
                    u_rows[r] = std::move(dcmp.u_data_t[r]);
            }
            u_cols = ST::col_to_row_format_bucket(u_rows, 8, 0, n, n_rows);
            u_cols.resize(n);
            std::fprintf(stderr, "# %s %s: U computed in %.2f s\n", input.c_str(), side.c_str(),
                    timer.elapsed_reset());
        }

        std::vector<Job> jobs;
        // full-matrix transposes of make_dynamic, in its order
        if (opt.matrices.count("R"))
            jobs.push_back({"R", &dcmp.get_R(), -1, 0, n, false});
        if (opt.matrices.count("V"))
            jobs.push_back({"V", &dcmp.get_V(), -1, 0, n, false});
        if (opt.matrices.count("D"))
            jobs.push_back({"D", &dcmp.get_D(), -1, 0, n, false});
        // per-dimension transposes, num_rows = all cells as in production
        for (const char* name : {"U", "Vt"}) {
            if (!opt.matrices.count(name))
                continue;
            const MatrixData* m = std::strcmp(name, "U") == 0 ? &u_cols : &dcmp.get_V();
            for (oineus::dim_type d = 0; d <= fil.max_dim(); ++d)
                jobs.push_back({name, m, int(d), dim_range[d].first, dim_range[d].second,
                                dualize && d == 1});
        }
        bench_jobs(input, opt, side, jobs, n_rows);
    }
}

static Fil load_filtration(const char* path)
{
    std::FILE* f = std::fopen(path, "rb");
    if (!f) { std::fprintf(stderr, "cannot open %s\n", path); std::exit(1); }
    auto rd = [&](void* p, size_t n) {
        if (std::fread(p, 1, n, f) != n) { std::fprintf(stderr, "short read\n"); std::exit(1); }
    };
    std::int64_t n_dims;
    rd(&n_dims, 8);
    typename Fil::CellVector cells;
    for (std::int64_t d = 0; d < n_dims; ++d) {
        std::int64_t n, k;
        rd(&n, 8);
        rd(&k, 8);
        std::vector<std::int64_t> verts(static_cast<size_t>(n) * k);
        std::vector<double> vals(static_cast<size_t>(n));
        rd(verts.data(), verts.size() * 8);
        rd(vals.data(), vals.size() * 8);
        cells.reserve(cells.size() + n);
        for (std::int64_t i = 0; i < n; ++i) {
            typename Simp::IdxVector vs(verts.begin() + i * k, verts.begin() + (i + 1) * k);
            std::sort(vs.begin(), vs.end());
            cells.emplace_back(Simp(oineus::presorted_t{}, std::move(vs)), vals[i]);
        }
    }
    std::fclose(f);
    return Fil(std::move(cells), false, 8);
}

static std::vector<Real> linspace(Real a, Real b, size_t n)
{
    std::vector<Real> result(n);
    for (size_t i = 0; i < n; ++i)
        result[i] = n > 1 ? a + (b - a) * Real(i) / Real(n - 1) : a;
    return result;
}

// Grid values in C order (the last axis varies fastest), D = 2 or 3. The
// smooth fields follow the campaign generators (random trigonometric
// polynomial of complexity 3; 8 Gaussian bumps), drawn from std::mt19937_64.
static std::vector<Real> make_field(const std::string& field, size_t side, size_t D,
                                    std::uint64_t seed)
{
    const size_t total = D == 2 ? side * side : side * side * side;
    std::vector<Real> out(total, 0.0);
    std::mt19937_64 gen(seed);
    std::uniform_real_distribution<Real> u01(0.0, 1.0);
    if (field == "uniform") {
        for (auto& x : out) x = u01(gen);
        return out;
    }
    auto uni = [&](Real a, Real b) { return a + (b - a) * u01(gen); };
    const bool smooth = field.ends_with("-smooth");
    const std::string base = smooth ? field.substr(0, field.size() - 7) : field;
    const Real two_pi = 2 * std::numbers::pi_v<Real>;

    // out += amp * f0(x_i) * f1(y_j) [* f2(z_k)] for per-axis factor tables
    auto add_separable = [&](Real amp, const std::vector<std::vector<Real>>& f) {
        for (size_t i = 0; i < side; ++i)
            for (size_t j = 0; j < side; ++j) {
                const Real fij = amp * f[0][i] * f[1][j];
                if (D == 2) {
                    out[i * side + j] += fij;
                } else {
                    Real* row = &out[(i * side + j) * side];
                    for (size_t k = 0; k < side; ++k)
                        row[k] += fij * f[2][k];
                }
            }
    };

    if (base == "trig") {
        const int complexity = 3;
        std::vector<std::vector<Real>> axes;
        for (size_t a = 0; a < D; ++a)
            axes.push_back(linspace(0.0, uni(two_pi, 2 * two_pi), side));
        std::vector<int> k(D, 1);
        // loop over all (k_0, ..., k_{D-1}) in [1, complexity]^D
        while (true) {
            const Real amp = uni(-1, 1);
            std::vector<std::vector<Real>> f(D, std::vector<Real>(side));
            for (size_t a = 0; a < D; ++a) {
                const Real phase = uni(0, two_pi);
                for (size_t i = 0; i < side; ++i) {
                    const Real arg = k[a] * axes[a][i] + phase;
                    f[a][i] = a == 1 ? std::cos(arg) : std::sin(arg);
                }
            }
            add_separable(amp, f);
            size_t a = D;
            while (a > 0 && k[a - 1] == complexity)
                k[--a] = 1;
            if (a == 0)
                break;
            ++k[a - 1];
        }
    } else if (base == "gauss") {
        const int complexity = 8;
        std::vector<Real> lo(D), hi(D);
        for (size_t a = 0; a < D; ++a) lo[a] = uni(-2, 0);
        for (size_t a = 0; a < D; ++a) hi[a] = uni(1, 3);
        std::vector<std::vector<Real>> axes;
        Real span = std::numeric_limits<Real>::max();
        for (size_t a = 0; a < D; ++a) {
            axes.push_back(linspace(lo[a], hi[a], side));
            span = std::min(span, hi[a] - lo[a]);
        }
        for (int b = 0; b < complexity; ++b) {
            std::vector<Real> c(D);
            for (size_t a = 0; a < D; ++a) c[a] = uni(lo[a], hi[a]);
            const Real s = uni(0.05, 0.2) * span;
            const Real amp = uni(0.5, 2.0);
            std::vector<std::vector<Real>> f(D, std::vector<Real>(side));
            for (size_t a = 0; a < D; ++a)
                for (size_t i = 0; i < side; ++i) {
                    const Real dx = axes[a][i] - c[a];
                    f[a][i] = std::exp(-dx * dx / (2 * s * s));
                }
            add_separable(amp, f);
        }
    } else {
        fail("unknown field " + field);
    }
    if (!smooth) {
        const auto [mn, mx] = std::minmax_element(out.begin(), out.end());
        const Real scale = (*mx - *mn) > 0 ? *mx - *mn : 1.0;
        std::normal_distribution<Real> normal(0.0, 1.0);
        for (auto& x : out) x += 0.05 * scale * normal(gen);
    }
    return out;
}

template<size_t D>
static void run_grid(const Options& opt, const std::string& input, bool cubical, bool slim)
{
    const Int side = std::atol(opt.arg.c_str());
    const auto data = make_field(opt.field, static_cast<size_t>(side), D, opt.seed.value_or(1));
    using Grid = oineus::Grid<Int, Real, D>;
    typename Grid::GridPoint dims;
    for (size_t a = 0; a < D; ++a) dims[a] = side;
    Grid grid(dims, false, data.data(), Grid::DataLocation::VERTEX);
    if (cubical)
        run(grid.cube_filtration(D, false, 8), input, opt);
    else if (slim)
        run(grid.freudenthal_filtration_slim(D, false, 8), input, opt);
    else
        run(grid.freudenthal_filtration(D, false, 8), input, opt);
}

int main(int argc, char** argv)
{
    if (argc < 4)
        fail(std::string("usage: ") + argv[0]
                + " (fr N | fr2 N | cube2 N | cube3 N | vr N | load FILE) MODE [threads_csv] [reps]"
                  " [key=value ...]; see the comment at the top of bench_transpose.cpp");
    Options opt;
    opt.kind = argv[1];
    opt.arg = argv[2];
    opt.mode = argv[3];
    if (opt.mode != "col" && opt.mode != "row" && opt.mode != "default" && opt.mode != "all"
            && opt.mode != "survey")
        fail("MODE must be col, row, default, all or survey");
    int n_positional = 0;
    for (int i = 4; i < argc; ++i) {
        const std::string a = argv[i];
        const size_t eq = a.find('=');
        if (eq == std::string::npos) {
            if (n_positional == 0)
                opt.threads = parse_threads(a);
            else if (n_positional == 1)
                opt.reps = std::atoi(a.c_str());
            else
                fail("unexpected argument " + a);
            ++n_positional;
            continue;
        }
        const std::string key = a.substr(0, eq), value = a.substr(eq + 1);
        if (key == "threads") opt.threads = parse_threads(value);
        else if (key == "reps") opt.reps = std::atoi(value.c_str());
        else if (key == "field") opt.field = value;
        else if (key == "points") opt.points = value;
        else if (key == "generator") opt.generator = value;
        else if (key == "seed") opt.seed = std::strtoull(value.c_str(), nullptr, 10);
        else if (key == "reduction") opt.reduction = value;
        else if (key == "sides") opt.sides = split_csv(value);
        else if (key == "matrices") {
            const auto list = split_csv(value);
            opt.matrices = std::set<std::string>(list.begin(), list.end());
        }
        else if (key == "min_nnz") opt.min_nnz = std::atof(value.c_str());
        else if (key == "check") opt.check = value == "1";
        else if (key == "warm") opt.warm = value == "1";
        else fail("unknown option " + key);
    }
    if (opt.threads.empty() || opt.reps < 1)
        fail("need at least one thread count and reps >= 1");
    if (opt.reduction != "par" && opt.reduction != "exact")
        fail("reduction must be par or exact");
    for (const auto& s : opt.sides)
        if (s != "hom" && s != "coh")
            fail("sides must be hom and/or coh");
    for (const auto& m : opt.matrices)
        if (m != "antitrans" && m != "D" && m != "R" && m != "V" && m != "U" && m != "Vt")
            fail("unknown matrix " + m);

    std::printf("input,reduction,matrix,side,dim,rows,nnz_per_row,mode,threads,seconds\n");
    std::fflush(stdout);

    if (opt.kind == "fr" || opt.kind == "fr2" || opt.kind == "cube2" || opt.kind == "cube3") {
        const bool cubical = opt.kind.starts_with("cube");
        const bool three_d = opt.kind == "fr" || opt.kind == "cube3";
        const std::string input = (cubical ? "cube_" : "freudenthal_") + opt.arg
                + (three_d ? "^3_" : "^2_") + opt.field;
        if (three_d)
            run_grid<3>(opt, input, cubical, /*slim=*/false);
        else
            run_grid<2>(opt, input, cubical, /*slim=*/true);
    } else if (opt.kind == "vr") {
        const size_t n = std::atol(opt.arg.c_str());
        if (opt.generator != "inorder" && opt.generator != "bk")
            fail("generator must be inorder or bk");
        const std::string input = "vr_" + opt.arg + "pts_" + opt.points
                + (opt.generator == "bk" ? "_bk" : "");
        std::mt19937_64 gen(opt.seed.value_or(2));
        std::uniform_real_distribution<Real> u01(0.0, 1.0);
        const Real inf = std::numeric_limits<Real>::max();
        auto build = [&](const auto& points) {
            return opt.generator == "bk" ? oineus::get_vr_filtration<Int>(points, 2, inf, 8)
                                         : oineus::get_vr_filtration_inorder<Int>(points, 2, inf, 8);
        };
        if (opt.points == "cube") {
            std::vector<oineus::Point<Real, 3>> points(n);
            for (auto& p : points)
                for (auto& x : p) x = u01(gen);
            run(build(points), input, opt);
        } else if (opt.points == "circles") {
            std::vector<oineus::Point<Real, 2>> points(n);
            std::normal_distribution<Real> normal(0.0, 1.0);
            const size_t n_big = n - n / 3;
            for (size_t i = 0; i < n; ++i) {
                const Real t = 2 * std::numbers::pi_v<Real> * u01(gen);
                const bool big = i < n_big;
                const Real r = big ? 1.0 : 0.5;
                points[i] = {r * std::cos(t) + (big ? 0.0 : 2.2) + 0.1 * normal(gen),
                             r * std::sin(t) + 0.1 * normal(gen)};
            }
            run(build(points), input, opt);
        } else {
            fail("points must be cube or circles");
        }
    } else if (opt.kind == "load") {
        run(load_filtration(opt.arg.c_str()), "loaded", opt);
    } else {
        fail("unknown input kind " + opt.kind);
    }
    return 0;
}
