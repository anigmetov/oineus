#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cstdlib>
#include <exception>
#include <functional>
#include <iostream>
#include <mutex>
#include <numeric>
#include <pthread.h>
#include <set>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <unordered_set>
#include <utility>
#include <vector>

#include "taskflow/taskflow.hpp"
#include "taskflow/algorithm/for_each.hpp"

#include "interrupt.h"

#ifndef OINEUS_DISABLE_ICECREAM
#include <icecream/icecream.hpp>
#else
#ifndef IC
#define IC(...)
#endif
#ifndef IC0
#define IC0()
#endif
#endif

#include "common_defs.h"
#include "reduction_timings.h"
#include "diagram.h"
#include "mem_reclamation.h"
#include "sparse_matrix.h"
#include "column_repr.h"
#include "apparent.h"
#include "filtration_kind.h"
#include "timer.h"
#include "dcmp_stats.h"

#ifdef OINEUS_COLUMN_TRACE
#include "column_trace.h"
#endif

namespace oineus {

    template<typename Cell, typename Real>
    class Filtration;

    using Idx = int;
    using AtomicIdxVector = std::vector<std::atomic<Idx>>;

    template<class MatrixTraits, class MemoryReclaimC>
    void update_column(bool& needs_update,
            MemoryReclaimC* mm,
            typename MatrixTraits::CachedColumn& cached_reduced_col,
            typename MatrixTraits::PColumn orig_col,
            typename MatrixTraits::AMatrix& rv,
            Idx current_column_idx)
    {
        if (needs_update) {
            // orig_col and new_col can be nullptr for zero columns, other functions can handle that
            typename MatrixTraits::PColumn new_col = MatrixTraits::load_from_cache(cached_reduced_col);

            assert(MatrixTraits::check_col_duplicates(new_col).empty());

            rv[current_column_idx].store(new_col, std::memory_order_seq_cst);

            mm->retire(orig_col);

#ifdef OINEUS_COLUMN_TRACE
            if (g_column_trace) {
                if (new_col == nullptr)
                    g_column_trace->record_free(static_cast<size_t>(current_column_idx), CT_ZEROED);
                else
                    g_column_trace->record_touch(static_cast<size_t>(current_column_idx));
            }
#endif
        }
        needs_update = false;
    }

    template<class Int, class PLogger>
    void get_next_chunk(const bool clearing, std::atomic<int>& next_free_chunk, const int chunk_size, const int n_cols,
                        int&my_chunk, int& chunk_begin, int& chunk_end, bool& done, PLogger& logger,
                        // these are only used if clearing is true
                        std::vector<std::atomic<int>>& next_free_chunks, const std::vector<Int>& dim_first, const std::vector<Int>& dim_last, Int& current_dim)
    {
        static_assert(std::is_signed_v<Int>, "Int must be signed: current_dim can go below 0 to signal done");
        done = false;
        if (clearing) {
            while(true) {
                if (current_dim < 0) {
                    done = true;
                    return;
                }
                my_chunk = next_free_chunks[current_dim].fetch_add(1, std::memory_order_seq_cst);
                chunk_begin = dim_first.at(current_dim) + my_chunk * chunk_size;
                if (chunk_begin > dim_last.at(current_dim)) {
                    current_dim--;
                    continue;
                }
                chunk_end = std::min(dim_last.at(current_dim) + 1, dim_first.at(current_dim) + (my_chunk + 1) * chunk_size);
                logger->debug("exiting get_next_chunk, clearing = {}, done = {}, my_chunk = {}, chunk_begin = {}, chunk_end = {}, current_dim ={}", clearing, done, my_chunk, chunk_begin, chunk_end, current_dim);
                break;
            }
        } else {
            my_chunk = next_free_chunk.fetch_add(1, std::memory_order_seq_cst);
            chunk_begin = my_chunk * chunk_size;
            chunk_end = std::min(n_cols, (my_chunk + 1) * chunk_size);
            done = (chunk_begin >= n_cols || chunk_end <= 0);
            logger->debug("exiting get_next_chunk, clearing = {}, done = {}, my_chunk = {}, chunk_begin = {}, chunk_end = {}", clearing, done, my_chunk, chunk_begin, chunk_end);
        }
    }

    template<class MatrixTraits, class Int, class MemoryReclaimC>
    void parallel_reduction(typename MatrixTraits::AMatrix& rv, AtomicIdxVector& pivots, std::atomic<int>& next_free_chunk,
            const ReductionParams params, int thread_idx, MemoryReclaimC* mm, ThreadStats& stats,
            std::vector<std::atomic<int>>& next_free_chunks, std::vector<Int>& dim_first, std::vector<Int>& dim_last,
            const ApparentResolver<Int>* resolver = nullptr)
    {
        // set logger
        bool log_each_thread_to_file = true;
        std::shared_ptr<spd::logger> logger;
        std::string logger_name = "oineus_log_thread_" + std::to_string(thread_idx);
        logger = spd::get(logger_name);
        if (!logger) {
            if (log_each_thread_to_file)
                logger = spd::basic_logger_mt(logger_name.c_str(), logger_name.c_str());
            else
                logger = spd::stderr_color_mt(logger_name.c_str());
        }
        auto log_level = log_level_from_env();
        logger->set_level(log_level);
        logger->flush_on(log_level);

        using PColumn = typename MatrixTraits::PColumn;

        std::memory_order acq = std::memory_order_seq_cst;
        std::memory_order rel =  std::memory_order_seq_cst;
        std::memory_order relax = std::memory_order_seq_cst;

        logger->debug("thread {} started, mm = {}, next_free_chunk = {}", thread_idx, (void*) (mm), (void*)(&next_free_chunk));

        const int n_cols = rv.size();

        // Reusable per-thread working column. It is loaded only when the first
        // column addition is needed, and reused so dense representations (Full,
        // BitTree) are sized once instead of being reallocated for every column.
        // (RV traits size their V half alike, and V indices are column indices)
        typename MatrixTraits::CachedColumn cached_reduced_col;
        MatrixTraits::reserve(cached_reduced_col, std::max(pivots.size(), static_cast<size_t>(n_cols)));

        // Per-thread cache of regenerated apparent (decorated-matrix) columns. Stays
        // empty unless an apparent pivot is actually used as a left-reducer (homology);
        // in cohomology Ripser's theorem keeps it empty, so this costs nothing there.
        // Node-based map => element addresses are stable across inserts. The cached
        // type is traits-parametric: RVColumn (identity V attached) on the RV path,
        // plain SparseColumn on the R-only path -- see MatrixTraits::make_resolved.
        using ResolvedColumn = typename MatrixTraits::Column;
        std::unordered_map<Int, ResolvedColumn> apparent_cache;

        int my_chunk, chunk_begin, chunk_end;
        Int current_dim = params.use_clearing ? dim_first.size() - 1 : 0;
        bool done;

        do {
            get_next_chunk(params.use_clearing, next_free_chunk, params.advanced.chunk_size, n_cols,
                        my_chunk, chunk_begin, chunk_end, done, logger,
                        // the following are only used if clearing is true
                        next_free_chunks, dim_first, dim_last, current_dim);

            if (done) {
                logger->debug("Thread {} finished", thread_idx);
                break;
            }

            logger->debug("thread {}, processing chunk {}, from {} to {}, n_cols = {}, current_dim = {}", thread_idx, my_chunk, chunk_begin, chunk_end, n_cols, current_dim);

            Idx current_column_idx = chunk_begin;
            int next_column = current_column_idx + 1;

#ifndef NDEBUG
            std::set<Idx> unprocessed_cols;
            for(Idx ii = chunk_begin; ii < chunk_end; ++ii)
                unprocessed_cols.insert(ii);
#endif
            while(true) {
                logger->debug("thread {}, started reducing column = {}", thread_idx, current_column_idx);

                PColumn orig_col = rv[current_column_idx].load(acq);

#ifndef NDEBUG
                // erase before the null check: a column zeroed by someone else
                // (cleared / apparent) is processed too, and skipping the erase
                // made the end-of-chunk completeness check below fire falsely
                unprocessed_cols.erase(current_column_idx);
#endif

                if (orig_col == nullptr) {
                    // this column has already been zeroed by someone else, continue to next one
                    current_column_idx = next_column;
                    next_column = current_column_idx + 1;

                    logger->debug("current column is already 0, advancing to next in chunk, current_column_idx = {}, next_column = {}", current_column_idx, next_column);

                    if (current_column_idx < chunk_end)
                        continue;
                    else
                        break;
                }

                assert(MatrixTraits::check_col_duplicates(orig_col).empty());

#ifdef OINEUS_COLUMN_TRACE
                if (g_column_trace) g_column_trace->record_touch(static_cast<size_t>(current_column_idx));
#endif

                if (params.use_clearing) {
                    if (!MatrixTraits::is_zero(orig_col)) {
                        int c_pivot_idx = pivots[current_column_idx].load(acq);
                        if (c_pivot_idx >= 0) {
                            // unset pivot from current_column_idx, if necessary
                            int c_current_low = MatrixTraits::low(orig_col);
                            Idx c_current_column_idx = current_column_idx;

                            pivots[c_current_low].compare_exchange_strong(c_current_column_idx, -1, rel, relax);
                            // if CAS fails here, it's totally fine, just means
                            // that this column is not set as pivot

                            rv[current_column_idx].store(nullptr, rel);
                            mm->retire(orig_col);

#ifdef OINEUS_COLUMN_TRACE
                            if (g_column_trace) g_column_trace->record_free(static_cast<size_t>(current_column_idx), CT_CLEARED);
#endif

                            stats.n_cleared++;

                            current_column_idx = next_column;
                            next_column = current_column_idx + 1;

                            logger->debug("Cleared column, advanced to next in chunk, current_column_idx = {}, next_column = {}", current_column_idx, next_column);

                            if (current_column_idx < chunk_end)
                                continue;
                            else
                                break;
                        }
                    }
                }

                bool needs_update = false;
                bool start_over = false;
                bool cache_loaded = false;

                auto reduced_is_zero = [&]() {
                    return cache_loaded
                            ? MatrixTraits::is_zero(cached_reduced_col)
                            : orig_col == nullptr || MatrixTraits::is_zero(orig_col);
                };

                auto reduced_low = [&]() {
                    assert(!reduced_is_zero());
                    return cache_loaded
                            ? MatrixTraits::low(cached_reduced_col)
                            : MatrixTraits::low(orig_col);
                };

                auto load_cache = [&]() {
                    if (!cache_loaded) {
                        MatrixTraits::load_to_cache(orig_col, cached_reduced_col);
                        cache_loaded = true;
                    }
                };

                Idx pivot_idx;

                while(!reduced_is_zero()) {

                    auto current_low = reduced_low();
                    PColumn pivot_col = nullptr;

                    logger->debug("thread {}, column = {}, low = {}", thread_idx, current_column_idx, current_low);

                    do {
                        pivot_idx = pivots[current_low].load(acq);
                        if (pivot_idx >= 0) {
                            pivot_col = rv[pivot_idx].load(acq);
                        }
//                      logger->trace("thread {}, column = {}, low = {}, pivot_idx = {}, pivolt_col = {}", thread_idx, current_column_idx, current_low, pivot_idx, (void*) pivot_col);
                    } while(pivot_idx >= 0 && pivot_col != nullptr && MatrixTraits::low(pivot_col) != current_low);

                    logger->debug("thread {}, column = {}, loaded pivot column, pivot_idx = {}", thread_idx, current_column_idx, pivot_idx);

#ifdef OINEUS_COLUMN_TRACE
                    // reading a materialized pivot column (its low was already
                    // dereferenced in the loop condition above) is a touch.
                    // pivot_idx >= 0 is required: the loop can exit with
                    // pivot_idx == -1 while pivot_col holds a stale non-null
                    // pointer from an earlier iteration.
                    if (g_column_trace && pivot_idx >= 0 && pivot_col != nullptr) g_column_trace->record_touch(static_cast<size_t>(pivot_idx));
#endif

                    // Apparent (decorated-matrix) resolver hook: pivots[current_low]
                    // points at an apparent column whose working slot was left null
                    // (so pivot_col loaded as nullptr above). Regenerate it on demand
                    // (cached per thread) and use it as a LEFT-reducer. An apparent
                    // column is already fully reduced, so adding it cancels current_low
                    // and is always valid; we never switch to reducing it (no
                    // right-pivot swap into a null slot). is_apparent disambiguates
                    // the null: a null NON-apparent slot (cleared, or -- R-only path
                    // only -- reduced to zero) falls through to the branches below,
                    // which tolerate it. Default path (resolver == nullptr) skips
                    // this branch entirely.
                    if (resolver != nullptr && pivot_col == nullptr && pivot_idx >= 0
                            && resolver->is_apparent(pivot_idx)) {
                        auto cache_it = apparent_cache.find(pivot_idx);
                        if (cache_it == apparent_cache.end()) {
                            cache_it = apparent_cache.emplace(static_cast<Int>(pivot_idx),
                                    MatrixTraits::make_resolved(resolver->resolve_r(pivot_idx),
                                            static_cast<Int>(pivot_idx))).first;
                        }
                        load_cache();
                        Timer addition_timer;
                        MatrixTraits::add_to_cached(&cache_it->second, cached_reduced_col);
                        stats.elapsed_column_additions
                                += addition_timer.elapsed();
                        ++stats.n_column_additions_r;
                        if (params.compute_v)
                            ++stats.n_column_additions_v;
#ifdef OINEUS_COLUMN_TRACE
                        // apparent-null pivot used as a left-reducer: record the touch
                        // (its working-matrix cost is 0 -- regenerated into a per-thread
                        // cache -- but the touch pattern is telemetry we want)
                        if (g_column_trace) g_column_trace->record_touch(static_cast<size_t>(pivot_idx));
#endif
                        needs_update = true;
                        continue;
                    }

                    if (pivot_idx == -1) {

                        update_column<MatrixTraits, MemoryReclaimC>(needs_update, mm, cached_reduced_col, orig_col, rv, current_column_idx);

                        if (!pivots[current_low].compare_exchange_weak(pivot_idx, current_column_idx, rel, relax)) {
                            start_over = true;
                        }
                        logger->debug("thread {}, column = {}, after CAS to set myself as pivot start_over = {}", thread_idx, current_column_idx, start_over);
                        break;
                    } else if (pivot_idx < current_column_idx) {
                        load_cache();
                        // for now, record statistics for r matrix only
#ifdef OINEUS_GATHER_ADD_STATS
                        stats.r_column_summand_sizes[{MatrixTraits::r_column_size(*pivot_col), MatrixTraits::r_column_size(cached_reduced_col)}]++;
                        stats.v_column_summand_sizes[{MatrixTraits::v_column_size(*pivot_col), MatrixTraits::v_column_size(cached_reduced_col)}]++;
#endif
                        // pivot to the left: kill lowest one in current column
                        Timer addition_timer;
                        MatrixTraits::add_to_cached(pivot_col, cached_reduced_col);
                        stats.elapsed_column_additions
                                += addition_timer.elapsed();
                        ++stats.n_column_additions_r;
                        if (params.compute_v)
                            ++stats.n_column_additions_v;
                        logger->debug("thread {}, column = {}, added pivot to the left OK", thread_idx, current_column_idx);
                        needs_update = true;
                    } else if (pivot_idx > current_column_idx) {
                        // pivot to the right: switch to reducing r[pivot_idx]

                        logger->debug("Pivot to the right, current_column_idx = {}, next_column = {}, pivot_idx = {}", current_column_idx, next_column, pivot_idx);
                        stats.n_right_pivots++;

                        // store current column, if needed
                        update_column<MatrixTraits, MemoryReclaimC>(needs_update, mm, cached_reduced_col, orig_col, rv, current_column_idx);

                        // set current column as new pivot, start reducing column r[pivot_idx]
                        if (pivots[current_low].compare_exchange_weak(pivot_idx, current_column_idx, rel, relax)) {
                            current_column_idx = pivot_idx;
                            orig_col = rv[current_column_idx].load(acq);
                            cache_loaded = false;
#ifdef OINEUS_COLUMN_TRACE
                            if (g_column_trace && orig_col != nullptr) g_column_trace->record_touch(static_cast<size_t>(current_column_idx));
#endif
                            logger->debug("Pivot to the right, CAS okay, set current_column_idx = {}, next_column = {}", current_column_idx, next_column);
                        } else {
                            logger->debug("Pivot to the right, CAS failed, set start_over = TRUE");
                            start_over = true;
                            break;
                        }
                    }
                } // reduction loop

                logger->debug("Exited reduction loop, needs_update = {}, start_over = {}", needs_update, start_over);

                if (not start_over) {
                    update_column<MatrixTraits, MemoryReclaimC>(needs_update, mm, cached_reduced_col, orig_col, rv, current_column_idx);
                    current_column_idx = next_column;
                    next_column = current_column_idx + 1;
                    logger->debug("not starting over, advanced to next column, current_column_idx = {}, next_column = {}, chunk_end = {}", current_column_idx, next_column, chunk_end);
                    if (current_column_idx >= chunk_end) {
                        logger->debug("exiting loop over chunk columns");
                        break;
                    }
                } // else we re-start with the same current_column_idx re-reading
                // the column, because one of CAS operations failed

            } //loop over columns

#ifndef NDEBUG
            if (!unprocessed_cols.empty()) {
                logger->critical("Error: chunk_begin = {}, {} unprocessed_cols remaining, first: {}, stats = {}", chunk_begin, unprocessed_cols.size(), *unprocessed_cols.begin(), stats);
                logger->flush();
                throw std::runtime_error("some columns in chunk not processed");
            }
#endif
            // Worker context (std::thread): MUST NOT throw on interrupt
            // -- uncaught exceptions from std::thread call std::terminate.
            // Set-and-return; the orchestrator (reduce_parallel_*) checks
            // oineus::interrupted() after join() and throws there.
            if (my_chunk % 100 == 0 && oineus::interrupted())
                return;
            mm->quiescent();
        } while(true); // loop over chunks
        logger->debug("thread {}, EXIT reduction, stats = {}", thread_idx, stats);
    }

    // ELZ restore of one column of the at-rest matrices (r_data, v_data: sorted
    // columns), the kernel of restore_elz(). Walk V[j]'s entries from the largest
    // index down. Entry i is undone -- column i added to column j in V, and in R
    // unless v_only -- when (i < j and R[i] == 0) or (R[j] != 0 and R[i] != 0 and
    // low(R[j]) > low(R[i])); otherwise it is kept. V is unit upper-triangular, so
    // an undo removes i and toggles only smaller entries: the candidates strictly
    // decrease, each index is visited at most once, and kept entries are final.
    // (An undone V[i] that does not end with i would stall the walk forever, so
    // it throws instead.) The additions happen in the working columns v_work,
    // r_work (RTraits' cached column, reused across the columns of one
    // restore_elz() call), and the column is written back once at the end;
    // kept_v and undone are reused scratch. Returns the number of undone
    // additions.
    //
    // An undo adds a zero column or one with a smaller low, so low(R[j]) and
    // whether R[j] is zero never change; neither do those of the earlier
    // columns, restored before j. The rule reads nothing else, which lets the
    // fast path below decide on the at-rest column, and R[j] be loaded only
    // when it first changes.
    //
    // U^T (u_data_t, when held and not v_only): undoing i adds row j of U to row
    // i, i.e. u_data_t[j] to u_data_t[i]. Row j does not change while column j is
    // processed (the diagonal j is never undone), so the rows are updated after
    // the walk. An interrupt (polled within the walk) therefore leaves column j
    // untouched in R, V and U^T, and the earlier columns restored, so R = D V
    // and U V = I still hold (unless v_only).
    //
    // work accumulates the flips and scanned entries across the columns of one
    // restore_elz() call; the walk polls for an interrupt and resets it once it
    // reaches restore_elz_poll_work (the caller polls between columns the same
    // way). The U^T updates count as work but are never interrupted.
    inline constexpr size_t restore_elz_poll_work = size_t(1) << 16;

    template<class RTraits>
    size_t restore_elz_column_at_rest(typename RTraits::Matrix& r_data,
            typename RTraits::Matrix& v_data,
            typename RTraits::Matrix* u_data_t,
            size_t current_col,
            bool v_only,
            typename RTraits::CachedColumn& v_work,
            typename RTraits::CachedColumn& r_work,
            std::vector<typename RTraits::Int>& kept_v,
            std::vector<typename RTraits::Int>& undone,
            size_t& work)
    {
        using Int = typename RTraits::Int;
        using Column = typename RTraits::Column;

        Column& v_col = v_data[current_col];
        Column& r_col = r_data[current_col];
        const Int j = static_cast<Int>(current_col);
        const bool is_death = not r_col.empty();
        const Int r_low = is_death ? r_col.back() : Int(-1);

        auto must_undo = [&](Int i) {
            const Column& r_i = r_data[i];
            return r_i.empty() ? (i < j) : (is_death and r_low > r_i.back());
        };

        // Fast path: most columns need no undo. Until the first undo the walk
        // visits the original entries in decreasing order, so a reverse scan of
        // the at-rest column decides it; it also locates the largest entry to
        // undo, above which every entry is kept unchanged.
        size_t n_head = v_col.size();
        while (n_head > 0 and not must_undo(v_col[n_head - 1]))
            --n_head;
        work += v_col.size() - n_head + 1;
        if (n_head == 0)
            return 0;

        v_work.load(std::span<const Int>(v_col.data(), n_head));

        // A zero R[j] only receives zero columns, so R changes only for a death
        // column and an added R[i] != 0; load R[j] at the first such addition
        const bool track_r = is_death and not v_only;
        bool r_loaded = false;

        kept_v.clear();     // survivors, in decreasing order
        undone.clear();

        while (true) {
            const Int i = RTraits::low(v_work);
            if (i < 0)
                break;

            if (must_undo(i)) {
                const Column& v_i = v_data[i];
                if (v_i.empty() or v_i.back() != i)
                    throw std::runtime_error("restore_elz: V is not unit upper-triangular (column "
                            + std::to_string(i) + ")");
                RTraits::add_to_cached(v_i, v_work);
                work += v_i.size();
                const Column& r_i = r_data[i];
                if (track_r and not r_i.empty()) {
                    if (not r_loaded) {
                        RTraits::load_to_cache(r_col, r_work);
                        r_loaded = true;
                        work += r_col.size();
                    }
                    RTraits::add_to_cached(r_i, r_work);
                    work += r_i.size();
                }
                undone.push_back(i);
            } else {
                kept_v.push_back(i);
                v_work.flip(i);     // clear the survivor from the working V
                ++work;
            }

            if (work >= restore_elz_poll_work) {
                work = 0;
                if (oineus::interrupted())
                    throw oineus::interrupted_exception{};    // column j not written yet
            }
        }

        // V[j]: the survivors in ascending order, then the untouched entries
        // above the first undo
        Column new_v_col;
        new_v_col.reserve(kept_v.size() + (v_col.size() - n_head));
        new_v_col.insert(new_v_col.end(), kept_v.rbegin(), kept_v.rend());
        new_v_col.insert(new_v_col.end(), v_col.begin() + n_head, v_col.end());
        v_col.swap(new_v_col);

        if (r_loaded)
            RTraits::load_from_cache(r_work, r_col);

        if (u_data_t != nullptr and not v_only) {
            const Column& u_row_j = (*u_data_t)[current_col];
            for (Int i : undone) {
                work += (*u_data_t)[i].size() + u_row_j.size();
                RTraits::add_to_column((*u_data_t)[i], u_row_j);
            }
        }

        return undone.size();
    }

    // Parallel ELZ restore of one column, using a working representative: the
    // in-reduction counterpart of restore_elz_column_at_rest (same rule and walk),
    // reading neighbour columns through the atomic RV matrix. It caches the
    // current R and V into reusable working columns
    // (v_work, r_work -- whatever cached column the RV traits selected:
    // BitTree/Heap/Full/Set), does every XOR in that representation allocation-free,
    // and materializes once at the end. The caller owns v_work/r_work and reuses
    // them across its column block, so the O(n) dense buffer is allocated once per
    // worker, not per column.
    //
    // In detail: walk V's entries from the largest index
    // down (= bottom-up in the sorted column). The current max is the candidate
    // `added_col`. If it triggers an undo, XOR its column into V and R -- V is
    // upper-triangular so this removes added_col and toggles only SMALLER entries,
    // leaving already-recorded larger survivors final. Otherwise the candidate is a
    // survivor: record it and clear it from the working V. Survivors are produced in
    // decreasing order, so reverse for the ascending at-rest column.
    template<class RVTraits>
    bool restore_elz_column_parallel_repr(
            typename RVTraits::AMatrix& r_v_matrix, size_t current_col,
            typename RVTraits::ComponentCachedColumn& v_work,
            typename RVTraits::ComponentCachedColumn& r_work,
            SparseColumn<typename RVTraits::Int>& kept_v)
    {
        using Int = typename RVTraits::Int;
        using RVColumn = typename RVTraits::Column;

        auto current_ptr = r_v_matrix[current_col].load(std::memory_order_relaxed);
        if (current_ptr == nullptr)
            return false;

        // Fast path: most columns need no undo at all (violators cluster in a
        // narrow range, especially on cohomology), and for a no-undo column the
        // main loop degenerates to a descending walk of the ORIGINAL entries with
        // r_work pinned at R[current_col] -- so the decision can be made by a
        // plain reverse scan of the at-rest column, before paying the two O(nnz)
        // working-representation loads and the survivor-clearing walk. The scan
        // mirrors the main loop exactly: candidates in descending order, a null
        // neighbour leaves the column as-is, the first violation falls through
        // to the full algorithm.
        {
            const auto& v_col = current_ptr->v_column;
            const auto& r_col = current_ptr->r_column;
            const bool is_current_col_death = not r_col.empty();
            const Int current_r_low = is_current_col_death ? r_col.back() : Int(-1);
            bool violation = false;
            for (size_t k = v_col.size(); k-- > 0;) {
                const Int added_col = v_col[k];
                auto added_ptr = r_v_matrix[added_col].load(std::memory_order_relaxed);
                if (added_ptr == nullptr)
                    return false;             // neighbour not materialized: leave column as-is
                const bool is_added_col_zero = added_ptr->r_column.empty();
                if ((added_col < static_cast<Int>(current_col) && is_added_col_zero) ||
                    (is_current_col_death && !is_added_col_zero &&
                     current_r_low > added_ptr->r_column.back())) {
                    violation = true;
                    break;
                }
            }
            if (not violation)
                return false;
        }

        v_work.load(current_ptr->v_column);   // clear + fill (O(nnz), reuses buffers)
        r_work.load(current_ptr->r_column);

        kept_v.clear();                       // survivors, pushed in DECREASING order
        bool changed = false;

        while (true) {
            const Int added_col = v_work.low();
            if (added_col < 0)
                break;

            auto added_ptr = r_v_matrix[added_col].load(std::memory_order_relaxed);
            if (added_ptr == nullptr)
                return changed;               // neighbour not materialized: leave column as-is

            const bool is_current_col_death = not r_work.is_zero();
            const bool is_added_col_zero = added_ptr->r_column.empty();
            const bool added_zero_column = (added_col < static_cast<Int>(current_col) && is_added_col_zero);
            const bool added_non_killing_column = (is_current_col_death && !is_added_col_zero &&
                    r_work.low() > added_ptr->r_column.back());

            if (added_zero_column || added_non_killing_column) {
                v_work.add(added_ptr->v_column);
                r_work.add(added_ptr->r_column);
                changed = true;
            } else {
                kept_v.push_back(added_col);
                const std::array<Int, 1> one{added_col};
                v_work.add(one);              // clear the survivor from the working V
            }
        }

        if (not changed)
            return false;                     // result equals the original column -> don't republish

        SparseColumn<Int> v_result(kept_v.rbegin(), kept_v.rend());   // descending -> ascending
        SparseColumn<Int> r_result;
        r_work.to_vector(r_result);

        auto* new_col = new RVColumn(std::move(r_result), std::move(v_result));
        r_v_matrix[current_col].store(new_col, std::memory_order_relaxed);
        return true;
    }

    namespace detail {

        template<class T> struct TypeTag {
            using type = T;
        };

        // Duplicate filter over indices [0, n) with O(1) reset: an index is
        // marked iff its stamp equals the current epoch. Sized on first use
        // and reused across the moves of one schedule.
        struct EpochMarks {
            std::vector<std::uint32_t> stamp;
            std::uint32_t epoch{0};

            void start(size_t n)
            {
                if (stamp.size() < n) stamp.resize(n, 0);
                if (++epoch == 0) {
                    std::fill(stamp.begin(), stamp.end(), 0);
                    epoch = 1;
                }
            }

            // true the first time x is inserted since the last start()
            bool insert(size_t x)
            {
                if (stamp[x] == epoch) return false;
                stamp[x] = epoch;
                return true;
            }
        };

        // Matrix columns stay as sorted vectors at rest. The concrete traits
        // fix one transient representation for this whole manipulation.
        template<class RTraits> struct ManipulationScratch {
            using CachedColumn = typename RTraits::CachedColumn;
            using Column = typename RTraits::Column;

            CachedColumn r_work;
            CachedColumn v_work;
            Column r_materialized;
            Column v_materialized;
            EpochMarks marks;

            explicit ManipulationScratch(size_t n_rows)
            {
                RTraits::reserve(r_work, n_rows);
                RTraits::reserve(v_work, n_rows);
            }
        };

    } // namespace detail

    template<typename Int_>
    struct VRUDecomposition {
        // types
        using Int = Int_;
        using SetRTraits = SetRMatrixTraits<Int>;
        using HeapRTraits = HeapRMatrixTraits<Int>;
        using FullRTraits = FullRMatrixTraits<Int>;
        using BitTreeRTraits = BitTreeRMatrixTraits<Int>;
        using SetRVTraits = SetRVMatrixTraits<Int>;
        using HeapRVTraits = HeapRVMatrixTraits<Int>;
        using FullRVTraits = FullRVMatrixTraits<Int>;
        using BitTreeRVTraits = BitTreeRVMatrixTraits<Int>;

        using IntSparseColumn = typename SetRTraits::Column;
        using MatrixData = typename SetRTraits::Matrix;

        static_assert(std::is_same_v<typename SetRTraits::Column,
                                    typename HeapRTraits::Column>);
        static_assert(std::is_same_v<typename SetRTraits::Column,
                                    typename FullRTraits::Column>);
        static_assert(std::is_same_v<typename SetRTraits::Column,
                                    typename BitTreeRTraits::Column>);
        static_assert(std::is_same_v<typename SetRVTraits::AMatrix,
                                    typename HeapRVTraits::AMatrix>);
        static_assert(std::is_same_v<typename SetRVTraits::AMatrix,
                                    typename FullRVTraits::AMatrix>);
        static_assert(std::is_same_v<typename SetRVTraits::AMatrix,
                                    typename BitTreeRVTraits::AMatrix>);

        template<class F>
        static decltype(auto) dispatch_r_traits_(ColumnRepr column_repr, F&& f)
        {
            switch (column_repr) {
            case ColumnRepr::Set:
                return std::forward<F>(f)(detail::TypeTag<SetRTraits>{});
            case ColumnRepr::Heap:
                return std::forward<F>(f)(detail::TypeTag<HeapRTraits>{});
            case ColumnRepr::Full:
                return std::forward<F>(f)(detail::TypeTag<FullRTraits>{});
            case ColumnRepr::BitTree:
                return std::forward<F>(f)(detail::TypeTag<BitTreeRTraits>{});
            }
            throw std::runtime_error("unknown column representation");
        }

        // data
        MatrixData d_data;
        MatrixData r_data;
        MatrixData v_data;
        MatrixData u_data_t;
        // Empty for ordinary dense decompositions. In the experimental SiRUP
        // tombstone mode this has one bit per physical matrix position.
        std::vector<bool> is_deleted_;
        // Per-phase wall-clock of the last reduce() call (see ReductionTimings)
        ReductionTimings timings_;
        // Per-phase wall-clock of the last compute_u_* call (see UComputeTimings).
        UComputeTimings u_timings_;
        // Diagnostic: per-thread wall-clock of the last parallel ELZ-restore pass
        // (one entry per worker), to measure load imbalance of the contiguous split.
        std::vector<double> dbg_restore_thread_times_;
        bool is_reduced {false};
        // Whether d_data (the original boundary) is held. The fused
        // reduce_from_filtration path builds R directly and does not keep D, so
        // sanity_check() then needs D supplied explicitly. Defaults true for the
        // ordinary ctor+reduce path.
        bool has_d_data_ {true};
        bool dualize_ {false};
        // Working-column representation the last reduce() ran with. The U-solve
        // reads it so its residual uses the same data structure as the reduction
        // (BitTree by default; Set/Heap/Full for the ablation study), rather than
        // hardcoding BitTree. Set in reduce(); carried by copy/move.
        ColumnRepr col_repr_ {ColumnRepr::BitTree};
        // True iff R, V are known to be in ELZ form. Maintained by the
        // reduction drivers and by restore_elz; consulted by
        // compute_partial_u_rows which requires V to be ELZ. A full
        // re-check via is_elz() walks the whole matrix and is too
        // expensive for the gradient-loop hot path.
        std::map<dim_type, bool> is_elz_in_dim_;

        // in parallel versions we use atomic pivots, in serial - normal
        std::vector<Int> _pivots;

        // Row-incidence indices (row -> sorted columns containing it) for R, V,
        // D, used to localize dynamic updates (vineyards / moves / warm starts)
        // to the changed support instead of scanning the whole matrix. Built
        // on demand by make_dynamic() (reusing the parallel col->row transpose)
        // and maintained incrementally by the manipulation methods. A static
        // decomposition never builds them. Invalidated by reduce() and any
        // resize.
        MatrixData ri_r_;
        MatrixData ri_v_;
        MatrixData ri_d_;
        bool is_dynamic_ {false};
        // Strategy that built the current full row-index triple. A different
        // explicit request rebuilds it so transpose ablations are not silently
        // bypassed by cache reuse.
        MatrixTransposeStrategy dynamic_transpose_strategy_{
                MatrixTransposeStrategy::Auto};

        std::vector<Int> dim_first;
        std::vector<Int> dim_last;

        // for cohomology: reverse dims,
        // corresponds to dimension of coboundary matrix
        std::vector<Int> _dim_first;
        std::vector<Int> _dim_last;

        size_t n_rows {0};

        // Live working RV columns retained by the fused keep-working path
        // (oin.reduce with compute_v and n_threads > 1, and the TopologyOptimizer).
        // When has_working_rv_ is true, R and V are NOT materialized in
        // r_data/v_data; the reduced columns live here as heap-owned RVColumn
        // pointers (a col_repr-independent type) and the at-rest matrices are
        // reconstructed lazily by materialize_from_working_(). Empty/false on every
        // classic path. The keep-working core always runs the Bauer fill, so every
        // entry here is non-null.
        std::vector<std::atomic<RVColumn<Int, 2>*>> working_rv_;
        bool has_working_rv_ {false};

        // Apparent-pairs (decorated-matrix) state, present only on the lean fused paths
        // built with params.use_apparent_pairs. `apparent_` records which working slots
        // were left null (the apparent columns) and their pre-seeded pivots;
        // `apparent_resolve_fn_` regenerates an apparent column's R on demand (it
        // closes over the source filtration, so that filtration must outlive any
        // deferred matrix access / materialize). On the RV (compute_v) path both are
        // cleared by materialize_from_working_ once the at-rest R, V are reconstructed;
        // on the R-only path there is nothing to materialize (pivots-only post-state),
        // so `apparent_` persists as telemetry while `apparent_resolve_fn_` is dropped
        // right after the reduce (no dangling closure). Never set on the default
        // (use_apparent_pairs OFF) path. diagram(fil) reads _pivots and needs neither.
        std::unique_ptr<ApparentMatching<Int>> apparent_;
        std::function<SparseColumn<Int>(Int)> apparent_resolve_fn_;

        // methods
        VRUDecomposition() = default;
        // working_rv_ holds heap-owned, non-copyable atomic pointers, so the
        // special members are hand-written. Copy materializes the source first
        // (a copy never carries a live working form); move steals the buffer and
        // disowns the source; the destructor frees a live working form.
        VRUDecomposition(const VRUDecomposition& other) { copy_from_(other); }
        VRUDecomposition(VRUDecomposition&& other) noexcept { move_from_(std::move(other)); }
        VRUDecomposition& operator=(const VRUDecomposition& other)
        {
            if (this != &other) { free_working_(); copy_from_(other); }
            return *this;
        }
        VRUDecomposition& operator=(VRUDecomposition&& other) noexcept
        {
            if (this != &other) { free_working_(); move_from_(std::move(other)); }
            return *this;
        }
        ~VRUDecomposition() { free_working_(); }

        void free_working_() noexcept
        {
            if (has_working_rv_) {
                for (auto& a : working_rv_)
                    delete a.load(std::memory_order_relaxed);
                working_rv_.clear();
                has_working_rv_ = false;
            }
            apparent_.reset();
            apparent_resolve_fn_ = nullptr;
        }

        void copy_from_(const VRUDecomposition& other)
        {
            other.ensure_materialized_();
            d_data = other.d_data;
            r_data = other.r_data;
            v_data = other.v_data;
            u_data_t = other.u_data_t;
            is_deleted_ = other.is_deleted_;
            is_reduced = other.is_reduced;
            has_d_data_ = other.has_d_data_;
            dualize_ = other.dualize_;
            col_repr_ = other.col_repr_;
            timings_ = other.timings_;
            u_timings_ = other.u_timings_;
            dbg_restore_thread_times_ = other.dbg_restore_thread_times_;
            is_elz_in_dim_ = other.is_elz_in_dim_;
            _pivots = other._pivots;
            ri_r_ = other.ri_r_;
            ri_v_ = other.ri_v_;
            ri_d_ = other.ri_d_;
            is_dynamic_ = other.is_dynamic_;
            dynamic_transpose_strategy_
                    = other.dynamic_transpose_strategy_;
            dim_first = other.dim_first;
            dim_last = other.dim_last;
            _dim_first = other._dim_first;
            _dim_last = other._dim_last;
            n_rows = other.n_rows;
            has_working_rv_ = false;
            // an RV source was just materialized; an R-only source is pivots-only
            // (nothing to materialize) -- either way the copy is a self-contained
            // at-rest decomposition and never carries lean apparent state
            apparent_.reset();
            apparent_resolve_fn_ = nullptr;
        }

        void move_from_(VRUDecomposition&& other) noexcept
        {
            d_data = std::move(other.d_data);
            r_data = std::move(other.r_data);
            v_data = std::move(other.v_data);
            u_data_t = std::move(other.u_data_t);
            is_deleted_ = std::move(other.is_deleted_);
            is_reduced = other.is_reduced;
            has_d_data_ = other.has_d_data_;
            dualize_ = other.dualize_;
            col_repr_ = other.col_repr_;
            timings_ = other.timings_;
            u_timings_ = other.u_timings_;
            dbg_restore_thread_times_ = std::move(other.dbg_restore_thread_times_);
            is_elz_in_dim_ = std::move(other.is_elz_in_dim_);
            _pivots = std::move(other._pivots);
            ri_r_ = std::move(other.ri_r_);
            ri_v_ = std::move(other.ri_v_);
            ri_d_ = std::move(other.ri_d_);
            is_dynamic_ = other.is_dynamic_;
            dynamic_transpose_strategy_
                    = other.dynamic_transpose_strategy_;
            dim_first = std::move(other.dim_first);
            dim_last = std::move(other.dim_last);
            _dim_first = std::move(other._dim_first);
            _dim_last = std::move(other._dim_last);
            n_rows = other.n_rows;
            working_rv_ = std::move(other.working_rv_);
            has_working_rv_ = other.has_working_rv_;
            other.has_working_rv_ = false;
            other.working_rv_.clear();
            apparent_ = std::move(other.apparent_);
            apparent_resolve_fn_ = std::move(other.apparent_resolve_fn_);
            other.apparent_.reset();
            other.apparent_resolve_fn_ = nullptr;
        }

        // Materialize r_data/v_data from the kept working RV columns, then drop the
        // working form. Lazy-cache idiom: logically const (the observable at-rest
        // matrices are the same whether built eagerly by copy-back or here), so the
        // const wrapper const_casts. No-op when there is no working form.
        void materialize_from_working_();
        void ensure_materialized_() const
        {
            if (has_working_rv_)
                const_cast<VRUDecomposition*>(this)->materialize_from_working_();
        }

        // Column count valid in both states: size() reads r_data.size(), which is
        // empty while keep-working.
        size_t n_cols_total() const { return has_working_rv_ ? working_rv_.size() : r_data.size(); }

        // Telemetry: number of apparent pairs detected by the lean (decorated-matrix)
        // reduction. 0 means the apparent path was not taken -- or, on the RV path,
        // the lean state has already been dropped by a materializing access (matrix
        // read, clone, pickle). The R-only path has nothing to materialize, so its
        // counter persists.
        size_t n_apparent_pairs() const { return apparent_ ? apparent_->n_apparent : 0; }

        // Per-column reads that work directly on the kept working form (no
        // materialization), falling back to at-rest r_data/v_data otherwise. The
        // topology optimizer's hot read sites use these. On the ordinary keep-working
        // form every column is non-null (Bauer fill), so v_col may dereference
        // directly. The apparent (decorated-matrix) lean form instead leaves null
        // slots whose R/V only the resolver knows, so it cannot answer per-column
        // here: force a one-time materialize first (cheap insurance -- the optimizer
        // never builds an apparent form today, but this keeps the accessors honest).
        Int r_low(size_t col) const
        {
            if (apparent_) ensure_materialized_();
            if (has_working_rv_) {
                auto* p = working_rv_[col].load(std::memory_order_relaxed);
                return p ? p->low() : Int(-1);
            }
            return low(&r_data[col]);
        }
        bool r_is_zero(size_t col) const
        {
            if (apparent_) ensure_materialized_();
            if (has_working_rv_) {
                auto* p = working_rv_[col].load(std::memory_order_relaxed);
                return p == nullptr or p->is_zero();
            }
            return is_zero(&r_data[col]);
        }
        const IntSparseColumn& v_col(size_t col) const
        {
            if (apparent_) ensure_materialized_();
            if (has_working_rv_)
                return working_rv_[col].load(std::memory_order_relaxed)->v_column;
            return v_data[col];
        }

        template<class C, class R>
        VRUDecomposition(const Filtration<C, R>& fil, bool _dualize, int n_threads=8)
                :
                d_data(_dualize ? fil.coboundary_matrix(n_threads) : fil.boundary_matrix(n_threads)),

                r_data(d_data),
                dualize_(_dualize),
                dim_first(fil.dims_first()),
                dim_last(fil.dims_last()),
                _dim_first(fil.dims_first()),
                _dim_last(fil.dims_last()),
                n_rows(d_data.size())
        {
            if (dualize_) {
                std::reverse(_dim_first.begin(), _dim_first.end());
                std::reverse(_dim_last.begin(), _dim_last.end());
                std::vector<Int> new_dim_first, new_dim_last;
                for(size_t i = 0; i < dim_first.size(); ++i) {
                    size_t cnt = _dim_last[i] - _dim_first[i];
                    if (i == 0) {
                        new_dim_first.push_back(0);
                        new_dim_last.push_back(cnt);
                    } else {
                        new_dim_first.push_back(new_dim_last.back() + 1);
                        new_dim_last.push_back(new_dim_first.back() + cnt);
                    }
                }
                _dim_first = new_dim_first;
                _dim_last = new_dim_last;
            }

            for(dim_type _dim = 0; _dim < dim_first.size(); ++_dim) {
                is_elz_in_dim_[_dim] = false;
            }
        }

        // Concrete working-array types consumed by the parallel cores. The stored
        // column type is col_repr-independent (see column_repr.h), so these are the
        // same type the filtration builders return.
        using RVWorkingMatrix = typename SetRVTraits::AMatrix;
        using RWorkingMatrix = typename SetRTraits::AMatrix;

        // Set the dim blocks (with the dualize remap), n_rows, has_d_data_, and ELZ
        // flags WITHOUT building any matrix. Used by the fused factories that build
        // the working-column array directly and leave r_data empty.
        void set_dims_(std::vector<Int> df, std::vector<Int> dl, bool _dualize, size_t n_cells)
        {
            has_d_data_ = false;
            dualize_ = _dualize;
            dim_first = std::move(df);
            dim_last = std::move(dl);
            _dim_first = dim_first;
            _dim_last = dim_last;
            n_rows = n_cells;

            if (dualize_) {
                std::reverse(_dim_first.begin(), _dim_first.end());
                std::reverse(_dim_last.begin(), _dim_last.end());
                std::vector<Int> new_dim_first, new_dim_last;
                for(size_t i = 0; i < dim_first.size(); ++i) {
                    size_t cnt = _dim_last[i] - _dim_first[i];
                    if (i == 0) {
                        new_dim_first.push_back(0);
                        new_dim_last.push_back(cnt);
                    } else {
                        new_dim_first.push_back(new_dim_last.back() + 1);
                        new_dim_last.push_back(new_dim_first.back() + cnt);
                    }
                }
                _dim_first = std::move(new_dim_first);
                _dim_last = std::move(new_dim_last);
            }
            for(dim_type _dim = 0; _dim < static_cast<dim_type>(dim_first.size()); ++_dim)
                is_elz_in_dim_[_dim] = false;
        }

        // init_fused_ / reduce_from_filtration_fused convenience: pull dims from a
        // filtration. The matrix is square, so n_rows == n_cols == fil.size().
        template<class C, class R>
        void set_dims_from_fil_(const Filtration<C, R>& fil, bool _dualize)
        {
            set_dims_(fil.dims_first(), fil.dims_last(), _dualize, fil.size());
        }

        // Run the parallel RV / R-only core, dispatching on params.advanced.col_repr exactly
        // like reduce_parallel_rv / reduce_parallel_r_only do. The working array is
        // already built; the col_repr choice flows in as the per-thread scratch.
        void run_rv_core_dispatch_(const ReductionParams& params, tf::Executor& executor,
                RVWorkingMatrix& rv, AtomicIdxVector& pivots, size_t n_cols,
                int n_threads, bool keep_working)
        {
            switch (params.advanced.col_repr) {
                case ColumnRepr::Set:     reduce_parallel_rv_core_<SetRVTraits>(params, executor, rv, pivots, n_cols, n_threads, keep_working); break;
                case ColumnRepr::Heap:    reduce_parallel_rv_core_<HeapRVTraits>(params, executor, rv, pivots, n_cols, n_threads, keep_working); break;
                case ColumnRepr::Full:    reduce_parallel_rv_core_<FullRVTraits>(params, executor, rv, pivots, n_cols, n_threads, keep_working); break;
                case ColumnRepr::BitTree: reduce_parallel_rv_core_<BitTreeRVTraits>(params, executor, rv, pivots, n_cols, n_threads, keep_working); break;
            }
        }
        void run_r_only_core_dispatch_(const ReductionParams& params, tf::Executor& executor,
                RWorkingMatrix& ar, AtomicIdxVector& pivots, size_t n_cols,
                int n_threads, bool copy_back_to_r)
        {
            switch (params.advanced.col_repr) {
                case ColumnRepr::Set:     reduce_parallel_r_only_core_<SetRTraits>(params, executor, ar, pivots, n_cols, n_threads, copy_back_to_r); break;
                case ColumnRepr::Heap:    reduce_parallel_r_only_core_<HeapRTraits>(params, executor, ar, pivots, n_cols, n_threads, copy_back_to_r); break;
                case ColumnRepr::Full:    reduce_parallel_r_only_core_<FullRTraits>(params, executor, ar, pivots, n_cols, n_threads, copy_back_to_r); break;
                case ColumnRepr::BitTree: reduce_parallel_r_only_core_<BitTreeRTraits>(params, executor, ar, pivots, n_cols, n_threads, copy_back_to_r); break;
            }
        }

        // Parallel pivots init shared by the fused factories.
        static void init_pivots_(tf::Executor& executor, AtomicIdxVector& pivots, size_t n)
        {
            tf::Taskflow tf_pivots;
            tf_pivots.for_each_index((size_t)0, n, (size_t)1,
                    [&pivots](size_t i) { pivots[i].store(-1, std::memory_order_relaxed); });
            executor.run(tf_pivots).get();
        }

        // Fused path: build R directly from the filtration (boundary, or for
        // dualize the coboundary) WITHOUT keeping the original boundary D, so we
        // skip the d_data->r_data copy of the ordinary ctor. sanity_check then
        // needs D supplied explicitly. Used by reduce_from_filtration().
        template<class C, class R>
        void init_fused_(const Filtration<C, R>& fil, bool _dualize, int n_threads)
        {
            r_data = _dualize ? fil.coboundary_matrix(n_threads) : fil.boundary_matrix(n_threads);
            d_data.clear();
            set_dims_from_fil_(fil, _dualize);
        }

        // One-shot fused reduction from a filtration: build R directly (no D, no
        // d_data->r_data copy), reduce with `params`, return the reduced
        // decomposition. diagram(fil) works as usual; sanity_check needs D passed
        // (e.g. fil.boundary_matrix()).
        template<class C, class R>
        static VRUDecomposition reduce_from_filtration(const Filtration<C, R>& fil, const ReductionParams& params, bool dualize = false)
        {
            VRUDecomposition dcmp;
            dcmp.init_fused_(fil, dualize, params.n_threads);
            dcmp.reduce(params);
            return dcmp;
        }

        // Resolve the tri-state params.use_apparent_pairs for one fused branch
        // (call sites sit past the can_fuse check, so n_threads > 1 and no
        // compute_u here; explicit On is still subject to the per-branch support
        // gate at the call site). Auto enables the optimization only in its
        // measured pure-win corner -- the fused R-only homology reduction of a
        // complete cubical grid, where it ties-or-wins on wall time AND sets the
        // peak-RSS floor. Everywhere else (RV, cohomology, Freudenthal) it
        // trades wall time for memory, so it stays opt-in.
        template<class C, class R>
        static bool apparent_requested_(const ReductionParams& params, const Filtration<C, R>& fil, bool dualize, bool r_only)
        {
            switch (params.use_apparent_pairs) {
                case ApparentPairs::On: return true;
                case ApparentPairs::Off: return false;
                case ApparentPairs::Auto: break;
            }
            return r_only and not dualize
                    and fil.kind() == FiltrationKind::Cubical
                    and not fil.is_subfiltration();
        }

        // True-fused reduction: build the parallel working-column array DIRECTLY
        // from the (co)boundary (no intermediate at-rest r_data, no prepare-copy)
        // and feed it straight to the reduction core. The diagram reads from
        // _pivots either way. For the parallel R-only path this leaves the
        // pivots-only state (r_data empty); for the parallel RV path R and V are
        // materialized into r_data/v_data. col_repr is honored via the same switch
        // the classic reducers use. Serial, compute_u, the empty complex, and
        // R-only-with-restore-ELZ fall back to the classic fused path
        // (init_fused_ + reduce), which handles them correctly.
        template<class C, class R>
        static VRUDecomposition reduce_from_filtration_fused(const Filtration<C, R>& fil, const ReductionParams& params, bool dualize = false)
        {
            VRUDecomposition dcmp;
            const size_t n_cols = fil.size();

            const bool restore_elz_r_only = (not params.advanced.dims_to_restore_elz.empty() and not params.compute_v);
            const bool can_fuse = params.n_threads > 1 and n_cols > 0
                    and not params.compute_u and not restore_elz_r_only;

            if (not can_fuse) {
                dcmp.init_fused_(fil, dualize, params.n_threads);
                dcmp.reduce(params);
                return dcmp;
            }

            dcmp.set_dims_from_fil_(fil, dualize);
            dcmp.timings_.reset();
            // Record the working-column repr just like member reduce() does, so a
            // later compute_u_* / row-form solve sees what the reduction ran with.
            dcmp.col_repr_ = params.advanced.col_repr;

            const int n_threads = std::min(params.n_threads, std::max(1, static_cast<int>(n_cols / params.advanced.chunk_size)));

            tf::Executor executor(n_threads);
            AtomicIdxVector pivots(dcmp.n_rows);
            init_pivots_(executor, pivots, dcmp.n_rows);

            Timer timer_build;
            if (params.compute_v) {
                RVWorkingMatrix rv;
                bool used_apparent = false;

                // Apparent-pairs (decorated-matrix) path. Gated by if constexpr so it
                // is only instantiated for cell types with a direct coboundary (slim
                // Cube, slim Freudenthal); fat Simplex / BitPacked filtrations never
                // compile it. Restricted at runtime to a complete grid complex built
                // by grid.h. Leaves the apparent columns null, pre-seeds their
                // pivots, and installs the on-demand R resolver.
                if constexpr (SupportsApparent<C>::value) {
                    // The apparent lean form skips the eager Bauer fill, which also
                    // hosts the ELZ-restore pass; refuse the combination so a
                    // requested ELZ restore is never silently dropped.
                    const bool apparent_active = apparent_requested_(params, fil, dualize, /*r_only=*/false)
                            and params.advanced.dims_to_restore_elz.empty()
                            and (fil.kind() == FiltrationKind::Cubical
                                    or fil.kind() == FiltrationKind::Freudenthal)
                            and not fil.is_subfiltration();
                    if (apparent_active) {
                        used_apparent = true;
                        dcmp.apparent_ = std::make_unique<ApparentMatching<Int>>();
                        rv = dualize
                            ? fil.coboundary_matrix_for_par_with_v_apparent(params.n_threads, *dcmp.apparent_)
                            : fil.boundary_matrix_for_par_with_v_apparent(params.n_threads, *dcmp.apparent_);

                        // Resolver: regenerate an apparent column's R in matrix-index
                        // space via the filtration's single-source column emitters
                        // (buffer (co)boundary + uid->sorted_id index), so the resolved
                        // columns match the fused build column-for-column. Closes over
                        // the filtration, which must outlive any deferred materialize
                        // AND stay immutable meanwhile: re-sorting it (set_values)
                        // between this reduce and a deferred materialization
                        // (r_data/clone/pickle) makes the resolver emit columns in the
                        // new order -- silently wrong. Runs on worker threads: the
                        // column lives in the caller's frame, no shared scratch.
                        const auto* fil_ptr = &fil;
                        const bool dual = dualize;
                        dcmp.apparent_resolve_fn_ = [fil_ptr, dual](Int mc) -> SparseColumn<Int> {
                            SparseColumn<Int> r;
                            if (not dual)
                                fil_ptr->emit_boundary_col_(fil_ptr->cells()[static_cast<size_t>(mc)], /*missing_ok=*/false, r);
                            else
                                fil_ptr->emit_cohomology_col_(static_cast<size_t>(mc), r);
                            return r;
                        };

                        // Pre-seed apparent pivots so clearing + diagram extraction
                        // treat them exactly like genuine pivots (no reduction needed).
                        const auto& apr = dcmp.apparent_->apparent_pivot_of_row;
                        for(size_t r = 0; r < apr.size(); ++r)
                            if (apr[r] >= 0)
                                pivots[r].store(apr[r], std::memory_order_relaxed);
                    }
                }

                if (not used_apparent) {
                    rv = dualize ? fil.coboundary_matrix_for_par_with_v(params.n_threads)
                                 : fil.boundary_matrix_for_par_with_v(params.n_threads);
                }
                // Keep the working RV columns: r_data/v_data stay empty and are
                // reconstructed lazily on first matrix/pickle access. diagram(fil)
                // reads _pivots, so diagram-only callers never pay the copy-back.
                dcmp.timings_.prepare = timer_build.elapsed();
                dcmp.run_rv_core_dispatch_(params, executor, rv, pivots, n_cols, n_threads, /*keep_working=*/true);
            } else {
                RWorkingMatrix ar;
                bool used_apparent = false;

                // R-only apparent (decorated-matrix) path: same gate as the RV
                // branch above, minus the ELZ clause (R-only + restore-ELZ never
                // fuses -- see restore_elz_r_only). Diagram extraction reads the
                // pre-seeded _pivots; nothing materializes V (an apparent
                // column's V is the identity anyway), and the post-state is the
                // usual pivots-only one (r_data stays empty).
                if constexpr (SupportsApparent<C>::value) {
                    const bool apparent_active = apparent_requested_(params, fil, dualize, /*r_only=*/true)
                            and (fil.kind() == FiltrationKind::Cubical
                                    or fil.kind() == FiltrationKind::Freudenthal)
                            and not fil.is_subfiltration();
                    if (apparent_active) {
                        used_apparent = true;
                        dcmp.apparent_ = std::make_unique<ApparentMatching<Int>>();
                        ar = dualize
                            ? fil.coboundary_matrix_for_par_apparent(params.n_threads, *dcmp.apparent_)
                            : fil.boundary_matrix_for_par_apparent(params.n_threads, *dcmp.apparent_);

                        // Same resolver as the RV branch (it only ever produces R
                        // columns); see the lifetime + immutability contract there.
                        const auto* fil_ptr = &fil;
                        const bool dual = dualize;
                        dcmp.apparent_resolve_fn_ = [fil_ptr, dual](Int mc) -> SparseColumn<Int> {
                            SparseColumn<Int> r;
                            if (not dual)
                                fil_ptr->emit_boundary_col_(fil_ptr->cells()[static_cast<size_t>(mc)], /*missing_ok=*/false, r);
                            else
                                fil_ptr->emit_cohomology_col_(static_cast<size_t>(mc), r);
                            return r;
                        };

                        // Pre-seed apparent pivots so clearing + diagram extraction
                        // treat them exactly like genuine pivots (no reduction needed).
                        const auto& apr = dcmp.apparent_->apparent_pivot_of_row;
                        for(size_t r = 0; r < apr.size(); ++r)
                            if (apr[r] >= 0)
                                pivots[r].store(apr[r], std::memory_order_relaxed);
                    }
                }

                if (not used_apparent) {
                    ar = dualize ? fil.coboundary_matrix_for_par(params.n_threads)
                                 : fil.boundary_matrix_for_par(params.n_threads);
                }
                dcmp.timings_.prepare = timer_build.elapsed();

#ifdef OINEUS_COLUMN_TRACE
                // Direction A (oracle ceiling) experiment: record per-column
                // build sizes -- including the WOULD-BE size of every
                // apparent-null slot, reconstructed through the same emitters
                // the resolver uses, so the offline EAGER policy can price the
                // plain (non-null-marked) working matrix honestly -- then arm
                // the global trace context for the reduction and dump one
                // binary record per column afterwards. Trace overhead is
                // irrelevant; only the event structure matters.
                std::unique_ptr<ColumnTraceCtx> trace_ctx;
                if (const char* trace_path = std::getenv("OINEUS_COLUMN_TRACE_FILE")) {
                    trace_ctx = std::make_unique<ColumnTraceCtx>(n_cols);
                    ColumnTraceCtx* ctx = trace_ctx.get();
                    const auto* fil_ptr = &fil;
                    const bool dual = dualize;
                    tf::Taskflow tf_trace_build;
                    tf_trace_build.for_each_index((size_t)0, n_cols, (size_t)1,
                            [&ar, ctx, fil_ptr, dual](size_t c) {
                                auto* p = ar[c].load(std::memory_order_relaxed);
                                if (p != nullptr) {
                                    ctx->record_build(c, static_cast<uint32_t>(p->size()), 0);
                                } else {
                                    // null slots exist only on the apparent build, which is
                                    // gated on SupportsApparent -- same emitters as the resolver
                                    if constexpr (SupportsApparent<C>::value) {
                                        SparseColumn<Int> r;
                                        if (not dual)
                                            fil_ptr->emit_boundary_col_(fil_ptr->cells()[c], /*missing_ok=*/false, r);
                                        else
                                            fil_ptr->emit_cohomology_col_(c, r);
                                        ctx->record_build(c, static_cast<uint32_t>(r.size()), CT_APPARENT_NULL);
                                    }
                                }
                            });
                    executor.run(tf_trace_build).get();
                    g_column_trace = ctx;
                }
#endif

                dcmp.run_r_only_core_dispatch_(params, executor, ar, pivots, n_cols, n_threads, /*copy_back_to_r=*/false);

#ifdef OINEUS_COLUMN_TRACE
                if (trace_ctx) {
                    g_column_trace = nullptr;
                    trace_ctx->dump(std::getenv("OINEUS_COLUMN_TRACE_FILE")); // same var that armed the ctx
                }
#endif
                // The R-only post-state is pivots-only: nothing can ever call the
                // resolver again, so drop the closure over `fil` now instead of
                // leaving a dormant dangling pointer around (apparent_ stays as
                // the n_apparent_pairs telemetry).
                dcmp.apparent_resolve_fn_ = nullptr;
            }

            return dcmp;
        }

        // True-fused reduction from a pre-built boundary matrix (the optimizer
        // already caches one). Same as reduce_from_filtration_fused, but the
        // working-column array is built from `bdry`: hom copies its columns, coh
        // antitransposes it -- both leave `bdry` intact so the optimizer can build
        // the other side. With keep_working the reduced RVColumns are kept (no
        // copy-back) and read via r_low/r_is_zero/v_col. Falls back to the classic
        // boundary ctor + reduce for serial / compute_u / empty / R-only+restoreELZ.
        static VRUDecomposition reduce_from_boundary_fused(const MatrixData& bdry,
                std::vector<Int> dim_first_, std::vector<Int> dim_last_,
                bool dualize, const ReductionParams& params, bool keep_working)
        {
            VRUDecomposition dcmp;
            const size_t n_cols = bdry.size();

            const bool restore_elz_r_only = (not params.advanced.dims_to_restore_elz.empty() and not params.compute_v);
            const bool can_fuse = params.n_threads > 1 and n_cols > 0
                    and not params.compute_u and not restore_elz_r_only;

            if (not can_fuse) {
                dcmp = VRUDecomposition(bdry, std::move(dim_first_), std::move(dim_last_), dualize, params.n_threads);
                dcmp.reduce(params);
                return dcmp;
            }

            dcmp.set_dims_(std::move(dim_first_), std::move(dim_last_), dualize, n_cols);
            dcmp.timings_.reset();
            // Record the working-column repr just like member reduce() does, so a
            // later compute_u_* / row-form solve sees what the reduction ran with.
            dcmp.col_repr_ = params.advanced.col_repr;

            const int n_threads = std::min(params.n_threads, std::max(1, static_cast<int>(n_cols / params.advanced.chunk_size)));
            tf::Executor executor(n_threads);
            AtomicIdxVector pivots(dcmp.n_rows);
            init_pivots_(executor, pivots, dcmp.n_rows);

            Timer timer_build;
            if (params.compute_v) {
                RVWorkingMatrix rv(n_cols);
                if (dualize) {
                    auto cb = antitranspose(bdry, n_cols);
                    tf::Taskflow tf_build;
                    tf_build.for_each_index((size_t)0, n_cols, (size_t)1, [&cb, &rv](size_t c) {
                        rv[c].store(new RVColumn<Int, 2>(std::move(cb[c]), IntSparseColumn{static_cast<Int>(c)}),
                                std::memory_order_relaxed);
                    });
                    executor.run(tf_build).get();
                } else {
                    tf::Taskflow tf_build;
                    tf_build.for_each_index((size_t)0, n_cols, (size_t)1, [&bdry, &rv](size_t c) {
                        rv[c].store(new RVColumn<Int, 2>(IntSparseColumn(bdry[c]), IntSparseColumn{static_cast<Int>(c)}),
                                std::memory_order_relaxed);
                    });
                    executor.run(tf_build).get();
                }
                dcmp.timings_.prepare = timer_build.elapsed();
                dcmp.run_rv_core_dispatch_(params, executor, rv, pivots, n_cols, n_threads, keep_working);
            } else {
                RWorkingMatrix ar(n_cols);
                if (dualize) {
                    auto cb = antitranspose(bdry, n_cols);
                    tf::Taskflow tf_build;
                    tf_build.for_each_index((size_t)0, n_cols, (size_t)1, [&cb, &ar](size_t c) {
                        ar[c].store(new SparseColumn<Int>(std::move(cb[c])), std::memory_order_relaxed);
                    });
                    executor.run(tf_build).get();
                } else {
                    tf::Taskflow tf_build;
                    tf_build.for_each_index((size_t)0, n_cols, (size_t)1, [&bdry, &ar](size_t c) {
                        ar[c].store(new SparseColumn<Int>(bdry[c]), std::memory_order_relaxed);
                    });
                    executor.run(tf_build).get();
                }
                dcmp.timings_.prepare = timer_build.elapsed();
                dcmp.run_r_only_core_dispatch_(params, executor, ar, pivots, n_cols, n_threads, /*copy_back_to_r=*/false);
            }

            return dcmp;
        }

        // Construct from a pre-built boundary matrix plus explicit dim
        // arrays from the source filtration. When dualize=true, the
        // antitranspose of bdry is used (this is what the existing
        // filtration ctor does internally when called with _dualize=true).
        // TopologyOptimizer uses this ctor to share one boundary matrix
        // across both hom and coh decompositions; building this ctor lets
        // us skip the redundant filtration walk that the templated ctor
        // would otherwise perform.
        VRUDecomposition(const MatrixData& bdry,
                         std::vector<Int> dim_first_,
                         std::vector<Int> dim_last_,
                         bool dualize,
                         int n_threads = 1)
                :
                d_data(dualize ? antitranspose(bdry, bdry.size()) : bdry),
                r_data(d_data),
                dualize_(dualize),
                dim_first(std::move(dim_first_)),
                dim_last(std::move(dim_last_)),
                _dim_first(dim_first),
                _dim_last(dim_last),
                n_rows(d_data.size())
        {
            if (dualize_) {
                std::reverse(_dim_first.begin(), _dim_first.end());
                std::reverse(_dim_last.begin(), _dim_last.end());
                std::vector<Int> new_dim_first, new_dim_last;
                for(size_t i = 0; i < dim_first.size(); ++i) {
                    size_t cnt = _dim_last[i] - _dim_first[i];
                    if (i == 0) {
                        new_dim_first.push_back(0);
                        new_dim_last.push_back(cnt);
                    } else {
                        new_dim_first.push_back(new_dim_last.back() + 1);
                        new_dim_last.push_back(new_dim_first.back() + cnt);
                    }
                }
                _dim_first = std::move(new_dim_first);
                _dim_last = std::move(new_dim_last);
            }
            for(dim_type _dim = 0; _dim < static_cast<dim_type>(dim_first.size()); ++_dim) {
                is_elz_in_dim_[_dim] = false;
            }
            (void) n_threads;
        }

        VRUDecomposition(const MatrixData& d, size_t n_rows = std::numeric_limits<decltype(n_rows)>::max(), bool dualize=false, bool skip_check=false)
                :
                d_data(d),
                r_data(d),
                dualize_(dualize),
                // TODO: think about dimensions here
                dim_first(std::vector<Int>({0})),
                dim_last(std::vector<Int>({static_cast<Int>(d.size() - 1)})),
                _dim_first(std::vector<Int>({0})),
                _dim_last(std::vector<Int>({static_cast<Int>(d.size() - 1)})),
                n_rows(n_rows == std::numeric_limits<decltype(n_rows)>::max() ? d_data.size() : n_rows)
        {
            for(dim_type _dim = 0; _dim < dim_first.size(); ++_dim) {
                is_elz_in_dim_[_dim] = false;
            }

            if (!skip_check) {
                for(auto&& col : d) {
                    for(auto&& e: col) {
                        if (static_cast<decltype(n_rows)>(e) >= n_rows) {
                            throw std::runtime_error("Row index out of range, specify a bigger value for n_rows");
                        }
                    }
                }
            }
        }

#ifndef OINEUS_COL_USE_STD_VECTOR
        // Convenience overload for C++ callers that hand-build a boundary
        // matrix as std::vector<std::vector<Int>> (the natural literal type).
        // The at-rest column container is an SBO small_vector, so a plain
        // vector-of-vectors no longer binds to the MatrixData ctor above;
        // copy column-by-column into MatrixData and delegate. Guarded out of
        // the std::vector baseline, where MatrixData *is* this type and the
        // two ctors would collide.
        VRUDecomposition(const std::vector<std::vector<Int>>& d,
                         size_t n_rows = std::numeric_limits<decltype(VRUDecomposition::n_rows)>::max(),
                         bool dualize = false, bool skip_check = false)
                : VRUDecomposition(to_matrix_data_(d), n_rows, dualize, skip_check)
        { }
#endif

        // Column count, valid in both the at-rest and keep-working states (the
        // latter leaves r_data empty). n_cols_total() is a synonym.
        [[nodiscard]] size_t size() const { return has_working_rv_ ? working_rv_.size() : r_data.size(); }

        bool dualize() const { return dualize_; }
        bool has_tombstones() const { return not is_deleted_.empty(); }
        bool is_deleted(size_t index) const
        {
            return has_tombstones() and is_deleted_[index];
        }
        size_t n_deleted() const
        {
            return static_cast<size_t>(
                    std::count(is_deleted_.begin(), is_deleted_.end(), true));
        }

        // True iff the decomposition is reduced but holds only _pivots, not the
        // reduced R columns. The fused diagram-only path (parallel R-only
        // reduce_from_filtration) frees the working matrix after extracting
        // pivots, so r_data is empty even though there are n_rows > 0 cells.
        // diagram(fil) still works (it reads _pivots); the R contents are gone
        // and cannot be recovered without re-reducing. Used to give a clear
        // error on r_data access rather than silently returning an empty matrix.
        // The R-only fused path frees the reduced columns, leaving only _pivots
        // (r_data empty, no working form). Keep-working also leaves r_data empty but
        // R is recoverable from working_rv_, so it is NOT pivots-only.
        bool is_pivots_only() const { return is_reduced and r_data.empty() and not has_working_rv_ and n_rows > 0; }

        bool operator==(const VRUDecomposition& other) const
        {
            // Compare at-rest data; materialize either side that is still
            // keep-working so r_data/v_data are populated.
            ensure_materialized_();
            other.ensure_materialized_();
            return d_data == other.d_data
                && r_data == other.r_data
                && v_data == other.v_data
                && u_data_t == other.u_data_t
                && is_deleted_ == other.is_deleted_
                && is_reduced == other.is_reduced
                && dualize_ == other.dualize_
                && _pivots == other._pivots
                && dim_first == other.dim_first
                && dim_last == other.dim_last
                && _dim_first == other._dim_first
                && _dim_last == other._dim_last
                && n_rows == other.n_rows;
        }

        bool operator!=(const VRUDecomposition& other) const
        {
            return !(*this == other);
        }

        void set_is_elz_flag(dim_type _dim, bool new_value);

        void reduce(const ReductionParams& params);

        // Public dispatchers: select the working-column representation from
        // params.advanced.col_repr and forward to the templated *_impl below.
        void reduce_serial(const ReductionParams& params);
        void reduce_parallel_r_only(const ReductionParams& params);
        void reduce_parallel_rv(const ReductionParams& params);

        // Templated reduction kernels, one instantiation per concrete R or RV
        // matrix traits type.
        template<class RTraits>
        void reduce_serial_impl(const ReductionParams& params);
        template<class RTraits>
        void reduce_parallel_r_only_impl(const ReductionParams& params);
        template<class RVTraits>
        void reduce_parallel_rv_impl(const ReductionParams& params);

        // Templated U-solve kernels. The public compute_u_from_v / _1 /
        // compute_partial_u_rows dispatch on col_repr_ and call these with the
        // matching R traits (same cached-column type as the reduction).
        // The row form (compute_partial_u_rows) needs top(), so Heap is excluded
        // there (see the dispatcher).
        template<class RTraits>
        void compute_u_from_v_impl(dim_type dim, size_t n_threads,
                                   bool verbose);
        template<class RTraits>
        void compute_u_from_v_1_impl(dim_type dim, size_t n_threads,
                                     bool verbose);
        template<class RTraits, typename Real, typename ValueAt,
                 typename CmpOp>
        void compute_partial_u_rows_impl(const std::vector<size_t>& rows,
                                         const std::vector<Real>& bounds,
                                         dim_type dim, ValueAt&& value_at,
                                         CmpOp&& cmp_op, size_t n_threads, bool verbose);

        // Parallel reduction "cores": everything after the prepare phase (thread
        // spawn/join, interrupt, stats, copy-back, copy-pivots, teardown). The
        // working column array and the pivots are built by the caller -- either the
        // classic *_impl prepare (from r_data) or a fused from-filtration builder --
        // and handed in. parallel_reduction itself is untouched. n_cols is sourced
        // from the working array (never size(), which is r_data.size()).
        template<class RTraits>
        void reduce_parallel_r_only_core_(const ReductionParams& params,
                tf::Executor& executor,
                typename RTraits::AMatrix& ar_matrix,
                AtomicIdxVector& pivots, size_t n_cols, int n_threads,
                bool copy_back_to_r);
        template<class RVTraits>
        void reduce_parallel_rv_core_(const ReductionParams& params,
                tf::Executor& executor,
                typename RVTraits::AMatrix& r_v_matrix,
                AtomicIdxVector& pivots, size_t n_cols, int n_threads,
                bool keep_working);

        bool is_negative(size_t simplex) const
        {
            return not is_positive(simplex);
        }

        bool is_positive(size_t simplex) const
        {
            assert(is_reduced);
            // r_is_zero reads the kept working form when r_data is not materialized.
            return r_is_zero(simplex);
        }

        bool has_matrix_u() const { return u_data_t.size() > 0; }
        bool has_matrix_v() const { return v_data.size() > 0 or has_working_rv_; }

        int is_column_elz(size_t col_idx) const;

        bool is_elz(int n_threads=8) const;
        size_t n_elz_violators(int n_threads) const;
        size_t n_elz_violators_in_dim(dim_type dim, int n_threads) const;
        // std::vector<int8_t> mark_elz_violators_in_dim(dim_type dim, int n_threads) const;

        // Bring R, V (and U^T, when held) to ELZ form in dimension dim, or in
        // all dimensions for k_all_dims, by undoing every column addition the
        // left-to-right reduction would not make (restore_elz_column_at_rest,
        // on working columns of the decomposition's col_repr). v_only: only V
        // changes; R and U^T are left as they are. Serial: n_threads is
        // ignored. Throws, before changing anything, when V is not unit
        // upper-triangular in the range. An interrupt leaves the columns before
        // the current one restored, the rest untouched, and the ELZ flags as
        // they were. The Python binding releases the GIL: the decomposition must
        // not be used from another thread meanwhile.
        void restore_elz(dim_type dim, bool v_only, bool verbose, int n_threads);

        size_t n_dims() const { return dim_first.size(); }

        // Clearing presumes a filtration boundary matrix in dimension blocks:
        // D^2 = 0, rows and columns index the same cells, and a cleared column
        // takes its V from a pivot column of the block above. A single block
        // (a raw matrix, or vertices only) has no block above. Left to right,
        // a column is cleared only when an earlier column has its pivot on or
        // below the diagonal, which a boundary matrix never has and a raw
        // matrix may, and the replacement is then wrong; with more columns
        // than rows clearing reads past the pivots. The parallel reduction
        // clears within the block and fills V from pivot columns that may
        // still be unreduced. reduce() and the warm starts reduce such
        // decompositions without clearing.
        bool clearing_applies_() const { return n_dims() > 1; }

        // working columns of a manipulation hold rows of R and columns of V
        size_t scratch_size_() const { return std::max(n_rows, size()); }

        // convert geometric dim into index in _dim_first/last vectors (same
        // for homology, reversed for cohomology)
        // internally use _dim to index, accept dim as parameter
        size_t _dim_from_dim(dim_type dim) const { return dualize() ? n_dims() - dim - 1 : dim; }

        // Emit the persistence point for one reduced column into `out`. Shared by
        // the serial and parallel diagram extractions so the finite/essential and
        // homology/cohomology (dualize) emit logic lives in one place. Pass the
        // precomputed low (col_low_val) and zero-ness (col_zero) of the column;
        // is_pivot_row is consulted only for essential points (it may be empty
        // when include_inf_points is false).
        // Takes the cell-type-erased FiltrationValues view (not Filtration<Cell>) so the
        // whole non-relative extraction below compiles once per Real, not once per cell type.
        template<typename Real>
        void emit_column_(const FiltrationValues<Real, Int>& fil, size_t col_idx,
                Int col_low_val, bool col_zero, const std::vector<char>& is_pivot_row,
                bool include_all, bool include_inf_points, bool only_zero_persistence,
                Diagrams<Real>& out) const;

        // Non-relative general diagram, serial implementation. Also the
        // n_threads <= 1 fast path of the dispatcher and the regression oracle.
        template<typename Real>
        Diagrams<Real> diagram_general_serial(const FiltrationValues<Real, Int>& fil, bool include_all, bool include_inf_points, bool only_zero_persistence) const;

        // Non-relative general diagram, parallel implementation (taskflow).
        template<typename Real>
        Diagrams<Real> diagram_general_par(const FiltrationValues<Real, Int>& fil, bool include_all, bool include_inf_points, bool only_zero_persistence, int n_threads) const;

        // Non-relative general diagram, parallel implementation using raw
        // std::thread (benchmark-only A/B variant; not exposed to Python).
        template<typename Real>
        Diagrams<Real> diagram_general_par_stdthread(const FiltrationValues<Real, Int>& fil, bool include_all, bool include_inf_points, bool only_zero_persistence, int n_threads) const;

        // Non-relative general diagram, dispatcher: n_threads <= 1 -> serial, else parallel.
        template<typename Real>
        Diagrams<Real> diagram_general(const FiltrationValues<Real, Int>& fil, bool include_all, bool include_inf_points, bool only_zero_persistence, int n_threads = 1) const;

        // Relative general diagram (kernel/image/cokernel): serial, unchanged.
        template<typename Cell, typename Real>
        Diagrams<Real> diagram_general(const Filtration<Cell, Real>& fil,
                const typename Cell::UidSet& relative,
                bool include_all, bool include_inf_points, bool only_zero_persistence) const;

        template<typename Cell, typename Real>
        Diagrams<Real> diagram(const Filtration<Cell, Real>& fil, bool include_inf_points, int n_threads = 1) const;

        // Serial diagram (regression oracle; mirrors diagram() at n_threads == 1).
        template<typename Cell, typename Real>
        Diagrams<Real> diagram_serial(const Filtration<Cell, Real>& fil, bool include_inf_points) const;

        template<typename Cell, typename Real>
        Diagrams<Real> diagram(const Filtration<Cell, Real>& fil, const typename Cell::UidSet& relative, bool include_inf_points) const;

        template<typename Cell, typename Real>
        Diagrams<Real> zero_persistence_diagram(const Filtration<Cell, Real>& fil, int n_threads = 1) const;

        template<typename Int>
        friend std::ostream& operator<<(std::ostream& out, const VRUDecomposition<Int>& m);

        // Verify R = D V (and U V = I if U present). When the decomposition does
        // not hold D (the fused reduce_from_filtration path), pass it in, e.g.
        // dcmp.sanity_check(fil.boundary_matrix()).
        bool sanity_check(const MatrixData& d_provided = {});

        // ===== decomposition manipulation (vineyards / moves / warm starts)
        // ===== Update a reduced R = DV decomposition when the filtration
        // changes, instead of recomputing from scratch. All require is_reduced,
        // has_matrix_v(), and retained d_data. Pure reorders also support
        // cohomology in matrix-index space; edit/resize operations are homology
        // only. d_data is kept consistent, but warm-start experiments may leave
        // V non-triangular. In that ablation, is_reduced_consistent() verifies
        // only reduced R and D V = R; the lows need not be the persistence
        // pairing because V is not filtration-compatible. Each method can
        // override the working representation recorded by the preceding
        // reduce() through its nested ReductionParams section.
        // u_data_t is invalidated. Stats accumulate per-phase wall-clock and
        // column-operation counts; collect_nnz controls the full-matrix
        // before/after nonzero scans.
        //
        // Permutations are given as `new_to_old` vectors: new_to_old[k] is the
        // old matrix index now occupying position k.

        // Opt into dynamic mode: build the row-incidence indices
        // so subsequent manipulations cost O(changed support) instead of
        // O(whole matrix). Optional -- the manipulation methods build the
        // indices on first use if absent. reduce() and resizes drop them.
        void make_dynamic(
                int n_threads = 1,
                MatrixTransposeStrategy transpose_strategy
                = MatrixTransposeStrategy::Auto);
        bool is_dynamic() const { return is_dynamic_; }

        // Vineyards (Cohen-Steiner; Piekenbrock-Perea Alg 6): transpose the
        // adjacent filtration positions i and i+1. The two cells must be
        // transposable (neither a face of the other); this holds whenever
        // they have equal dimension, which is the only case transpose_to /
        // apply_move_schedule ever generate.
        void transpose(size_t i, DecompositionManipStats& stats,
                       const ReductionParams& params = ReductionParams{});

        // Realize target order `new_to_old` as a sequence of adjacent
        // transpositions (per-dimension). Returns the number performed.
        // Interruptible. A call that stops part-way through the reorder (an
        // interrupt or an error after validation) leaves R, V and D in an
        // intermediate order and marks the decomposition unreduced: discard it
        // and rebuild from the filtration. Invalid input leaves it untouched.
        size_t transpose_to(const std::vector<size_t>& new_to_old,
                            DecompositionManipStats& stats,
                            const ReductionParams& params = ReductionParams{});

        // Moves (Busaryev; Piekenbrock-Perea 2.4): move the cell at position i
        // to position j (R = DV is invalid mid-call, valid on return).
        void move(size_t i, size_t j,
                  DecompositionManipStats& stats,
                  const ReductionParams& params = ReductionParams{});
        void move_right(size_t i, size_t j,
                        DecompositionManipStats& stats,
                        const ReductionParams& params
                        = ReductionParams{}); // i < j
        void move_left(size_t i, size_t j,
                       DecompositionManipStats& stats,
                       const ReductionParams& params
                       = ReductionParams{}); // i > j

        // Move schedule (Piekenbrock-Perea Alg 4/5): realize `new_to_old` as a
        // minimal-size set of moves via a per-dimension LIS. The default uses
        // the paper's greedy Spearman-footrule heuristic; AscendingTarget is
        // the cardinality-only ablation. Returns #moves. Interruptible between
        // moves, with the same effect as for transpose_to.
        size_t apply_move_schedule(const std::vector<size_t>& new_to_old,
                                   DecompositionManipStats& stats,
                                   const ReductionParams& params
                                   = ReductionParams{});

        // Luo-Nelson Algorithm 3: warm-start update under a pure reorder of a
        // fixed-size filtration to target order `new_to_old`.
        // params.warm_starts selects clearing, Algorithm 2's
        // MakeUpperTriangular pass, and the working-column representation.
        // D^2 = 0 preserves D V = R under Bauer's clearing replacement, but
        // does not ensure that V stays invertible. This implementation uses
        // upper-triangular V as that certificate and throws before mutation
        // when the requested combination would violate it.
        void update_with_permutation(const std::vector<size_t>& new_to_old,
                                     DecompositionManipStats& stats,
                                     const ReductionParams& params
                                     = ReductionParams{});

        // Luo-Nelson Algorithm 4: warm-start update with cell insertion /
        // deletion
        // plus reorder; resizes the decomposition to new_boundary.size().
        //   new_to_old[k] = old index of the cell now at new position k, or -1
        //                   if the cell at position k is freshly inserted.
        //   new_boundary  = full boundary matrix of the new filtration
        //                   (n_new columns, new sorted order).
        // Deletions must be coface-closed (no surviving cell may have a deleted
        // face), which any valid filtration edit satisfies. Reuses the survivor
        // factorization: reorders survivors to the front via Algorithm 3,
        // truncates the deleted tail, then re-reduces only R over the new
        // (warm) basis. Algorithm 4 requires triangular V before truncation, so
        // the update throws before mutation if the requested parameters disable
        // re-triangularization and the survivor reorder makes V non-triangular.
        // new_dim_first/new_dim_last carry the dimension-block layout of the
        // new filtration so the decomposition stays consistent with Oineus's
        // dimension-blocked model.
        void update_with_edits(const std::vector<long long>& new_to_old,
                               const MatrixData& new_boundary,
                               const std::vector<Int>& new_dim_first,
                               const std::vector<Int>& new_dim_last,
                               DecompositionManipStats& stats,
                               const ReductionParams& params
                               = ReductionParams{});

        // SiRUP (Giunti-Lazovskis, "Pruning vineyards: updating barcodes and
        // representative cycles by removing simplices", Algorithm 2): update
        // the reduced R = D V decomposition when a coface-closed set of cells
        // (a union of stars) is removed, instead of recomputing from scratch.
        //   cells_to_remove = matrix-space indices (sorted_ids) to drop. The
        //   set
        //     must be up-closed under the coface relation so that F \ L is
        //     again a filtration; build it with Filtration::star_closure. It is
        //     validated here when D is available.
        // Unlike the other manipulation methods, SiRUP reads only R and V
        // (never D), so it does NOT require has_d_data_; d_data is compacted in
        // lockstep only if present, keeping sanity_check() a valid oracle. The
        // result is a reduced decomposition of F \ L with updated
        // representative cycles in V; column indices stay in filtration order,
        // matching Filtration::subfiltration over the survivors. Homology only
        // (throws on dualize). Provably minimal in column additions.
        // params.sirup.in_place_compaction packs and renumbers survivor columns
        // in their existing storage; false keeps the rebuild baseline for A/B.
        // params.sirup.keep_tombstones is a one-shot benchmark mode: physical
        // indices stay unchanged and generic decomposition consumers are
        // disabled until a real compact representation is implemented.
        void remove_simplices(const std::vector<size_t>& cells_to_remove,
                              DecompositionManipStats& stats,
                              int n_threads = 1,
                              const ReductionParams& params
                              = ReductionParams{});

        // Prepare a materialized R-only reverse-order state. Checks sparse
        // structure and reducedness and builds pivot ownership, but cannot
        // certify the provenance R = D V. Dimension sizes are filtration
        // order (ascending geometric dimension); omit for raw matrix use.
        static VRUDecomposition from_reduced_coboundary(
                MatrixData reduced, std::vector<size_t> dimension_sizes = {});

        // Corrected CoF-SiRUP. Input IDs are reverse-filtration matrix indices.
        // Requires a reduced R admitting a unit upper-triangular V. Retains
        // that factor if present; otherwise assume_triangular must be true.
        // Without D, assume_coface_closed must be true. The compact result
        // supports another update and normal diagram extraction.
        CoFSiRUPStats remove_simplices_cohomology(
                const std::vector<size_t>& cells_to_remove,
                bool assume_triangular = false,
                bool assume_coface_closed = false,
                std::optional<ColumnRepr> col_repr = std::nullopt);

        void set_cof_sirup_dims_(const std::vector<size_t>& counts);

        // --- manipulation helpers ---
        // Throw std::runtime_error if a manipulation cannot be applied
        // (not reduced, no retained D, no V, or a non-square matrix).
        void check_manip_preconditions_(const char* who) const;
        void check_move_preconditions_(const char* who, MoveKernel kernel) const
        {
            check_manip_preconditions_(who);
            if (kernel == MoveKernel::PaperCorrected && d_data.size() != n_rows)
                throw std::runtime_error(std::string(who)
                        + ": PaperCorrected requires a square boundary matrix");
        }

        // Reduce red[col] against `pivots` (pivots[low] = owning column index,
        // -1 if none), mirroring each column-add into mir; when a fresh pivot
        // appears, set pivots[low(red[col])] = col. Mirrors the inner loop of
        // reduce_serial_impl but operates on the at-rest sorted columns and
        // resumes from a given pivot state. n_add_red/n_add_mir accumulate
        // the column-op counts.
        void reduce_column_with_pivots_(MatrixData& red, MatrixData& mir,
                                        size_t col, std::vector<Int>& pivots,
                                        long long& n_add_red,
                                        long long& n_add_mir);
        template<class RTraits> void
        reduce_column_with_pivots_(MatrixData& red, MatrixData& mir, size_t col,
                                   std::vector<Int>& pivots,
                                   typename RTraits::CachedColumn& red_work,
                                   typename RTraits::CachedColumn& mir_work,
                                   long long& n_add_red, long long& n_add_mir,
                                   double& elapsed_column_additions);

        // Internal manipulation entry points share one pair of working columns
        // across a whole vineyard or move schedule.
        template<class RTraits>
        void transpose_impl_(size_t i, VineyardsStats& stats, int n_threads,
                             MatrixTransposeStrategy transpose_strategy,
                             detail::ManipulationScratch<RTraits>& scratch);
        template<class RTraits>
        void move_impl_(size_t i, size_t j, MoveSchedulesStats& stats,
                        int n_threads,
                        const ReductionParams::MoveSchedules& moves,
                        detail::ManipulationScratch<RTraits>& scratch);
        template<class RTraits>
        void move_right_impl_(size_t i, size_t j, MoveSchedulesStats& stats,
                              int n_threads,
                              const ReductionParams::MoveSchedules& moves,
                              detail::ManipulationScratch<RTraits>& scratch);
        template<class RTraits>
        void move_left_impl_(size_t i, size_t j, MoveSchedulesStats& stats,
                             int n_threads,
                             const ReductionParams::MoveSchedules& moves,
                             detail::ManipulationScratch<RTraits>& scratch);

        // Implementation shared by the public pure-permutation update and the
        // survivor-to-front phase of the general update.
        void update_with_permutation_impl_(
                const std::vector<size_t>& new_to_old, bool use_clearing,
                bool ensure_V_triangular, WarmStartsStats& stats,
                ColumnRepr column_repr = ColumnRepr::BitTree);
        template<class RTraits> void update_with_permutation_impl_(
                const std::vector<size_t>& new_to_old, bool use_clearing,
                bool ensure_V_triangular, WarmStartsStats& stats,
                detail::ManipulationScratch<RTraits>& scratch);

        // Final warm reduction of R, mirroring operations into V. This
        // implementation admits Bauer's basis replacement only when V is
        // upper-triangular, which certifies that the replacement preserves a
        // basis.
        template<class RTraits>
        void rereduce_warm_(bool use_clearing,
                            detail::ManipulationScratch<RTraits>& scratch,
                            long long& n_add_r, long long& n_add_v,
                            long long& n_cleared,
                            double& elapsed_column_additions);

        static bool is_unit_upper_triangular_(const MatrixData& m);
        static bool is_unit_upper_triangular_after_permutation_(
                const MatrixData& m, const std::vector<size_t>& new_to_old,
                const std::vector<size_t>& old_to_new);

        static std::vector<size_t> invert_perm(const std::vector<size_t>& p);

        // Throw if p is not a permutation of [0, n): wrong size, out of range,
        // or duplicate entries.
        static void validate_permutation_(const std::vector<size_t>& p,
                                          size_t n, const char* who);

        // Boolean mask of one longest strictly-increasing subsequence of `a`.
        static std::vector<char> lis_mask(const std::vector<size_t>& a);

        // Swap rows i and i+1 in a column-stored matrix. Because i and i+1 are
        // adjacent integers, relabeling i<->i+1 inside a sorted column keeps it
        // sorted, so no re-sort is needed. O(total non-zeros).
        static void swap_adjacent_rows_(MatrixData& m, Int i);

        // --- dynamic-mode (row-index) helpers ---
        static MatrixData transpose_for_rows_(
                const MatrixData& matrix, int n_threads, size_t n_rows,
                MatrixTransposeStrategy transpose_strategy);
        void ensure_dynamic_(
                int n_threads = 1,
                MatrixTransposeStrategy transpose_strategy
                = MatrixTransposeStrategy::Auto);
        // Build only the V row-incidence index (ri_v_). SiRUP needs row access
        // to V but never to R or D, so this is lighter than make_dynamic and
        // works even without d_data. Leaves is_dynamic_ false (ri_r_, ri_d_ are
        // not built), so a later make_dynamic() still rebuilds the full triple.
        void ensure_ri_v_(
                int n_threads = 1,
                MatrixTransposeStrategy transpose_strategy
                = MatrixTransposeStrategy::Auto);
        void invalidate_dynamic_();
        // a row's incidence list is a sorted std::vector<Int> of column indices
        static bool ri_contains_(const IntSparseColumn& lst, Int c);
        static void ri_insert_(IntSparseColumn& lst, Int c);
        static void ri_remove_(IntSparseColumn& lst, Int c);
        // Indexed column ops that keep the row index `ri` (for matrix `m`) in
        // sync. col_add: m[dst] += src_col. col_swap: swap m[a], m[b].
        // col_swap_external swaps a matrix column with an external donor
        // column. row_swap_adjacent: swap rows i, i+1 of m, touching only
        // columns the index says contain those rows.
        template<class RTraits>
        static void col_add_indexed_(MatrixData& m, MatrixData& ri, size_t dst,
                                     const IntSparseColumn& src_col,
                                     typename RTraits::CachedColumn& work,
                                     IntSparseColumn& materialized,
                                     double& elapsed_column_additions);
        template<class RTraits> static void
        store_indexed_work_(MatrixData& m, MatrixData& ri, size_t dst,
                            const typename RTraits::CachedColumn& work,
                            IntSparseColumn& materialized);
        static void col_swap_indexed_(MatrixData& m, MatrixData& ri, size_t a,
                                      size_t b);
        static void col_swap_external_indexed_(MatrixData& m, MatrixData& ri,
                                               size_t col,
                                               IntSparseColumn& external);
        static size_t move_column_indexed_(MatrixData& m, MatrixData& ri,
                                           size_t from, size_t to,
                                           detail::EpochMarks& marks);
        static size_t move_row_indexed_(MatrixData& m, MatrixData& ri,
                                        size_t from, size_t to,
                                        detail::EpochMarks& marks);
        static size_t relabel_cyclic_(IntSparseColumn& lst, size_t from,
                                      size_t to);
        static void row_swap_adjacent_indexed_(MatrixData& m, MatrixData& ri,
                                               Int i);

        // Relabel row entries of every column by `map` (r -> map[r]); re-sorts
        // each column (an arbitrary relabel breaks sortedness). Columns are not
        // reordered. (= left-multiply by the permutation matrix.)
        static void relabel_rows_(MatrixData& m,
                                  const std::vector<size_t>& map);

        // Relaxed algebraic check for warm-start ablations that do not
        // re-triangularize V: R is reduced and D V == R (over Z_2). It does not
        // require V upper-triangular and therefore does not certify persistence
        // pairings.
        bool is_reduced_consistent() const;

        // Total non-zeros (sum of column sizes) of a column-stored matrix.
        static size_t matrix_nnz_(const MatrixData& m);

        // Copy a plain vector-of-vectors boundary matrix into the at-rest
        // MatrixData (SBO columns). Used by the convenience ctor above.
        static MatrixData to_matrix_data_(const std::vector<std::vector<Int>>& d)
        {
            MatrixData out(d.size());
            for(size_t i = 0; i < d.size(); ++i)
                out[i].assign(d[i].begin(), d[i].end());
            return out;
        }

        const MatrixData& get_D() const
        {
            return d_data;
        }

        const MatrixData& get_V() const
        {
            return v_data;
        }

        const MatrixData& get_R() const
        {
            return r_data;
        }

        size_t filtration_index(size_t matrix_idx) const
        {
            return dualize() ? size() - matrix_idx - 1 : matrix_idx;
        }

        bool is_R_column_zero(size_t col_idx) const { return r_is_zero(col_idx); }
        bool is_V_column_zero(size_t col_idx) const { return v_col(col_idx).empty(); }

        // Column-form U solve (R u_c = D_c). WorkCol is the residual data
        // structure -- any of the four ColumnRepr types; the driver picks it
        // from col_repr_.
        template<class WorkCol>
        IntSparseColumn compute_u_column(size_t col_idx, WorkCol& residual) const;
        // Convenience overload for single-column callers: allocates a fresh residual
        IntSparseColumn compute_u_column(size_t col_idx) const
        {
            BitTreeColumn<Int_> residual;
            residual.reserve(scratch_size_());   // holds rows of D and R
            return compute_u_column(col_idx, residual);
        }
        void compute_u_from_v(dim_type dim, size_t n_threads=1, bool verbose=false);

        template<class WorkCol>
        IntSparseColumn compute_u_column_1(size_t col_idx, WorkCol& residual) const;
        // Convenience overload for single-column callers: allocates a fresh residual
        IntSparseColumn compute_u_column_1(size_t col_idx) const
        {
            BitTreeColumn<Int_> residual;
            residual.reserve(n_cols_total());
            return compute_u_column_1(col_idx, residual);
        }
        void compute_u_from_v_1(dim_type dim, size_t n_threads=1, bool verbose=false);

        // Shared entry gate of the U-from-V solvers: reconstruct the at-rest
        // R/V from the kept working form of the fused reduce (no-op otherwise)
        // and fail on the calling thread -- the per-column checks throw inside
        // worker std::threads, which would call std::terminate.
        void require_v_for_u_solve_(const char* what)
        {
            materialize_from_working_();
            if (not is_reduced)
                throw std::runtime_error(std::string(what) + ": decomposition is not reduced, call reduce() first");
            if (not has_matrix_v())
                throw std::runtime_error(std::string(what)
                        + " is not available: V was not computed. U is solved from V, "
                        "so reduce with compute_v=True first. If this decomposition came "
                        "from the fused diagram-only reduce (oin.reduce with n_threads > 1 "
                        "and compute_v=False), the reduced columns were freed after "
                        "extracting pivots; re-reduce with compute_v=True or use the "
                        "classic Decomposition(fil) + reduce() path.");
        }

        // Row-form U primitives. Solves (row r of U) V = e_r^T in
        // residual style against V^T (lower unit-triangular, forward
        // substitution). Each row solve is independent and writes its
        // row directly into u_data_t -- no col->row stage is needed.
        // Caller must build vt_data once via
        // MatrixTraits::col_to_row_format_parallel restricted to the
        // dim of interest, and pass it in.
        //
        // cmp_op direction depends on dualize x walker direction:
        //   hom (dualize=false), increase_death walker:
        //     cmp_op(piv_value, bound) = (piv_value > bound)  ["above"]
        //   coh (dualize=true), decrease_birth walker:
        //     cmp_op(piv_value, bound) = (piv_value < bound)  ["below"]
        // Negate flips both directions; not yet supported.
        template<class WorkCol, typename Real, typename ValueAt, typename CmpOp>
        IntSparseColumn compute_u_row_bounded(size_t row_idx,
                                              const MatrixData& vt_data,
                                              Real value_bound,
                                              ValueAt&& value_at,
                                              CmpOp&& cmp_op,
                                              WorkCol& residual) const;

        // Convenience overload for single-row callers: allocates a fresh residual
        template<typename Real, typename ValueAt, typename CmpOp>
        IntSparseColumn compute_u_row_bounded(size_t row_idx,
                                              const MatrixData& vt_data,
                                              Real value_bound,
                                              ValueAt&& value_at,
                                              CmpOp&& cmp_op) const
        {
            BitTreeColumn<Int_> residual;
            residual.reserve(n_cols_total());
            return compute_u_row_bounded(row_idx, vt_data, value_bound,
                                         std::forward<ValueAt>(value_at),
                                         std::forward<CmpOp>(cmp_op), residual);
        }

        // Parallel partial-rows driver. Builds vt_data internally for
        // `dim`, then runs n_threads row solves on the rows list.
        // u_data_t is sized to v_data.size() if not already; only the
        // rows[i] slots are written. cmp_op is shared across rows
        // (same direction; see table above).
        template<typename Real, typename ValueAt, typename CmpOp>
        void compute_partial_u_rows(const std::vector<size_t>& rows,
                                    const std::vector<Real>& bounds,
                                    dim_type dim,
                                    ValueAt&& value_at,
                                    CmpOp&& cmp_op,
                                    size_t n_threads = 1,
                                    bool verbose = false);

        // Full-rows pass: same machinery but with rows = entire dim
        // and cmp_op = never_stop. Equivalent to compute_u_from_v_1
        // for the dim, but produces u_data_t directly without a
        // col->row conversion.
        template<typename Real, typename ValueAt>
        void compute_full_u_rows(dim_type dim,
                                 ValueAt&& value_at,
                                 size_t n_threads = 1,
                                 bool verbose = false);

        size_t range_start_(dim_type _dim) const;
        size_t range_end_(dim_type _dim) const;
    };

    template<class Matrix>
    bool are_matrix_columns_sorted(const Matrix& matrix_cols)
    {
        for(auto&& col: matrix_cols) {
            if (not std::is_sorted(col.begin(), col.end())) {
                for(auto e: col)
                    std::cerr << "NOT SORTED: " << e << std::endl;
                return false;
            }
        }
        return true;
    }

    template<class Matrix>
    bool is_matrix_reduced(const Matrix& matrix_cols)
    {
        using Int = typename Matrix::value_type::value_type;
        std::unordered_set<Int> lowest_ones;

        for(auto&& col: matrix_cols) {
            if (is_zero(col))
                continue;
            Int lo = low(col);
            if (lowest_ones.count(lo))
                return false;
            else
                lowest_ones.insert(lo);
        }
        return true;
    }

    template<class Matrix>
    bool do_rows_and_columns_match(const Matrix& matrix_cols, const Matrix& matrix_rows)
    {
        if (matrix_cols.empty())
            return matrix_rows.empty();

        std::set<std::pair<size_t, size_t>> e_rows, e_cols;

        for(size_t col_idx = 0; col_idx < matrix_cols.size(); ++col_idx)
            for(auto row_idx: matrix_cols[col_idx])
                e_cols.emplace(static_cast<size_t>(row_idx), col_idx);

        for(size_t row_idx = 0; row_idx < matrix_rows.size(); ++row_idx)
            for(auto col_idx: matrix_rows[row_idx])
                e_rows.emplace(row_idx, static_cast<size_t>(col_idx));

        return e_cols == e_rows;
    }
    template<class Int>
    bool VRUDecomposition<Int>::sanity_check(const MatrixData& d_provided)
    {
        bool verbose = true;
        // Keep-working decompositions hold R/V only in the working form; build the
        // at-rest matrices this check reads.
        materialize_from_working_();
        // D comes from the held d_data, or from the caller for the fused path.
        const MatrixData& d_use = has_d_data_ ? d_data : d_provided;
        if (not has_d_data_ and d_provided.empty()) {
            std::cerr << "sanity_check: this decomposition does not hold D; "
                         "pass it, e.g. dcmp.sanity_check(fil.boundary_matrix())" << std::endl;
            return false;
        }
        // R is reduced
        if (not is_matrix_reduced(r_data)) {
            std::cerr << "sanity_check: R not reduced!" << std::endl;
            return false;
        }
        if (verbose) std::cerr << "R reduced" << std::endl;

        // R is sorted
        if (not are_matrix_columns_sorted(r_data)) {
            std::cerr << "sanity_check: R not sorted!" << std::endl;
            return false;
        }
        if (verbose) std::cerr << "R sorted" << std::endl;

        // V is sorted
        if (not are_matrix_columns_sorted(v_data)) {
            std::cerr << "sanity_check: V not sorted!" << std::endl;
            return false;
        }
        if (verbose) std::cerr << "V sorted" << std::endl;

        // U is sorted
        if (has_matrix_u() and not are_matrix_columns_sorted(u_data_t)) {
            std::cerr << "sanity_check: U not sorted!" << std::endl;
            return false;
        }
        if (verbose) std::cerr << "U sorted" << std::endl;

        size_t n_simplices = r_data.size();

        // all matrices are square
        SparseMatrix<Int> dd(d_use, n_simplices, true);
        SparseMatrix<Int> rr(r_data, n_simplices, true);
        SparseMatrix<Int> uu(u_data_t, n_simplices, false);
        SparseMatrix<Int> vv(v_data, n_simplices, true);

        SparseMatrix<Int> ii = eye<Int>(n_simplices);

        SparseMatrix<Int> dv = mat_multiply_2(dd, vv);
        if (verbose) std::cerr << "DV computed" << std::endl;

        SparseMatrix<Int> uv = mat_multiply_2(uu, vv);
        if (verbose) std::cerr << "UV computed" << std::endl;

        if (not vv.is_upper_triangular()) {
            std::cerr << "V not upper-triangular" << std::endl;
            return false;
        }
        if (verbose) std::cerr << "V upper-triangular" << std::endl;

        if (has_matrix_u() and not uu.is_upper_triangular()) {
            std::cerr << "U not upper-triangular" << std::endl;
            return false;
        }
        if (verbose) std::cerr << "U upper-triangular" << std::endl;

        dv.compute_cols();

        for(size_t i = 0; i < rr.n_cols(); ++ i) {
            if (rr.col(i) != dv.col(i)) {
                std::cerr << "R = " << rr << std::endl;
                std::cerr << "D = " << dd << std::endl;
                std::cerr << "V = " << vv << std::endl;
                std::cerr << "U = " << uu << std::endl;
                std::cerr << "R != DV" << std::endl;
                return false;
            }
        }

        if (verbose) std::cerr << "R = DV" << std::endl;


        //if (uv != ii) {
        //    std::cerr << "uv: " << uv.sanity_check() << std::endl;
        //    std::cerr << "ii: " << ii.sanity_check() << std::endl;
        //    std::cerr << "UV != I" << std::endl;
        //    return false;
        //}
        //if (verbose) std::cerr << "UV = I" << std::endl;
        return true;
    }

    template<class Int>
    int VRUDecomposition<Int>::is_column_elz(size_t col_idx) const
    {
        assert(has_matrix_v());
        bool is_death = not is_R_column_zero(col_idx);
        for(auto row_idx : v_data[col_idx]) {
            if (row_idx == static_cast<Int>(col_idx))
                continue;
            // we added column that was eventually zeroed
            if (is_R_column_zero(row_idx))
                return 0;
            // in the ELZ reduction, this column would not be added: it's low is higher than ours,
            // so it does not kill anything
            if (is_death and r_data[col_idx].back() > r_data[row_idx].back())
                return 0;
        }
        return 1;
    }

    template<class Int>
    bool VRUDecomposition<Int>::is_elz(int n_threads) const
    {
        if (not has_matrix_v()) {
            throw std::runtime_error("VRUDecomposition: cannot check ELZ without V matrix");
        }

        size_t n_cols = r_data.size();

        // Don't use multithreading if too few columns
        if (n_threads == 1 or n_cols < static_cast<size_t>(8 * n_threads)) {
            // Serial version
            for (size_t col_idx = 0; col_idx < n_cols; ++col_idx) {
                if (not is_column_elz(col_idx)) {
                    return false;
                }
            }
            return true;
        }

        // Parallel version
        std::atomic<bool> found_violator{false};

        tf::Executor executor(n_threads);
        tf::Taskflow taskflow;

        taskflow.for_each_index(size_t(0), n_cols, size_t(1),
            [this, &found_violator](size_t col_idx) {
                // Check flag before processing each column
                if (found_violator.load(std::memory_order_relaxed)) {
                    return;
                }

                if (not is_column_elz(col_idx)) {
                    found_violator.store(true, std::memory_order_relaxed);
                }
            });

        executor.run(taskflow).wait();

        return !found_violator.load();
    }

    template<class Int>
    size_t VRUDecomposition<Int>::n_elz_violators(int n_threads) const
    {
        size_t result = 0;
        for(dim_type d = 0; d < _dim_first.size(); ++ d) {
            result += n_elz_violators_in_dim(d, n_threads);
        }
        return result;
    }


    template<class Int>
    size_t VRUDecomposition<Int>::n_elz_violators_in_dim(dim_type dim, int n_threads) const
    {
        if (not has_matrix_v()) {
            throw std::runtime_error("VRUDecomposition: cannot check ELZ without V matrix");
        }

        auto _dim = _dim_from_dim(dim);

        size_t start_idx = _dim_first.at(_dim);
        size_t end_idx = _dim_last.at(_dim) + 1;

        size_t n_cols_to_check = end_idx - start_idx;

        // Don't use multithreading if too few columns
        if (n_threads == 1 or n_cols_to_check < static_cast<size_t>(8 * n_threads)) {
            // Serial version
            size_t count = 0;
            for (size_t col_idx = start_idx; col_idx < end_idx; ++col_idx) {
                if (!is_column_elz(col_idx)) {
                    count++;
                }
            }
            return count;
        }

        // Parallel version - each thread maintains its own counter
        std::vector<size_t> thread_counts(n_threads, 0);

        tf::Executor executor(n_threads);
        tf::Taskflow taskflow;

        // Calculate chunk size for each thread
        size_t chunk_size = (n_cols_to_check + n_threads - 1) / n_threads;

        for (int tid = 0; tid < n_threads; ++tid) {
            taskflow.emplace([this, tid, start_idx, end_idx, chunk_size, &thread_counts]() {
                size_t thread_start = start_idx + tid * chunk_size;
                size_t thread_end = std::min(thread_start + chunk_size, end_idx);

                size_t local_count = 0;
                for (size_t col_idx = thread_start; col_idx < thread_end; ++col_idx) {
                    if (!is_column_elz(col_idx)) {
                        local_count++;
                    }
                }
                thread_counts[tid] = local_count;
            });
        }

        executor.run(taskflow).wait();

        // Sum up counts from all threads
        size_t total_count = 0;
        for (size_t count : thread_counts) {
            total_count += count;
        }

        return total_count;
    }

    // return the beginning of interesting range
    // if dim > top dimensions, use all dimensions except 0 for homology
    template<class Int>
    size_t VRUDecomposition<Int>::range_start_(dim_type _dim) const
    {
        if (_dim < n_dims() and _dim >= 0)
            return _dim_first[_dim];
        // in cohomology the matrix starts with the (zero) top-dimensional
        // block, so the whole matrix is the range (see range_end_); so it is
        // for a raw matrix (a single block)
        if (dualize() or n_dims() <= 1)
            return 0;
        // in homology, boundary of vertices is empty, we should start from dim 1
        return _dim_first[1];
    }

    // return the end of interesting range
    // if dim > top dimensions, the range runs to the end of the matrix. In
    // cohomology the matrix-space blocks are reversed (set_dims_): the top
    // dimension comes first and the vertices last, so stopping one block early
    // skipped the vertex coboundaries, which can violate ELZ after a
    // manipulation. The top-dimensional block is zero there and costs nothing.
    template<class Int>
    size_t VRUDecomposition<Int>::range_end_(dim_type _dim) const
    {
        if (_dim < n_dims() and _dim >= 0)
            return _dim_last[_dim] + 1;
        return _dim_last.back() + 1;
    }

    template<class Int>
    void VRUDecomposition<Int>::set_is_elz_flag(dim_type _dim, bool new_value)
    {
        if (_dim != k_all_dims) {
            is_elz_in_dim_[_dim] = new_value;
        } else {
            for(dim_type d = 0; d < _dim_first.size(); ++d) {
                is_elz_in_dim_[d] = new_value;
            }
        }
    }

    template<class Int>
    void VRUDecomposition<Int>::restore_elz(dim_type dim, bool v_only, bool verbose, int n_threads)
    {
        (void)n_threads;
        if (has_tombstones())
            throw std::runtime_error(
                    "restore_elz: tombstoned decompositions are "
                    "benchmark-only");
        // The restore reads and rewrites the at-rest R/V columns; reconstruct
        // them from the kept working form of the fused reduce first (no-op
        // otherwise). Without this, the has_matrix_v gate passes on a
        // keep-working decomposition and the loop below indexes empty matrices.
        materialize_from_working_();
        if (not has_matrix_v()) {
            throw std::runtime_error("VRUDecomposition: cannot restore ELZ without V matrix");
        }

        [[maybe_unused]] size_t n_violators = 0;   // read only by IC, which may be compiled out
        // Keep the all-dims sentinel out of the dualize remap: _dim_from_dim
        // maps k_all_dims to n_dims() when dualize (size_t wrap-around), and
        // set_is_elz_flag would then record key n_dims() -- one that no checker
        // (compute_partial_u_rows & co read keys 0..n_dims()-1) ever consults,
        // so a successful all-dims restore looked like no restore at all.
        // range_start_/range_end_ treat k_all_dims and n_dims() identically
        // (both take the all-dims branch), so the restored columns are the same.
        const auto _dim = (dim == k_all_dims) ? k_all_dims : _dim_from_dim(dim);
        const size_t range_start_idx = range_start_(_dim);
        const size_t range_end_idx = range_end_(_dim);

        if (verbose) { IC(dim, range_start_idx, range_end_idx); }

        if (v_data.size() != r_data.size() or range_end_idx > r_data.size())
            throw std::runtime_error("restore_elz: R has " + std::to_string(r_data.size())
                    + " columns, V has " + std::to_string(v_data.size())
                    + ", the dimension blocks end at column " + std::to_string(range_end_idx));
        if (has_matrix_u() and u_data_t.size() != v_data.size())
            throw std::runtime_error("restore_elz: U^T has " + std::to_string(u_data_t.size())
                    + " rows, V has " + std::to_string(v_data.size()) + " columns");

        // The ELZ factors have a unit upper-triangular V, and the undo walk
        // relies on it; reject any other V before changing anything. V is block
        // diagonal by dimension, so the undone columns lie in the range too (the
        // kernel still checks each one it undoes).
        for (size_t c = range_start_idx; c < range_end_idx; ++c)
            if (v_data[c].empty() or v_data[c].back() != static_cast<Int>(c))
                throw std::runtime_error("restore_elz: V is not unit upper-triangular (column "
                        + std::to_string(c) + "); a warm start keeps V triangular only with "
                        "params.warm_starts.ensure_v_triangular or params.warm_starts.use_clearing");

        Timer timer;

        // Rewritten columns make any row index stale, also after an interrupt
        // that leaves earlier columns restored.
        bool changed = false;
        try {
            dispatch_r_traits_(col_repr_, [&](auto tag) {
                using RTraits = typename decltype(tag)::type;
                // one pair of working columns for the whole pass; V indices are
                // below v_data.size(), R indices below n_rows
                detail::ManipulationScratch<RTraits> scratch(scratch_size_());
                std::vector<Int> kept_v;
                std::vector<Int> undone;
                MatrixData* u_data_t_ptr = has_matrix_u() ? &u_data_t : nullptr;
                size_t work = 0;

                for (size_t current_col = range_start_idx; current_col < range_end_idx; ++current_col) {
                    const size_t n_fixes = restore_elz_column_at_rest<RTraits>(r_data, v_data, u_data_t_ptr,
                            current_col, v_only, scratch.v_work, scratch.r_work, kept_v, undone, work);
                    n_violators += n_fixes;
                    changed = changed or n_fixes > 0;

                    if (work >= restore_elz_poll_work) {
                        work = 0;
                        if (oineus::interrupted())
                            throw oineus::interrupted_exception{};
                    }
                }
            });
        } catch (...) {
            if (changed)
                invalidate_dynamic_();
            throw;
        }
        if (changed)
            invalidate_dynamic_();

        set_is_elz_flag(_dim, true);

        if (verbose) { IC(n_violators, size(), timer.elapsed()); }
    }

    template<class Int>
    void VRUDecomposition<Int>::reduce(const ReductionParams& params_in)
    {
        CALI_CXX_MARK_FUNCTION;

        if (has_tombstones())
            throw std::runtime_error(
                    "reduce: tombstoned decompositions are benchmark-only");
        invalidate_dynamic_();   // R, V are rebuilt; any row index is now stale
        timings_.reset();

        ReductionParams params = params_in;
        if (not clearing_applies_())
            params.use_clearing = false;

        // Record the working-column repr so a later compute_u_* uses the same
        // residual data structure (not a hardcoded BitTree).
        col_repr_ = params.advanced.col_repr;

        if (r_data.empty()) {
            is_reduced = true;
            return;
        }

        if (params.n_threads > 1 and params.compute_u)
            throw std::runtime_error("Cannot compute U matrix in parallel");

        // Serial + no clearing already produces ELZ, so restore_elz is ignored there.
        const bool serial_without_clearing = (params.n_threads == 1 && !params.use_clearing);
        if (not params.advanced.dims_to_restore_elz.empty() and not params.compute_v and not serial_without_clearing)
            throw std::runtime_error("Cannot restore ELZ during reduction without V matrix");

        if (params.n_threads == 1)
            reduce_serial(params);
        else if (params.compute_v)
            reduce_parallel_rv(params);
        else
            reduce_parallel_r_only(params);
    }

    // ---- working-column dispatchers: pick WorkCol from params.advanced.col_repr ----

    template<class Int>
    void VRUDecomposition<Int>::reduce_serial(const ReductionParams& params)
    {
        switch (params.advanced.col_repr) {
            case ColumnRepr::Set:     reduce_serial_impl<SetRTraits>(params); break;
            case ColumnRepr::Heap:    reduce_serial_impl<HeapRTraits>(params); break;
            case ColumnRepr::Full:    reduce_serial_impl<FullRTraits>(params); break;
            case ColumnRepr::BitTree: reduce_serial_impl<BitTreeRTraits>(params); break;
        }
    }

    template<class Int>
    void VRUDecomposition<Int>::reduce_parallel_r_only(const ReductionParams& params)
    {
        switch (params.advanced.col_repr) {
            case ColumnRepr::Set:     reduce_parallel_r_only_impl<SetRTraits>(params); break;
            case ColumnRepr::Heap:    reduce_parallel_r_only_impl<HeapRTraits>(params); break;
            case ColumnRepr::Full:    reduce_parallel_r_only_impl<FullRTraits>(params); break;
            case ColumnRepr::BitTree: reduce_parallel_r_only_impl<BitTreeRTraits>(params); break;
        }
    }

    template<class Int>
    void VRUDecomposition<Int>::reduce_parallel_rv(const ReductionParams& params)
    {
        switch (params.advanced.col_repr) {
            case ColumnRepr::Set:     reduce_parallel_rv_impl<SetRVTraits>(params); break;
            case ColumnRepr::Heap:    reduce_parallel_rv_impl<HeapRVTraits>(params); break;
            case ColumnRepr::Full:    reduce_parallel_rv_impl<FullRVTraits>(params); break;
            case ColumnRepr::BitTree: reduce_parallel_rv_impl<BitTreeRVTraits>(params); break;
        }
    }

    template<class Int>
    template<class RTraits>
    void VRUDecomposition<Int>::reduce_serial_impl(const ReductionParams& params)
    {
        CALI_CXX_MARK_FUNCTION;

        // If clearing is off, serial reduction is already ELZ and restore_elz is ignored.
        if (not params.advanced.dims_to_restore_elz.empty() and params.use_clearing and not params.compute_v) {
            throw std::runtime_error("Cannot restore ELZ during serial reduction without V matrix");
        }

        Timer timer_reduction;

        using MatrixTraits = RTraits;

        ThreadStats stats {0};
        int n_cleared = 0;

        std::unordered_set<Int> cleared_cols;

        if (params.compute_v)
            v_data = MatrixTraits::eye(size());

        if (params.compute_u)
            u_data_t = MatrixTraits::eye(size());

        // D matrix empty, nothing to do
        if (r_data.empty()) {
            is_reduced = true;
            return;
        }

        _pivots = std::vector<Int>(n_rows, -1);

        // homology: go from top dimension to 0, to make clearing possible
        // cohomology: the opposite
        // NB: _dim_first, _dim_last were reversed in ctor for cohomology!
        // Reusable working columns, filled in place per column so dense
        // representations are sized once rather than reallocated per column.
        typename MatrixTraits::CachedColumn cached_r_col;
        typename MatrixTraits::CachedColumn cached_v_col;
        MatrixTraits::reserve(cached_r_col, n_rows);
        if (params.compute_v)   // V indices are column indices
            MatrixTraits::reserve(cached_v_col, size());

        for(int dim = _dim_first.size() - 1; dim >= 0; --dim) {
            for(Int i = _dim_first[dim]; i <= _dim_last[dim]; ++i) {
                if (params.use_clearing and not is_zero(r_data[i])) {
                    // simplex i is pivot -> i is positive -> its column is 0
                    if (_pivots[i] >= 0) {
                        r_data[i].clear();
                        n_cleared++;
                        // U. Bauer's trick to get a valid V column for cleared columns
                        if (params.compute_v) {
                            v_data[i] = r_data[_pivots[i]];
                        }
                        continue;
                    }
                }

                MatrixTraits::load_to_cache(r_data[i], cached_r_col);

                if (params.compute_v) {
                    MatrixTraits::load_to_cache(v_data[i], cached_v_col);
                }

                while(not MatrixTraits::is_zero(cached_r_col)) {

                    Int& pivot = _pivots[MatrixTraits::low(cached_r_col)];

                    if (pivot == -1) {
                        pivot = i;
                        break;
                    } else {

#ifdef OINEUS_GATHER_ADD_STATS
                        stats.r_column_summand_sizes[{MatrixTraits::r_column_size(r_data[pivot]), MatrixTraits::r_column_size(cached_r_col)}]++;
#endif
                        Timer addition_timer;
                        MatrixTraits::add_to_cached(r_data[pivot], cached_r_col);
                        ++timings_.n_column_additions_r;

                        if (params.compute_v) {
#ifdef OINEUS_GATHER_ADD_STATS
                            stats.v_column_summand_sizes[{MatrixTraits::v_column_size(v_data[pivot]), MatrixTraits::v_column_size(cached_v_col)}]++;
#endif
                            MatrixTraits::add_to_cached(v_data[pivot], cached_v_col);
                            ++timings_.n_column_additions_v;
                        }
                        timings_.elapsed_column_additions
                                += addition_timer.elapsed();

                        if (params.compute_u)
                            u_data_t[pivot].push_back(i);
                    }

                    if (i % 1000 == 0 && oineus::interrupted())
                        throw oineus::interrupted_exception{};
                } // reduction loop
                MatrixTraits::load_from_cache(cached_r_col, r_data[i]);
                if (params.compute_v)
                    MatrixTraits::load_from_cache(cached_v_col, v_data[i]);
            } // loop over columns in fixed dimension
        } // loop over dimensions

        // Serial reduces in place: no prepare / copy_back / copy_pivots phases.
        timings_.reduce = timer_reduction.elapsed();

        // Serial reduction with clearing off produces ELZ by construction.
        if (not params.use_clearing) {
            set_is_elz_flag(k_all_dims, true);
        }

        if (params.advanced.dims_to_restore_elz.size() > 0 and params.use_clearing) {
            Timer timer_restore;
            for(auto dim : params.advanced.dims_to_restore_elz) {
                if (dim >= dim_first.size())
                    continue;
                restore_elz(dim, false, params.verbose, 1);
            }
            timings_.restore_elz = timer_restore.elapsed();
        }

        if (params.verbose) {
            std::cerr << "reduce_serial, matrix_size = " << r_data.size()
                      << ", use_clearing = " << params.use_clearing
                      << ", n_cleared = " << n_cleared
                      << ", reduction elapsed: " << timings_.reduce
                      << ", restore_elz elapsed: " << timings_.restore_elz
                      << ", total elapsed: " << timings_.reduction_total()
                      << std::endl;
        }

        is_reduced = true;
    }

    // ===================================================================
    // Decomposition manipulation: shared helpers
    // ===================================================================

    template<class Int>
    void VRUDecomposition<Int>::check_manip_preconditions_(const char* who) const
    {
        // Homology and cohomology are both fine: the manipulation methods are
        // generic R = D V maintenance in MATRIX-index space. For cohomology
        // (dualize), the matrix stores the antitransposed boundary in reversed
        // filtration order, the dimension blocks are _dim_first/_dim_last
        // (matrix space), and the caller must give the permutation in matrix
        // space (= reversal-conjugate of a filtration reorder). diagram() maps
        // matrix indices back via index_in_filtration(., dualize()).
        if (not is_reduced)
            throw std::runtime_error(std::string(who) + ": decomposition must be reduced first");
        // The manipulation API operates on the at-rest R, V, AND the original
        // boundary D (e.g. transpose reads d_data[i+1]). The fused reduce path
        // (oin.reduce / the optimizer) builds R directly from the filtration and
        // never retains D (has_d_data_ == false, set by set_dims_), and its
        // keep-working state leaves r_data/v_data unmaterialized too. Without this
        // guard those methods index an empty d_data and crash. has_working_rv_ is
        // always accompanied by has_d_data_ == false, so this single check covers
        // every fused state; materializing R/V would not help because D is gone.
        if (not has_d_data_)
            throw std::runtime_error(std::string(who) + ": the original boundary matrix D is "
                    "required, but this decomposition came from the fused reduce path (oin.reduce / "
                    "TopologyOptimizer), which does not retain D. Rebuild it with the classic "
                    "Decomposition(fil) + reduce(params) path to use decomposition manipulation.");
        if (not has_matrix_v())
            throw std::runtime_error(std::string(who) + ": V matrix is required (reduce with compute_v = true)");
        // A manipulation reorders cells, which index both the rows and the
        // columns; on a non-square matrix the relabeled rows overrun R, V or D.
        if (n_rows != r_data.size())
            throw std::runtime_error(std::string(who) + ": manipulations need a square boundary "
                    "matrix (rows and columns index the same cells), but it has "
                    + std::to_string(n_rows) + " rows and " + std::to_string(r_data.size())
                    + " columns");
    }

    template<class Int>
    std::vector<size_t> VRUDecomposition<Int>::invert_perm(const std::vector<size_t>& p)
    {
        std::vector<size_t> inv(p.size(), p.size());
        for(size_t i = 0; i < p.size(); ++i) {
            if (p[i] >= p.size() or inv[p[i]] != p.size())
                throw std::runtime_error("invert_perm: argument is not a permutation");
            inv[p[i]] = i;
        }
        return inv;
    }

    template<class Int>
    void VRUDecomposition<Int>::validate_permutation_(const std::vector<size_t>& p, size_t n, const char* who)
    {
        if (p.size() != n)
            throw std::runtime_error(std::string(who) + ": permutation size mismatch");
        std::vector<char> seen(n, 0);
        for(size_t e : p) {
            if (e >= n)
                throw std::runtime_error(std::string(who) + ": permutation entry out of range");
            if (seen[e])
                throw std::runtime_error(std::string(who) + ": permutation has duplicate entries");
            seen[e] = 1;
        }
    }

    template<class Int>
    std::vector<char> VRUDecomposition<Int>::lis_mask(const std::vector<size_t>& a)
    {
        const size_t n = a.size();
        std::vector<char> in_lis(n, 0);
        if (n == 0)
            return in_lis;
        std::vector<size_t> tails;          // tails[k] = index into a of the smallest tail of an increasing subseq of length k+1
        std::vector<size_t> prev(n, n);     // predecessor index in the reconstructed subsequence
        for(size_t idx = 0; idx < n; ++idx) {
            // strictly increasing: first tail whose value is >= a[idx]
            size_t lo = 0, hi = tails.size();
            while (lo < hi) {
                size_t mid = (lo + hi) / 2;
                if (a[tails[mid]] < a[idx]) lo = mid + 1;
                else hi = mid;
            }
            if (lo > 0)
                prev[idx] = tails[lo - 1];
            if (lo == tails.size())
                tails.push_back(idx);
            else
                tails[lo] = idx;
        }
        size_t k = tails.back();
        while (k != n) {
            in_lis[k] = 1;
            k = prev[k];
        }
        return in_lis;
    }

    template<class Int> void VRUDecomposition<Int>::reduce_column_with_pivots_(
            MatrixData& red, MatrixData& mir, size_t col,
            std::vector<Int>& pivots, long long& n_add_red,
            long long& n_add_mir)
    {
        double elapsed_column_additions = 0.0;
        dispatch_r_traits_(col_repr_, [&](auto tag) {
            using RTraits = typename decltype(tag)::type;
            detail::ManipulationScratch<RTraits> scratch(scratch_size_());
            reduce_column_with_pivots_<RTraits>(red, mir, col, pivots,
                                                scratch.r_work, scratch.v_work,
                                                n_add_red, n_add_mir,
                                                elapsed_column_additions);
        });
    }

    template<class Int> template<class RTraits>
    void VRUDecomposition<Int>::reduce_column_with_pivots_(
            MatrixData& red, MatrixData& mir, size_t col,
            std::vector<Int>& pivots, typename RTraits::CachedColumn& red_work,
            typename RTraits::CachedColumn& mir_work, long long& n_add_red,
            long long& n_add_mir, double& elapsed_column_additions)
    {
        RTraits::load_to_cache(red[col], red_work);
        RTraits::load_to_cache(mir[col], mir_work);
        // Standard left-to-right reduction of a single column against the
        // current pivot state. When col shares its low with an earlier pivot
        // column, add that column (and its mirror) and repeat; the low
        // strictly decreases each step, so this terminates.
        while (not RTraits::is_zero(red_work)) {
            Int lo = RTraits::low(red_work);
            Int piv = pivots[lo];
            if (piv == -1) {
                pivots[lo] = static_cast<Int>(col); // fresh pivot for this row
                break;
            }
            if (static_cast<size_t>(piv) == col) break; // already owns this low
            Timer addition_timer;
            RTraits::add_to_cached(red[piv], red_work);
            ++n_add_red;
            RTraits::add_to_cached(mir[piv], mir_work);
            ++n_add_mir;
            elapsed_column_additions += addition_timer.elapsed();
        }
        RTraits::load_from_cache(red_work, red[col]);
        RTraits::load_from_cache(mir_work, mir[col]);
    }

    template<class Int>
    typename VRUDecomposition<Int>::MatrixData
    VRUDecomposition<Int>::transpose_for_rows_(
            const MatrixData& matrix, int n_threads, size_t n_rows,
            MatrixTransposeStrategy transpose_strategy)
    {
        using ST = SimpleSparseMatrixTraits<Int, 2>;
        const Int rows = static_cast<Int>(n_rows);
        switch (transpose_strategy) {
            case MatrixTransposeStrategy::Auto:
                return ST::col_to_row_format_parallel(
                        matrix, n_threads, 0, matrix.size(), rows);
            case MatrixTransposeStrategy::Serial:
                return ST::col_to_row_format(
                        matrix, 0, matrix.size(), rows);
            case MatrixTransposeStrategy::Parallel:
                return ST::col_to_row_format_parallel(
                        matrix, n_threads, 0, matrix.size(), rows,
                        /*prefer_row_scatter=*/false,
                        /*allow_bucket=*/false);
            case MatrixTransposeStrategy::ParallelRow:
                return ST::col_to_row_format_parallel(
                        matrix, n_threads, 0, matrix.size(), rows,
                        /*prefer_row_scatter=*/true,
                        /*allow_bucket=*/false);
            case MatrixTransposeStrategy::Bucket:
                return ST::col_to_row_format_bucket(
                        matrix, n_threads, 0, matrix.size(), rows);
        }
        throw std::runtime_error("unknown matrix transpose strategy");
    }

    template<class Int>
    void VRUDecomposition<Int>::make_dynamic(
            int n_threads, MatrixTransposeStrategy transpose_strategy)
    {
        // Builds row-incidence indices from r_data/v_data/d_data, so it needs
        // the same at-rest, D-holding state as the rest of the manipulation
        // API. Without this a fused decomposition would silently build bogus
        // indices from empty matrices and set is_dynamic_ = true.
        check_manip_preconditions_("make_dynamic");
        auto build = [&](const MatrixData& m) -> MatrixData {
            MatrixData ri = transpose_for_rows_(
                    m, n_threads, n_rows, transpose_strategy);
            ri.resize(
                    n_rows); // one list per row, including trailing empty rows
            // Every transpose kernel visits columns in index order, so each row
            // list comes out sorted; a serial per-row sort here used to undo
            // most of the parallel speedup of the transpose.
            assert(std::all_of(ri.begin(), ri.end(), [](const auto& lst) {
                return std::is_sorted(lst.begin(), lst.end());
            }));
            return ri;
        };
        ri_r_ = build(r_data);
        ri_v_ = build(v_data);
        ri_d_ = build(d_data);
        dynamic_transpose_strategy_ = transpose_strategy;
        is_dynamic_ = true;
    }

    template<class Int>
    void VRUDecomposition<Int>::ensure_dynamic_(
            int n_threads, MatrixTransposeStrategy transpose_strategy)
    {
        if (not is_dynamic_
            or dynamic_transpose_strategy_ != transpose_strategy)
            make_dynamic(n_threads, transpose_strategy);
    }

    template<class Int> void VRUDecomposition<Int>::invalidate_dynamic_()
    {
        is_dynamic_ = false;
        ri_r_.clear();
        ri_v_.clear();
        ri_d_.clear();
        dynamic_transpose_strategy_ = MatrixTransposeStrategy::Auto;
    }

    template<class Int>
    bool VRUDecomposition<Int>::ri_contains_(const IntSparseColumn& lst, Int c)
    {
        return std::binary_search(lst.begin(), lst.end(), c);
    }

    template<class Int>
    void VRUDecomposition<Int>::ri_insert_(IntSparseColumn& lst, Int c)
    {
        auto it = std::lower_bound(lst.begin(), lst.end(), c);
        if (it == lst.end() or *it != c) lst.insert(it, c);
    }

    template<class Int>
    void VRUDecomposition<Int>::ri_remove_(IntSparseColumn& lst, Int c)
    {
        auto it = std::lower_bound(lst.begin(), lst.end(), c);
        if (it != lst.end() and *it == c) lst.erase(it);
    }

    template<class Int> template<class RTraits>
    void VRUDecomposition<Int>::col_add_indexed_(
            MatrixData& m, MatrixData& ri, size_t dst,
            const IntSparseColumn& src_col,
            typename RTraits::CachedColumn& work, IntSparseColumn& materialized,
            double& elapsed_column_additions)
    {
        RTraits::load_to_cache(m[dst], work);
        Timer addition_timer;
        RTraits::add_to_cached(src_col, work);
        elapsed_column_additions += addition_timer.elapsed();
        store_indexed_work_<RTraits>(m, ri, dst, work, materialized);
    }

    template<class Int> template<class RTraits>
    void VRUDecomposition<Int>::store_indexed_work_(
            MatrixData& m, MatrixData& ri, size_t dst,
            const typename RTraits::CachedColumn& work,
            IntSparseColumn& materialized)
    {
        RTraits::load_from_cache(work, materialized);

        const Int cdst = static_cast<Int>(dst);
        // Toggle row-incidence entries on the exact support delta. In
        // particular, HeapColumn is lazy internally, so a donor support is not
        // a sufficient description of the canonical result.
        auto old_it = m[dst].begin();
        auto new_it = materialized.begin();
        while (old_it != m[dst].end() or new_it != materialized.end()) {
            Int r;
            if (new_it == materialized.end()
                or (old_it != m[dst].end() and *old_it < *new_it)) {
                r = *old_it++;
            }
            else if (old_it == m[dst].end() or *new_it < *old_it) {
                r = *new_it++;
            }
            else {
                ++old_it;
                ++new_it;
                continue;
            }
            auto& lst = ri[static_cast<size_t>(r)];
            auto it = std::lower_bound(lst.begin(), lst.end(), cdst);
            if (it != lst.end() and *it == cdst)
                lst.erase(it);
            else
                lst.insert(it, cdst);
        }
        m[dst].swap(materialized);
    }

    template<class Int>
    void VRUDecomposition<Int>::col_swap_indexed_(MatrixData& m, MatrixData& ri,
                                                  size_t a, size_t b)
    {
        const Int ca = static_cast<Int>(a), cb = static_cast<Int>(b);
        for (Int r: m[a]) // rows in m[a] only move a -> b in ri
            if (not ri_contains_(ri[static_cast<size_t>(r)], cb)) {
                ri_remove_(ri[static_cast<size_t>(r)], ca);
                ri_insert_(ri[static_cast<size_t>(r)], cb);
            }
        for(Int r : m[b])                 // rows in m[b] only move b -> a in ri
            if (not ri_contains_(ri[static_cast<size_t>(r)], ca)) {
                ri_remove_(ri[static_cast<size_t>(r)], cb);
                ri_insert_(ri[static_cast<size_t>(r)], ca);
            }
        std::swap(m[a], m[b]);
    }

    template<class Int> void VRUDecomposition<Int>::col_swap_external_indexed_(
            MatrixData& m, MatrixData& ri, size_t col,
            IntSparseColumn& external)
    {
        const Int c = static_cast<Int>(col);
        for (Int r: m[col]) ri_remove_(ri[static_cast<size_t>(r)], c);
        for (Int r: external) ri_insert_(ri[static_cast<size_t>(r)], c);
        std::swap(m[col], external);
    }

    // Relabel one sorted index list under the cyclic move from -> to: indices
    // between from (exclusive) and to (inclusive) shift one step towards from,
    // and from becomes to. Entries outside [min, max] are untouched and the
    // list stays sorted. Returns the number of entries inside the moved range.
    template<class Int>
    size_t VRUDecomposition<Int>::relabel_cyclic_(IntSparseColumn& lst,
                                                  size_t from, size_t to)
    {
        const size_t lo = std::min(from, to);
        const size_t hi = std::max(from, to);
        auto first = std::lower_bound(lst.begin(), lst.end(),
                                      static_cast<Int>(lo));
        auto last = std::upper_bound(first, lst.end(), static_cast<Int>(hi));
        if (from < to) {
            if (first != last and *first == static_cast<Int>(from)) {
                for (auto it = first; std::next(it) != last; ++it)
                    *it = *std::next(it) - 1;
                *std::prev(last) = static_cast<Int>(to);
            }
            else {
                for (auto it = first; it != last; ++it) --*it;
            }
        }
        else {
            if (first != last and *std::prev(last) == static_cast<Int>(from)) {
                for (auto it = std::prev(last); it != first; --it)
                    *it = *std::prev(it) + 1;
                *first = static_cast<Int>(to);
            }
            else {
                for (auto it = first; it != last; ++it) ++*it;
            }
        }
        return static_cast<size_t>(std::distance(first, last));
    }

    // Columns from..to of m rotate. Every row list naming one of them is
    // relabelled once: the duplicate filter replaces a sort-unique of all
    // their entries (O(N) instead of O(N log N) per move). Visiting order is
    // irrelevant because each list is relabelled independently, and m itself
    // is only rotated after the loop.
    template<class Int>
    size_t VRUDecomposition<Int>::move_column_indexed_(MatrixData& m,
                                                       MatrixData& ri,
                                                       size_t from, size_t to,
                                                       detail::EpochMarks& marks)
    {
        if (from == to) return 0;
        const size_t lo = std::min(from, to);
        const size_t hi = std::max(from, to);
        marks.start(ri.size());
        size_t n_scanned = hi - lo + 1;
        for (size_t c = lo; c <= hi; ++c)
            for (Int r: m[c])
                if (marks.insert(static_cast<size_t>(r)))
                    n_scanned += relabel_cyclic_(ri[static_cast<size_t>(r)],
                                                 from, to);

        if (from < to)
            std::rotate(m.begin() + from, m.begin() + from + 1,
                        m.begin() + to + 1);
        else
            std::rotate(m.begin() + to, m.begin() + from, m.begin() + from + 1);
        return n_scanned;
    }

    // Rows from..to rotate: the transpose of move_column_indexed_.
    template<class Int>
    size_t VRUDecomposition<Int>::move_row_indexed_(MatrixData& m,
                                                    MatrixData& ri, size_t from,
                                                    size_t to,
                                                    detail::EpochMarks& marks)
    {
        if (from == to) return 0;
        const size_t lo = std::min(from, to);
        const size_t hi = std::max(from, to);
        marks.start(m.size());
        size_t n_scanned = hi - lo + 1;
        for (size_t r = lo; r <= hi; ++r)
            for (Int c: ri[r])
                if (marks.insert(static_cast<size_t>(c)))
                    n_scanned += relabel_cyclic_(m[static_cast<size_t>(c)],
                                                 from, to);

        if (from < to)
            std::rotate(ri.begin() + from, ri.begin() + from + 1,
                        ri.begin() + to + 1);
        else
            std::rotate(ri.begin() + to, ri.begin() + from,
                        ri.begin() + from + 1);
        return n_scanned;
    }

    template<class Int>
    void VRUDecomposition<Int>::row_swap_adjacent_indexed_(MatrixData& m, MatrixData& ri, Int i)
    {
        const Int j = i + 1;
        for(Int c : ri[static_cast<size_t>(i)])      // columns with row i only: relabel i -> j
            if (not ri_contains_(ri[static_cast<size_t>(j)], c)) {
                auto& col = m[static_cast<size_t>(c)];
                *std::lower_bound(col.begin(), col.end(), i) = j;
            }
        for(Int c : ri[static_cast<size_t>(j)])      // columns with row j only: relabel j -> i
            if (not ri_contains_(ri[static_cast<size_t>(i)], c)) {
                auto& col = m[static_cast<size_t>(c)];
                *std::lower_bound(col.begin(), col.end(), j) = i;
            }
        // rows i, j exchange their whole incidence sets
        std::swap(ri[static_cast<size_t>(i)], ri[static_cast<size_t>(j)]);
    }

    template<class Int>
    void VRUDecomposition<Int>::swap_adjacent_rows_(MatrixData& m, Int i)
    {
        const Int j = i + 1;
        for(auto& col : m) {
            auto it_i = std::lower_bound(col.begin(), col.end(), i);
            bool has_i = (it_i != col.end() and *it_i == i);
            auto it_j = std::lower_bound(col.begin(), col.end(), j);
            bool has_j = (it_j != col.end() and *it_j == j);
            if (has_i != has_j) {
                if (has_i) *it_i = j;   // i -> i+1; stays sorted (i+1 absent)
                else       *it_j = i;   // i+1 -> i; stays sorted (i absent)
            }
        }
    }

    // ===================================================================
    // Vineyards: adjacent transposition (Cohen-Steiner; Piekenbrock-Perea
    // Algorithm 6). Conjugation PRP swaps columns and rows i, i+1 of R, V, D;
    // the case-specific S column-adds restore the reduced/upper-triangular
    // invariants of R, V (D only conjugates -- the S factors cancel through
    // PP = I in D' = PDP).
    // ===================================================================

    template<class Int> void
    VRUDecomposition<Int>::transpose(size_t i, DecompositionManipStats& stats,
                                     const ReductionParams& params)
    {
        Timer total_timer;
        check_manip_preconditions_("transpose");
        const ColumnRepr column_repr
                = params.vineyards.col_repr.value_or(col_repr_);
        stats.vineyards.column_repr = column_repr;
        stats.vineyards.transpose_strategy
                = params.vineyards.transpose_strategy;
        if (stats.collect_nnz) {
            stats.vineyards.nnz_r_before = matrix_nnz_(r_data);
            stats.vineyards.nnz_v_before = matrix_nnz_(v_data);
        }
        dispatch_r_traits_(column_repr, [&](auto tag) {
            using RTraits = typename decltype(tag)::type;
            detail::ManipulationScratch<RTraits> scratch(scratch_size_());
            transpose_impl_<RTraits>(i, stats.vineyards, params.n_threads,
                                     params.vineyards.transpose_strategy,
                                     scratch);
        });
        if (stats.collect_nnz) {
            stats.vineyards.nnz_r_after = matrix_nnz_(r_data);
            stats.vineyards.nnz_v_after = matrix_nnz_(v_data);
        }
        stats.vineyards.elapsed_total += total_timer.elapsed();
        stats.refresh_legacy(stats.vineyards);
    }

    template<class Int> template<class RTraits>
    void VRUDecomposition<Int>::transpose_impl_(
            size_t i, VineyardsStats& stats, int n_threads,
            MatrixTransposeStrategy transpose_strategy,
            detail::ManipulationScratch<RTraits>& scratch)
    {
        check_manip_preconditions_("transpose");

        if (i + 1 >= n_rows)
            throw std::runtime_error("transpose: index out of range");

        // The two cells must be transposable: neither a face of the other.
        // sigma_{i+1} (later) cannot be a face of sigma_i; the only obstruction
        // is sigma_i being a face of sigma_{i+1} (row i present in D column
        // i+1).
        if (std::binary_search(d_data[i + 1].begin(), d_data[i + 1].end(),
                               static_cast<Int>(i)))
            throw std::runtime_error("transpose: cells are in a face relation "
                                     "and cannot be transposed");

        const bool builds_row_indices
                = not is_dynamic_
                  or dynamic_transpose_strategy_ != transpose_strategy;
        Timer row_index_timer;
        ensure_dynamic_(
                n_threads,
                transpose_strategy); // localizes conjugation to the cells' stars
        if (builds_row_indices) {
            stats.elapsed_row_index_build += row_index_timer.elapsed();
            ++stats.n_row_index_builds;
        }

        Timer timer;
        long long n_add_r = 0, n_add_v = 0, n_queries = 0;

        const bool pos_i = r_data[i].empty(); // i positive (creator)
        const bool pos_j = r_data[i + 1].empty(); // i+1 positive

        auto v_has_i_in_iplus1 = [&]() {
            ++n_queries;
            // V[i][i+1] != 0  <=>  column i+1 is in the row-i incidence list of
            // V
            return ri_contains_(ri_v_[i], static_cast<Int>(i + 1));
        };

        auto add_r = [&](size_t src, size_t dst) {
            col_add_indexed_<RTraits>(r_data, ri_r_, dst, r_data[src],
                                      scratch.r_work, scratch.r_materialized,
                                      stats.elapsed_column_additions);
            ++n_add_r;
        };
        auto add_v = [&](size_t src, size_t dst) {
            col_add_indexed_<RTraits>(v_data, ri_v_, dst, v_data[src],
                                      scratch.v_work, scratch.v_materialized,
                                      stats.elapsed_column_additions);
            ++n_add_v;
        };

        auto conjugate = [&]() {
            col_swap_indexed_(r_data, ri_r_, i, i + 1);
            col_swap_indexed_(v_data, ri_v_, i, i + 1);
            col_swap_indexed_(d_data, ri_d_, i, i + 1);
            row_swap_adjacent_indexed_(r_data, ri_r_, static_cast<Int>(i));
            row_swap_adjacent_indexed_(v_data, ri_v_, static_cast<Int>(i));
            row_swap_adjacent_indexed_(d_data, ri_d_, static_cast<Int>(i));
        };

        // R columns whose low may change = stars of rows i, i+1 (plus i, i+1).
        // Snapshot their lows now; recompute _pivots only for these afterward.
        std::vector<size_t> cand{i, i + 1};
        for (Int c: ri_r_[i]) cand.push_back(static_cast<size_t>(c));
        for (Int c: ri_r_[i + 1]) cand.push_back(static_cast<size_t>(c));
        std::sort(cand.begin(), cand.end());
        cand.erase(std::unique(cand.begin(), cand.end()), cand.end());
        std::vector<Int> cand_old_low(cand.size());
        for (size_t t = 0; t < cand.size(); ++t)
            cand_old_low[t] = r_data[cand[t]].empty() ? Int(-1)
                                                      : r_data[cand[t]].back();

        if (pos_i and pos_j) {
            // Case (+,+): both positive (births)
            if (v_has_i_in_iplus1()) add_v(i, i + 1);

            Int k = _pivots[i]; // column with low_R = i (death of birth i)
            Int l = _pivots[i + 1]; // column with low_R = i+1
            n_queries += 2;
            bool special = (k != -1) and (l != -1)
                           and std::binary_search(
                                   r_data[l].begin(), r_data[l].end(),
                                   static_cast<Int>(i)); // R[i,l] != 0
            ++n_queries;
            if (special) {
                if (k < l) {
                    add_r(k, l);
                    add_v(k, l);
                }
                else {
                    add_r(l, k);
                    add_v(l, k);
                }
            }
            conjugate();
        }
        else if (not pos_i and not pos_j) {
            // Case (-,-): both negative (deaths)
            if (v_has_i_in_iplus1()) {
                Int low_i = r_data[i].back();
                Int low_j = r_data[i + 1].back();
                add_r(i, i + 1);
                add_v(i, i + 1);
                conjugate();
                if (not(low_i
                        < low_j)) { // pivots collide after swap -> reduce again
                    add_r(i, i + 1);
                    add_v(i, i + 1);
                }
            }
            else {
                conjugate();
            }
        }
        else if (not pos_i and pos_j) {
            // Case (-,+): i negative, i+1 positive
            if (v_has_i_in_iplus1()) {
                add_r(i, i + 1);
                add_v(i, i + 1);
                conjugate();
                add_r(i, i + 1);
                add_v(i, i + 1);
            }
            else {
                conjugate();
            }
        }
        else {
            // Case (+,-): i positive, i+1 negative
            if (v_has_i_in_iplus1()) add_v(i, i + 1);
            conjugate();
        }

        // Incremental pivot update: only the candidate columns' lows can have
        // changed. Clear the stale entries they owned, then set their new lows.
        for (size_t t = 0; t < cand.size(); ++t)
            if (cand_old_low[t] >= 0
                and _pivots[cand_old_low[t]] == static_cast<Int>(cand[t]))
                _pivots[cand_old_low[t]] = -1;
        for (size_t c: cand)
            if (not r_data[c].empty())
                _pivots[r_data[c].back()] = static_cast<Int>(c);

        // U (= V^{-1} transposed) is now stale.
        if (not u_data_t.empty()) u_data_t.clear();
        for (auto& kv: is_elz_in_dim_) kv.second = false;

        stats.n_transpositions += 1;
        stats.n_column_additions_r += n_add_r;
        stats.n_column_additions_v += n_add_v;
        stats.n_queries += n_queries;
        // localized: columns actually visited (stars of rows i, i+1)
        stats.n_columns_scanned += static_cast<long long>(
                cand.size() + ri_v_[i].size() + ri_v_[i + 1].size()
                + ri_d_[i].size() + ri_d_[i + 1].size());
        stats.elapsed_transpose += timer.elapsed();
    }

    template<class Int> size_t
    VRUDecomposition<Int>::transpose_to(const std::vector<size_t>& new_to_old,
                                        DecompositionManipStats& stats,
                                        const ReductionParams& params)
    {
        Timer total_timer;
        check_manip_preconditions_("transpose_to");
        const size_t n = r_data.size();
        validate_permutation_(new_to_old, n, "transpose_to");

        const ColumnRepr column_repr
                = params.vineyards.col_repr.value_or(col_repr_);
        stats.vineyards.column_repr = column_repr;
        stats.vineyards.transpose_strategy
                = params.vineyards.transpose_strategy;
        if (stats.collect_nnz) {
            stats.vineyards.nnz_r_before = matrix_nnz_(r_data);
            stats.vineyards.nnz_v_before = matrix_nnz_(v_data);
        }
        // key[p] = target position of the cell currently at position p.
        // Initially position p holds old cell p, whose target is old_to_new[p].
        std::vector<size_t> key = invert_perm(new_to_old);

        // Insertion sort of key via adjacent transpositions: each cell sinks
        // left past the larger keys in front of it. Every swap removes one
        // inversion, so the count equals the Kendall tau distance, the
        // minimum for adjacent transpositions, and the driver's own work is
        // O(n + inversions). A bubble sort with full passes swaps the same set
        // of cell pairs, in a different order, and scans O(n * max leftward
        // displacement) positions. Vineyard updates depend on the order, so R,
        // V and the column-addition counts may differ from the bubble sort's.
        size_t count = 0;
        try {
            dispatch_r_traits_(column_repr, [&](auto tag) {
                using RTraits = typename decltype(tag)::type;
                detail::ManipulationScratch<RTraits> scratch(scratch_size_());
                for (size_t q = 1; q < n; ++q) {
                    if (q % 4096 == 0 && oineus::interrupted())
                        throw oineus::interrupted_exception{};
                    for (size_t p = q; p > 0 and key[p - 1] > key[p]; --p) {
                        if (count % 256 == 0 && oineus::interrupted())
                            throw oineus::interrupted_exception{};
                        transpose_impl_<RTraits>(
                                p - 1, stats.vineyards, params.n_threads,
                                params.vineyards.transpose_strategy, scratch);
                        std::swap(key[p - 1], key[p]);
                        ++count;
                    }
                }
            });
        }
        catch (...) {
            // R = DV stays valid, but for an intermediate order nobody recorded:
            // mark the decomposition unusable rather than silently wrong
            is_reduced = false;
            throw;
        }

        if (stats.collect_nnz) {
            stats.vineyards.nnz_r_after = matrix_nnz_(r_data);
            stats.vineyards.nnz_v_after = matrix_nnz_(v_data);
        }
        stats.vineyards.elapsed_total += total_timer.elapsed();
        stats.refresh_legacy(stats.vineyards);
        return count;
    }

    // ===================================================================
    // Moves (Busaryev; Piekenbrock-Perea 2.4) and move schedules (Alg 4/5).
    // A move repairs the affected columns once around one cyclic conjugation;
    // unlike vineyards, it does not maintain a valid decomposition at every
    // adjacent crossing inside the move.
    // ===================================================================

    template<class Int>
    void VRUDecomposition<Int>::move_right(size_t i, size_t j,
                                           DecompositionManipStats& stats,
                                           const ReductionParams& params)
    {
        Timer total_timer;
        check_move_preconditions_("move_right", params.move_schedules.kernel);
        const ColumnRepr column_repr
                = params.move_schedules.col_repr.value_or(col_repr_);
        stats.move_schedules.kernel = params.move_schedules.kernel;
        stats.move_schedules.column_repr = column_repr;
        stats.move_schedules.transpose_strategy
                = params.move_schedules.transpose_strategy;
        if (stats.collect_nnz) {
            stats.move_schedules.nnz_r_before = matrix_nnz_(r_data);
            stats.move_schedules.nnz_v_before = matrix_nnz_(v_data);
        }
        if (i != j) {
            dispatch_r_traits_(column_repr, [&](auto tag) {
                using RTraits = typename decltype(tag)::type;
                detail::ManipulationScratch<RTraits> scratch(scratch_size_());
                move_right_impl_<RTraits>(
                        i, j, stats.move_schedules, params.n_threads,
                        params.move_schedules, scratch);
            });
        }
        if (stats.collect_nnz) {
            stats.move_schedules.nnz_r_after = matrix_nnz_(r_data);
            stats.move_schedules.nnz_v_after = matrix_nnz_(v_data);
        }
        stats.move_schedules.elapsed_total += total_timer.elapsed();
        stats.refresh_legacy(stats.move_schedules);
    }

    template<class Int> template<class RTraits>
    void VRUDecomposition<Int>::move_right_impl_(
            size_t i, size_t j, MoveSchedulesStats& stats, int n_threads,
            const ReductionParams::MoveSchedules& moves,
            detail::ManipulationScratch<RTraits>& scratch)
    {
        check_manip_preconditions_("move_right");
        if (i == j) return;
        if (i > j) throw std::runtime_error("move_right requires i < j");
        if (j >= n_rows)
            throw std::runtime_error("move_right: index out of range");

        bool same_dim = false;
        for (size_t d = 0; d < _dim_first.size(); ++d) {
            const size_t lo = static_cast<size_t>(_dim_first[d]);
            const size_t hi = static_cast<size_t>(_dim_last[d]);
            if (lo <= i and i <= hi) {
                same_dim = lo <= j and j <= hi;
                break;
            }
        }
        if (not same_dim)
            throw std::runtime_error("move_right: indices must belong to the "
                                     "same dimension block");

        const auto transpose_strategy = moves.transpose_strategy;
        if (false) {
            // Retained intentionally for the move-vs-vineyard ablation: this
            // realizes one move as fully maintained adjacent transpositions.
            VineyardsStats vineyard_stats;
            for (size_t p = i; p < j; ++p)
                transpose_impl_<RTraits>(p, vineyard_stats, n_threads,
                                         transpose_strategy, scratch);
            stats.n_column_additions_r
                    += vineyard_stats.n_column_additions_r;
            stats.n_column_additions_v
                    += vineyard_stats.n_column_additions_v;
            stats.elapsed_column_additions
                    += vineyard_stats.elapsed_column_additions;
            stats.n_queries += vineyard_stats.n_queries;
            stats.n_columns_scanned += vineyard_stats.n_columns_scanned;
            stats.elapsed_row_index_build
                    += vineyard_stats.elapsed_row_index_build;
            stats.elapsed_move += vineyard_stats.elapsed_transpose;
            stats.n_moves += 1;
            return;
        }

        const bool builds_row_indices
                = not is_dynamic_
                  or dynamic_transpose_strategy_ != transpose_strategy;
        Timer row_index_timer;
        ensure_dynamic_(n_threads, transpose_strategy);
        if (builds_row_indices) {
            stats.elapsed_row_index_build += row_index_timer.elapsed();
            ++stats.n_row_index_builds;
        }
        Timer timer;
        long long n_add_r = 0, n_add_v = 0, n_queries = 0, n_scanned = 0;

        if (moves.kernel == MoveKernel::PaperCorrected) {
            // A raw matrix has no grading metadata to rule out crossing a
            // coface. Test direct incidence before touching the factors.
            const auto& cofaces = ri_d_[i];
            auto k = std::upper_bound(cofaces.begin(), cofaces.end(), Int(i));
            if (k != cofaces.end() && *k <= Int(j))
                throw std::runtime_error("move_right: cannot cross a coface");
        }

        // Algorithm 1: I is the row-i support of V restricted to [i, j].
        std::vector<size_t> columns_i;
        {
            const auto& row = ri_v_[i];
            auto first = std::lower_bound(row.begin(), row.end(),
                                          static_cast<Int>(i));
            auto last = std::upper_bound(first, row.end(), static_cast<Int>(j));
            for (auto it = first; it != last; ++it)
                columns_i.push_back(static_cast<size_t>(*it));
            n_queries += static_cast<long long>(columns_i.size());
            n_scanned += static_cast<long long>(columns_i.size());
        }
        if (columns_i.empty() or columns_i.front() != i)
            throw std::runtime_error("move_right: V is not upper unitriangular "
                                     "at the moved column");

        // J contains columns whose low lies in [i, j] and whose row i is
        // nonzero.
        std::vector<size_t> columns_j;
        for (Int c_int: ri_r_[i]) {
            const size_t c = static_cast<size_t>(c_int);
            ++n_queries;
            if (not r_data[c].empty()) {
                const Int low = r_data[c].back();
                if (static_cast<Int>(i) <= low and low <= static_cast<Int>(j))
                    columns_j.push_back(c);
            }
        }
        n_scanned += static_cast<long long>(ri_r_[i].size());

        // Snapshot every column whose low can change, so the pivot index can be
        // updated locally after the cyclic conjugation. Order is irrelevant:
        // after the move R is reduced, so no two candidates share a low.
        std::vector<size_t> candidates;
        candidates.reserve(j - i + 1 + columns_i.size() + columns_j.size());
        scratch.marks.start(n_rows);
        auto add_candidate = [&](size_t c) {
            if (scratch.marks.insert(c)) candidates.push_back(c);
        };
        for (size_t c = i; c <= j; ++c) add_candidate(c);
        for (size_t c: columns_i) add_candidate(c);
        for (size_t c: columns_j) add_candidate(c);
        for (size_t r = i; r <= j; ++r)
            for (Int c: ri_r_[r]) add_candidate(static_cast<size_t>(c));
        std::vector<Int> old_lows(candidates.size(), Int(-1));
        for (size_t k = 0; k < candidates.size(); ++k)
            if (not r_data[candidates[k]].empty())
                old_lows[k] = r_data[candidates[k]].back();

        // RestoreRight keeps a donor pair outside the matrices. When a lower
        // pivot is encountered, swapping the donor with the matrix column makes
        // the donor replacement O(1) at the column-container level.
        auto restore_right = [&](const std::vector<size_t>& columns)
                -> std::pair<IntSparseColumn, IntSparseColumn> {
            if (columns.empty()) return {};
            IntSparseColumn donor_r = r_data[columns.front()];
            IntSparseColumn donor_v = v_data[columns.front()];
            Int donor_low = donor_r.empty() ? Int(-1) : donor_r.back();
            for (size_t pos = 1; pos < columns.size(); ++pos) {
                const size_t c = columns[pos];
                const bool current_zero = r_data[c].empty();
                const Int current_low
                        = current_zero ? Int(-1) : r_data[c].back();
                const bool replace_donor
                        = current_low < donor_low
                          or (moves.kernel == MoveKernel::Legacy && current_zero);
                ++n_queries;
                if (replace_donor) {
                    col_swap_external_indexed_(r_data, ri_r_, c, donor_r);
                    col_swap_external_indexed_(v_data, ri_v_, c, donor_v);
                    col_add_indexed_<RTraits>(r_data, ri_r_, c, donor_r,
                                              scratch.r_work,
                                              scratch.r_materialized,
                                              stats.elapsed_column_additions);
                    col_add_indexed_<RTraits>(v_data, ri_v_, c, donor_v,
                                              scratch.v_work,
                                              scratch.v_materialized,
                                              stats.elapsed_column_additions);
                    donor_low = donor_r.empty() ? Int(-1) : donor_r.back();
                }
                else {
                    col_add_indexed_<RTraits>(r_data, ri_r_, c, donor_r,
                                              scratch.r_work,
                                              scratch.r_materialized,
                                              stats.elapsed_column_additions);
                    col_add_indexed_<RTraits>(v_data, ri_v_, c, donor_v,
                                              scratch.v_work,
                                              scratch.v_materialized,
                                              stats.elapsed_column_additions);
                }
                ++n_add_r;
                ++n_add_v;
                n_scanned += static_cast<long long>(donor_r.size()
                                                    + donor_v.size());
            }
            return {std::move(donor_r), std::move(donor_v)};
        };

        auto donors = restore_right(columns_i);
        (void)restore_right(columns_j);

        // Apply the cyclic conjugation once, without vineyard repairs at its
        // adjacent crossings.
        Timer perm_timer;
        n_scanned += static_cast<long long>(
                move_column_indexed_(r_data, ri_r_, i, j, scratch.marks));
        n_scanned += static_cast<long long>(
                move_column_indexed_(v_data, ri_v_, i, j, scratch.marks));
        n_scanned += static_cast<long long>(
                move_column_indexed_(d_data, ri_d_, i, j, scratch.marks));
        n_scanned += static_cast<long long>(
                move_row_indexed_(r_data, ri_r_, i, j, scratch.marks));
        n_scanned += static_cast<long long>(
                move_row_indexed_(v_data, ri_v_, i, j, scratch.marks));
        n_scanned += static_cast<long long>(
                move_row_indexed_(d_data, ri_d_, i, j, scratch.marks));
        stats.elapsed_permute += perm_timer.elapsed();

        // The saved donor becomes column j after applying the same row move.
        auto relabel_donor = [&](IntSparseColumn& col) {
            for (Int& r: col) {
                if (r == static_cast<Int>(i))
                    r = static_cast<Int>(j);
                else if (static_cast<Int>(i) < r and r <= static_cast<Int>(j))
                    --r;
            }
            std::sort(col.begin(), col.end());
        };
        relabel_donor(donors.first);
        relabel_donor(donors.second);
        col_swap_external_indexed_(r_data, ri_r_, j, donors.first);
        col_swap_external_indexed_(v_data, ri_v_, j, donors.second);

        for (size_t k = 0; k < candidates.size(); ++k)
            if (old_lows[k] >= 0
                and _pivots[old_lows[k]] == static_cast<Int>(candidates[k]))
                _pivots[old_lows[k]] = -1;
        // a cyclic relabel is a bijection: candidates stay distinct
        for (size_t& c: candidates) {
            if (c == i)
                c = j;
            else if (i < c and c <= j)
                --c;
        }
        for (size_t c: candidates)
            if (not r_data[c].empty())
                _pivots[r_data[c].back()] = static_cast<Int>(c);

        if (not u_data_t.empty()) u_data_t.clear();
        for (auto& kv: is_elz_in_dim_) kv.second = false;

        stats.n_moves += 1;
        stats.n_column_additions_r += n_add_r;
        stats.n_column_additions_v += n_add_v;
        stats.n_queries += n_queries;
        stats.n_columns_scanned += n_scanned;
        stats.elapsed_move += timer.elapsed();
    }

    template<class Int>
    void VRUDecomposition<Int>::move_left(size_t i, size_t j,
                                          DecompositionManipStats& stats,
                                          const ReductionParams& params)
    {
        Timer total_timer;
        check_move_preconditions_("move_left", params.move_schedules.kernel);
        const ColumnRepr column_repr
                = params.move_schedules.col_repr.value_or(col_repr_);
        stats.move_schedules.kernel = params.move_schedules.kernel;
        stats.move_schedules.column_repr = column_repr;
        stats.move_schedules.transpose_strategy
                = params.move_schedules.transpose_strategy;
        if (stats.collect_nnz) {
            stats.move_schedules.nnz_r_before = matrix_nnz_(r_data);
            stats.move_schedules.nnz_v_before = matrix_nnz_(v_data);
        }
        if (i != j) {
            dispatch_r_traits_(column_repr, [&](auto tag) {
                using RTraits = typename decltype(tag)::type;
                detail::ManipulationScratch<RTraits> scratch(scratch_size_());
                move_left_impl_<RTraits>(
                        i, j, stats.move_schedules, params.n_threads,
                        params.move_schedules, scratch);
            });
        }
        if (stats.collect_nnz) {
            stats.move_schedules.nnz_r_after = matrix_nnz_(r_data);
            stats.move_schedules.nnz_v_after = matrix_nnz_(v_data);
        }
        stats.move_schedules.elapsed_total += total_timer.elapsed();
        stats.refresh_legacy(stats.move_schedules);
    }

    template<class Int> template<class RTraits>
    void VRUDecomposition<Int>::move_left_impl_(
            size_t i, size_t j, MoveSchedulesStats& stats, int n_threads,
            const ReductionParams::MoveSchedules& moves,
            detail::ManipulationScratch<RTraits>& scratch)
    {
        check_manip_preconditions_("move_left");
        if (i == j) return;
        if (i < j) throw std::runtime_error("move_left requires i > j");
        if (i >= n_rows)
            throw std::runtime_error("move_left: index out of range");

        size_t move_dim = _dim_first.size();
        for (size_t d = 0; d < _dim_first.size(); ++d) {
            const size_t lo = static_cast<size_t>(_dim_first[d]);
            const size_t hi = static_cast<size_t>(_dim_last[d]);
            if (lo <= i and i <= hi) {
                if (lo <= j and j <= hi) move_dim = d;
                break;
            }
        }
        if (move_dim == _dim_first.size())
            throw std::runtime_error("move_left: indices must belong to the "
                                     "same dimension block");

        const auto transpose_strategy = moves.transpose_strategy;
        if (false) {
            // Retained intentionally for the move-vs-vineyard ablation: this
            // realizes one move as fully maintained adjacent transpositions.
            VineyardsStats vineyard_stats;
            for (size_t p = i; p > j; --p)
                transpose_impl_<RTraits>(p - 1, vineyard_stats, n_threads,
                                         transpose_strategy, scratch);
            stats.n_column_additions_r
                    += vineyard_stats.n_column_additions_r;
            stats.n_column_additions_v
                    += vineyard_stats.n_column_additions_v;
            stats.elapsed_column_additions
                    += vineyard_stats.elapsed_column_additions;
            stats.n_queries += vineyard_stats.n_queries;
            stats.n_columns_scanned += vineyard_stats.n_columns_scanned;
            stats.elapsed_row_index_build
                    += vineyard_stats.elapsed_row_index_build;
            stats.elapsed_move += vineyard_stats.elapsed_transpose;
            stats.n_moves += 1;
            return;
        }

        const bool builds_row_indices
                = not is_dynamic_
                  or dynamic_transpose_strategy_ != transpose_strategy;
        Timer row_index_timer;
        ensure_dynamic_(n_threads, transpose_strategy);
        if (builds_row_indices) {
            stats.elapsed_row_index_build += row_index_timer.elapsed();
            ++stats.n_row_index_builds;
        }
        Timer timer;
        long long n_add_r = 0, n_add_v = 0, n_queries = 0, n_scanned = 0;

        const bool paper = moves.kernel == MoveKernel::PaperCorrected;
        // Old indices until the conjugation. The first repair changes only
        // moved/crossed columns; the second repairs collisions caused by the
        // row move. Include both sets when refreshing pivot ownership.
        // Order is irrelevant (see move_right_impl_); duplicates are filtered.
        std::vector<size_t> candidates;
        scratch.marks.start(n_rows);
        auto add_candidate = [&](size_t c) {
            if (scratch.marks.insert(c)) candidates.push_back(c);
        };
        for (size_t c = j; c <= i; ++c) add_candidate(c);
        std::vector<size_t> columns_j;
        if (paper) {
            const auto& faces = d_data[i];
            auto k = std::lower_bound(faces.begin(), faces.end(), Int(j));
            if (k != faces.end() && *k < Int(i))
                throw std::runtime_error("move_left: cannot cross a face");

            // All other old lows simply relabel. Only the old low-i owner
            // can start a row-induced collision. Its new column contains row
            // j, unlike the old owners of [j,i), so the moving collision
            // cannot descend below j. See docs/direct_moves.md.
            for (size_t r = j; r <= i; ++r) {
                ++n_queries;
                const Int owner = _pivots[r];
                if (owner < 0) continue;
                const size_t c = static_cast<size_t>(owner);
                add_candidate(c);
                columns_j.push_back(c == i ? j : (j <= c && c < i ? c + 1 : c));
            }
        }
        else {
            for (size_t r = j; r <= i; ++r)
                for (Int c: ri_r_[r]) add_candidate(static_cast<size_t>(c));
            if (_dim_first.size() == 1) {
                for (size_t c = 0; c < r_data.size(); ++c) add_candidate(c);
            }
            else if (move_dim + 1 < _dim_first.size()) {
                const size_t lo = static_cast<size_t>(_dim_first[move_dim + 1]);
                const size_t hi = static_cast<size_t>(_dim_last[move_dim + 1]);
                for (size_t c = lo; c <= hi; ++c) add_candidate(c);
            }
        }
        std::vector<Int> old_lows(candidates.size(), Int(-1));
        for (size_t k = 0; k < candidates.size(); ++k)
            if (not r_data[candidates[k]].empty())
                old_lows[k] = r_data[candidates[k]].back();

        // Algorithm 2 first clears every off-diagonal entry V[k, i] that
        // would fall below the diagonal after moving column i to j.
        std::vector<size_t> columns_i;
        std::unordered_set<Int> active_v_rows;
        active_v_rows.reserve(v_data[i].size());
        for (Int r: v_data[i])
            if (static_cast<Int>(j) <= r and r < static_cast<Int>(i))
                active_v_rows.insert(r);
        n_scanned += static_cast<long long>(v_data[i].size());
        bool moved_column_cached = false;
        for (size_t k = i; k-- > j;) {
            ++n_queries;
            if (active_v_rows.count(static_cast<Int>(k))) {
                if (not moved_column_cached) {
                    RTraits::load_to_cache(r_data[i], scratch.r_work);
                    RTraits::load_to_cache(v_data[i], scratch.v_work);
                    moved_column_cached = true;
                }
                Timer addition_timer;
                RTraits::add_to_cached(r_data[k], scratch.r_work);
                RTraits::add_to_cached(v_data[k], scratch.v_work);
                stats.elapsed_column_additions += addition_timer.elapsed();
                // The matrix row index is intentionally updated only once
                // below. Track the queried interval locally while the selected
                // working column remains cached.
                for (Int r: v_data[k]) {
                    if (static_cast<Int>(j) <= r and r < static_cast<Int>(i)) {
                        auto [it, inserted] = active_v_rows.insert(r);
                        if (not inserted) active_v_rows.erase(it);
                    }
                }
                columns_i.push_back(k + 1);
                ++n_add_r;
                ++n_add_v;
                n_scanned += static_cast<long long>(r_data[k].size()
                                                    + v_data[k].size());
            }
        }
        if (moved_column_cached) {
            store_indexed_work_<RTraits>(r_data, ri_r_, i, scratch.r_work,
                                         scratch.r_materialized);
            store_indexed_work_<RTraits>(v_data, ri_v_, i, scratch.v_work,
                                         scratch.v_materialized);
        }

        Timer perm_timer;
        n_scanned += static_cast<long long>(
                move_column_indexed_(r_data, ri_r_, i, j, scratch.marks));
        n_scanned += static_cast<long long>(
                move_column_indexed_(v_data, ri_v_, i, j, scratch.marks));
        n_scanned += static_cast<long long>(
                move_column_indexed_(d_data, ri_d_, i, j, scratch.marks));
        n_scanned += static_cast<long long>(
                move_row_indexed_(r_data, ri_r_, i, j, scratch.marks));
        n_scanned += static_cast<long long>(
                move_row_indexed_(v_data, ri_v_, i, j, scratch.marks));
        n_scanned += static_cast<long long>(
                move_row_indexed_(d_data, ri_d_, i, j, scratch.marks));
        stats.elapsed_permute += perm_timer.elapsed();

        // RestoreLeft repeatedly cancels the maximal duplicate low, always
        // adding the earlier column into the later one so V stays upper
        // triangular.
        auto restore_left = [&](const std::vector<size_t>& columns) {
            std::set<std::pair<Int, size_t>> work;
            for (size_t c: columns) {
                ++n_queries;
                if (not r_data[c].empty()) work.emplace(r_data[c].back(), c);
            }
            const size_t no_cached_column = r_data.size();
            size_t cached_dst = no_cached_column;
            auto flush_cached = [&]() {
                if (cached_dst == no_cached_column) return;
                store_indexed_work_<RTraits>(r_data, ri_r_, cached_dst,
                                             scratch.r_work,
                                             scratch.r_materialized);
                store_indexed_work_<RTraits>(v_data, ri_v_, cached_dst,
                                             scratch.v_work,
                                             scratch.v_materialized);
                cached_dst = no_cached_column;
            };
            while (work.size() > 1) {
                auto right = std::prev(work.end());
                auto left = std::prev(right);
                if (left->first != right->first) {
                    if (cached_dst == right->second) flush_cached();
                    work.erase(right);
                    continue;
                }
                const size_t src = left->second;
                const size_t dst = right->second;
                if (cached_dst != no_cached_column and cached_dst != dst)
                    flush_cached();
                if (cached_dst == no_cached_column) {
                    RTraits::load_to_cache(r_data[dst], scratch.r_work);
                    RTraits::load_to_cache(v_data[dst], scratch.v_work);
                    cached_dst = dst;
                }
                work.erase(right);
                Timer addition_timer;
                RTraits::add_to_cached(r_data[src], scratch.r_work);
                RTraits::add_to_cached(v_data[src], scratch.v_work);
                stats.elapsed_column_additions += addition_timer.elapsed();
                ++n_add_r;
                ++n_add_v;
                n_scanned += static_cast<long long>(r_data[src].size()
                                                    + v_data[src].size());
                if (not RTraits::is_zero(scratch.r_work))
                    work.emplace(RTraits::low(scratch.r_work), dst);
            }
            flush_cached();
        };

        columns_i.push_back(j);
        std::sort(columns_i.begin(), columns_i.end());
        columns_i.erase(std::unique(columns_i.begin(), columns_i.end()),
                        columns_i.end());
        restore_left(columns_i);

        // Only the legacy kernel scans the whole following dimension (or
        // the whole raw matrix). Both run the same duplicate-low restorer.
        if (not paper && _dim_first.size() == 1) {
            columns_j.resize(r_data.size());
            std::iota(columns_j.begin(), columns_j.end(), size_t(0));
        }
        else if (not paper && move_dim + 1 < _dim_first.size()) {
            const size_t next_lo
                    = static_cast<size_t>(_dim_first[move_dim + 1]);
            const size_t next_hi = static_cast<size_t>(_dim_last[move_dim + 1]);
            columns_j.resize(next_hi - next_lo + 1);
            std::iota(columns_j.begin(), columns_j.end(), next_lo);
        }
        stats.n_left_restore_j_columns += static_cast<long long>(columns_j.size());
        restore_left(columns_j);
        n_scanned += static_cast<long long>(columns_j.size());

        for (size_t k = 0; k < candidates.size(); ++k)
            if (old_lows[k] >= 0
                and _pivots[old_lows[k]] == static_cast<Int>(candidates[k]))
                _pivots[old_lows[k]] = -1;
        // a cyclic relabel is a bijection: candidates stay distinct
        for (size_t& c: candidates) {
            if (c == i)
                c = j;
            else if (j <= c and c < i)
                ++c;
        }
        for (size_t c: candidates)
            if (not r_data[c].empty())
                _pivots[r_data[c].back()] = static_cast<Int>(c);
        n_scanned += static_cast<long long>(candidates.size());

        if (not u_data_t.empty()) u_data_t.clear();
        for (auto& kv: is_elz_in_dim_) kv.second = false;

        stats.n_moves += 1;
        stats.n_column_additions_r += n_add_r;
        stats.n_column_additions_v += n_add_v;
        stats.n_queries += n_queries;
        stats.n_columns_scanned += n_scanned;
        stats.elapsed_move += timer.elapsed();
    }

    template<class Int>
    void VRUDecomposition<Int>::move(size_t i, size_t j,
                                     DecompositionManipStats& stats,
                                     const ReductionParams& params)
    {
        Timer total_timer;
        check_move_preconditions_("move", params.move_schedules.kernel);
        const ColumnRepr column_repr
                = params.move_schedules.col_repr.value_or(col_repr_);
        stats.move_schedules.kernel = params.move_schedules.kernel;
        stats.move_schedules.column_repr = column_repr;
        stats.move_schedules.transpose_strategy
                = params.move_schedules.transpose_strategy;
        if (stats.collect_nnz) {
            stats.move_schedules.nnz_r_before = matrix_nnz_(r_data);
            stats.move_schedules.nnz_v_before = matrix_nnz_(v_data);
        }
        if (i != j) {
            dispatch_r_traits_(column_repr, [&](auto tag) {
                using RTraits = typename decltype(tag)::type;
                detail::ManipulationScratch<RTraits> scratch(scratch_size_());
                move_impl_<RTraits>(
                        i, j, stats.move_schedules, params.n_threads,
                        params.move_schedules, scratch);
            });
        }
        if (stats.collect_nnz) {
            stats.move_schedules.nnz_r_after = matrix_nnz_(r_data);
            stats.move_schedules.nnz_v_after = matrix_nnz_(v_data);
        }
        stats.move_schedules.elapsed_total += total_timer.elapsed();
        stats.refresh_legacy(stats.move_schedules);
    }

    template<class Int> template<class RTraits>
    void VRUDecomposition<Int>::move_impl_(
            size_t i, size_t j, MoveSchedulesStats& stats, int n_threads,
            const ReductionParams::MoveSchedules& moves,
            detail::ManipulationScratch<RTraits>& scratch)
    {
        if (i < j)
            move_right_impl_<RTraits>(i, j, stats, n_threads,
                                      moves, scratch);
        else if (i > j)
            move_left_impl_<RTraits>(i, j, stats, n_threads, moves, scratch);
    }

    template<class Int> size_t VRUDecomposition<Int>::apply_move_schedule(
            const std::vector<size_t>& new_to_old,
            DecompositionManipStats& stats, const ReductionParams& params)
    {
        Timer total_timer;
        check_move_preconditions_("apply_move_schedule", params.move_schedules.kernel);
        const size_t n = r_data.size();
        validate_permutation_(new_to_old, n, "apply_move_schedule");
        for (size_t d = 0; d < _dim_first.size(); ++d) {
            const size_t lo = static_cast<size_t>(_dim_first[d]);
            const size_t hi = static_cast<size_t>(_dim_last[d]);
            for (size_t new_pos = lo; new_pos <= hi; ++new_pos)
                if (new_to_old[new_pos] < lo or new_to_old[new_pos] > hi)
                    throw std::runtime_error("apply_move_schedule: permutation "
                                             "must preserve dimension blocks");
        }

        const ColumnRepr column_repr
                = params.move_schedules.col_repr.value_or(col_repr_);
        stats.move_schedules.kernel = params.move_schedules.kernel;
        stats.move_schedules.column_repr = column_repr;
        stats.move_schedules.transpose_strategy
                = params.move_schedules.transpose_strategy;
        if (stats.collect_nnz) {
            stats.move_schedules.nnz_r_before = matrix_nnz_(r_data);
            stats.move_schedules.nnz_v_before = matrix_nnz_(v_data);
        }

        auto old_to_new = invert_perm(new_to_old);
        auto footrule = [&](const std::vector<size_t>& position_to_old) {
            size_t result = 0;
            for (size_t p = 0; p < position_to_old.size(); ++p) {
                const size_t target = old_to_new[position_to_old[p]];
                result += p > target ? p - target : target - p;
            }
            return result;
        };

        Timer schedule_timer;
        // Per dimension, one longest increasing subsequence is the maintained
        // common subsequence. Every other cell moves exactly once, so the
        // schedule has the minimum possible cardinality.
        std::vector<char> is_anchor(n, 0);
        std::vector<size_t> movable;
        std::vector<std::pair<size_t, size_t>> active_windows;
        // Schedule on the changed support: per dimension, trim the fixed
        // (old_to_new[p] == p) prefix/suffix and run the LIS only over the
        // window that actually moved. Cells outside the window are fixed and
        // cost nothing, so the O(n log n) LIS becomes O(window log window) --
        // the rest of the call is then dominated by the moves themselves.
        // Window per MATRIX-space dimension block: _dim_first/_dim_last are the
        // column-index blocks (== dim_first/dim_last for homology; reversed for
        // cohomology). Using these keeps the per-dimension LIS correct in both.
        for (size_t d = 0; d < _dim_first.size(); ++d) {
            size_t blo = static_cast<size_t>(_dim_first[d]);
            size_t bhi = static_cast<size_t>(_dim_last[d]);
            if (bhi < blo) continue;
            size_t wlo = blo;
            while (wlo <= bhi and old_to_new[wlo] == wlo) ++wlo;
            if (wlo > bhi) continue; // whole block already in place
            size_t whi = bhi;
            while (old_to_new[whi] == whi)
                --whi; // stops at >= wlo (wlo is movable)
            active_windows.emplace_back(wlo, whi);
            std::vector<size_t>
                    seq; // target position of each cell in the window
            seq.reserve(whi - wlo + 1);
            for (size_t p = wlo; p <= whi; ++p) seq.push_back(old_to_new[p]);
            auto mask = lis_mask(seq);
            for (size_t t = 0; t < seq.size(); ++t) {
                const size_t cell = wlo + t;
                if (mask[t])
                    is_anchor[cell] = 1;
                else
                    movable.push_back(cell);
            }
        }
        std::vector<size_t> pos(n), cur(n);
        std::iota(pos.begin(), pos.end(),
                  size_t(0)); // pos[p] = old cell at position p
        std::iota(cur.begin(), cur.end(),
                  size_t(0)); // cur[o] = position of old cell o
        stats.move_schedules.initial_footrule = footrule(pos);

        double schedule_seconds = schedule_timer.elapsed();

        auto apply_position_move = [&](size_t source, size_t target) {
            if (source < target) {
                const size_t moved = pos[source];
                for (size_t p = source; p < target; ++p) {
                    pos[p] = pos[p + 1];
                    cur[pos[p]] = p;
                }
                pos[target] = moved;
                cur[moved] = target;
            }
            else {
                const size_t moved = pos[source];
                for (size_t p = source; p > target; --p) {
                    pos[p] = pos[p - 1];
                    cur[pos[p]] = p;
                }
                pos[target] = moved;
                cur[moved] = target;
            }
        };

        size_t n_moves_done = 0;
        try {
        dispatch_r_traits_(column_repr, [&](auto tag) {
            using RTraits = typename decltype(tag)::type;
            detail::ManipulationScratch<RTraits> scratch(scratch_size_());
            if (params.move_schedules.strategy
                == MoveScheduleStrategy::AscendingTarget) {
                Timer strategy_timer;
                std::sort(movable.begin(), movable.end(),
                          [&](size_t a, size_t b) {
                              return old_to_new[a] < old_to_new[b];
                          });
                schedule_seconds += strategy_timer.elapsed();
                for (size_t cell: movable) {
                    Timer choice_timer;
                    const size_t target_position = old_to_new[cell];
                    const size_t source = cur[cell];
                    size_t target;
                    if (target_position == 0) { target = 0; }
                    else {
                        const size_t predecessor
                                = cur[new_to_old[target_position - 1]];
                        target = source > predecessor ? predecessor + 1
                                                      : predecessor;
                    }
                    schedule_seconds += choice_timer.elapsed();
                    if (source == target) continue;
                    if (oineus::interrupted())
                        throw oineus::interrupted_exception{};
                    move_impl_<RTraits>(
                            source, target, stats.move_schedules,
                            params.n_threads,
                            params.move_schedules, scratch);
                    ++n_moves_done;
                    Timer bookkeeping_timer;
                    apply_position_move(source, target);
                    schedule_seconds += bookkeeping_timer.elapsed();
                }
            }
            else {
                // Piekenbrock-Perea's cost-aware heuristic. For every
                // non-anchor symbol, form the closest move that can add it to
                // the maintained common subsequence. Choose the move whose
                // resulting permutation has minimum Spearman footrule distance
                // to the target.
                std::vector<size_t> previous_anchor(n, n);
                std::vector<size_t> next_anchor(n, n);
                std::vector<long long> shift_left_prefix(n + 1, 0);
                std::vector<long long> shift_right_prefix(n + 1, 0);
                long long current_cost = static_cast<long long>(footrule(pos));
                while (not movable.empty()) {
                    Timer choice_timer;
                    for (const auto& window: active_windows) {
                        const size_t lo = window.first;
                        const size_t hi = window.second;
                        size_t previous = n;
                        for (size_t target = lo; target <= hi; ++target) {
                            previous_anchor[target] = previous;
                            const size_t cell = new_to_old[target];
                            if (is_anchor[cell]) previous = cell;
                        }
                        size_t next = n;
                        for (size_t target = hi + 1; target-- > lo;) {
                            next_anchor[target] = next;
                            const size_t cell = new_to_old[target];
                            if (is_anchor[cell]) next = cell;
                        }

                        shift_left_prefix[lo] = 0;
                        shift_right_prefix[lo] = 0;
                        for (size_t p = lo; p <= hi; ++p) {
                            const size_t target = old_to_new[pos[p]];
                            const long long old_distance
                                    = static_cast<long long>(
                                            p > target ? p - target
                                                       : target - p);
                            const size_t left_position = p == 0 ? 0 : p - 1;
                            const long long left_distance
                                    = static_cast<long long>(
                                            left_position > target
                                                    ? left_position - target
                                                    : target - left_position);
                            const size_t right_position = p + 1;
                            const long long right_distance
                                    = static_cast<long long>(
                                            right_position > target
                                                    ? right_position - target
                                                    : target - right_position);
                            shift_left_prefix[p + 1] = shift_left_prefix[p]
                                                       + left_distance
                                                       - old_distance;
                            shift_right_prefix[p + 1] = shift_right_prefix[p]
                                                        + right_distance
                                                        - old_distance;
                        }
                    }

                    size_t best_index = movable.size();
                    size_t best_source = n;
                    size_t best_target = n;
                    long long best_cost = std::numeric_limits<long long>::max();

                    for (size_t index = 0; index < movable.size(); ++index) {
                        const size_t cell = movable[index];
                        const size_t source = cur[cell];
                        const size_t target_position = old_to_new[cell];
                        const size_t lower = previous_anchor[target_position];
                        const size_t upper = next_anchor[target_position];
                        size_t target;
                        if (lower == n) { target = cur[upper]; }
                        else if (upper == n) {
                            target = cur[lower];
                        }
                        else if (source < cur[lower]) {
                            target = cur[lower];
                        }
                        else if (source > cur[upper]) {
                            target = cur[upper];
                        }
                        else {
                            throw std::runtime_error(
                                    "apply_move_schedule: non-LIS cell already "
                                    "lies between its anchors");
                        }

                        const size_t desired = old_to_new[cell];
                        const long long old_moved_distance
                                = static_cast<long long>(
                                        source > desired ? source - desired
                                                         : desired - source);
                        const long long new_moved_distance
                                = static_cast<long long>(
                                        target > desired ? target - desired
                                                         : desired - target);
                        long long candidate_cost = current_cost
                                                   - old_moved_distance
                                                   + new_moved_distance;
                        if (source < target) {
                            candidate_cost += shift_left_prefix[target + 1]
                                              - shift_left_prefix[source + 1];
                        }
                        else {
                            candidate_cost += shift_right_prefix[source]
                                              - shift_right_prefix[target];
                        }
                        if (candidate_cost < best_cost) {
                            best_index = index;
                            best_source = source;
                            best_target = target;
                            best_cost = candidate_cost;
                        }
                    }
                    stats.move_schedules.n_candidate_scores
                            += static_cast<long long>(movable.size());
                    schedule_seconds += choice_timer.elapsed();

                    const size_t cell = movable[best_index];
                    if (oineus::interrupted())
                        throw oineus::interrupted_exception{};
                    move_impl_<RTraits>(
                            best_source, best_target, stats.move_schedules,
                            params.n_threads,
                            params.move_schedules, scratch);
                    ++n_moves_done;

                    Timer bookkeeping_timer;
                    apply_position_move(best_source, best_target);
                    current_cost = best_cost;
                    is_anchor[cell] = 1;
                    movable.erase(movable.begin()
                                  + static_cast<std::ptrdiff_t>(best_index));
                    schedule_seconds += bookkeeping_timer.elapsed();
                }
            }
        });
        }
        catch (...) {
            // valid R = DV for an unrecorded intermediate order: mark unusable
            is_reduced = false;
            throw;
        }

        if (pos != new_to_old) {
            is_reduced = false;   // the factors follow an unintended order
            throw std::runtime_error(
                    "apply_move_schedule: internal scheduler did not realize "
                    "the requested permutation");
        }

        stats.move_schedules.elapsed_schedule_build += schedule_seconds;
        stats.move_schedules.final_footrule = footrule(pos);
        if (stats.collect_nnz) {
            stats.move_schedules.nnz_r_after = matrix_nnz_(r_data);
            stats.move_schedules.nnz_v_after = matrix_nnz_(v_data);
        }
        stats.move_schedules.elapsed_total += total_timer.elapsed();
        stats.refresh_legacy(stats.move_schedules);
        return n_moves_done;
    }

    // ===================================================================
    // Luo-Nelson warm-start updates (Algorithms 3 and 4).
    // Notation map: their D = our d_data, their V = our v_data, their R = R.
    // ===================================================================

    template<class Int>
    size_t VRUDecomposition<Int>::matrix_nnz_(const MatrixData& m)
    {
        size_t s = 0;
        for(const auto& c : m)
            s += c.size();
        return s;
    }

    template<class Int>
    bool VRUDecomposition<Int>::is_reduced_consistent() const
    {
        using ST = SimpleSparseMatrixTraits<Int, 2>;
        if (not is_matrix_reduced(r_data))
            return false;
        if (v_data.size() != r_data.size() or d_data.size() != r_data.size())
            return false;
        // check D V == R, column by column over Z_2
        for(size_t c = 0; c < r_data.size(); ++c) {
            IntSparseColumn acc;
            for(Int k : v_data[c])
                ST::add_to_column(acc, d_data[static_cast<size_t>(k)]);
            if (acc != r_data[c])
                return false;
        }
        return true;
    }

    template<class Int>
    void VRUDecomposition<Int>::relabel_rows_(MatrixData& m, const std::vector<size_t>& map)
    {
        for(auto& col : m) {
            for(auto& r : col)
                r = static_cast<Int>(map[static_cast<size_t>(r)]);
            std::sort(col.begin(), col.end());
        }
    }

    template<class Int>
    bool VRUDecomposition<Int>::is_unit_upper_triangular_(
            const MatrixData& m)
    {
        for(size_t c = 0; c < m.size(); ++c)
            if (m[c].empty() or m[c].back() != static_cast<Int>(c))
                return false;
        return true;
    }

    template<class Int>
    bool VRUDecomposition<Int>::is_unit_upper_triangular_after_permutation_(
            const MatrixData& m,
            const std::vector<size_t>& new_to_old,
            const std::vector<size_t>& old_to_new)
    {
        for(size_t c = 0; c < m.size(); ++c) {
            bool has_diagonal = false;
            for(Int r : m[new_to_old[c]]) {
                const size_t new_r = old_to_new[static_cast<size_t>(r)];
                if (new_r > c)
                    return false;
                has_diagonal = has_diagonal or new_r == c;
            }
            if (not has_diagonal)
                return false;
        }
        return true;
    }

    template<class Int> template<class RTraits>
    void VRUDecomposition<Int>::rereduce_warm_(
            bool use_clearing, detail::ManipulationScratch<RTraits>& scratch,
            long long& n_add_r, long long& n_add_v, long long& n_cleared,
            double& elapsed_column_additions)
    {
        const size_t n = r_data.size();
        _pivots.assign(n_rows, Int(-1));

        // D^2 = 0 makes Bauer's replacement V[i] = R[pivot(i)] a cycle,
        // preserving D V = R. It does not imply that the replacement preserves
        // a basis. Upper-triangularity is the sufficient invariant used here:
        // the replacement has pivot i, so V stays unit upper-triangular.
        if (use_clearing and not is_unit_upper_triangular_(v_data))
                throw std::runtime_error(
                    "warm-start clearing requires upper-triangular V; "
                    "enable params.warm_starts.ensure_v_triangular or disable "
                    "params.warm_starts.use_clearing");

        // A single block is reduced without clearing (see clearing_applies_);
        // the request still requires a triangular V, as checked above.
        if (not use_clearing or not clearing_applies_()) {
            for (size_t c = 0; c < n; ++c)
                reduce_column_with_pivots_<RTraits>(
                        r_data, v_data, c, _pivots, scratch.r_work,
                        scratch.v_work, n_add_r, n_add_v,
                        elapsed_column_additions);
            return;
        }

        // Match reduce_serial_impl: process matrix-space dimensions from high
        // to low, so pivots discovered in dimension q+1 can clear columns in q.
        for (int dim = static_cast<int>(_dim_first.size()) - 1; dim >= 0;
             --dim) {
            const size_t first = static_cast<size_t>(_dim_first[dim]);
            const size_t last = static_cast<size_t>(_dim_last[dim]);
            for (size_t c = first; c <= last; ++c) {
                if (not r_data[c].empty() and _pivots[c] >= 0) {
                    r_data[c].clear();
                    v_data[c] = r_data[static_cast<size_t>(_pivots[c])];
                    ++n_cleared;
                    continue;
                }
                reduce_column_with_pivots_<RTraits>(
                        r_data, v_data, c, _pivots, scratch.r_work,
                        scratch.v_work, n_add_r, n_add_v,
                        elapsed_column_additions);
            }
        }
    }

    template<class Int> void VRUDecomposition<Int>::update_with_permutation(
            const std::vector<size_t>& new_to_old,
            DecompositionManipStats& stats, const ReductionParams& params)
    {
        Timer total_timer;
        const ColumnRepr column_repr
                = params.warm_starts.col_repr.value_or(col_repr_);
        stats.warm_starts.column_repr = column_repr;
        if (stats.collect_nnz) {
            stats.warm_starts.nnz_r_before = matrix_nnz_(r_data);
            stats.warm_starts.nnz_v_before = matrix_nnz_(v_data);
        }
        dispatch_r_traits_(column_repr, [&](auto tag) {
            using RTraits = typename decltype(tag)::type;
            detail::ManipulationScratch<RTraits> scratch(scratch_size_());
            update_with_permutation_impl_<RTraits>(
                    new_to_old, params.warm_starts.use_clearing,
                    params.warm_starts.ensure_v_triangular, stats.warm_starts,
                    scratch);
        });
        if (stats.collect_nnz) {
            stats.warm_starts.nnz_r_after = matrix_nnz_(r_data);
            stats.warm_starts.nnz_v_after = matrix_nnz_(v_data);
        }
        stats.warm_starts.elapsed_total += total_timer.elapsed();
        stats.refresh_legacy(stats.warm_starts);
    }

    template<class Int>
    void VRUDecomposition<Int>::update_with_permutation_impl_(
            const std::vector<size_t>& new_to_old, bool use_clearing,
            bool ensure_V_triangular, WarmStartsStats& stats,
            ColumnRepr column_repr)
    {
        dispatch_r_traits_(column_repr, [&](auto tag) {
            using RTraits = typename decltype(tag)::type;
            detail::ManipulationScratch<RTraits> scratch(scratch_size_());
            update_with_permutation_impl_<RTraits>(new_to_old, use_clearing,
                                                   ensure_V_triangular, stats,
                                                   scratch);
        });
    }

    template<class Int> template<class RTraits>
    void VRUDecomposition<Int>::update_with_permutation_impl_(
            const std::vector<size_t>& new_to_old, bool use_clearing,
            bool ensure_V_triangular, WarmStartsStats& stats,
            detail::ManipulationScratch<RTraits>& scratch)
    {
        check_manip_preconditions_("update_with_permutation");
        const size_t n = r_data.size();
        validate_permutation_(new_to_old, n, "update_with_permutation");

        auto old_to_new = invert_perm(new_to_old);

        // Reject the incompatible experiment combination before touching the
        // decomposition. Direct conjugation below transforms row `r` to
        // old_to_new[r] and old column new_to_old[c] to target column c.
        if (use_clearing and not ensure_V_triangular) {
            if (not is_unit_upper_triangular_after_permutation_(
                        v_data, new_to_old, old_to_new))
                throw std::runtime_error(
                        "update_with_permutation: use_clearing=true requires "
                        "upper-triangular V after the permutation; enable "
                        "params.warm_starts.ensure_v_triangular or disable "
                        "params.warm_starts.use_clearing");
        }

        // All compatibility checks precede mutation, including invalidation of
        // the optional row indices.
        invalidate_dynamic_(); // not yet localized: drops the row index

        // Luo-Nelson Algorithm 3. For a filtration reorder, both P_r and
        // P_c^T act as "relabel rows by old_to_new".
        Timer t_permute;
        // Relabel rows of R, V and D; columns stay in old order.
        // D V = R is intentionally broken here and restored by the end.
        relabel_rows_(r_data, old_to_new);
        relabel_rows_(v_data, old_to_new);
        relabel_rows_(d_data, old_to_new);
        stats.elapsed_permute += t_permute.elapsed();

        long long ar = 0, av = 0;
        long long n_cleared = 0;

        if (ensure_V_triangular) {
            Timer triangular_timer;
            // Algorithm 2, MakeUpperTriangular: reduce V while mirroring column
            // operations into R, then pivot-sort the coupled columns. V is full
            // rank, so every row occurs as exactly one pivot.
            std::vector<Int> vpiv(n, Int(-1));
            for (size_t c = 0; c < n; ++c)
                reduce_column_with_pivots_<RTraits>(v_data, r_data, c, vpiv,
                                                    scratch.v_work,
                                                    scratch.r_work, av, ar,
                                                    stats.elapsed_column_additions);

            MatrixData nV(n), nR(n), nD(n);
            for (size_t j = 0; j < n; ++j) {
                Int src = vpiv[j];
                if (src < 0)
                    throw std::runtime_error("update_with_permutation: V not "
                                             "full rank (unexpected)");
                size_t s = static_cast<size_t>(src);
                nV[j] = std::move(v_data[s]);
                nR[j] = std::move(r_data[s]);
                nD[j] = std::move(d_data[s]);
            }
            v_data = std::move(nV);
            r_data = std::move(nR);
            d_data = std::move(nD);
            stats.elapsed_make_upper_triangular
                    += triangular_timer.elapsed();
        }
        else {
            Timer conjugation_timer;
            // Experimental ablation: conjugate all three matrices directly into
            // the target order and skip MakeUpperTriangular. This restores
            // D V = R immediately and preserves full rank, but V will generally
            // not be upper-triangular.
            MatrixData nV(n), nR(n), nD(n);
            for(size_t j = 0; j < n; ++j) {
                const size_t src = new_to_old[j];
                nV[j] = std::move(v_data[src]);
                nR[j] = std::move(r_data[src]);
                nD[j] = std::move(d_data[src]);
            }
            v_data = std::move(nV);
            r_data = std::move(nR);
            d_data = std::move(nD);
            stats.elapsed_permute += conjugation_timer.elapsed();
        }

        // Final Algorithm 3 reduction of R, recording column operations into V.
        Timer t_re;
        rereduce_warm_<RTraits>(
                use_clearing, scratch, ar, av, n_cleared,
                stats.elapsed_column_additions);
        stats.elapsed_rereduce += t_re.elapsed();

        is_reduced = true;
        if (not u_data_t.empty())
            u_data_t.clear();
        for(auto& kv : is_elz_in_dim_)
            kv.second = false;

        stats.n_column_additions_r += ar;
        stats.n_column_additions_v += av;
        stats.n_cleared += n_cleared;
        // Three row-relabels, three column materializations, final reduction,
        // the optional V-reduction pass, the clearing guard, and the fail-fast
        // V scan for the no-triangularization case.
        stats.n_columns_scanned
                += (use_clearing ? 9
                                 : (ensure_V_triangular ? 8 : 7))
                   * static_cast<long long>(n);
    }

    template<class Int>
    void VRUDecomposition<Int>::update_with_edits(const std::vector<long long>& new_to_old,
                                                  const MatrixData& new_boundary,
                                                  const std::vector<Int>& new_dim_first,
                                                  const std::vector<Int>& new_dim_last,
                                                  DecompositionManipStats& stats,
                                                  const ReductionParams& params)
    {
        Timer total_timer;
        const bool use_clearing = params.warm_starts.use_clearing;
        const bool ensure_V_triangular
                = params.warm_starts.ensure_v_triangular;
        const ColumnRepr column_repr
                = params.warm_starts.col_repr.value_or(col_repr_);

        check_manip_preconditions_("update_with_edits");
        if (dualize_)
            throw std::runtime_error("update_with_edits: cohomology (dualize) not supported yet "
                                     "(insert/delete under the reversed layout is not handled)");
        const size_t n_old = r_data.size();
        const size_t n_new = new_to_old.size();
        if (new_boundary.size() != n_new)
            throw std::runtime_error("update_with_edits: new_boundary size mismatch");
        if (new_dim_first.size() != new_dim_last.size())
            throw std::runtime_error(
                    "update_with_edits: dim arrays size mismatch");

        stats.warm_starts.column_repr = column_repr;
        if (stats.collect_nnz) {
            stats.warm_starts.nnz_r_before = matrix_nnz_(r_data);
            stats.warm_starts.nnz_v_before = matrix_nnz_(v_data);
        }

        // survivors in new order; ranks and maps
        std::vector<size_t> survivor_old_by_rank;  // rank -> old index
        std::vector<size_t> srank_to_newpos;       // rank -> new full position
        survivor_old_by_rank.reserve(n_new);
        srank_to_newpos.reserve(n_new);
        for(size_t k = 0; k < n_new; ++k) {
            if (new_to_old[k] >= 0) {
                if (static_cast<size_t>(new_to_old[k]) >= n_old)
                    throw std::runtime_error("update_with_edits: old index out of range");
                survivor_old_by_rank.push_back(static_cast<size_t>(new_to_old[k]));
                srank_to_newpos.push_back(k);
            }
        }
        const size_t n_surv = survivor_old_by_rank.size();
        if (n_surv > n_old)
            throw std::runtime_error("update_with_edits: more survivors than old cells");

        std::vector<char> is_surv(n_old, 0);
        std::vector<size_t> old_to_srank(n_old, 0);
        for(size_t s = 0; s < n_surv; ++s) {
            if (is_surv[survivor_old_by_rank[s]])
                throw std::runtime_error("update_with_edits: old index referenced twice");
            is_surv[survivor_old_by_rank[s]] = 1;
            old_to_srank[survivor_old_by_rank[s]] = s;
        }

        // Step 1: reorder the old decomposition so survivors come first (in new
        // relative order) and deleted cells last (old order).
        Timer t_resize;
        std::vector<size_t> reorder(n_old);
        for(size_t s = 0; s < n_surv; ++s)
            reorder[s] = survivor_old_by_rank[s];
        size_t dp = n_surv;
        for(size_t o = 0; o < n_old; ++o)
            if (not is_surv[o])
                reorder[dp++] = o;

        const bool deleting_cells = n_surv < n_old;
        // Algorithm 4 truncates a top-left block of V, which is valid only when
        // V is upper-triangular. Use the experiment switch exactly as specified;
        // either clearing's internal guard or this deletion-specific guard
        // rejects an unsafe reorder instead of silently enabling Algorithm 2.
        if (deleting_cells and not use_clearing
            and not ensure_V_triangular) {
            const auto old_to_new = invert_perm(reorder);
            if (not is_unit_upper_triangular_after_permutation_(
                        v_data, reorder, old_to_new))
                throw std::runtime_error(
                        "update_with_edits: deletion requires "
                        "upper-triangular V after the survivor reorder; "
                        "enable params.warm_starts.ensure_v_triangular");
        }
        stats.warm_starts.elapsed_resize += t_resize.elapsed();
        dispatch_r_traits_(column_repr, [&](auto tag) {
            using RTraits = typename decltype(tag)::type;
            detail::ManipulationScratch<RTraits> scratch(
                    std::max(n_rows, n_new));
            update_with_permutation_impl_<RTraits>(reorder, use_clearing,
                                                   ensure_V_triangular,
                                                   stats.warm_starts, scratch);
            Timer rebuild_timer;

            // Step 2: drop the deleted tail. At this point V is triangular,
            // either because Algorithm 2 ran or because the checked reorder
            // preserved it, so survivor columns reference only rows < n_surv.
            r_data.resize(n_surv);
            v_data.resize(n_surv);
            d_data.resize(n_surv);

            // Step 3: rebuild to the full new order. Survivor reduced columns
            // are relabeled by the order-preserving map rank->new position.
            // This keeps triangular V triangular when Algorithm 2 ran;
            // otherwise it preserves the experimental non-triangular basis.
            // Inserted cells get the new boundary column in R/D and an identity
            // column in V.
            MatrixData nR(n_new), nV(n_new), nD(n_new);
            for (size_t k = 0; k < n_new; ++k) {
                if (new_to_old[k] >= 0) {
                    size_t s = old_to_srank[static_cast<size_t>(new_to_old[k])];
                    IntSparseColumn rc, vc;
                    rc.reserve(r_data[s].size());
                    for (Int r: r_data[s])
                        rc.push_back(static_cast<Int>(
                                srank_to_newpos[static_cast<size_t>(r)]));
                    vc.reserve(v_data[s].size());
                    for (Int r: v_data[s])
                        vc.push_back(static_cast<Int>(
                                srank_to_newpos[static_cast<size_t>(r)]));
                    // relabel is order-preserving, so already sorted
                    nR[k] = std::move(rc);
                    nV[k] = std::move(vc);
                }
                else {
                    nR[k] = new_boundary[k];
                    nV[k] = IntSparseColumn{static_cast<Int>(k)};
                }
                nD[k] = new_boundary[k];
            }
            r_data = std::move(nR);
            v_data = std::move(nV);
            d_data = std::move(nD);
            n_rows = n_new;
            // dimension layout of the new filtration (homology: _dim == dim)
            dim_first = new_dim_first;
            dim_last = new_dim_last;
            _dim_first = new_dim_first;
            _dim_last = new_dim_last;
            is_elz_in_dim_.clear();
            for (dim_type d = 0; d < dim_first.size(); ++d)
                is_elz_in_dim_[d] = false;
            stats.warm_starts.elapsed_resize += rebuild_timer.elapsed();

            // Step 4: re-reduce R over the warm basis.
            Timer t_re;
            long long ar = 0, av = 0, n_cleared = 0;
            rereduce_warm_<RTraits>(
                    use_clearing, scratch, ar, av, n_cleared,
                    stats.warm_starts.elapsed_column_additions);
            stats.warm_starts.elapsed_rereduce += t_re.elapsed();

            is_reduced = true;
            if (not u_data_t.empty()) u_data_t.clear();

            stats.warm_starts.n_column_additions_r += ar;
            stats.warm_starts.n_column_additions_v += av;
            stats.warm_starts.n_cleared += n_cleared;
            // Algorithm 3 recorded its own scans above. Count the three
            // nR/nV/nD rebuild passes, the final R pass, and the optional
            // clearing guard here.
            stats.warm_starts.n_columns_scanned
                    += (use_clearing ? 5 : 4) * static_cast<long long>(n_new);
            if (stats.collect_nnz) {
                stats.warm_starts.nnz_r_after = matrix_nnz_(r_data);
                stats.warm_starts.nnz_v_after = matrix_nnz_(v_data);
            }
            stats.warm_starts.elapsed_total += total_timer.elapsed();
            stats.refresh_legacy(stats.warm_starts);
        });
    }

    template<class Int>
    void VRUDecomposition<Int>::ensure_ri_v_(
            int n_threads, MatrixTransposeStrategy transpose_strategy)
    {
        MatrixData ri = transpose_for_rows_(
                v_data, n_threads, n_rows, transpose_strategy);
        ri.resize(n_rows);              // one list per row, including trailing empty rows
        // rows come out sorted (see make_dynamic)
        assert(std::all_of(ri.begin(), ri.end(), [](const auto& lst) {
            return std::is_sorted(lst.begin(), lst.end());
        }));
        ri_v_ = std::move(ri);
        // ri_r_, ri_d_ intentionally left empty; is_dynamic_ stays false.
    }

    // SiRUP (Giunti-Lazovskis, Algorithm 2). For each removed cell sigma_j,
    // processed in decreasing index order, A = row j of V is the set of columns
    // whose representative cycle uses sigma_j; B is the prefix run of strict
    // pivot-minima over (j, A...). Each column i in A then gets a single column
    // B_k added (in R and V) -- the net of all the additions Naive removal
    // would do -- which restores reducedness and clears row j from the
    // survivors. Finally the removed rows/columns are dropped and the survivors
    // compacted. Pivot convention: a column's pivot is the row of its lowest 1,
    // or -1 for a zero column; comparisons use plain integer order, so a zero
    // column (-1) is the smallest pivot.
    template<class Int> void VRUDecomposition<Int>::remove_simplices(
            const std::vector<size_t>& cells_to_remove,
            DecompositionManipStats& stats, int n_threads,
            const ReductionParams& params)
    {
        Timer total_timer;
        if (has_tombstones())
            throw std::runtime_error(
                    "remove_simplices: repeated removal from a tombstoned "
                    "decomposition is not supported");
        const ColumnRepr column_repr
                = params.sirup.col_repr.value_or(col_repr_);
        stats.sirup.column_repr = column_repr;
        stats.sirup.transpose_strategy
                = params.sirup.transpose_strategy;
        // Lighter preconditions than check_manip_preconditions_: SiRUP reads
        // only R and V, never D, so d_data is not required.
        if (not is_reduced)
            throw std::runtime_error(
                    "remove_simplices: decomposition must be reduced first");
        ensure_materialized_(); // SiRUP works on the at-rest r_data/v_data
        if (not has_matrix_v())
            throw std::runtime_error("remove_simplices: V matrix is required "
                                     "(reduce with compute_v = true)");
        if (dualize_)
            throw std::runtime_error(
                    "remove_simplices: cohomology (dualize) is not supported "
                    "(the paper does not adapt removal to cohomology)");
        // A removed cell drops its row and its column; on a non-square matrix
        // the removed rows overrun the removal marks or the row index of V.
        if (n_rows != r_data.size())
            throw std::runtime_error("remove_simplices: SiRUP needs a square boundary matrix "
                    "(rows and columns index the same cells), but it has "
                    + std::to_string(n_rows) + " rows and " + std::to_string(r_data.size())
                    + " columns");

        const size_t n_old = r_data.size();

        long long n_add_r = 0, n_add_v = 0;
        long long n_queries = 0, n_scanned = 0;
        if (stats.collect_nnz) {
            stats.sirup.nnz_r_before = matrix_nnz_(r_data);
            stats.sirup.nnz_v_before = matrix_nnz_(v_data);
        }

        // mark removed set (dedup + range check)
        std::vector<char> dead(n_old, 0);
        std::vector<size_t> L;
        L.reserve(cells_to_remove.size());
        for (size_t c: cells_to_remove) {
            ++n_queries;
            if (c >= n_old)
                throw std::runtime_error(
                        "remove_simplices: index out of range");
            if (not dead[c]) {
                dead[c] = 1;
                L.push_back(c);
            }
        }

        // The empty update is a true no-op. In particular, preserve a valid
        // full row-index cache instead of replacing it with a V-only index.
        if (L.empty()) {
            stats.sirup.n_queries += n_queries;
            if (stats.collect_nnz) {
                stats.sirup.nnz_r_after = stats.sirup.nnz_r_before;
                stats.sirup.nnz_v_after = stats.sirup.nnz_v_before;
            }
            stats.sirup.elapsed_total += total_timer.elapsed();
            stats.refresh_legacy(stats.sirup);
            return;
        }

        // coface-closedness check (only possible with D): no surviving cell may
        // have a removed face, i.e. no survivor boundary column references a
        // removed row.
        if (has_d_data_) {
            for (size_t c = 0; c < n_old; ++c) {
                ++n_scanned;
                if (dead[c]) continue;
                for (Int r: d_data[c]) {
                    ++n_queries;
                    if (dead[static_cast<size_t>(r)])
                        throw std::runtime_error(
                                "remove_simplices: the removal set is not "
                                "coface-closed "
                                "(a surviving cell has a removed face); pass a "
                                "union of stars "
                                "(see Filtration::star_closure)");
                }
            }
        }

        // process in decreasing index order: each removed cell is then maximal
        // among the not-yet-removed cells (its cofaces, of higher index, are
        // already gone), and lower-index columns are still untouched.
        std::sort(L.begin(), L.end(), std::greater<size_t>());

        // SiRUP needs row access to V only.
        invalidate_dynamic_();
        Timer row_index_timer;
        ensure_ri_v_(n_threads, params.sirup.transpose_strategy);
        stats.sirup.elapsed_row_index_build += row_index_timer.elapsed();
        ++stats.sirup.n_row_index_builds;
        n_scanned += static_cast<long long>(n_old);
        Timer update_timer;

        // pivot of column c: row of its lowest 1, or -1 for a zero column. The
        // SiRUP comparisons use plain integer order, so a zero column (-1) is
        // the smallest pivot. Read live, because columns are modified in place.
        auto pkey = [&](size_t c) -> Int {
            return r_data[c].empty() ? Int(-1) : r_data[c].back();
        };

        dispatch_r_traits_(column_repr, [&](auto tag) {
            using RTraits = typename decltype(tag)::type;
            detail::ManipulationScratch<RTraits> scratch(scratch_size_());
            for (size_t j: L) {
                // A = { i : V[j,i] != 0, i != j }, increasing. Columns removed
                // at earlier (larger) indices have already been cleared and
                // pulled out of ri_v_. Columns scheduled for removal at smaller
                // indices must still participate: their updated values are
                // donors in later removal steps when V is not upper-triangular.
                std::vector<size_t> A;
                A.reserve(ri_v_[j].size());
                for (Int ci: ri_v_[j]) {
                    size_t i = static_cast<size_t>(ci);
                    if (i != j) A.push_back(i);
                }
                n_scanned += static_cast<long long>(ri_v_[j].size());

                // B = j followed by the A columns whose pivot is a new strict
                // minimum. Built from the pre-update pivots: nothing in this
                // j-step has been modified yet, so pkey is the original value
                // here.
                std::vector<size_t> B{j};
                Int run_min = pkey(j);
                for (size_t i: A) {
                    ++n_queries;
                    Int ki = pkey(i);
                    if (ki < run_min) {
                        B.push_back(i);
                        run_min = ki;
                    }
                }

                // for each i in A, decreasing: add the right B column to R[i],
                // V[i]. The k-lookup uses LIVE pivots (columns mutate in
                // place), so it is a linear scan -- B is small (bounded by the
                // cells in dim(sigma_j)).
                for (auto it = A.rbegin(); it != A.rend(); ++it) {
                    size_t i = *it;
                    ++n_queries;
                    Int ki = pkey(i);
                    // smallest index k in B with pkey(B[k]) <= ki
                    size_t k = B.size();
                    for (size_t idx = 0; idx < B.size(); ++idx) {
                        ++n_queries;
                        if (pkey(B[idx]) <= ki) {
                            k = idx;
                            break;
                        }
                    }
                    if (k == B.size())
                        throw std::runtime_error(
                                "remove_simplices: internal error "
                                "-- no B column found");
                    if (B[k] == i) // i is itself in B; step one earlier
                        --k; // k >= 1 here, since B[0] = j != i
                    size_t bk = B[k];
                    // add column bk to column i in R (a zero bk leaves R
                    // unchanged
                    // -- skip it, paper Prop 3.5) and in V (keeping the V row
                    // index).
                    if (not r_data[bk].empty()) {
                        RTraits::load_to_cache(r_data[i], scratch.r_work);
                        Timer addition_timer;
                        RTraits::add_to_cached(r_data[bk], scratch.r_work);
                        stats.sirup.elapsed_column_additions
                                += addition_timer.elapsed();
                        RTraits::load_from_cache(scratch.r_work, r_data[i]);
                        ++n_add_r;
                    }
                    col_add_indexed_<RTraits>(v_data, ri_v_, i, v_data[bk],
                                              scratch.v_work,
                                              scratch.v_materialized,
                                              stats.sirup.elapsed_column_additions);
                    ++n_add_v;
                    n_scanned += 2;
                }

                // remove column/row j: after the loop row j is clear in every
                // surviving column, so drop column j and pull it from the V row
                // index so later A's never see it.
                for (Int r: v_data[j])
                    ri_remove_(ri_v_[static_cast<size_t>(r)],
                               static_cast<Int>(j));
                v_data[j].clear();
                r_data[j].clear();
            }
        });

        stats.sirup.elapsed_update += update_timer.elapsed();
        Timer compaction_timer;

        if (params.sirup.keep_tombstones) {
            is_deleted_.assign(n_old, false);
            for(size_t j : L) {
                is_deleted_[j] = true;
                if (has_d_data_) d_data[j].clear();
            }

            _pivots.assign(n_old, Int(-1));
            for(size_t c = 0; c < n_old; ++c) {
                ++n_scanned;
                if (not is_deleted_[c] and not r_data[c].empty())
                    _pivots[static_cast<size_t>(r_data[c].back())]
                            = static_cast<Int>(c);
            }

            if (not u_data_t.empty()) u_data_t.clear();
            is_elz_in_dim_.clear();
            for(dim_type d = 0; d < dim_first.size(); ++d)
                is_elz_in_dim_[d] = false;
            invalidate_dynamic_();

            // The live submatrices are reduced and still satisfy D V = R, but
            // zero tombstone columns make physical V singular. Keep generic
            // decomposition consumers from treating this as a compact result.
            is_reduced = false;

            stats.sirup.elapsed_compaction += compaction_timer.elapsed();
            stats.sirup.n_removed += static_cast<long long>(L.size());
            stats.sirup.n_column_additions_r += n_add_r;
            stats.sirup.n_column_additions_v += n_add_v;
            stats.sirup.n_queries += n_queries;
            stats.sirup.n_columns_scanned += n_scanned;
            if (stats.collect_nnz) {
                stats.sirup.nnz_r_after = matrix_nnz_(r_data);
                stats.sirup.nnz_v_after = matrix_nnz_(v_data);
            }
            stats.sirup.elapsed_total += total_timer.elapsed();
            stats.refresh_legacy(stats.sirup);
            return;
        }

        // -------- compaction: drop removed rows/columns, renumber survivors
        // ----
        const size_t n_new = n_old - L.size();
        std::vector<size_t> old_to_new(n_old,
                                       n_old); // n_old = "removed" sentinel
        {
            size_t p = 0;
            for (size_t c = 0; c < n_old; ++c)
                if (not dead[c]) old_to_new[c] = p++;
        }

        // old per-column dimension (to rebuild the dimension blocks)
        std::vector<dim_type> old_dim(n_old, 0);
        for (dim_type d = 0; d < dim_first.size(); ++d)
            for (Int c = dim_first[d]; c <= dim_last[d]; ++c)
                old_dim[static_cast<size_t>(c)] = d;
        n_scanned += static_cast<long long>(n_old);

        std::vector<dim_type> new_dim(n_new, 0);
        long long n_compaction_entries_r = 0;
        long long n_compaction_entries_v = 0;
        long long n_compaction_entries_d = 0;
        long long n_compaction_column_moves = 0;
        long long n_compaction_column_copies = 0;

        auto new_row = [&](Int r, const char* what) {
            size_t nr = old_to_new[static_cast<size_t>(r)];
            if (nr == n_old)
                throw std::runtime_error(
                        std::string("remove_simplices: internal error -- ")
                        + what
                        + " column of a survivor references a removed row");
            return static_cast<Int>(nr);
        };

        if (params.sirup.in_place_compaction) {
            auto renumber_in_place = [&](IntSparseColumn& col,
                                         const char* what) {
                for (Int& r: col)
                    r = new_row(r, what);
            };

            size_t p = 0;
            for (size_t c = 0; c < n_old; ++c) {
                ++n_scanned;
                if (dead[c]) continue;
                new_dim[p] = old_dim[c];
                n_compaction_entries_r +=
                        static_cast<long long>(r_data[c].size());
                n_compaction_entries_v +=
                        static_cast<long long>(v_data[c].size());
                if (has_d_data_)
                    n_compaction_entries_d +=
                            static_cast<long long>(d_data[c].size());
                renumber_in_place(r_data[c], "R");
                renumber_in_place(v_data[c], "V");
                if (has_d_data_) renumber_in_place(d_data[c], "D");
                if (p != c) {
                    r_data[p] = std::move(r_data[c]);
                    v_data[p] = std::move(v_data[c]);
                    n_compaction_column_moves += 2;
                    if (has_d_data_) {
                        d_data[p] = std::move(d_data[c]);
                        ++n_compaction_column_moves;
                    }
                }
                ++p;
            }
            r_data.resize(n_new);
            v_data.resize(n_new);
            if (has_d_data_) d_data.resize(n_new);
        }
        else {
            MatrixData nR(n_new), nV(n_new), nD;
            if (has_d_data_) nD.resize(n_new);

            auto renumber = [&](const IntSparseColumn& src,
                                const char* what) {
                IntSparseColumn out;
                out.reserve(src.size());
                for (Int r: src)
                    out.push_back(new_row(r, what));
                return out; // order-preserving relabel keeps it sorted
            };

            for (size_t c = 0; c < n_old; ++c) {
                ++n_scanned;
                if (dead[c]) continue;
                size_t p = old_to_new[c];
                new_dim[p] = old_dim[c];
                n_compaction_entries_r +=
                        static_cast<long long>(r_data[c].size());
                n_compaction_entries_v +=
                        static_cast<long long>(v_data[c].size());
                if (has_d_data_)
                    n_compaction_entries_d +=
                            static_cast<long long>(d_data[c].size());
                nR[p] = renumber(r_data[c], "R");
                nV[p] = renumber(v_data[c], "V");
                if (has_d_data_) nD[p] = renumber(d_data[c], "D");
                n_compaction_column_copies += has_d_data_ ? 3 : 2;
            }

            r_data = std::move(nR);
            v_data = std::move(nV);
            if (has_d_data_) d_data = std::move(nD);
        }

        // rebuild dimension blocks from new_dim (non-decreasing); missing dims
        // get an empty range (dim_last < dim_first) so dim loops skip them.
        dim_type max_dim = 0;
        for (size_t p = 0; p < n_new; ++p)
            max_dim = std::max(max_dim, new_dim[p]);
        n_scanned += static_cast<long long>(n_new);
        dim_first.assign(max_dim + 1, 0);
        dim_last.assign(max_dim + 1, -1);
        {
            std::vector<char> seen(max_dim + 1, 0);
            for (size_t p = 0; p < n_new; ++p) {
                ++n_scanned;
                dim_type d = new_dim[p];
                if (not seen[d]) {
                    dim_first[d] = static_cast<Int>(p);
                    seen[d] = 1;
                }
                dim_last[d] = static_cast<Int>(p);
            }
        }
        _dim_first = dim_first; // homology: matrix dims == filtration dims
        _dim_last = dim_last;

        // rebuild pivots over the compacted R
        _pivots.assign(n_new, Int(-1));
        for (size_t p = 0; p < n_new; ++p) {
            ++n_scanned;
            if (not r_data[p].empty())
                _pivots[r_data[p].back()] = static_cast<Int>(p);
        }

        n_rows = n_new;
        is_deleted_.clear();
        if (not u_data_t.empty()) u_data_t.clear();
        is_elz_in_dim_.clear();
        for (dim_type d = 0; d < dim_first.size(); ++d)
            is_elz_in_dim_[d] = false;
        invalidate_dynamic_(); // ri_v_ is now stale / wrong-sized
        is_reduced = true;

        stats.sirup.elapsed_compaction += compaction_timer.elapsed();
        stats.sirup.n_removed += static_cast<long long>(L.size());
        stats.sirup.n_compaction_survivor_columns +=
                static_cast<long long>(n_new);
        stats.sirup.n_compaction_entries_r += n_compaction_entries_r;
        stats.sirup.n_compaction_entries_v += n_compaction_entries_v;
        stats.sirup.n_compaction_entries_d += n_compaction_entries_d;
        stats.sirup.n_compaction_column_moves += n_compaction_column_moves;
        stats.sirup.n_compaction_column_copies += n_compaction_column_copies;
        stats.sirup.n_column_additions_r += n_add_r;
        stats.sirup.n_column_additions_v += n_add_v;
        stats.sirup.n_queries += n_queries;
        stats.sirup.n_columns_scanned += n_scanned;
        if (stats.collect_nnz) {
            stats.sirup.nnz_r_after = matrix_nnz_(r_data);
            stats.sirup.nnz_v_after = matrix_nnz_(v_data);
        }
        stats.sirup.elapsed_total += total_timer.elapsed();
        stats.refresh_legacy(stats.sirup);
    }

    template<class Int>
    void VRUDecomposition<Int>::set_cof_sirup_dims_(
            const std::vector<size_t>& counts)
    {
        const size_t n_dims = counts.size();
        dim_first.resize(n_dims);
        dim_last.resize(n_dims);
        _dim_first.resize(n_dims);
        _dim_last.resize(n_dims);
        is_elz_in_dim_.clear();
        size_t start = 0, reverse_start = 0;
        for (size_t d = 0; d < n_dims; ++d) {
            dim_first[d] = static_cast<Int>(start);
            start += counts[d];
            dim_last[d] = static_cast<Int>(start) - 1;
            _dim_first[d] = static_cast<Int>(reverse_start);
            reverse_start += counts[n_dims - d - 1];
            _dim_last[d] = static_cast<Int>(reverse_start) - 1;
            is_elz_in_dim_[d] = false;
        }
        n_rows = start;
    }

    template<class Int>
    VRUDecomposition<Int> VRUDecomposition<Int>::from_reduced_coboundary(
            MatrixData reduced, std::vector<size_t> dimension_sizes)
    {
        const size_t n = reduced.size();
        if (n > static_cast<size_t>(std::numeric_limits<Int>::max()))
            throw std::runtime_error("from_reduced_coboundary: too many cells");
        if (dimension_sizes.empty()) dimension_sizes.push_back(n);
        size_t total = 0;
        for (size_t count: dimension_sizes) {
            if (count > n - total)
                throw std::runtime_error(
                        "from_reduced_coboundary: invalid dimension sizes");
            total += count;
        }
        if (total != n)
            throw std::runtime_error(
                    "from_reduced_coboundary: invalid dimension sizes");

        VRUDecomposition out;
        out.has_d_data_ = false;
        out.dualize_ = true;
        out.set_cof_sirup_dims_(dimension_sizes);
        out._pivots.assign(n, Int(-1));
        for (size_t c = 0; c < n; ++c) {
            const auto& col = reduced[c];
            Int prev = -1;
            for (Int row: col) {
                if (row <= prev or row >= static_cast<Int>(c))
                    throw std::runtime_error("from_reduced_coboundary: R must "
                            "have sorted, unique, strictly upper entries");
                prev = row;
            }
            if (prev < 0) continue;
            if (out._pivots[prev] >= 0)
                throw std::runtime_error(
                        "from_reduced_coboundary: duplicate pivot in R");
            out._pivots[prev] = static_cast<Int>(c);
        }
        out.r_data = std::move(reduced);
        out.is_reduced = true;
        return out;
    }

    template<class Int>
    CoFSiRUPStats VRUDecomposition<Int>::remove_simplices_cohomology(
            const std::vector<size_t>& cells_to_remove,
            bool assume_triangular, bool assume_coface_closed,
            std::optional<ColumnRepr> col_repr)
    {
        Timer total_timer;
        CoFSiRUPStats stats;
        stats.column_repr = col_repr.value_or(col_repr_);
        if (not dualize_)
            throw std::runtime_error(
                    "CoF-SiRUP: requires a reverse-order coboundary decomposition");
        if (not is_reduced or has_tombstones())
            throw std::runtime_error(
                    "CoF-SiRUP: requires a reduced, non-tombstoned input");
        if (cells_to_remove.empty()) {
            stats.elapsed_total = total_timer.elapsed();
            return stats;
        }
        ensure_materialized_();
        const size_t n = n_rows;
        if (r_data.size() != n or _pivots.size() != n
            or (has_d_data_ and d_data.size() != n))
            throw std::runtime_error(
                    "CoF-SiRUP: requires materialized square R, not just pivots");
        const bool track_v = not v_data.empty();
        if (track_v) {
            if (v_data.size() != n or not is_unit_upper_triangular_(v_data))
                throw std::runtime_error(
                        "CoF-SiRUP: V must be unit upper triangular");
        }
        else if (not assume_triangular) {
            throw std::runtime_error("CoF-SiRUP: R-only input requires "
                    "assume_triangular=True; its R must admit R = D V "
                    "with unit upper triangular V");
        }
        if (not has_d_data_ and not assume_coface_closed)
            throw std::runtime_error("CoF-SiRUP: without retained D, verify "
                    "coface closure separately and set assume_coface_closed=True");

        auto removed = cells_to_remove;
        std::sort(removed.begin(), removed.end());
        removed.erase(std::unique(removed.begin(), removed.end()), removed.end());
        if (removed.back() >= n)
            throw std::runtime_error("CoF-SiRUP: removal index out of range");
        const std::unordered_set<size_t> scheduled(removed.begin(), removed.end());
        if (has_d_data_) {
            // For coboundary D, removed columns (not surviving columns)
            // must have no surviving rows. Only inspect these incidence lists.
            for (size_t i: removed) {
                for (Int row: d_data[i]) {
                    if (row < 0 or static_cast<size_t>(row) >= i)
                        throw std::runtime_error("CoF-SiRUP: invalid coboundary "
                                "order in a removed column");
                    if (scheduled.count(static_cast<size_t>(row)) == 0)
                        throw std::runtime_error("CoF-SiRUP: removal set is not "
                                "coface-closed (a removed cell has a surviving coface)");
                }
            }
        }
        stats.n_removed = removed.size();
        stats.elapsed_validation = total_timer.elapsed();

        Timer update_timer;
        dispatch_r_traits_(stats.column_repr, [&](auto tag) {
            using RTraits = typename decltype(tag)::type;
            typename RTraits::CachedColumn r_work;
            typename RTraits::CachedColumn v_work;
            bool reserved = false;
            // Only newly exposed pivots need physical removal now. Interior
            // entries on dead rows are harmless: projection onto live rows
            // commutes with XOR. Rows scheduled later are still live donors.
            auto dead = [&](Int row, size_t i) {
                return row >= 0 and static_cast<size_t>(row) <= i
                        and scheduled.count(static_cast<size_t>(row)) != 0;
            };
            for (size_t i: removed) {
                Int active = _pivots[i];
                _pivots[i] = -1;
                if (active < 0) continue;
                if (static_cast<size_t>(active) <= i
                    or r_data[active].empty() or r_data[active].back() != Int(i))
                    throw std::runtime_error("CoF-SiRUP: inconsistent pivot ownership");

                ++stats.n_pivot_losses;
                size_t chain_length = 0;
                bool cached = false;
                // Only the active column may be newer in the cache than in the matrix
                auto flush = [&]() {
                    if (not cached) return;
                    RTraits::load_from_cache(r_work, r_data[active]);
                    if (track_v)
                        RTraits::load_from_cache(v_work, v_data[active]);
                    cached = false;
                };
                for (;;) {
                    Int r;
                    if (cached) {
                        r = RTraits::low(r_work);
                        while (dead(r, i)) {
                            r_work.flip(r);
                            ++stats.n_lazy_row_erases;
                            r = RTraits::low(r_work);
                        }
                    } else {
                        auto& col = r_data[active];
                        while (not col.empty() and dead(col.back(), i)) {
                            col.pop_back();
                            ++stats.n_lazy_row_erases;
                        }
                        r = col.empty() ? Int(-1) : col.back();
                    }
                    if (r < 0) break;
                    Int& owner = _pivots[r];
                    if (owner < 0) {
                        owner = active;
                        break;
                    }
                    Int src = owner;
                    if (active < owner) {
                        // The active column is now the donor; materialize it first
                        flush();
                        src = active;
                        active = owner;
                    }
                    if (not cached) {
                        if (not reserved) {
                            RTraits::reserve(r_work, n);
                            if (track_v)
                                RTraits::reserve(v_work, n);
                            reserved = true;
                        }
                        RTraits::load_to_cache(r_data[active], r_work);
                        if (track_v)
                            RTraits::load_to_cache(v_data[active], v_work);
                        cached = true;
                    }
                    RTraits::add_to_cached(r_data[src], r_work);
                    ++stats.n_column_additions_r;
                    if (track_v) {
                        RTraits::add_to_cached(v_data[src], v_work);
                        ++stats.n_column_additions_v;
                    }
                    // The earlier column keeps its pivot; the later column
                    // becomes the sole active column, with a smaller low.
                    owner = src;
                    ++chain_length;
                }
                flush();
                stats.max_repair_chain = std::max(stats.max_repair_chain,
                                                  chain_length);
            }
        });
        stats.elapsed_update = update_timer.elapsed();

        Timer compaction_timer;
        // Final projection into compact order. Remap the already-maintained
        // pivot table and preserve both filtration and matrix-space grading.
        std::vector<Int> old_to_new(n, Int(-1));
        size_t remaining = 0, next_removed = 0;
        for (size_t c = 0; c < n; ++c) {
            if (next_removed < removed.size() and removed[next_removed] == c)
                ++next_removed;
            else
                old_to_new[c] = static_cast<Int>(remaining++);
        }
        std::vector<size_t> survivors_by_dim(dim_first.size(), 0);
        for (size_t d = 0; d < _dim_first.size(); ++d) {
            if (_dim_last[d] < _dim_first[d]) continue;
            const auto lo = std::lower_bound(removed.begin(), removed.end(),
                                            static_cast<size_t>(_dim_first[d]));
            const auto hi = std::upper_bound(lo, removed.end(),
                                            static_cast<size_t>(_dim_last[d]));
            survivors_by_dim[_dim_first.size() - d - 1]
                    = static_cast<size_t>(_dim_last[d] - _dim_first[d] + 1)
                      - static_cast<size_t>(hi - lo);
        }
        while (survivors_by_dim.size() > 1 and survivors_by_dim.back() == 0)
            survivors_by_dim.pop_back();

        auto compact_column = [&](MatrixData& m, size_t c, size_t target) {
            auto& col = m[c];
            size_t write = 0;
            for (Int r: col) {
                const Int p = old_to_new[r];
                if (p >= 0) col[write++] = p;
            }
            col.resize(write);
            if (target != c) m[target] = std::move(col);
        };
        for (size_t c = 0; c < n; ++c) {
            const Int target = old_to_new[c];
            if (target < 0) continue;
            const auto p = static_cast<size_t>(target);
            compact_column(r_data, c, p);
            if (track_v) compact_column(v_data, c, p);
            if (has_d_data_) compact_column(d_data, c, p);
            _pivots[p] = _pivots[c] < 0 ? Int(-1) : old_to_new[_pivots[c]];
        }
        r_data.resize(remaining);
        if (track_v) v_data.resize(remaining);
        if (has_d_data_) d_data.resize(remaining);
        _pivots.resize(remaining);
        u_data_t.clear();
        invalidate_dynamic_();
        set_cof_sirup_dims_(survivors_by_dim);

        stats.elapsed_compaction = compaction_timer.elapsed();
        stats.elapsed_total = total_timer.elapsed();
        return stats;
    }

    template<class Int>
    template<class RTraits>
    void VRUDecomposition<Int>::reduce_parallel_r_only_impl(const ReductionParams& params)
    {
        CALI_CXX_MARK_FUNCTION;
        using namespace std::placeholders;

        size_t n_cols = size();

        if (n_cols == 0)
            return;

        using MatrixTraits = RTraits;
        using Column = typename MatrixTraits::Column;
        using AMatrix = std::vector<typename MatrixTraits::APColumn>;

        const int n_threads = std::min(params.n_threads, std::max(1, static_cast<int>(n_cols / params.advanced.chunk_size)));

        Timer timer_prepare;

        AMatrix ar_matrix(n_cols);
        AtomicIdxVector pivots(n_rows);

        tf::Executor executor(n_threads);

        // move data to ar_matrix and set pivots in parallel
        {
            tf::Taskflow taskflow_prepare;
            taskflow_prepare.for_each_index((size_t)0, n_cols, (size_t)1,
                    [this, &ar_matrix](size_t col_idx) {
                        ar_matrix[col_idx] = new Column(std::move(r_data[col_idx]));
                        assert(MatrixTraits::check_col_duplicates(ar_matrix[col_idx]).empty());
                    });
            taskflow_prepare.for_each_index((size_t)0, n_rows, (size_t)1,
                    [&pivots](size_t col_idx) {
                        pivots[col_idx].store(-1, std::memory_order_relaxed);
                    });
            executor.run(taskflow_prepare).get();
        }
        timings_.prepare = timer_prepare.elapsed();

        spd::debug("Pivots initialized");

        // copy_back_to_r mirrors the classic has_d_data_ gate: the ordinary
        // ctor+reduce path keeps R in r_data; the fused diagram-only path frees the
        // working columns and leaves the pivots-only state.
        reduce_parallel_r_only_core_<RTraits>(params, executor, ar_matrix, pivots,
                n_cols, n_threads, has_d_data_);
    }

    // Parallel R-only core: consumes a prepared working-column array (built by the
    // classic prepare from r_data, or by a fused from-filtration builder) plus an
    // initialized pivots array, and runs the reduction, copy-back (or free),
    // copy-pivots, and teardown. parallel_reduction itself is untouched.
    template<class Int>
    template<class RTraits>
    void VRUDecomposition<Int>::reduce_parallel_r_only_core_(const ReductionParams& params,
            tf::Executor& executor,
            typename RTraits::AMatrix& ar_matrix,
            AtomicIdxVector& pivots, size_t n_cols, int n_threads,
            bool copy_back_to_r)
    {
        using MatrixTraits = RTraits;
        using Column = typename MatrixTraits::Column;
        using MemoryReclaimC = MemoryReclaim<Column>;

        std::atomic<typename MemoryReclaimC::EpochCounter> counter;
        counter = 0;

        std::atomic<int> next_free_chunk = 0;
        std::vector<std::atomic<int>> next_free_chunks(_dim_first.size());
        for(auto& nfc : next_free_chunks) {
            nfc.store(0, std::memory_order_relaxed);
        }

        std::vector<std::thread> ts;
        std::vector<std::unique_ptr<MemoryReclaimC>> mms;
        std::vector<ThreadStats> stats;

        mms.reserve(n_threads);
        stats.reserve(n_threads);

        // Apparent-pairs resolver (decorated matrix): non-null only on the lean fused
        // R-only path built with use_apparent_pairs (reduce_from_filtration_fused,
        // compute_v=false). The local view outlives the worker threads (they join
        // below). nullptr => the reducer's hook is a no-op branch; the classic
        // ctor+reduce path never sets apparent_. Copy-back would turn the null
        // apparent slots into wrongly-empty r_data columns, hence the assert.
        ApparentResolver<Int> resolver_view{ apparent_.get(), &apparent_resolve_fn_ };
        const ApparentResolver<Int>* resolver = resolver_view.active() ? &resolver_view : nullptr;
        assert(resolver == nullptr or not copy_back_to_r);

        Timer timer_reduction;

        for(int thread_idx = 0; thread_idx < n_threads; ++thread_idx) {

            mms.emplace_back(new MemoryReclaimC(n_threads, counter, thread_idx));
            stats.emplace_back(thread_idx);

            ts.emplace_back(parallel_reduction<MatrixTraits, Int, MemoryReclaimC>,
                    std::ref(ar_matrix), std::ref(pivots), std::ref(next_free_chunk),
                    params, thread_idx, mms[thread_idx].get(), std::ref(stats[thread_idx]),
                    std::ref(next_free_chunks), std::ref(_dim_first), std::ref(_dim_last), resolver);

#ifdef __linux__
            cpu_set_t cpuset;
            CPU_ZERO(&cpuset);
            CPU_SET(thread_idx, &cpuset);
            int rc = pthread_setaffinity_np(ts[thread_idx].native_handle(), sizeof(cpu_set_t), &cpuset);
            if (rc != 0) { std::cerr << "Error calling pthread_setaffinity_np: " << rc << "\n"; }
#endif
        }

        spd::info("{} threads created", ts.size());

        for(auto& t: ts) {
            t.join();
        }

        // Workers in parallel_reduction set-and-return on interrupt; the
        // orchestrator throws on the joining thread.
        if (oineus::interrupted())
            throw oineus::interrupted_exception{};

        timings_.reduce = timer_reduction.elapsed();
        for (const auto& s: stats) {
            timings_.n_column_additions_r += s.n_column_additions_r;
            timings_.n_column_additions_v += s.n_column_additions_v;
            timings_.elapsed_column_additions
                    += s.elapsed_column_additions;
        }

        if (params.verbose) {
            long total_cleared = 0;
            for(const auto& s: stats) {
                total_cleared += s.n_cleared;
                spd::info("Thread {}: cleared {}, right jumps {}", s.thread_id, s.n_cleared, s.n_right_pivots);
            }
            spd::info("n_threads = {}, chunk = {}, total_cleared = {}, elapsed = {} sec", n_threads, params.advanced.chunk_size, total_cleared, timings_.reduce);
        }

#ifdef OINEUS_GATHER_ADD_STATS
        write_add_stats_file(stats);
#endif
        {
            Timer timer_copy_back;
            if (copy_back_to_r) {
                // Normal path: move the reduced columns back into r_data.
                tf::Taskflow taskflow_finish;
                taskflow_finish.for_each_index((size_t)0, n_cols, (size_t)1,
                        [this, &ar_matrix](size_t col_idx) {
                            auto p = ar_matrix[col_idx].load(std::memory_order_relaxed);
                            if (p) {
                                r_data[col_idx] = std::move(*p);
                                delete p;
                            } else {
                                r_data[col_idx].clear();
                            }
                        });
                executor.run(taskflow_finish).get();
            } else {
                // Fused diagram-only path (reduce_from_filtration, R-only): the
                // reduced R contents are never needed -- the diagram is read from
                // _pivots alone (diagram_general's from_pivots branch) -- so free
                // the working columns WITHOUT copying them back and leave r_data
                // empty. This is the "skip copy-back" win and the pivots-only
                // post-state. (n_cols is captured for the resize below, since
                // r_data.size() becomes 0 here.)
                tf::Taskflow taskflow_free;
                taskflow_free.for_each_index((size_t)0, n_cols, (size_t)1,
                        [&ar_matrix](size_t col_idx) {
                            delete ar_matrix[col_idx].load(std::memory_order_relaxed);
                        });
                executor.run(taskflow_free).get();
                r_data.clear();
            }
            timings_.copy_back = timer_copy_back.elapsed();
        }

        {
            Timer timer_copy_pivots;
            tf::Taskflow taskflow_copy_pivots;
            // pivots are indexed by row, as in the serial reduction
            _pivots.clear();
            _pivots.resize(pivots.size());
            taskflow_copy_pivots.for_each_index((size_t)0, pivots.size(), (size_t)1,
                    [this, &pivots](size_t row_idx) {
                        _pivots[row_idx] = pivots[row_idx].load(std::memory_order_relaxed);
                    });
            executor.run(taskflow_copy_pivots).get();
            timings_.copy_pivots = timer_copy_pivots.elapsed();
        }

        // Free the working columns retired during reduction (deferred by the
        // hazard-pointer reclaimers). This is real teardown of the working
        // matrix, so account it under copy_back rather than leaving it untimed
        // at scope exit. Safe now that all worker threads have joined.
        {
            Timer timer_teardown;
            mms.clear();
            timings_.copy_back += timer_teardown.elapsed();
        }

        is_reduced = true;
    }

    template<class Int>
    template<class RVTraits>
    void VRUDecomposition<Int>::reduce_parallel_rv_impl(const ReductionParams& params)
    {
        CALI_CXX_MARK_FUNCTION;
        using namespace std::placeholders;

        size_t n_cols = size();

        if (n_cols == 0)
            return;

        int n_threads = std::min(params.n_threads, std::max(1, static_cast<int>(n_cols / params.advanced.chunk_size)));

        Timer timer_prepare;

        v_data = std::vector<IntSparseColumn>(n_cols);

        using MatrixTraits = RVTraits;

        using RVColumn = typename MatrixTraits::Column;
        using RVMatrix = std::vector<typename MatrixTraits::APColumn>;

        RVMatrix r_v_matrix(n_cols);

        AtomicIdxVector pivots(n_rows);

        tf::Executor executor(n_threads);

        // move data to r_v_matrix and set pivots in parallel (classic prepare: the
        // boundary column is copied into the fused RV working column)
        {
            tf::Taskflow taskflow_prepare;

            taskflow_prepare.for_each_index((size_t)0, n_cols, (size_t)1,
                    [this, &r_v_matrix](size_t col_idx) {
                        IntSparseColumn v_column = {static_cast<Int>(col_idx)};
                        r_v_matrix[col_idx] = new RVColumn(r_data[col_idx], v_column);
                    });
            taskflow_prepare.for_each_index((size_t)0, n_rows, (size_t)1,
                    [&pivots](size_t col_idx) {
                        pivots[col_idx].store(-1, std::memory_order_relaxed);
                    });
            executor.run(taskflow_prepare).get();
        }
        timings_.prepare = timer_prepare.elapsed();

        reduce_parallel_rv_core_<RVTraits>(params, executor, r_v_matrix,
                pivots, n_cols, n_threads, /*keep_working=*/false);
    }

    // Parallel RV core: consumes a prepared working RV-column array (built by the
    // classic prepare from r_data, or by a fused from-filtration builder) plus an
    // initialized pivots array, runs the reduction, optional ELZ restore, copy-back
    // into r_data/v_data, copy-pivots, and teardown. Assumes v_data is sized to
    // n_cols by the caller. parallel_reduction itself is untouched.
    template<class Int>
    template<class RVTraits>
    void VRUDecomposition<Int>::reduce_parallel_rv_core_(const ReductionParams& params,
            tf::Executor& executor,
            typename RVTraits::AMatrix& r_v_matrix,
            AtomicIdxVector& pivots, size_t n_cols, int n_threads,
            bool keep_working)
    {
        using MatrixTraits = RVTraits;
        using RVColumn = typename MatrixTraits::Column;
        using MemoryReclaimC = MemoryReclaim<RVColumn>;

        std::atomic<typename MemoryReclaimC::EpochCounter> counter;
        counter = 0;

        std::atomic<int> next_free_chunk = 0;
        std::vector<std::atomic<int>> next_free_chunks(_dim_first.size());
        for(auto& nfc : next_free_chunks) {
            nfc.store(0, std::memory_order_seq_cst);
        }

        std::vector<std::thread> ts;
        std::vector<std::unique_ptr<MemoryReclaimC>> mms;
        std::vector<ThreadStats> stats;

        mms.reserve(n_threads);
        stats.reserve(n_threads);

        // Apparent-pairs resolver (decorated matrix): non-null only on the lean fused
        // path built with use_apparent_pairs. The local view outlives the worker threads
        // (they join below). nullptr => the reducer's hook is a no-op branch.
        ApparentResolver<Int> resolver_view{ apparent_.get(), &apparent_resolve_fn_ };
        const ApparentResolver<Int>* resolver = resolver_view.active() ? &resolver_view : nullptr;

        Timer timer_reduction;

        for(int thread_idx = 0; thread_idx < n_threads; ++thread_idx) {

            mms.emplace_back(new MemoryReclaimC(n_threads, counter, thread_idx));
            stats.emplace_back(thread_idx);

            ts.emplace_back(parallel_reduction<MatrixTraits, Int, MemoryReclaimC>,
                    std::ref(r_v_matrix), std::ref(pivots), std::ref(next_free_chunk),
                    params, thread_idx, mms[thread_idx].get(), std::ref(stats[thread_idx]),
                    std::ref(next_free_chunks), std::ref(_dim_first),
                    std::ref(_dim_last), resolver);

#ifdef __linux__
            cpu_set_t cpuset;
            CPU_ZERO(&cpuset);
            CPU_SET(thread_idx, &cpuset);
            int rc = pthread_setaffinity_np(ts[thread_idx].native_handle(), sizeof(cpu_set_t), &cpuset);
            if (rc != 0) { std::cerr << "Error calling pthread_setaffinity_np: " << rc << "\n"; }
#endif
        }

        spd::info("{} threads created", ts.size());

        for(auto& t: ts) {
            t.join();
        }

        if (oineus::interrupted())
            throw oineus::interrupted_exception{};

        timings_.reduce = timer_reduction.elapsed();
        for (const auto& s: stats) {
            timings_.n_column_additions_r += s.n_column_additions_r;
            timings_.n_column_additions_v += s.n_column_additions_v;
            timings_.elapsed_column_additions
                    += s.elapsed_column_additions;
        }

        if (params.verbose) {
            long total_cleared = 0;
            for(const auto& s: stats) {
                total_cleared += s.n_cleared;
                spd::info("Thread {}: cleared {}, right jumps {}", s.thread_id, s.n_cleared, s.n_right_pivots);
            }
            spd::info("n_threads = {}, chunk = {}, total_cleared = {}, elapsed = {} sec", n_threads, params.advanced.chunk_size, total_cleared, timings_.reduce);
        }

#ifdef OINEUS_GATHER_ADD_STATS
        write_add_stats_file(stats);
#endif
        const size_t n_workers = std::max<size_t>(1, std::min(static_cast<size_t>(n_threads), n_cols));

        // Deterministic static partitioning to avoid a hot global fetch_add in tight loops.

        // thread_times (optional): if given, filled with each worker's wall-clock
        // so callers can measure load imbalance of the equal-column-count split.
        auto run_parallel_cols = [this, n_workers](dim_type dim, const auto& fn,
                                                   std::vector<double>* thread_times = nullptr) {
            if (dualize()) {
                dim = _dim_first.size() - dim - 1;
            }
            const size_t start_idx = static_cast<size_t>(_dim_first[dim]);
            const size_t end_idx   = static_cast<size_t>(_dim_last[dim]) + 1;
            const size_t n_cols_in_dim = end_idx - start_idx;
            if (n_cols_in_dim == 0)
                return;

            const size_t n_workers_eff = std::min(n_workers, n_cols_in_dim);
            if (thread_times)
                thread_times->assign(n_workers_eff, 0.0);

            // Equal-column-count contiguous blocks. This is badly imbalanced on
            // cohomology (the ELZ violations cluster in one column range, so one
            // worker does ~all the work), BUT a work-balanced dynamic split is
            // WORSE: restore_elz_column reads neighbour columns, so processing the
            // heavy range out of increasing order makes columns read not-yet-
            // restored neighbours and re-do work, blowing total work up ~Nx. The
            // in-order contiguous walk of the heavy range is the minimal-work serial
            // chain; the coh bottleneck is intrinsic order-dependence, not scheduling.
            std::vector<std::thread> workers;
            workers.reserve(n_workers_eff);

            for (size_t tid = 0; tid < n_workers_eff; ++tid) {
                const size_t begin = start_idx + (tid * n_cols_in_dim) / n_workers_eff;
                const size_t end   = start_idx + ((tid + 1) * n_cols_in_dim) / n_workers_eff;
                workers.emplace_back([begin, end, &fn, thread_times, tid]() {
                    Timer tm;
                    for (size_t col_idx = begin; col_idx < end; ++col_idx) {
                        fn(col_idx);
                    }
                    if (thread_times)
                        (*thread_times)[tid] = tm.elapsed();
                });
            }

            for (auto& t : workers) {
                t.join();
            }
        };

        // auto run_parallel_cols = [n_cols, n_workers](const auto& fn) {
        //     std::vector<std::thread> workers;
        //     workers.reserve(n_workers);
        //
        //     for (size_t tid = 0; tid < n_workers; ++tid) {
        //         const size_t begin = (tid * n_cols) / n_workers;
        //         const size_t end = ((tid + 1) * n_cols) / n_workers;
        //         workers.emplace_back([begin, end, &fn]() {
        //             for (size_t col_idx = begin; col_idx < end; ++col_idx) {
        //                 fn(col_idx);
        //             }
        //         });
        //     }
        //
        //     for (auto& t : workers) {
        //         t.join();
        //     }
        // };


        const bool do_restore = params.advanced.dims_to_restore_elz.size() > 0;
        // Keep-working hands the live RV columns to the decomposition, so every
        // column must be non-null (the optimizer and materialize read V on cleared
        // columns); run the Bauer fill for keep_working as well as for restore_elz.
        // The apparent (decorated-matrix) lean form deliberately keeps null slots
        // (apparent columns, and cleared births whose death partner is apparent), so
        // the eager Bauer fill is skipped -- diagram reads _pivots, and the lazy
        // materialize_from_working_ reconstructs R, V on demand via the resolver.
        const bool apparent_lean = (resolver != nullptr);
        const bool need_bauer = (do_restore or keep_working) and not apparent_lean;

        // Snapshot of pre-restore pointers, populated only when restoring ELZ so
        // the pointers restore_elz replaces can be freed without a double-free.
        std::vector<RVColumn*> r_v_matrix_copy;

        if (need_bauer) {
            Timer timer_bauer;

            // Bauer-trick fill for ALL cleared columns across every dim. Both the
            // copy-back below and the kept working form require every column
            // pointer to be non-null.
            {
                std::atomic<Int> missing_bauer_col{-1};
                for (dim_type d = 0;
                     d < static_cast<dim_type>(_dim_first.size()); ++d) {
                    run_parallel_cols(dualize() ? _dim_first.size() - d - 1 : d,
                                      [&](size_t col_idx) {
                        auto p = r_v_matrix[col_idx].load(std::memory_order_relaxed);
                        if (p != nullptr) return;
                        const Int pivot_col = pivots[col_idx].load(std::memory_order_relaxed);
                        if (pivot_col < 0) {
                            Int expected = -1;
                            missing_bauer_col.compare_exchange_strong(expected, static_cast<Int>(col_idx),
                                    std::memory_order_relaxed, std::memory_order_relaxed);
                            return;
                        }
                        auto pivot_ptr = r_v_matrix[pivot_col].load(std::memory_order_relaxed);
                        if (pivot_ptr == nullptr) {
                            Int expected = -1;
                            missing_bauer_col.compare_exchange_strong(expected, static_cast<Int>(col_idx),
                                    std::memory_order_relaxed, std::memory_order_relaxed);
                            return;
                        }
                        IntSparseColumn filled_v_col(pivot_ptr->r_column);
                        auto* new_col = new RVColumn(IntSparseColumn(), std::move(filled_v_col));
                        r_v_matrix[col_idx].store(new_col, std::memory_order_relaxed);
                    });
                }
                if (missing_bauer_col.load(std::memory_order_relaxed) >= 0) {
                    throw std::runtime_error("Bauer trick failed while filling V in reduce_parallel_rv");
                }
            }
            timings_.bauer = timer_bauer.elapsed();

            if (do_restore) {
                Timer timer_restore;
                // snapshot pointers before restore_elz swaps some of them
                r_v_matrix_copy.assign(n_cols, nullptr);
                for(size_t col_idx = 0; col_idx < n_cols; ++col_idx) {
                    r_v_matrix_copy[col_idx] = r_v_matrix[col_idx].load(std::memory_order_relaxed);
                }

                // ELZ restore over the requested dims (others stay unrestored but
                // still have valid Bauer-filled V columns).
                for(dim_type dim: params.advanced.dims_to_restore_elz) {
                    if (dim >= static_cast<dim_type>(_dim_first.size()))
                        continue;   // as in the serial reduction
                    // Dedicated parallel restore: each worker owns one reusable
                    // (v_work, r_work) cached-column pair (the col_repr-chosen
                    // representation) and reuses it across its contiguous column
                    // block, so the O(n) dense buffer is allocated once per worker
                    // rather than once per column. Contiguous in-order blocks are
                    // intentional: restore_elz_column reads neighbour columns, so the
                    // in-increasing-order walk of the (cohomology) heavy range is the
                    // minimal-work serial chain -- a balanced/out-of-order split blows
                    // total work up. Per-thread wall times feed restore_thread_times.
                    const dim_type _d = dualize()
                            ? static_cast<dim_type>(_dim_first.size()) - dim - 1 : dim;
                    const size_t cs = static_cast<size_t>(_dim_first[_d]);
                    const size_t ce = static_cast<size_t>(_dim_last[_d]) + 1;
                    const size_t ncol = ce - cs;
                    if (ncol > 0) {
                        const size_t nw = std::min(n_workers, ncol);
                        dbg_restore_thread_times_.assign(nw, 0.0);
                        std::vector<std::thread> restore_workers;
                        restore_workers.reserve(nw);
                        for (size_t tid = 0; tid < nw; ++tid) {
                            const size_t begin = cs + (tid * ncol) / nw;
                            const size_t end   = cs + ((tid + 1) * ncol) / nw;
                            restore_workers.emplace_back(
                                    [this, &r_v_matrix, begin, end, tid, n_cols]() {
                                Timer tm;
                                using RTraits =
                                        typename RVTraits::RMatrixTraits;
                                typename RVTraits::ComponentCachedColumn
                                        v_work, r_work;
                                RTraits::reserve(v_work, n_cols);
                                RTraits::reserve(r_work, n_rows);
                                SparseColumn<Int> kept_v;   // survivor scratch, reused across columns
                                for (size_t col_idx = begin; col_idx < end; ++col_idx)
                                    restore_elz_column_parallel_repr<RVTraits>(
                                            r_v_matrix, col_idx, v_work, r_work, kept_v);
                                dbg_restore_thread_times_[tid] = tm.elapsed();
                            });
                        }
                        for (auto& w : restore_workers)
                            w.join();
                    }
                    // is_elz_in_dim_ uses the internal _dim key (matrix layout).
                    const dim_type _dim = static_cast<dim_type>(_dim_from_dim(dim));
                    set_is_elz_flag(_dim, true);
                }
                timings_.restore_elz = timer_restore.elapsed();
            }
        }

        Timer timer_copy_back;
        // Shared error capture for the parallel copy-back branches: worker tasks
        // must not throw (that would std::terminate), so record the first invariant
        // violation and throw on the joining thread afterwards.
        std::atomic<bool> cb_error{false};
        std::atomic<Int> cb_err_col{-1};
        std::atomic<int> cb_err_code{0};   // 1=pivot mismatch, 2=V not 1-diag, 3=null column
        auto cb_record = [&](int code, Int col) {
            cb_err_code.store(code, std::memory_order_relaxed);
            cb_err_col.store(col, std::memory_order_relaxed);
            cb_error.store(true, std::memory_order_relaxed);
        };
        auto cb_throw_if_error = [&]() {
            if (not cb_error.load(std::memory_order_relaxed))
                return;
            const std::string col = std::to_string(cb_err_col.load(std::memory_order_relaxed));
            switch (cb_err_code.load(std::memory_order_relaxed)) {
                case 3: throw std::runtime_error("NULL column after restore_elz in reduce_parallel_rv (col " + col + ")");
                case 1: throw std::runtime_error("pivots[low(r_data[col_idx])] != col_idx (col " + col + ")");
                default: throw std::runtime_error("V column is not 1-diag (col " + col + ")");
            }
        };
        if (keep_working) {
            // Free the pre-restore versions that restore_elz replaced; the current
            // (live) pointers move into working_rv_. r_data/v_data stay empty and
            // are reconstructed lazily by materialize_from_working_().
            if (do_restore) {
                for(size_t col_idx = 0; col_idx < n_cols; ++col_idx) {
                    auto p_current = r_v_matrix[col_idx].load(std::memory_order_relaxed);
                    auto p_original = r_v_matrix_copy[col_idx];
                    if (p_current != p_original)
                        delete p_original;
                }
            }
            working_rv_ = std::move(r_v_matrix);
            has_working_rv_ = true;
        } else if (do_restore) {
            // Restore branch: every column is non-null (restore_elz already
            // Bauer-filled), so the move has no cross-column dependency -> flat
            // parallel pass over all columns, then a parallel free pass.
            {
                tf::Taskflow tf_move;
                tf_move.for_each_index((size_t) 0, n_cols, (size_t) 1, [&](size_t col_idx) {
                    auto p = r_v_matrix[col_idx].load(std::memory_order_relaxed);
                    if (p == nullptr) {
                        cb_record(3, static_cast<Int>(col_idx));
                        return;
                    }
                    r_data[col_idx] = std::move(p->r_column);
                    v_data[col_idx] = std::move(p->v_column);
                    if (r_data[col_idx].size() > 0
                        and pivots[r_data[col_idx].back()] != static_cast<Int>(col_idx))
                        cb_record(1, static_cast<Int>(col_idx));
                    if (v_data[col_idx].empty() or v_data[col_idx].back() != static_cast<Int>(col_idx))
                        cb_record(2, static_cast<Int>(col_idx));
                });
                executor.run(tf_move).get();
            }
            {
                tf::Taskflow tf_free;
                tf_free.for_each_index((size_t) 0, n_cols, (size_t) 1, [&](size_t col_idx) {
                    auto p_current = r_v_matrix[col_idx].load(std::memory_order_relaxed);
                    auto p_original = r_v_matrix_copy[col_idx];
                    if (p_current == p_original) {
                        delete p_current;
                    } else {
                        delete p_current;
                        delete p_original;
                    }
                });
                executor.run(tf_free).get();
            }
            cb_throw_if_error();
        } else {
            // Plain branch: cleared columns Bauer-fill V from r_data[pivots[col]],
            // which is a HIGHER-dim column already moved (loop is high->low). So the
            // dim loop stays serial and only the inner column loop is parallel; within
            // a dim every column writes its own r_data/v_data and reads only
            // already-finished higher dims.
            for (int dim_idx = int(_dim_first.size()) - 1; dim_idx >= 0; --dim_idx) {
                const Int lo = _dim_first[dim_idx];
                const Int hi = _dim_last[dim_idx];   // inclusive
                if (hi < lo)
                    continue;
                tf::Taskflow tf_cb;
                tf_cb.for_each_index(static_cast<size_t>(lo), static_cast<size_t>(hi) + 1, (size_t) 1,
                        [&](size_t col_idx) {
                    auto p = r_v_matrix[col_idx].load(std::memory_order_relaxed);
                    if (p) {
                        r_data[col_idx] = std::move(p->r_column);
                        v_data[col_idx] = std::move(p->v_column);
                        if (r_data[col_idx].size() > 0
                            and pivots[r_data[col_idx].back()] != static_cast<Int>(col_idx))
                            cb_record(1, static_cast<Int>(col_idx));
                        delete p;
                    } else {
                        // cleared column: Bauer's trick fills V from the higher-dim R
                        r_data[col_idx].clear();
                        v_data[col_idx] = r_data[pivots[col_idx]];
                    }
                    if (v_data[col_idx].empty() or v_data[col_idx].back() != static_cast<Int>(col_idx))
                        cb_record(2, static_cast<Int>(col_idx));
                });
                executor.run(tf_cb).get();
            }
            cb_throw_if_error();
        }
        timings_.copy_back = timer_copy_back.elapsed();

        {
            Timer timer_copy_pivots;
            tf::Taskflow taskflow_copy_pivots;
            // pivots are indexed by row, as in the serial reduction
            _pivots.clear();
            _pivots.resize(pivots.size());
            taskflow_copy_pivots.for_each_index((size_t)0, pivots.size(), (size_t)1,
                    [this, &pivots](size_t row_idx) {
                        _pivots[row_idx] = pivots[row_idx].load(std::memory_order_relaxed);
                    });
            executor.run(taskflow_copy_pivots).get();
            timings_.copy_pivots = timer_copy_pivots.elapsed();
        }

        // Free the working columns retired during reduction (deferred by the
        // hazard-pointer reclaimers). This is real teardown of the working
        // matrix, so account it under copy_back rather than leaving it untimed
        // at scope exit. Safe now that all worker threads have joined.
        {
            Timer timer_teardown;
            mms.clear();
            timings_.copy_back += timer_teardown.elapsed();
        }

        is_reduced = true;
    }

    // Deferred copy-back: build at-rest r_data/v_data from the kept working RV
    // columns, then drop the working form. The non-apparent keep-working core always
    // Bauer-fills (every column non-null), so that is a flat move.
    //
    // The apparent (decorated-matrix) lean form skips the eager Bauer fill and leaves
    // two kinds of null slots, reconstructed here on demand:
    //   - apparent columns: R = the cell's direct (co)boundary (via the resolver),
    //     V = identity {col} (an apparent column is already reduced).
    //   - cleared births whose death partner was apparent: R = empty, V = R[death]
    //     (Bauer's trick), where R[death] is now materialized (pass 2).
    // After this runs the decomposition is a self-contained at-rest R = D V, so the
    // apparent state is dropped.
    template<class Int>
    void VRUDecomposition<Int>::materialize_from_working_()
    {
        if (not has_working_rv_)
            return;
        const size_t nc = working_rv_.size();
        r_data = MatrixData(nc);
        v_data = MatrixData(nc);

        const bool apparent = (apparent_ and not apparent_->empty());

        if (not apparent) {
            for(size_t col = 0; col < nc; ++col) {
                auto* p = working_rv_[col].load(std::memory_order_relaxed);
                r_data[col] = std::move(p->r_column);
                v_data[col] = std::move(p->v_column);
                delete p;
            }
        } else {
            // Pass 1: move the genuine columns, resolve the apparent ones, and record
            // the cleared births (null, non-apparent) to Bauer-fill in pass 2.
            std::vector<size_t> cleared_births;
            for(size_t col = 0; col < nc; ++col) {
                auto* p = working_rv_[col].load(std::memory_order_relaxed);
                if (p != nullptr) {
                    r_data[col] = std::move(p->r_column);
                    v_data[col] = std::move(p->v_column);
                    delete p;
                } else if (apparent_->is_apparent(static_cast<Int>(col))) {
                    r_data[col] = apparent_resolve_fn_(static_cast<Int>(col));
                    v_data[col] = IntSparseColumn{static_cast<Int>(col)};
                } else {
                    // cleared birth: V filled by Bauer's trick in pass 2
                    if (col >= _pivots.size() or _pivots[col] < 0)
                        throw std::runtime_error("materialize_from_working_: null column is neither apparent nor a cleared birth");
                    cleared_births.push_back(col);
                }
            }
            // Pass 2: V[birth] = R[death], with R[death] now fully materialized.
            for(size_t col : cleared_births)
                v_data[col] = r_data.at(static_cast<size_t>(_pivots[col]));
        }

        working_rv_.clear();
        has_working_rv_ = false;
        apparent_.reset();
        apparent_resolve_fn_ = nullptr;
    }

    template<class Int>
    template<class Real>
    void VRUDecomposition<Int>::emit_column_(const FiltrationValues<Real, Int>& fil, size_t col_idx,
            Int col_low_val, bool col_zero, const std::vector<char>& is_pivot_row,
            bool include_all, bool include_inf_points, bool only_zero_persistence,
            Diagrams<Real>& out) const
    {
        if (col_zero) {
            if (not include_inf_points or is_pivot_row[col_idx])
                // we don't want infinite points or col_idx is a negative simplex
                return;

            // point at infinity
            auto simplex_idx = fil.index_in_filtration(col_idx, dualize());
            dim_type dim = fil.dim_by_sorted_id(simplex_idx);
            Real birth = fil.value_by_sorted_id(simplex_idx);
            auto simplex_idx_us = fil.get_id_by_sorted_id(simplex_idx);

            out.add_point(dim, birth, fil.infinity(), simplex_idx, plus_inf, simplex_idx_us, plus_inf);
        } else {
            // finite point
            Int death_idx = fil.index_in_filtration(col_idx, dualize());
            Int birth_idx = fil.index_in_filtration(col_low_val, dualize());
            Real birth = fil.value_by_sorted_id(birth_idx), death = fil.value_by_sorted_id(death_idx);

            bool include_point = include_all or (only_zero_persistence ? birth == death : birth != death);

            if (not include_point)
                return;

            dim_type dim = fil.dim_by_sorted_id(birth_idx);
            Int birth_idx_us = fil.get_id_by_sorted_id(birth_idx), death_idx_us = fil.get_id_by_sorted_id(death_idx);

            if (dualize()) {
                out.add_point(dim - 1, death, birth, death_idx, birth_idx, death_idx_us, birth_idx_us);
            } else {
                out.add_point(dim, birth, death, birth_idx, death_idx, birth_idx_us, death_idx_us);
            }
        }
    }

    template<class Int>
    template<class Real>
    Diagrams<Real> VRUDecomposition<Int>::diagram_general_serial(const FiltrationValues<Real, Int>& fil, bool include_all, bool include_inf_points, bool only_zero_persistence) const
    {
        if (not is_reduced)
            throw std::runtime_error("Cannot compute diagram from non-reduced matrix, call reduce_parallel");

        Diagrams<Real> result = fil.size() == 0 ? Diagrams<Real>() : Diagrams<Real>(fil.max_dim());

        // Diagram needs only low(R[col]) and is_zero(R[col]) per column. When R is
        // materialized we read it directly; in the fused / diagram-only state R is
        // not kept, so derive both from _pivots (invert it: col_to_low[c] = r where
        // _pivots[r] == c). Both yield identical diagrams. The matrix is square, so
        // the column count is n_rows when R is absent.
        const bool from_pivots = r_data.empty() and not _pivots.empty();
        const size_t n_cols = from_pivots ? n_rows : r_data.size();
        std::vector<Int> col_to_low;
        if (from_pivots) {
            col_to_low.assign(n_cols, Int(-1));
            for(size_t r = 0; r < _pivots.size(); ++r)
                if (_pivots[r] >= 0)
                    col_to_low[static_cast<size_t>(_pivots[r])] = static_cast<Int>(r);
        }
        auto col_low = [&](size_t i) -> Int { return from_pivots ? col_to_low[i] : low(&r_data[i]); };
        auto col_is_zero = [&](size_t i) -> bool { return from_pivots ? (col_to_low[i] < 0) : is_zero(&r_data[i]); };

        if (include_all) {
            include_inf_points = true;
            only_zero_persistence = false;
        } else if (only_zero_persistence) {
            include_inf_points = false;
        }

        // Mark pivot rows (rows that are the lowest one of some column = deaths)
        // in a dense bitmap, so the inf-point test in the loop below is an O(1)
        // array read instead of an unordered_set hash lookup per cell. Same
        // source of truth (col_low) as before, just a faster container.
        std::vector<char> is_pivot_row;
        if (include_inf_points) {
            is_pivot_row.assign(n_cols, 0);
            for(size_t i = 0; i < n_cols; ++i) {
                if (!col_is_zero(i))
                    is_pivot_row[static_cast<size_t>(col_low(i))] = 1;

                if (i % 100 == 0 && oineus::interrupted())
                    throw oineus::interrupted_exception{};
            }
        }

        // The per-cell filtration lookups (index_in_filtration, dim_by_sorted_id,
        // value_by_sorted_id, get_id_by_sorted_id) are deferred into the branches
        // and past the include filters, so they run only for the points actually
        // emitted (typically a tiny fraction of the cells) rather than once per
        // cell.
        for(size_t col_idx = 0; col_idx < n_cols; ++col_idx) {
            emit_column_(fil, col_idx, col_low(col_idx), col_is_zero(col_idx), is_pivot_row,
                    include_all, include_inf_points, only_zero_persistence, result);

            if (col_idx % 100 == 0 && oineus::interrupted())
                throw oineus::interrupted_exception{};
        }

        return result;
    }

    // Parallel diagram extraction (taskflow). Mirrors diagram_general_serial but
    // splits the O(n_cols) passes across n_threads: invert _pivots (serial,
    // cheap), build the pivot-row bitmap (race-free scatter), then emit into
    // per-worker local diagrams that are concatenated at the end. Covers both the
    // classic (r_data) and fused (_pivots-only) states via the same col_low /
    // col_is_zero accessors as the serial path. add_point is not thread-safe, so
    // each worker owns its own Diagrams and there is no shared mutable diagram.
    template<class Int>
    template<class Real>
    Diagrams<Real> VRUDecomposition<Int>::diagram_general_par(const FiltrationValues<Real, Int>& fil, bool include_all, bool include_inf_points, bool only_zero_persistence, int n_threads) const
    {
        if (not is_reduced)
            throw std::runtime_error("Cannot compute diagram from non-reduced matrix, call reduce_parallel");

        if (fil.size() == 0)
            return Diagrams<Real>();

        const dim_type max_dim = fil.max_dim();
        const bool from_pivots = r_data.empty() and not _pivots.empty();
        const size_t n_cols = from_pivots ? n_rows : r_data.size();

        // Fall back to serial for a single effective thread or tiny inputs, where
        // thread setup costs more than the O(n_cols) scan it parallelizes.
        constexpr size_t min_cols_for_par = 4096;
        const int eff_threads = std::min<int>(n_threads, static_cast<int>(std::max<size_t>(1, n_cols)));
        if (eff_threads <= 1 or n_cols < min_cols_for_par)
            return diagram_general_serial(fil, include_all, include_inf_points, only_zero_persistence);

        // Pass A: invert _pivots -> col_to_low (serial; race-free but cheap).
        std::vector<Int> col_to_low;
        if (from_pivots) {
            col_to_low.assign(n_cols, Int(-1));
            for(size_t r = 0; r < _pivots.size(); ++r)
                if (_pivots[r] >= 0)
                    col_to_low[static_cast<size_t>(_pivots[r])] = static_cast<Int>(r);
        }
        auto col_low = [&](size_t i) -> Int { return from_pivots ? col_to_low[i] : low(&r_data[i]); };
        auto col_is_zero = [&](size_t i) -> bool { return from_pivots ? (col_to_low[i] < 0) : is_zero(&r_data[i]); };

        if (include_all) {
            include_inf_points = true;
            only_zero_persistence = false;
        } else if (only_zero_persistence) {
            include_inf_points = false;
        }

        tf::Executor executor(eff_threads);

        // Pass B: mark pivot rows in a dense bitmap. Writes are race-free: each
        // row is the low of at most one column (distinct indices), and distinct
        // char cells are distinct memory locations. Only needed for inf points.
        std::vector<char> is_pivot_row;
        if (include_inf_points) {
            is_pivot_row.assign(n_cols, 0);
            tf::Taskflow tf_b;
            tf_b.for_each_index((size_t)0, n_cols, (size_t)1, [&](size_t i) {
                if (i % 1024 == 0 and oineus::interrupted())
                    return;
                if (!col_is_zero(i))
                    is_pivot_row[static_cast<size_t>(col_low(i))] = 1;
            });
            executor.run(tf_b).get();
            if (oineus::interrupted())
                throw oineus::interrupted_exception{};
        }

        // Pass C: emit into per-worker local diagrams over contiguous column
        // chunks. Workers poll the interrupt flag and return (never throw); the
        // orchestrator throws after the barrier.
        const size_t chunk = (n_cols + static_cast<size_t>(eff_threads) - 1) / static_cast<size_t>(eff_threads);
        std::vector<Diagrams<Real>> locals(eff_threads, Diagrams<Real>(max_dim));
        tf::Taskflow tf_c;
        tf_c.for_each_index((size_t)0, (size_t)eff_threads, (size_t)1, [&](size_t t) {
            const size_t lo = static_cast<size_t>(t) * chunk;
            const size_t hi = std::min(lo + chunk, n_cols);
            Diagrams<Real>& out = locals[t];
            for(size_t col_idx = lo; col_idx < hi; ++col_idx) {
                if ((col_idx - lo) % 1024 == 0 and oineus::interrupted())
                    return;
                emit_column_(fil, col_idx, col_low(col_idx), col_is_zero(col_idx), is_pivot_row,
                        include_all, include_inf_points, only_zero_persistence, out);
            }
        });
        executor.run(tf_c).get();
        if (oineus::interrupted())
            throw oineus::interrupted_exception{};

        // Merge: concatenate per-dimension vectors (cost O(|diagram|) << n_cols).
        Diagrams<Real> result(max_dim);
        for(dim_type d = 0; d <= max_dim; ++d) {
            size_t total = 0;
            for(int t = 0; t < eff_threads; ++t)
                total += locals[t][d].size();
            auto& dst = result[d];
            dst.reserve(total);
            for(int t = 0; t < eff_threads; ++t) {
                auto& src = locals[t][d];
                dst.insert(dst.end(), std::make_move_iterator(src.begin()), std::make_move_iterator(src.end()));
            }
        }

        return result;
    }

    // Raw-std::thread variant of diagram_general_par: same algorithm, same emit
    // logic (emit_column_), same contiguous chunking and merge, but barriers are
    // std::thread joins instead of taskflow. Exists only to A/B the taskflow
    // scheduler overhead in benchmarks; not exposed to Python.
    template<class Int>
    template<class Real>
    Diagrams<Real> VRUDecomposition<Int>::diagram_general_par_stdthread(const FiltrationValues<Real, Int>& fil, bool include_all, bool include_inf_points, bool only_zero_persistence, int n_threads) const
    {
        if (not is_reduced)
            throw std::runtime_error("Cannot compute diagram from non-reduced matrix, call reduce_parallel");

        if (fil.size() == 0)
            return Diagrams<Real>();

        const dim_type max_dim = fil.max_dim();
        const bool from_pivots = r_data.empty() and not _pivots.empty();
        const size_t n_cols = from_pivots ? n_rows : r_data.size();

        constexpr size_t min_cols_for_par = 4096;
        const int eff_threads = std::min<int>(n_threads, static_cast<int>(std::max<size_t>(1, n_cols)));
        if (eff_threads <= 1 or n_cols < min_cols_for_par)
            return diagram_general_serial(fil, include_all, include_inf_points, only_zero_persistence);

        std::vector<Int> col_to_low;
        if (from_pivots) {
            col_to_low.assign(n_cols, Int(-1));
            for(size_t r = 0; r < _pivots.size(); ++r)
                if (_pivots[r] >= 0)
                    col_to_low[static_cast<size_t>(_pivots[r])] = static_cast<Int>(r);
        }
        auto col_low = [&](size_t i) -> Int { return from_pivots ? col_to_low[i] : low(&r_data[i]); };
        auto col_is_zero = [&](size_t i) -> bool { return from_pivots ? (col_to_low[i] < 0) : is_zero(&r_data[i]); };

        if (include_all) {
            include_inf_points = true;
            only_zero_persistence = false;
        } else if (only_zero_persistence) {
            include_inf_points = false;
        }

        const size_t chunk = (n_cols + static_cast<size_t>(eff_threads) - 1) / static_cast<size_t>(eff_threads);

        // Contiguous-chunk parallel-for over [0, n_cols) with raw std::thread;
        // barrier via join. Workers poll the interrupt flag and return (never
        // throw); the orchestrator throws after join.
        auto run_chunks = [&](auto&& body) {
            std::vector<std::thread> workers;
            workers.reserve(eff_threads);
            for(int t = 0; t < eff_threads; ++t) {
                workers.emplace_back([&, t]() {
                    const size_t lo = static_cast<size_t>(t) * chunk;
                    const size_t hi = std::min(lo + chunk, n_cols);
                    for(size_t i = lo; i < hi; ++i) {
                        if ((i - lo) % 1024 == 0 and oineus::interrupted())
                            return;
                        body(i, static_cast<size_t>(t));
                    }
                });
            }
            for(auto& w : workers)
                w.join();
            if (oineus::interrupted())
                throw oineus::interrupted_exception{};
        };

        std::vector<char> is_pivot_row;
        if (include_inf_points) {
            is_pivot_row.assign(n_cols, 0);
            run_chunks([&](size_t i, size_t) {
                if (!col_is_zero(i))
                    is_pivot_row[static_cast<size_t>(col_low(i))] = 1;
            });
        }

        std::vector<Diagrams<Real>> locals(eff_threads, Diagrams<Real>(max_dim));
        run_chunks([&](size_t i, size_t t) {
            emit_column_(fil, i, col_low(i), col_is_zero(i), is_pivot_row,
                    include_all, include_inf_points, only_zero_persistence, locals[t]);
        });

        Diagrams<Real> result(max_dim);
        for(dim_type d = 0; d <= max_dim; ++d) {
            size_t total = 0;
            for(int t = 0; t < eff_threads; ++t)
                total += locals[t][d].size();
            auto& dst = result[d];
            dst.reserve(total);
            for(int t = 0; t < eff_threads; ++t) {
                auto& src = locals[t][d];
                dst.insert(dst.end(), std::make_move_iterator(src.begin()), std::make_move_iterator(src.end()));
            }
        }

        return result;
    }

    // Dispatcher: n_threads <= 1 runs the serial implementation; otherwise the
    // parallel one (which itself falls back to serial for tiny inputs).
    template<class Int>
    template<class Real>
    Diagrams<Real> VRUDecomposition<Int>::diagram_general(const FiltrationValues<Real, Int>& fil, bool include_all, bool include_inf_points, bool only_zero_persistence, int n_threads) const
    {
        if (n_threads <= 1)
            return diagram_general_serial(fil, include_all, include_inf_points, only_zero_persistence);
        return diagram_general_par(fil, include_all, include_inf_points, only_zero_persistence, n_threads);
    }

    template<class Int>
    template<class Cell, class Real>
    Diagrams<Real> VRUDecomposition<Int>::diagram_general(const Filtration<Cell, Real>& fil,
            const typename Cell::UidSet& relative,
            bool include_all, bool include_inf_points, bool only_zero_persistence) const
    {
        if (not is_reduced)
            throw std::runtime_error("Cannot compute diagram from non-reduced matrix, call reduce_parallel");

        Diagrams<Real> result = fil.size() == 0 ? Diagrams<Real>() : Diagrams<Real>(fil.max_dim());

        std::unordered_set<Int> rows_with_lowest_one;

        if (include_all) {
            include_inf_points = true;
            only_zero_persistence = false;
        } else if (only_zero_persistence) {
            include_inf_points = false;
        }

        if (include_inf_points)
            for(size_t i = 0; i < r_data.size(); ++i) {

                // skip cells in relative
                auto column_cell = fil.get_cell(fil.index_in_filtration(i, dualize()));
                auto column_uid = column_cell.get_uid();
                if (relative.find(column_uid) != relative.end())
                    continue;

                if (!is_zero(&r_data[i]))
                    rows_with_lowest_one.insert(low(&r_data[i]));

                if (i % 100 == 0 && oineus::interrupted())
                    throw oineus::interrupted_exception{};
            }

        for(size_t col_idx = 0; col_idx < r_data.size(); ++col_idx) {

            auto col_cell = fil.get_cell(fil.index_in_filtration(col_idx, dualize()));
            auto col_uid = col_cell.get_uid();

            if (relative.find(col_uid) != relative.end()) {
                assert(is_zero(r_data[col_idx]));
                continue;
            }

            auto col = &r_data[col_idx];

            auto simplex_idx = fil.index_in_filtration(col_idx, dualize());
            auto simplex_idx_us = fil.get_id_by_sorted_id(simplex_idx);

            if (is_zero(col)) {
                if (not include_inf_points or rows_with_lowest_one.count(col_idx) != 0)
                    // we don't want infinite points or col_idx is a negative simplex
                    continue;

                // point at infinity
                dim_type dim = fil.dim_by_sorted_id(simplex_idx);
                Real birth = fil.value_by_sorted_id(simplex_idx);
                Real death = fil.infinity();

                result.add_point(dim, birth, death, simplex_idx, plus_inf, simplex_idx_us, plus_inf);
            } else {
                // finite point
                Int birth_idx = fil.index_in_filtration(low(col), dualize()), death_idx = simplex_idx;
				Int birth_idx_us = fil.get_id_by_sorted_id(birth_idx), death_idx_us = fil.get_id_by_sorted_id(death_idx);
                dim_type dim = fil.dim_by_sorted_id(birth_idx);
                Real birth = fil.value_by_sorted_id(birth_idx), death = fil.value_by_sorted_id(death_idx);

                bool include_point = include_all or (only_zero_persistence ? birth == death : birth != death);

                if (not include_point)
                    continue;

                if (dualize()) {
                    result.add_point(dim - 1, death, birth, death_idx, birth_idx, death_idx_us, birth_idx_us);
                } else {
                    result.add_point(dim, birth, death, birth_idx, death_idx, birth_idx_us, death_idx_us);
                }
            }

            if (col_idx % 100 == 0 && oineus::interrupted())
                throw oineus::interrupted_exception{};
        }

        return result;
    }

    template<class Int>
    template<class Cell, class Real>
    Diagrams<Real> VRUDecomposition<Int>::diagram(const Filtration<Cell, Real>& fil, bool include_inf_points, int n_threads) const
    {
        // erase the cell type into the FiltrationValues view once; the heavy extraction
        // below it is compiled per Real, not per cell type
        return diagram_general(fil.values_view(), false, include_inf_points, false, n_threads);
    }

    template<class Int>
    template<class Cell, class Real>
    Diagrams<Real> VRUDecomposition<Int>::diagram_serial(const Filtration<Cell, Real>& fil, bool include_inf_points) const
    {
        return diagram_general_serial(fil.values_view(), false, include_inf_points, false);
    }

    template<class Int>
    template<class Cell, class Real>
    Diagrams<Real> VRUDecomposition<Int>::diagram(const Filtration<Cell, Real>& fil, const typename Cell::UidSet& relative, bool include_inf_points) const
    {
        return diagram_general(fil, relative, false, include_inf_points, false);
    }

    template<class Int>
    template<class Cell, class Real>
    Diagrams<Real> VRUDecomposition<Int>::zero_persistence_diagram(const Filtration<Cell, Real>& fil, int n_threads) const
    {
        return diagram_general(fil.values_view(), false, false, true, n_threads);
    }

    template<typename Int_>
    template<class WorkCol>
    typename VRUDecomposition<Int_>::IntSparseColumn
    VRUDecomposition<Int_>::compute_u_column(size_t col_idx, WorkCol& residual) const
    {
        if (not is_reduced)
            throw std::runtime_error("Cannot compute U column from non-reduced decomposisition");

        if (not has_matrix_v())
            throw std::runtime_error("Cannot compute U column from non-reduced decomposisition");

        IntSparseColumn result;

        // Reduce the residual with the reduction's fast working column (BitTree),
        // reused across columns by the caller -- not a std::set. load() clears it.
        residual.load(d_data.at(col_idx));

        while (not residual.is_zero()) {
            auto low_idx = residual.low();
            auto piv_col_idx = _pivots.at(low_idx);
            result.push_back(piv_col_idx);
            residual.add(r_data[piv_col_idx]);
        }

        std::sort(result.begin(), result.end());

        if (result.empty() or result.back() < static_cast<Int>(col_idx)) {
            if (!r_data.at(col_idx).empty())
                throw std::runtime_error("diagonal problem");
            result.push_back(col_idx);
        }

        return result;
    }

    template<typename Int_>
    template<class WorkCol>
    typename VRUDecomposition<Int_>::IntSparseColumn
    VRUDecomposition<Int_>::compute_u_column_1(size_t col_idx, WorkCol& residual) const
    {
        if (not is_reduced)
            throw std::runtime_error("Cannot compute U column from non-reduced decomposisition");

        if (not has_matrix_v())
            throw std::runtime_error("Cannot compute U column from non-reduced decomposisition");

        IntSparseColumn result;

        // Fast BitTree residual (reused by the caller), seeded with the identity
        // column {col_idx}.
        residual.clear();
        residual.flip(static_cast<Int_>(col_idx));

        while (not residual.is_zero()) {
            // V is upper triangular: low and pivot of a column are equal
            auto piv_col_idx = residual.low();
            result.push_back(piv_col_idx);
            residual.add(v_data[piv_col_idx]);
        }

        if (result.empty()) {
            result.push_back(col_idx);
        } else {
            std::sort(result.begin(), result.end());
        }

        return result;
    }

    template<typename Int_>
    void VRUDecomposition<Int_>::compute_u_from_v_1(dim_type dim, size_t n_threads, bool verbose)
    {
        require_v_for_u_solve_("compute_u_from_v_1");

        // Pick the residual data structure from the reduction's col_repr (all
        // four are valid for the column form).
        switch (col_repr_) {
            case ColumnRepr::Set:     compute_u_from_v_1_impl<SetRTraits>(dim, n_threads, verbose); break;
            case ColumnRepr::Heap:    compute_u_from_v_1_impl<HeapRTraits>(dim, n_threads, verbose); break;
            case ColumnRepr::Full:    compute_u_from_v_1_impl<FullRTraits>(dim, n_threads, verbose); break;
            case ColumnRepr::BitTree: compute_u_from_v_1_impl<BitTreeRTraits>(dim, n_threads, verbose); break;
        }
    }

    template<typename Int_>
    template<class RTraits>
    void VRUDecomposition<Int_>::compute_u_from_v_1_impl(dim_type dim, size_t n_threads, bool verbose)
    {
        Timer timer;
        u_timings_.reset();
        using MatrixTraits = RTraits;

        // compute columns of U in parallel
        MatrixData u_data = MatrixData(v_data.size());

        const size_t _dim = _dim_from_dim(dim);

        const size_t col_start = range_start_(_dim);
        const size_t col_end = range_end_(_dim);

        // for(size_t col_idx = col_start; col_idx < col_end; ++col_idx) {
        //     u_data[col_idx] = compute_u_column(col_idx);
        // }

        if (verbose) IC(col_start, col_end);

        std::atomic<size_t> next_free_column(col_start);
        std::vector<std::thread> workers;
        workers.reserve(n_threads);
        std::exception_ptr worker_error;
        std::mutex worker_error_mutex;

        for(size_t tid = 0; tid < n_threads; ++tid) {
            workers.emplace_back([this, &u_data, &next_free_column, col_end,
                                  &worker_error, &worker_error_mutex]() {
                // as in compute_partial_u_rows: keep the first exception for
                // the joining thread and stop the others
                try {
                    typename RTraits::CachedColumn residual;
                    RTraits::reserve(
                            residual,
                            v_data.size()); // V column indices < v_data.size()
                    while(true) {
                        const size_t col_idx = next_free_column.fetch_add(1, std::memory_order_relaxed);
                        if (col_idx >= col_end)
                            break;
                        u_data[col_idx] = compute_u_column_1(col_idx, residual);
                    }
                } catch (...) {
                    next_free_column.store(col_end, std::memory_order_relaxed);
                    std::lock_guard<std::mutex> lock(worker_error_mutex);
                    if (not worker_error)
                        worker_error = std::current_exception();
                }
            });
        }

        for(auto& worker: workers)
            worker.join();
        if (worker_error)
            std::rethrow_exception(worker_error);

        u_timings_.col_solve = timer.elapsed_reset();

        // (side,dim) scatter routing: row-partitioned only for the dense cohomology
        // dim-1 transpose, column-partitioned otherwise (characterized on LS/alpha/VR,
        // dims 0/1/2; no scalar metric generalizes, so route by side+dim).
        u_data_t = MatrixTraits::col_to_row_format_parallel(
                u_data, n_threads, col_start, col_end, v_data.size(),
                /*prefer_row_scatter=*/(dim == 1 && dualize_));

        u_timings_.col_to_row = timer.elapsed_reset();

        if (verbose) IC(u_timings_.col_solve, u_timings_.col_to_row);
    }

    template<typename Int_>
    void VRUDecomposition<Int_>::compute_u_from_v(dim_type dim, size_t n_threads, bool verbose)
    {
        require_v_for_u_solve_("compute_u_from_v");
        // plus a D gate: this variant re-reduces the original boundary columns
        if (not has_d_data_)
            throw std::runtime_error(
                    "compute_u_from_v is not available: it reads the boundary matrix "
                    "D, which the fused reduce (oin.reduce) does not retain. Use "
                    "compute_u_from_v_1 (solves from V alone), or the classic "
                    "Decomposition(fil, dualize) constructor, which stores D.");

        // Pick the residual data structure from the reduction's col_repr (all
        // four are valid for the column form).
        switch (col_repr_) {
            case ColumnRepr::Set:     compute_u_from_v_impl<SetRTraits>(dim, n_threads, verbose); break;
            case ColumnRepr::Heap:    compute_u_from_v_impl<HeapRTraits>(dim, n_threads, verbose); break;
            case ColumnRepr::Full:    compute_u_from_v_impl<FullRTraits>(dim, n_threads, verbose); break;
            case ColumnRepr::BitTree: compute_u_from_v_impl<BitTreeRTraits>(dim, n_threads, verbose); break;
        }
    }

    template<typename Int_>
    template<class RTraits>
    void VRUDecomposition<Int_>::compute_u_from_v_impl(dim_type dim, size_t n_threads, bool verbose)
    {
        Timer timer;
        u_timings_.reset();
        using MatrixTraits = RTraits;

        // compute columns of U in parallel
        MatrixData u_data = MatrixData(v_data.size());

        const auto _dim = _dim_from_dim(dim);
        const size_t col_start = range_start_(_dim);
        const size_t col_end = range_end_(_dim);

        std::atomic<size_t> next_free_column(col_start);
        std::vector<std::thread> workers;
        workers.reserve(n_threads);
        std::exception_ptr worker_error;
        std::mutex worker_error_mutex;

        for(size_t tid = 0; tid < n_threads; ++tid) {
            workers.emplace_back([this, &u_data, &next_free_column, col_end,
                                  &worker_error, &worker_error_mutex]() {
                // as in compute_partial_u_rows: keep the first exception for
                // the joining thread and stop the others
                try {
                    typename RTraits::CachedColumn residual;
                    RTraits::reserve(residual, scratch_size_());   // holds rows of D and R
                    while(true) {
                        const size_t col_idx = next_free_column.fetch_add(1, std::memory_order_relaxed);
                        if (col_idx >= col_end)
                            break;
                        u_data[col_idx] = compute_u_column(col_idx, residual);
                    }
                } catch (...) {
                    next_free_column.store(col_end, std::memory_order_relaxed);
                    std::lock_guard<std::mutex> lock(worker_error_mutex);
                    if (not worker_error)
                        worker_error = std::current_exception();
                }
            });
        }

        for(auto& worker: workers)
            worker.join();
        if (worker_error)
            std::rethrow_exception(worker_error);

        u_timings_.col_solve = timer.elapsed_reset();

        // (side,dim) scatter routing: row-partitioned only for the dense cohomology
        // dim-1 transpose, column-partitioned otherwise (characterized on LS/alpha/VR,
        // dims 0/1/2; no scalar metric generalizes, so route by side+dim).
        u_data_t = MatrixTraits::col_to_row_format_parallel(
                u_data, n_threads, col_start, col_end, v_data.size(),
                /*prefer_row_scatter=*/(dim == 1 && dualize_));

        u_timings_.col_to_row = timer.elapsed_reset();

        if (verbose) IC(u_timings_.col_solve, u_timings_.col_to_row);
    }

    template<typename Int_>
    template<class WorkCol, typename Real, typename ValueAt, typename CmpOp>
    typename VRUDecomposition<Int_>::IntSparseColumn
    VRUDecomposition<Int_>::compute_u_row_bounded(size_t row_idx,
                                                  const MatrixData& vt_data,
                                                  Real value_bound,
                                                  ValueAt&& value_at,
                                                  CmpOp&& cmp_op,
                                                  WorkCol& residual) const
    {
        // Row-form analogue of compute_u_column_1_bounded. Solves
        // (row r of U) * V = e_r^T via residual-style forward
        // substitution against V^T (lower unit-triangular). Pivots
        // strictly increase in matrix index because vt_data[p]'s
        // smallest entry is p (V[p][p] = 1) and XOR cancels it; the
        // remaining entries are all > p.

        if (not is_reduced)
            throw std::runtime_error("Cannot compute U row from non-reduced decomposition");
        if (not has_matrix_v())
            throw std::runtime_error("Cannot compute U row from non-reduced decomposition");

        IntSparseColumn result;
        // Fast BitTree residual (reused by the caller), seeded with identity {row}.
        // top() gives the smallest index -> forward substitution up the triangle.
        residual.clear();
        residual.flip(static_cast<Int_>(row_idx));

        while (not residual.is_zero()) {
            auto piv_col_idx = residual.top();
            if (cmp_op(value_at(piv_col_idx), value_bound)) {
                break;
            }
            // Defensive fence: if vt_data[piv] is empty, residual will
            // not advance and we would loop forever (with result growing
            // without bound -> memory exhaustion / OS kill). This means
            // V[piv][piv] = 1 is not satisfied -- typically because
            // clearing zeroed the diagonal for this column on the
            // forward side and restore_elz did not put it back. Bail out
            // with a clear error rather than hang.
            if (static_cast<size_t>(piv_col_idx) >= vt_data.size()
                or vt_data[piv_col_idx].empty()) {
                std::ostringstream dbg;
                if (static_cast<size_t>(piv_col_idx) < v_data.size()) {
                    dbg << " v_data[" << piv_col_idx << "].size()="
                        << v_data[piv_col_idx].size() << " contents:";
                    for (auto x : v_data[piv_col_idx]) dbg << " " << x;
                }
                throw std::runtime_error(
                    "compute_u_row_bounded: vt_data["
                    + std::to_string(piv_col_idx) + "] is empty; "
                    "V does not have unit diagonal at this column."
                    + dbg.str());
            }
            result.push_back(piv_col_idx);
            residual.add(vt_data[piv_col_idx]);
        }

        if (result.empty()) {
            // Diagonal-element invariant: U[r][r] = 1 always; the
            // walker's assert(not result.empty()) requires u_data_t[r]
            // to contain r. A degenerate bound that ruled out the
            // diagonal still falls back here.
            result.push_back(row_idx);
        }
        // result is sorted ascending by construction (pivots strictly
        // increase), so no explicit sort needed.

        return result;
    }

    template<typename Int_>
    template<typename Real, typename ValueAt, typename CmpOp>
    void VRUDecomposition<Int_>::compute_partial_u_rows(
            const std::vector<size_t>& rows,
            const std::vector<Real>& bounds,
            dim_type dim,
            ValueAt&& value_at,
            CmpOp&& cmp_op,
            size_t n_threads,
            bool verbose)
    {
        // Row form needs top() (min index). A max-heap cannot expose it cheaply,
        // so Heap is unsupported here; Set/Full/BitTree all work.
        switch (col_repr_) {
            case ColumnRepr::Set:
                compute_partial_u_rows_impl<SetRTraits>(rows, bounds, dim,
                        std::forward<ValueAt>(value_at), std::forward<CmpOp>(cmp_op), n_threads, verbose);
                break;
            case ColumnRepr::Full:
                compute_partial_u_rows_impl<FullRTraits>(rows, bounds, dim,
                        std::forward<ValueAt>(value_at), std::forward<CmpOp>(cmp_op), n_threads, verbose);
                break;
            case ColumnRepr::BitTree:
                compute_partial_u_rows_impl<BitTreeRTraits>(rows, bounds, dim,
                        std::forward<ValueAt>(value_at), std::forward<CmpOp>(cmp_op), n_threads, verbose);
                break;
            case ColumnRepr::Heap:
                throw std::runtime_error(
                    "compute_partial_u_rows (row-form U solve) does not support "
                    "ColumnRepr::Heap: a max-heap has no efficient top(). Use "
                    "Set, Full, or BitTree.");
        }
    }

    template<typename Int_>
    template<class RTraits, typename Real, typename ValueAt, typename CmpOp>
    void VRUDecomposition<Int_>::compute_partial_u_rows_impl(
            const std::vector<size_t>& rows,
            const std::vector<Real>& bounds,
            dim_type dim,
            ValueAt&& value_at,
            CmpOp&& cmp_op,
            size_t n_threads,
            bool verbose)
    {
        if (rows.size() != bounds.size())
            throw std::runtime_error("compute_partial_u_rows: rows and bounds must have the same size");

        u_timings_.reset();

        // The apparent lean working form has null slots the resolver alone can fill;
        // reading V per-column here would deref null, so materialize first.
        if (apparent_) ensure_materialized_();

        // Column count, valid whether V is at-rest (v_data) or in the kept
        // working form (v_data empty).
        const size_t nc = has_working_rv_ ? n_cols_total() : v_data.size();
        if (u_data_t.size() != nc) {
            u_data_t = MatrixData(nc);
        }

        if (rows.empty())
            return;

        const auto _dim = _dim_from_dim(dim);

        // The row solver assumes V is in ELZ form. Silent drift here
        // yields wrong gradients; consult the cached flag. A full
        // is_elz() walk would be O(matrix) per call, far too
        // expensive for the gradient loop. The flag is set by
        // restore_elz() and by serial reduction without clearing.
        if (not is_elz_in_dim_.at(_dim))
            throw std::runtime_error(
                "compute_partial_u_rows: V is not known to be in ELZ "
                "form. Call restore_elz() or reduce serially without "
                "clearing before this entry point.");

        if (n_threads == 0) n_threads = 1;
        n_threads = std::min(n_threads, rows.size());

        Timer timer;
        using MatrixTraits = RTraits;

        // Stage A: build vt_data restricted to dim d (parallel transpose).
        // V is block-diagonal in dim, so transposing only the dim's
        // matrix-column range gives us exactly the rows of V^T that
        // any row solve in dim d will read.
        const size_t cs = range_start_(_dim), ce = range_end_(_dim);
        MatrixData vt_data;
        if (has_working_rv_) {
            // Read V from the kept working form. V is block-diagonal in dim, so
            // only this dim's V columns are copied out; the rest of the
            // keep-working form stays untouched (no full materialization).
            MatrixData v_dim(nc);
            for (size_t c = cs; c < ce; ++c)
                v_dim[c] = working_rv_[c].load(std::memory_order_relaxed)->v_column;
            vt_data = MatrixTraits::col_to_row_format_parallel(
                    v_dim, static_cast<int>(n_threads), cs, ce,
                    static_cast<typename MatrixTraits::Int>(nc),
                    /*prefer_row_scatter=*/(dim == 1 && dualize_));
        } else {
            vt_data = MatrixTraits::col_to_row_format_parallel(
                    v_data, static_cast<int>(n_threads), cs, ce,
                    static_cast<typename MatrixTraits::Int>(v_data.size()),
                    /*prefer_row_scatter=*/(dim == 1 && dualize_));
        }

        u_timings_.transpose_v = timer.elapsed_reset();

        // Stage B: parallel row solves. Each row writes to its own
        // u_data_t[r] slot; no shared writes.
        std::atomic<size_t> next_free(0);
        std::vector<std::thread> workers;
        workers.reserve(n_threads);
        std::exception_ptr worker_error;
        std::mutex worker_error_mutex;

        for (size_t tid = 0; tid < n_threads; ++tid) {
            workers.emplace_back([this, &rows, &bounds, &vt_data, nc,
                                  &next_free, &value_at, &cmp_op, &worker_error, &worker_error_mutex]() {
                // an exception escaping a std::thread terminates the process:
                // keep the first one for the joining thread and stop the others
                try {
                    typename RTraits::CachedColumn residual;
                    RTraits::reserve(
                            residual, nc); // V^T column indices < nc
                    while (true) {
                        const size_t i = next_free.fetch_add(1, std::memory_order_relaxed);
                        if (i >= rows.size()) break;
                        u_data_t[rows[i]] = compute_u_row_bounded(
                                rows[i], vt_data, bounds[i], value_at, cmp_op, residual);
                    }
                } catch (...) {
                    next_free.store(rows.size(), std::memory_order_relaxed);
                    std::lock_guard<std::mutex> lock(worker_error_mutex);
                    if (not worker_error)
                        worker_error = std::current_exception();
                }
            });
        }

        for (auto& w : workers) w.join();
        if (worker_error)
            std::rethrow_exception(worker_error);

        u_timings_.row_solve = timer.elapsed_reset();

        if (verbose) IC(u_timings_.transpose_v, u_timings_.row_solve);
    }

    template<typename Int_>
    template<typename Real, typename ValueAt>
    void VRUDecomposition<Int_>::compute_full_u_rows(dim_type dim,
                                                     ValueAt&& value_at,
                                                     size_t n_threads,
                                                     bool verbose)
    {
        u_timings_.reset();
        const auto _dim = _dim_from_dim(dim);
        const size_t cstart = range_start_(_dim);
        const size_t cend = range_end_(_dim);
        if (cend <= cstart) {
            if (u_data_t.size() != v_data.size())
                u_data_t = MatrixData(v_data.size());
            return;
        }
        std::vector<size_t> rows;
        rows.reserve(cend - cstart);
        for (size_t r = cstart; r < cend; ++r) rows.push_back(r);
        std::vector<Real> bounds(rows.size(),
                                 std::numeric_limits<Real>::max());
        auto never_stop = [](Real, Real) { return false; };
        compute_partial_u_rows(rows, bounds, dim, value_at, never_stop,
                               n_threads, verbose);
    }

    // Concise, bounded summary (the __str__/__repr__ form): dimensions and which
    // matrices are stored/materialized -- never the entries. A decomposition can
    // hold millions of columns, so printing them all would hang a REPL/notebook.
    // For the full per-entry dump use to_str_debug (opt-in) below.
    template<typename Int>
    std::ostream& operator<<(std::ostream& out, const VRUDecomposition<Int>& m)
    {
        out << "Decomposition(n_rows=" << m.n_rows
            << ", dualize=" << (m.dualize() ? "true" : "false")
            << ", reduced=" << (m.is_reduced ? "true" : "false")
            << ", tombstones=" << m.n_deleted()
            << ", has_V=" << (m.has_matrix_v() ? "true" : "false")
            << ", has_U=" << (m.has_matrix_u() ? "true" : "false")
            << "; stored columns D=" << m.d_data.size()
            << " R=" << m.r_data.size()
            << " V=" << m.v_data.size()
            << " U=" << m.u_data_t.size()
            << ")";
        return out;
    }

    // Full per-entry dump of every stored matrix (D, R, V, U). Unbounded -- for
    // debugging small decompositions only; the pretty operator<< above omits this.
    template<typename Int>
    std::string to_str_debug(const VRUDecomposition<Int>& m)
    {
        using Traits = SimpleSparseMatrixTraits<Int, 2>;
        using MatrixData = typename VRUDecomposition<Int>::MatrixData;

        std::stringstream out;
        out << m << "\n";

        auto print_matrix = [&out](const char* tag, const char* line_tag,
                                   const MatrixData& mat) {
            out << "Matrix " << tag << "[\n";
            for(size_t idx = 0; idx < mat.size(); ++idx) {
                out << line_tag << " " << idx << ": ";
                Traits::print_column(out, mat[idx]);
                out << "\n";
            }
            out << "]\n";
        };

        print_matrix("D", "Column", m.d_data);
        print_matrix("R", "Column", m.r_data);
        print_matrix("V", "Column", m.v_data);
        print_matrix("U", "Row",    m.u_data_t);

        return out.str();
    }
}
