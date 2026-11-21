#ifndef OINEUS_DCMP_STATS_H
#define OINEUS_DCMP_STATS_H

#include <cstddef>
#include <iostream>

#include "params.h"

namespace oineus {

// Counters shared by all decomposition-manipulation methods. elapsed_total is
// always measured directly around a public, highest-level operation. The
// method-specific elapsed_accounted() sum intentionally excludes it.
struct ManipulationStatsBase {
    double elapsed_total{0.0};
    double elapsed_row_index_build{0.0};
    // Nested in method-specific stages. Times only sparse R/V XOR kernels.
    double elapsed_column_additions{0.0};
    long long n_row_index_builds{0};

    long long n_column_additions_r{0};
    long long n_column_additions_v{0};
    long long n_queries{0};
    long long n_columns_scanned{0};

    std::size_t nnz_r_before{0};
    std::size_t nnz_r_after{0};
    std::size_t nnz_v_before{0};
    std::size_t nnz_v_after{0};

    ColumnRepr column_repr{ColumnRepr::BitTree};
    MatrixTransposeStrategy transpose_strategy{
            MatrixTransposeStrategy::Auto};

    long long n_column_additions() const
    {
        return n_column_additions_r + n_column_additions_v;
    }
};

inline std::ostream& operator<<(std::ostream& out,
                               const ManipulationStatsBase& s)
{
    out << "ManipulationStatsBase(n_col_ops = "
        << s.n_column_additions();
    out << " (r = " << s.n_column_additions_r
        << ", v = " << s.n_column_additions_v << ")";
    out << ", n_queries = " << s.n_queries;
    out << ", n_columns_scanned = " << s.n_columns_scanned;
    out << ", elapsed_total = " << s.elapsed_total << "s";
    out << ", elapsed_row_index_build = "
        << s.elapsed_row_index_build << "s";
    out << ", elapsed_column_additions = "
        << s.elapsed_column_additions << "s";
    out << ", n_row_index_builds = " << s.n_row_index_builds;
    out << ", column_repr = " << s.column_repr;
    out << ", transpose_strategy = " << s.transpose_strategy;
    out << ", nnz_r = " << s.nnz_r_before << " -> " << s.nnz_r_after;
    out << ", nnz_v = " << s.nnz_v_before << " -> " << s.nnz_v_after;
    out << ")";
    return out;
}

struct VineyardsStats : ManipulationStatsBase {
    double elapsed_transpose{0.0};
    long long n_transpositions{0};

    double elapsed_accounted() const
    {
        return elapsed_row_index_build + elapsed_transpose;
    }

    double elapsed_unaccounted() const
    {
        return elapsed_total - elapsed_accounted();
    }
};

inline std::ostream& operator<<(std::ostream& out, const VineyardsStats& s)
{
    out << "VineyardsStats(n_transpositions = " << s.n_transpositions;
    out << ", n_col_ops = " << s.n_column_additions();
    out << ", elapsed_total = " << s.elapsed_total << "s";
    out << ", elapsed_accounted = " << s.elapsed_accounted() << "s";
    out << ", elapsed_unaccounted = " << s.elapsed_unaccounted() << "s";
    out << ", column_repr = " << s.column_repr;
    out << ", transpose_strategy = " << s.transpose_strategy << ")";
    return out;
}

struct MoveSchedulesStats : ManipulationStatsBase {
    double elapsed_schedule_build{0.0};
    double elapsed_move{0.0};
    // Subphase of elapsed_move; do not add it again in elapsed_accounted()
    double elapsed_permute{0.0};

    // Kernel of the last public move call. Use fresh stats for comparisons.
    MoveKernel kernel{MoveKernel::Legacy};
    // Sum of candidate-set sizes in the second (row-induced) left repair.
    long long n_left_restore_j_columns{0};
    long long n_moves{0};
    long long n_candidate_scores{0};
    std::size_t initial_footrule{0};
    std::size_t final_footrule{0};

    double elapsed_accounted() const
    {
        return elapsed_row_index_build + elapsed_schedule_build + elapsed_move;
    }

    double elapsed_unaccounted() const
    {
        return elapsed_total - elapsed_accounted();
    }
};

inline std::ostream& operator<<(std::ostream& out,
                               const MoveSchedulesStats& s)
{
    out << "MoveSchedulesStats(n_moves = " << s.n_moves;
    out << ", kernel = " << s.kernel;
    out << ", n_left_restore_j_columns = " << s.n_left_restore_j_columns;
    out << ", n_candidate_scores = " << s.n_candidate_scores;
    out << ", n_col_ops = " << s.n_column_additions();
    out << ", elapsed_total = " << s.elapsed_total << "s";
    out << ", elapsed_accounted = " << s.elapsed_accounted() << "s";
    out << ", elapsed_unaccounted = " << s.elapsed_unaccounted() << "s";
    out << ", initial_footrule = " << s.initial_footrule;
    out << ", final_footrule = " << s.final_footrule;
    out << ", column_repr = " << s.column_repr;
    out << ", transpose_strategy = " << s.transpose_strategy << ")";
    return out;
}

struct WarmStartsStats : ManipulationStatsBase {
    double elapsed_permute{0.0};
    double elapsed_make_upper_triangular{0.0};
    double elapsed_rereduce{0.0};
    double elapsed_resize{0.0};
    long long n_cleared{0};

    double elapsed_accounted() const
    {
        return elapsed_permute + elapsed_make_upper_triangular
            + elapsed_rereduce + elapsed_resize;
    }

    double elapsed_unaccounted() const
    {
        return elapsed_total - elapsed_accounted();
    }
};

inline std::ostream& operator<<(std::ostream& out, const WarmStartsStats& s)
{
    out << "WarmStartsStats(n_col_ops = " << s.n_column_additions();
    out << ", n_cleared = " << s.n_cleared;
    out << ", elapsed_total = " << s.elapsed_total << "s";
    out << ", elapsed_accounted = " << s.elapsed_accounted() << "s";
    out << ", elapsed_unaccounted = " << s.elapsed_unaccounted() << "s";
    out << ", column_repr = " << s.column_repr << ")";
    return out;
}

struct SiRUPStats : ManipulationStatsBase {
    double elapsed_update{0.0};
    double elapsed_compaction{0.0};
    long long n_removed{0};
    // Logical survivor columns and sparse entries visited during compaction.
    long long n_compaction_survivor_columns{0};
    long long n_compaction_entries_r{0};
    long long n_compaction_entries_v{0};
    long long n_compaction_entries_d{0};
    // Inner-column move assignments in the in-place path, and fresh columns
    // rebuilt entry-by-entry in the baseline path, across R, V, and D.
    long long n_compaction_column_moves{0};
    long long n_compaction_column_copies{0};

    double elapsed_accounted() const
    {
        return elapsed_row_index_build + elapsed_update + elapsed_compaction;
    }

    double elapsed_unaccounted() const
    {
        return elapsed_total - elapsed_accounted();
    }
};

inline std::ostream& operator<<(std::ostream& out, const SiRUPStats& s)
{
    out << "SiRUPStats(n_removed = " << s.n_removed;
    out << ", n_col_ops = " << s.n_column_additions();
    out << ", n_compaction_survivor_columns = "
        << s.n_compaction_survivor_columns;
    out << ", n_compaction_entries = (r = "
        << s.n_compaction_entries_r;
    out << ", v = " << s.n_compaction_entries_v;
    out << ", d = " << s.n_compaction_entries_d << ")";
    out << ", n_compaction_column_moves = "
        << s.n_compaction_column_moves;
    out << ", n_compaction_column_copies = "
        << s.n_compaction_column_copies;
    out << ", elapsed_total = " << s.elapsed_total << "s";
    out << ", elapsed_accounted = " << s.elapsed_accounted() << "s";
    out << ", elapsed_unaccounted = " << s.elapsed_unaccounted() << "s";
    out << ", column_repr = " << s.column_repr;
    out << ", transpose_strategy = " << s.transpose_strategy << ")";
    return out;
}

// One corrected CoF-SiRUP call. The timed local repair excludes closure
// checking, materialization, preparation of imported R, and final compaction.
struct CoFSiRUPStats {
    double elapsed_total{0.0};
    double elapsed_validation{0.0};
    double elapsed_update{0.0};
    double elapsed_compaction{0.0};
    std::size_t n_removed{0};
    std::size_t n_pivot_losses{0};
    std::size_t n_column_additions_r{0};
    std::size_t n_column_additions_v{0};
    std::size_t max_repair_chain{0};
    std::size_t n_lazy_row_erases{0};
    ColumnRepr column_repr{ColumnRepr::BitTree};
};

// Public collector. Passing one object to several manipulation methods keeps
// the results separated, which is convenient for experiment tables.
struct DecompositionManipStats {
    bool collect_nnz{true};

    VineyardsStats vineyards;
    MoveSchedulesStats move_schedules;
    WarmStartsStats warm_starts;
    SiRUPStats sirup;

    // Legacy flat view, kept synchronized after every successful public
    // manipulation call. New experiment code should use the method records
    // above; these fields preserve the pre-existing C++ and Python API.
    double elapsed_total{0.0};
    double elapsed_schedule_build{0.0};
    double elapsed_transpose{0.0};
    double elapsed_move{0.0};
    double elapsed_permute{0.0};
    double elapsed_rereduce{0.0};
    double elapsed_resize{0.0};

    long long n_transpositions{0};
    long long n_moves{0};
    long long n_column_additions_r{0};
    long long n_column_additions_v{0};
    long long n_queries{0};
    long long n_columns_scanned{0};

    std::size_t nnz_r_before{0};
    std::size_t nnz_r_after{0};
    std::size_t nnz_v_before{0};
    std::size_t nnz_v_after{0};

    void reset()
    {
        const bool collect_nnz_after_reset = collect_nnz;
        *this = DecompositionManipStats{};
        collect_nnz = collect_nnz_after_reset;
    }

    long long n_column_additions() const
    {
        return n_column_additions_r + n_column_additions_v;
    }

    void refresh_legacy(const ManipulationStatsBase& latest)
    {
        LegacyAccumulators current;
        current.elapsed_total = vineyards.elapsed_total
                              + move_schedules.elapsed_total
                              + warm_starts.elapsed_total
                              + sirup.elapsed_total;
        current.elapsed_schedule_build
                = move_schedules.elapsed_schedule_build;
        current.elapsed_transpose = vineyards.elapsed_transpose;
        current.elapsed_move = move_schedules.elapsed_move;
        current.elapsed_permute = move_schedules.elapsed_permute
                                + warm_starts.elapsed_permute;
        current.elapsed_rereduce = warm_starts.elapsed_rereduce;
        current.elapsed_resize = warm_starts.elapsed_resize;
        current.n_transpositions = vineyards.n_transpositions;
        current.n_moves = move_schedules.n_moves;
        current.n_column_additions_r = vineyards.n_column_additions_r
                                     + move_schedules.n_column_additions_r
                                     + warm_starts.n_column_additions_r
                                     + sirup.n_column_additions_r;
        current.n_column_additions_v = vineyards.n_column_additions_v
                                     + move_schedules.n_column_additions_v
                                     + warm_starts.n_column_additions_v
                                     + sirup.n_column_additions_v;
        current.n_queries = vineyards.n_queries + move_schedules.n_queries
                          + warm_starts.n_queries + sirup.n_queries;
        current.n_columns_scanned = vineyards.n_columns_scanned
                                  + move_schedules.n_columns_scanned
                                  + warm_starts.n_columns_scanned
                                  + sirup.n_columns_scanned;

        elapsed_total += current.elapsed_total
                       - legacy_snapshot_.elapsed_total;
        elapsed_schedule_build += current.elapsed_schedule_build
                                - legacy_snapshot_.elapsed_schedule_build;
        elapsed_transpose += current.elapsed_transpose
                           - legacy_snapshot_.elapsed_transpose;
        elapsed_move += current.elapsed_move
                      - legacy_snapshot_.elapsed_move;
        elapsed_permute += current.elapsed_permute
                         - legacy_snapshot_.elapsed_permute;
        elapsed_rereduce += current.elapsed_rereduce
                          - legacy_snapshot_.elapsed_rereduce;
        elapsed_resize += current.elapsed_resize
                        - legacy_snapshot_.elapsed_resize;
        n_transpositions += current.n_transpositions
                          - legacy_snapshot_.n_transpositions;
        n_moves += current.n_moves - legacy_snapshot_.n_moves;
        n_column_additions_r += current.n_column_additions_r
                              - legacy_snapshot_.n_column_additions_r;
        n_column_additions_v += current.n_column_additions_v
                              - legacy_snapshot_.n_column_additions_v;
        n_queries += current.n_queries - legacy_snapshot_.n_queries;
        n_columns_scanned += current.n_columns_scanned
                           - legacy_snapshot_.n_columns_scanned;
        legacy_snapshot_ = current;

        nnz_r_before = latest.nnz_r_before;
        nnz_r_after = latest.nnz_r_after;
        nnz_v_before = latest.nnz_v_before;
        nnz_v_after = latest.nnz_v_after;
    }

private:
    struct LegacyAccumulators {
        double elapsed_total{0.0};
        double elapsed_schedule_build{0.0};
        double elapsed_transpose{0.0};
        double elapsed_move{0.0};
        double elapsed_permute{0.0};
        double elapsed_rereduce{0.0};
        double elapsed_resize{0.0};
        long long n_transpositions{0};
        long long n_moves{0};
        long long n_column_additions_r{0};
        long long n_column_additions_v{0};
        long long n_queries{0};
        long long n_columns_scanned{0};
    };

    LegacyAccumulators legacy_snapshot_;
};

inline std::ostream& operator<<(std::ostream& out,
                               const DecompositionManipStats& s)
{
    out << "DecompositionManipStats(collect_nnz = "
        << (s.collect_nnz ? "true" : "false");
    out << ", vineyards = " << s.vineyards;
    out << ", move_schedules = " << s.move_schedules;
    out << ", warm_starts = " << s.warm_starts;
    out << ", sirup = " << s.sirup << ")";
    return out;
}

} // namespace oineus

#endif // OINEUS_DCMP_STATS_H
