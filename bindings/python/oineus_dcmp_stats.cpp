#include "oineus_persistence_bindings.h"

void init_oineus_dcmp_stats(nb::module_& m)
{
    using Base = oin::ManipulationStatsBase;
    using Vineyards = oin::VineyardsStats;
    using Moves = oin::MoveSchedulesStats;
    using Warm = oin::WarmStartsStats;
    using SiRUP = oin::SiRUPStats;
    using Stats = oin::DecompositionManipStats;

    using CoF = oin::CoFSiRUPStats;
    nb::class_<CoF>(m, "CoFSiRUPStats", "Timings and work of corrected cohomological removal")
            .def_ro("elapsed_total", &CoF::elapsed_total)
            .def_ro("elapsed_validation", &CoF::elapsed_validation)
            .def_ro("elapsed_update", &CoF::elapsed_update)
            .def_ro("elapsed_compaction", &CoF::elapsed_compaction)
            .def_ro("n_removed", &CoF::n_removed)
            .def_ro("n_pivot_losses", &CoF::n_pivot_losses)
            .def_ro("n_column_additions_r", &CoF::n_column_additions_r)
            .def_ro("n_column_additions_v", &CoF::n_column_additions_v)
            .def_ro("max_repair_chain", &CoF::max_repair_chain)
            .def_ro("n_lazy_row_erases", &CoF::n_lazy_row_erases)
            .def_ro("column_repr", &CoF::column_repr);

    using BaseState = std::tuple<
            double, double, double, long long, long long, long long,
            long long, long long, size_t, size_t, size_t, size_t, int, int>;
    using OldBaseState = std::tuple<
            double, double, long long, long long, long long, long long,
            long long, size_t, size_t, size_t, size_t, int, int>;
    auto base_state = [](const Base& s) -> BaseState {
        return std::make_tuple(
                s.elapsed_total, s.elapsed_row_index_build,
                s.elapsed_column_additions, s.n_row_index_builds,
                s.n_column_additions_r, s.n_column_additions_v,
                s.n_queries, s.n_columns_scanned, s.nnz_r_before,
                s.nnz_r_after, s.nnz_v_before, s.nnz_v_after,
                static_cast<int>(s.column_repr),
                static_cast<int>(s.transpose_strategy));
    };
    auto set_base_state = [](Base& s, const BaseState& t) {
        s.elapsed_total = std::get<0>(t);
        s.elapsed_row_index_build = std::get<1>(t);
        s.elapsed_column_additions = std::get<2>(t);
        s.n_row_index_builds = std::get<3>(t);
        s.n_column_additions_r = std::get<4>(t);
        s.n_column_additions_v = std::get<5>(t);
        s.n_queries = std::get<6>(t);
        s.n_columns_scanned = std::get<7>(t);
        s.nnz_r_before = std::get<8>(t);
        s.nnz_r_after = std::get<9>(t);
        s.nnz_v_before = std::get<10>(t);
        s.nnz_v_after = std::get<11>(t);
        s.column_repr
                = static_cast<oin::ColumnRepr>(std::get<12>(t));
        s.transpose_strategy
                = static_cast<oin::MatrixTransposeStrategy>(std::get<13>(t));
    };
    auto set_old_base_state = [](Base& s, const OldBaseState& t) {
        s.elapsed_total = std::get<0>(t);
        s.elapsed_row_index_build = std::get<1>(t);
        s.n_row_index_builds = std::get<2>(t);
        s.n_column_additions_r = std::get<3>(t);
        s.n_column_additions_v = std::get<4>(t);
        s.n_queries = std::get<5>(t);
        s.n_columns_scanned = std::get<6>(t);
        s.nnz_r_before = std::get<7>(t);
        s.nnz_r_after = std::get<8>(t);
        s.nnz_v_before = std::get<9>(t);
        s.nnz_v_after = std::get<10>(t);
        s.column_repr
                = static_cast<oin::ColumnRepr>(std::get<11>(t));
        s.transpose_strategy
                = static_cast<oin::MatrixTransposeStrategy>(std::get<12>(t));
    };

    nb::class_<Base>(m, "ManipulationStatsBase",
            "Counters and directly measured total shared by manipulation stats")
            .def(nb::init<>())
            .def_rw("elapsed_total", &Base::elapsed_total,
                    "Direct Timer measurement around the public operation")
            .def_rw("elapsed_row_index_build",
                    &Base::elapsed_row_index_build)
            .def_rw("elapsed_column_additions",
                    &Base::elapsed_column_additions,
                    "Time inside sparse R/V addition kernels; nested in method stages")
            .def_rw("n_row_index_builds", &Base::n_row_index_builds)
            .def_rw("n_column_additions_r",
                    &Base::n_column_additions_r)
            .def_rw("n_column_additions_v",
                    &Base::n_column_additions_v)
            .def_rw("n_queries", &Base::n_queries)
            .def_rw("n_columns_scanned", &Base::n_columns_scanned)
            .def_rw("nnz_r_before", &Base::nnz_r_before)
            .def_rw("nnz_r_after", &Base::nnz_r_after)
            .def_rw("nnz_v_before", &Base::nnz_v_before)
            .def_rw("nnz_v_after", &Base::nnz_v_after)
            .def_rw("column_repr", &Base::column_repr)
            .def_rw("transpose_strategy", &Base::transpose_strategy)
            .def("n_column_additions", &Base::n_column_additions)
            .def("__repr__", [](const Base& self) {
                std::stringstream ss;
                ss << self;
                return ss.str();
            })
            .def("__getstate__", [base_state](const Base& s) {
                return base_state(s);
            })
            .def("__setstate__",
                    [set_base_state](Base& s, const BaseState& t) {
                        new (&s) Base();
                        set_base_state(s, t);
                    })
            .def("__setstate__",
                    [set_old_base_state](Base& s,
                                         const OldBaseState& t) {
                        new (&s) Base();
                        set_old_base_state(s, t);
                    });

    using VineyardsState
            = std::tuple<BaseState, double, long long>;
    using OldVineyardsState
            = std::tuple<OldBaseState, double, long long>;
    nb::class_<Vineyards, Base>(m, "VineyardsStats")
            .def(nb::init<>())
            .def_rw("elapsed_transpose", &Vineyards::elapsed_transpose)
            .def_rw("n_transpositions", &Vineyards::n_transpositions)
            .def("elapsed_accounted", &Vineyards::elapsed_accounted)
            .def("elapsed_unaccounted", &Vineyards::elapsed_unaccounted)
            .def("__repr__", [](const Vineyards& self) {
                std::stringstream ss;
                ss << self;
                return ss.str();
            })
            .def("__getstate__",
                    [base_state](const Vineyards& s) -> VineyardsState {
                        return std::make_tuple(
                                base_state(s), s.elapsed_transpose,
                                s.n_transpositions);
                    })
            .def("__setstate__",
                    [set_base_state](Vineyards& s,
                                     const VineyardsState& t) {
                        new (&s) Vineyards();
                        set_base_state(s, std::get<0>(t));
                        s.elapsed_transpose = std::get<1>(t);
                        s.n_transpositions = std::get<2>(t);
                    })
            .def("__setstate__",
                    [set_old_base_state](Vineyards& s,
                                         const OldVineyardsState& t) {
                        new (&s) Vineyards();
                        set_old_base_state(s, std::get<0>(t));
                        s.elapsed_transpose = std::get<1>(t);
                        s.n_transpositions = std::get<2>(t);
                    });

    using MovesState = std::tuple<
            BaseState, double, double, double, long long, long long, size_t,
            size_t, int, long long>;
    using PreviousMovesState = std::tuple<
            BaseState, double, double, double, long long, long long, size_t,
            size_t>;
    using OldMovesState = std::tuple<
            OldBaseState, double, double, double, long long, long long,
            size_t, size_t>;
    nb::class_<Moves, Base>(m, "MoveSchedulesStats")
            .def(nb::init<>())
            .def_rw("elapsed_schedule_build",
                    &Moves::elapsed_schedule_build)
            .def_rw("elapsed_move", &Moves::elapsed_move)
            .def_rw("elapsed_permute", &Moves::elapsed_permute)
            .def_rw("kernel", &Moves::kernel)
            .def_rw("n_left_restore_j_columns", &Moves::n_left_restore_j_columns)
            .def_rw("n_moves", &Moves::n_moves)
            .def_rw("n_candidate_scores", &Moves::n_candidate_scores)
            .def_rw("initial_footrule", &Moves::initial_footrule)
            .def_rw("final_footrule", &Moves::final_footrule)
            .def("elapsed_accounted", &Moves::elapsed_accounted)
            .def("elapsed_unaccounted", &Moves::elapsed_unaccounted)
            .def("__repr__", [](const Moves& self) {
                std::stringstream ss;
                ss << self;
                return ss.str();
            })
            .def("__getstate__",
                    [base_state](const Moves& s) -> MovesState {
                        return std::make_tuple(
                                base_state(s), s.elapsed_schedule_build,
                                s.elapsed_move, s.elapsed_permute, s.n_moves,
                                s.n_candidate_scores, s.initial_footrule,
                                s.final_footrule, static_cast<int>(s.kernel),
                                s.n_left_restore_j_columns);
                    })
            .def("__setstate__",
                    [set_base_state](Moves& s, const MovesState& t) {
                        new (&s) Moves();
                        set_base_state(s, std::get<0>(t));
                        s.elapsed_schedule_build = std::get<1>(t);
                        s.elapsed_move = std::get<2>(t);
                        s.elapsed_permute = std::get<3>(t);
                        s.n_moves = std::get<4>(t);
                        s.n_candidate_scores = std::get<5>(t);
                        s.initial_footrule = std::get<6>(t);
                        s.final_footrule = std::get<7>(t);
                        s.kernel = static_cast<oin::MoveKernel>(std::get<8>(t));
                        s.n_left_restore_j_columns = std::get<9>(t);
                    })
            .def("__setstate__",
                    [set_base_state](Moves& s, const PreviousMovesState& t) {
                        new (&s) Moves();
                        set_base_state(s, std::get<0>(t));
                        s.elapsed_schedule_build = std::get<1>(t);
                        s.elapsed_move = std::get<2>(t);
                        s.elapsed_permute = std::get<3>(t);
                        s.n_moves = std::get<4>(t);
                        s.n_candidate_scores = std::get<5>(t);
                        s.initial_footrule = std::get<6>(t);
                        s.final_footrule = std::get<7>(t);
                    })
            .def("__setstate__",
                    [set_old_base_state](Moves& s,
                                         const OldMovesState& t) {
                        new (&s) Moves();
                        set_old_base_state(s, std::get<0>(t));
                        s.elapsed_schedule_build = std::get<1>(t);
                        s.elapsed_move = std::get<2>(t);
                        s.elapsed_permute = std::get<3>(t);
                        s.n_moves = std::get<4>(t);
                        s.n_candidate_scores = std::get<5>(t);
                        s.initial_footrule = std::get<6>(t);
                        s.final_footrule = std::get<7>(t);
                    });

    using WarmState
            = std::tuple<BaseState, double, double, double, double, long long>;
    using OldWarmState = std::tuple<
            OldBaseState, double, double, double, double, long long>;
    nb::class_<Warm, Base>(m, "WarmStartsStats")
            .def(nb::init<>())
            .def_rw("elapsed_permute", &Warm::elapsed_permute)
            .def_rw("elapsed_make_upper_triangular",
                    &Warm::elapsed_make_upper_triangular)
            .def_rw("elapsed_rereduce", &Warm::elapsed_rereduce)
            .def_rw("elapsed_resize", &Warm::elapsed_resize)
            .def_rw("n_cleared", &Warm::n_cleared)
            .def("elapsed_accounted", &Warm::elapsed_accounted)
            .def("elapsed_unaccounted", &Warm::elapsed_unaccounted)
            .def("__repr__", [](const Warm& self) {
                std::stringstream ss;
                ss << self;
                return ss.str();
            })
            .def("__getstate__",
                    [base_state](const Warm& s) -> WarmState {
                        return std::make_tuple(
                                base_state(s), s.elapsed_permute,
                                s.elapsed_make_upper_triangular,
                                s.elapsed_rereduce, s.elapsed_resize,
                                s.n_cleared);
                    })
            .def("__setstate__",
                    [set_base_state](Warm& s, const WarmState& t) {
                        new (&s) Warm();
                        set_base_state(s, std::get<0>(t));
                        s.elapsed_permute = std::get<1>(t);
                        s.elapsed_make_upper_triangular = std::get<2>(t);
                        s.elapsed_rereduce = std::get<3>(t);
                        s.elapsed_resize = std::get<4>(t);
                        s.n_cleared = std::get<5>(t);
                    })
            .def("__setstate__",
                    [set_old_base_state](Warm& s,
                                         const OldWarmState& t) {
                        new (&s) Warm();
                        set_old_base_state(s, std::get<0>(t));
                        s.elapsed_permute = std::get<1>(t);
                        s.elapsed_make_upper_triangular = std::get<2>(t);
                        s.elapsed_rereduce = std::get<3>(t);
                        s.elapsed_resize = std::get<4>(t);
                        s.n_cleared = std::get<5>(t);
                    });

    using SiRUPState = std::tuple<
            BaseState, double, double, long long, long long, long long,
            long long, long long, long long, long long>;
    using PreviousSiRUPState
            = std::tuple<BaseState, double, double, long long>;
    using OldSiRUPState
            = std::tuple<OldBaseState, double, double, long long>;
    nb::class_<SiRUP, Base>(m, "SiRUPStats")
            .def(nb::init<>())
            .def_rw("elapsed_update", &SiRUP::elapsed_update)
            .def_rw("elapsed_compaction", &SiRUP::elapsed_compaction)
            .def_rw("n_removed", &SiRUP::n_removed)
            .def_rw("n_compaction_survivor_columns",
                    &SiRUP::n_compaction_survivor_columns)
            .def_rw("n_compaction_entries_r",
                    &SiRUP::n_compaction_entries_r)
            .def_rw("n_compaction_entries_v",
                    &SiRUP::n_compaction_entries_v)
            .def_rw("n_compaction_entries_d",
                    &SiRUP::n_compaction_entries_d)
            .def_rw("n_compaction_column_moves",
                    &SiRUP::n_compaction_column_moves)
            .def_rw("n_compaction_column_copies",
                    &SiRUP::n_compaction_column_copies)
            .def("elapsed_accounted", &SiRUP::elapsed_accounted)
            .def("elapsed_unaccounted", &SiRUP::elapsed_unaccounted)
            .def("__repr__", [](const SiRUP& self) {
                std::stringstream ss;
                ss << self;
                return ss.str();
            })
            .def("__getstate__",
                    [base_state](const SiRUP& s) -> SiRUPState {
                        return std::make_tuple(
                                base_state(s), s.elapsed_update,
                                s.elapsed_compaction, s.n_removed,
                                s.n_compaction_survivor_columns,
                                s.n_compaction_entries_r,
                                s.n_compaction_entries_v,
                                s.n_compaction_entries_d,
                                s.n_compaction_column_moves,
                                s.n_compaction_column_copies);
                    })
            .def("__setstate__",
                    [set_base_state](SiRUP& s, const SiRUPState& t) {
                        new (&s) SiRUP();
                        set_base_state(s, std::get<0>(t));
                        s.elapsed_update = std::get<1>(t);
                        s.elapsed_compaction = std::get<2>(t);
                        s.n_removed = std::get<3>(t);
                        s.n_compaction_survivor_columns = std::get<4>(t);
                        s.n_compaction_entries_r = std::get<5>(t);
                        s.n_compaction_entries_v = std::get<6>(t);
                        s.n_compaction_entries_d = std::get<7>(t);
                        s.n_compaction_column_moves = std::get<8>(t);
                        s.n_compaction_column_copies = std::get<9>(t);
                    })
            .def("__setstate__",
                    [set_base_state](SiRUP& s,
                                     const PreviousSiRUPState& t) {
                        new (&s) SiRUP();
                        set_base_state(s, std::get<0>(t));
                        s.elapsed_update = std::get<1>(t);
                        s.elapsed_compaction = std::get<2>(t);
                        s.n_removed = std::get<3>(t);
                    })
            .def("__setstate__",
                    [set_old_base_state](SiRUP& s,
                                         const OldSiRUPState& t) {
                        new (&s) SiRUP();
                        set_old_base_state(s, std::get<0>(t));
                        s.elapsed_update = std::get<1>(t);
                        s.elapsed_compaction = std::get<2>(t);
                        s.n_removed = std::get<3>(t);
                    });

    using LegacyStatsState = std::tuple<
            double, double, double, double, double, double, double, long long,
            long long, long long, long long, long long, long long, size_t,
            size_t, size_t, size_t>;
    using StatsState
            = std::tuple<bool, Vineyards, Moves, Warm, SiRUP,
                         LegacyStatsState>;
    auto legacy_state = [](const Stats& s) -> LegacyStatsState {
        return std::make_tuple(
                s.elapsed_total, s.elapsed_schedule_build,
                s.elapsed_transpose, s.elapsed_move, s.elapsed_permute,
                s.elapsed_rereduce, s.elapsed_resize, s.n_transpositions,
                s.n_moves, s.n_column_additions_r, s.n_column_additions_v,
                s.n_queries, s.n_columns_scanned, s.nnz_r_before,
                s.nnz_r_after, s.nnz_v_before, s.nnz_v_after);
    };
    auto set_legacy_state = [](Stats& s, const LegacyStatsState& t) {
        s.elapsed_total = std::get<0>(t);
        s.elapsed_schedule_build = std::get<1>(t);
        s.elapsed_transpose = std::get<2>(t);
        s.elapsed_move = std::get<3>(t);
        s.elapsed_permute = std::get<4>(t);
        s.elapsed_rereduce = std::get<5>(t);
        s.elapsed_resize = std::get<6>(t);
        s.n_transpositions = std::get<7>(t);
        s.n_moves = std::get<8>(t);
        s.n_column_additions_r = std::get<9>(t);
        s.n_column_additions_v = std::get<10>(t);
        s.n_queries = std::get<11>(t);
        s.n_columns_scanned = std::get<12>(t);
        s.nnz_r_before = std::get<13>(t);
        s.nnz_r_after = std::get<14>(t);
        s.nnz_v_before = std::get<15>(t);
        s.nnz_v_after = std::get<16>(t);
    };
    nb::class_<Stats>(m, "DecompositionManipStats",
            "Method-separated profiling record for decomposition manipulation")
            .def(nb::init<>())
            .def_rw("collect_nnz", &Stats::collect_nnz,
                    "Collect before/after nonzero counts by scanning R and V")
            .def_rw("vineyards", &Stats::vineyards)
            .def_rw("move_schedules", &Stats::move_schedules)
            .def_rw("warm_starts", &Stats::warm_starts)
            .def_rw("sirup", &Stats::sirup)
            .def_rw("elapsed_total", &Stats::elapsed_total,
                    "Compatibility aggregate; method totals are measured directly")
            .def_rw("elapsed_schedule_build",
                    &Stats::elapsed_schedule_build)
            .def_rw("elapsed_transpose", &Stats::elapsed_transpose)
            .def_rw("elapsed_move", &Stats::elapsed_move)
            .def_rw("elapsed_permute", &Stats::elapsed_permute)
            .def_rw("elapsed_rereduce", &Stats::elapsed_rereduce)
            .def_rw("elapsed_resize", &Stats::elapsed_resize)
            .def_rw("n_transpositions", &Stats::n_transpositions)
            .def_rw("n_moves", &Stats::n_moves)
            .def_rw("n_column_additions_r",
                    &Stats::n_column_additions_r)
            .def_rw("n_column_additions_v",
                    &Stats::n_column_additions_v)
            .def_rw("n_queries", &Stats::n_queries)
            .def_rw("n_columns_scanned", &Stats::n_columns_scanned)
            .def_rw("nnz_r_before", &Stats::nnz_r_before)
            .def_rw("nnz_r_after", &Stats::nnz_r_after)
            .def_rw("nnz_v_before", &Stats::nnz_v_before)
            .def_rw("nnz_v_after", &Stats::nnz_v_after)
            .def("n_column_additions", &Stats::n_column_additions)
            .def("reset", &Stats::reset)
            .def("__repr__", [](const Stats& self) {
                std::stringstream ss;
                ss << self;
                return ss.str();
            })
            .def("__getstate__",
                    [legacy_state](const Stats& s) -> StatsState {
                return std::make_tuple(
                        s.collect_nnz, s.vineyards, s.move_schedules,
                        s.warm_starts, s.sirup, legacy_state(s));
            })
            .def("__setstate__",
                    [set_legacy_state](Stats& s, const StatsState& t) {
                        new (&s) Stats();
                        s.collect_nnz = std::get<0>(t);
                        s.vineyards = std::get<1>(t);
                        s.move_schedules = std::get<2>(t);
                        s.warm_starts = std::get<3>(t);
                        s.sirup = std::get<4>(t);
                        const auto& legacy = std::get<5>(t);
                        Base latest;
                        latest.nnz_r_before = std::get<13>(legacy);
                        latest.nnz_r_after = std::get<14>(legacy);
                        latest.nnz_v_before = std::get<15>(legacy);
                        latest.nnz_v_after = std::get<16>(legacy);
                        s.refresh_legacy(latest);
                        set_legacy_state(s, legacy);
                    })
            .def("__setstate__",
                    [set_legacy_state](Stats& s,
                                       const LegacyStatsState& t) {
                        new (&s) Stats();
                        s.vineyards.elapsed_transpose
                                = std::get<2>(t);
                        s.vineyards.n_transpositions
                                = std::get<7>(t);
                        s.move_schedules.elapsed_total = std::get<0>(t);
                        s.move_schedules.elapsed_schedule_build
                                = std::get<1>(t);
                        s.move_schedules.elapsed_move = std::get<3>(t);
                        s.move_schedules.n_moves = std::get<8>(t);
                        s.warm_starts.elapsed_permute = std::get<4>(t);
                        s.warm_starts.elapsed_rereduce
                                = std::get<5>(t);
                        s.warm_starts.elapsed_resize = std::get<6>(t);
                        s.move_schedules.n_column_additions_r
                                = std::get<9>(t);
                        s.move_schedules.n_column_additions_v
                                = std::get<10>(t);
                        s.move_schedules.n_queries = std::get<11>(t);
                        s.move_schedules.n_columns_scanned
                                = std::get<12>(t);
                        s.move_schedules.nnz_r_before = std::get<13>(t);
                        s.move_schedules.nnz_r_after = std::get<14>(t);
                        s.move_schedules.nnz_v_before = std::get<15>(t);
                        s.move_schedules.nnz_v_after = std::get<16>(t);
                        Base latest;
                        latest.nnz_r_before = std::get<13>(t);
                        latest.nnz_r_after = std::get<14>(t);
                        latest.nnz_v_before = std::get<15>(t);
                        latest.nnz_v_after = std::get<16>(t);
                        s.refresh_legacy(latest);
                        set_legacy_state(s, t);
                    });
}
