#include <optional>
#include <type_traits>

#include <nanobind/stl/optional.h>

#include "oineus_persistence_bindings.h"

void init_oineus_common(nb::module_& m)
{
    using VREdge = oin::VREdge<oin_int>;
    using VREdgeStateTuple = std::tuple<decltype(VREdge::x), decltype(VREdge::y)>;

    using oin::DenoiseStrategy;
    using oin::ConflictStrategy;
    using oin::DiagramPlaneDomain;
    using oin::FrechetMeanInit;
    using oin::FiltrationKind;
    using ReductionParams = oin::ReductionParams;
    using KICRParams = oin::KICRParams;
    std::string vr_edge_name = "VREdge";

    // nb::bind_vector<Z2_Column>(m, "Z2_Column");
    // nb::bind_vector<Z2_Matrix>(m, "Z2_Matrix");

    nb::class_<VREdge>(m, vr_edge_name.c_str())
            .def("__init__", [](VREdge* p, oin_int x, oin_int y) {
                new (p) VREdge{x, y};
            }, nb::arg("x")=0, nb::arg("y")=0)
            .def_rw("x", &VREdge::x)
            .def_rw("y", &VREdge::y)
            .def("__getitem__", [](const VREdge& p, int i) {
              if (i == 0)
                  return p.x;
              else if (i == 1)
                  return p.y;
              else
                  throw std::out_of_range("i must be 0 or 1");
            })
            .def("__repr__", [](const VREdge& p) {
              std::stringstream ss;
              ss << p;
              return ss.str();
            })
            .def(nb::self == nb::self)
            .def(nb::self != nb::self)
            .def("__getstate__", [](const VREdge& p) -> VREdgeStateTuple {
                return std::make_tuple(p.x, p.y);
            })
            .def("__setstate__", [](VREdge& p, const VREdgeStateTuple& t) {
                new (&p) VREdge();
                p.x = std::get<0>(t);
                p.y = std::get<1>(t);
            });

    using RPAdvanced = ReductionParams::Advanced;
    using RPWarmStarts = ReductionParams::WarmStarts;
    using RPMoveSchedules = ReductionParams::MoveSchedules;
    using RPVineyards = ReductionParams::Vineyards;
    using RPSiRUP = ReductionParams::SiRUP;
    using RPAdvancedTuple = std::tuple<int,    // chunk_size
                                       int,    // col_repr
                                       decltype (RPAdvanced::dims_to_restore_elz)
                                     >;
    using RPWarmStartsTuple
            = std::tuple<bool, bool, std::optional<oin::ColumnRepr>>;
    using RPMoveSchedulesTuple
            = std::tuple<int, std::optional<oin::ColumnRepr>, int, int>;
    using OldRPMoveSchedulesTuple
            = std::tuple<int, std::optional<oin::ColumnRepr>, int>;
    using RPTransposeTuple
            = std::tuple<std::optional<oin::ColumnRepr>, int>;
    using RPSiRUPTuple
            = std::tuple<std::optional<oin::ColumnRepr>, int, bool, bool>;
    using PreviousRPSiRUPTuple
            = std::tuple<std::optional<oin::ColumnRepr>, int, bool>;

    using RedParamsTuple = std::tuple<int,    // n_threads
                                      bool,   // use_clearing
                                      bool,   // compute_v
                                      bool,   // compute_u
                                      bool,   // sanity_check
                                      bool,   // verbose
                                      int,    // use_apparent_pairs (ApparentPairs as int)
                                      RPAdvanced,
                                      RPWarmStarts,
                                      RPMoveSchedules,
                                      RPVineyards,
                                      RPSiRUP
                                    >;
    using LegacyRedParamsTuple = std::tuple<
            int, bool, bool, bool, bool, bool, int, RPAdvanced>;

    // Python-facing form of the tri-state ApparentPairs: None <-> Auto,
    // True <-> On, False <-> Off, so every existing bool call site keeps working
    auto apparent_to_py = [](oin::ApparentPairs a) -> nb::object {
        if (a == oin::ApparentPairs::Auto)
            return nb::none();
        return nb::cast(a == oin::ApparentPairs::On);
    };
    auto apparent_from_py = [](std::optional<bool> v) -> oin::ApparentPairs {
        if (not v.has_value())
            return oin::ApparentPairs::Auto;
        return *v ? oin::ApparentPairs::On : oin::ApparentPairs::Off;
    };

    nb::enum_<oin::ColumnRepr>(m, "ColumnRepr", "Working-column data structure used during reduction")
            .value("Set", oin::ColumnRepr::Set, "std::set (baseline, PHAT A-Set)")
            .value("Heap", oin::ColumnRepr::Heap, "lazy max-heap (PHAT A-Heap)")
            .value("Full", oin::ColumnRepr::Full, "dense bitset + max-heap (PHAT A-Full)")
            .value("BitTree", oin::ColumnRepr::BitTree, "hierarchical 64-ary bitset (PHAT A-Bit-Tree, default)");

    nb::enum_<oin::MatrixTransposeStrategy>(
            m, "MatrixTransposeStrategy",
            "Column-to-row transpose used to build manipulation row indices")
            .value("Auto", oin::MatrixTransposeStrategy::Auto,
                   "calibrated production router; environment override honored")
            .value("Serial", oin::MatrixTransposeStrategy::Serial,
                   "naive serial transpose")
            .value("Parallel", oin::MatrixTransposeStrategy::Parallel,
                   "parallel column-scatter transpose")
            .value("ParallelRow", oin::MatrixTransposeStrategy::ParallelRow,
                   "parallel row-scatter transpose (the column scatter with one thread)")
            .value("Bucket", oin::MatrixTransposeStrategy::Bucket,
                   "parallel bucketed transpose");

    nb::enum_<oin::MoveKernel>(m, "MoveKernel", "Direct matrix update for a single move")
            .value("Legacy", oin::MoveKernel::Legacy, "existing Oineus direct move")
            .value("PaperCorrected", oin::MoveKernel::PaperCorrected,
                   "strict right donor and corrected local left restoration");

    nb::enum_<oin::MoveScheduleStrategy>(
            m, "MoveScheduleStrategy",
            "Ordering heuristic for a minimum-cardinality move schedule")
            .value("AscendingTarget",
                   oin::MoveScheduleStrategy::AscendingTarget,
                   "deterministic cardinality-only baseline")
            .value("SpearmanFootrule",
                   oin::MoveScheduleStrategy::SpearmanFootrule,
                   "paper's greedy cost-aware heuristic");

    using ReductionTimings = oin::ReductionTimings;
    using TimingsStateTuple = std::tuple<
            double, double, double, long long, long long, double, double,
            double, double>;
    using OldTimingsStateTuple
            = std::tuple<double, double, double, double, double, double>;

    nb::class_<ReductionTimings>(m, "ReductionTimings",
            "Per-phase wall-clock breakdown (seconds) of the last reduce() call, "
            "available as Decomposition.timings. Some fields are 0 when a path skips "
            "that phase: the serial path reduces in place, so it has no prepare / "
            "copy_back / copy_pivots. reduction_total is the path-comparable total.")
            .def(nb::init<>())
            .def_rw("prepare", &ReductionTimings::prepare, "build the working atomic-pointer matrix (parallel only)")
            .def_rw("reduce", &ReductionTimings::reduce, "the reduction itself (serial loop or parallel threads)")
            .def_rw("elapsed_column_additions",
                    &ReductionTimings::elapsed_column_additions,
                    "Cumulative time inside sparse R/V addition kernels; parallel "
                    "reduction sums worker-local durations")
            .def_rw("n_column_additions_r",
                    &ReductionTimings::n_column_additions_r)
            .def_rw("n_column_additions_v",
                    &ReductionTimings::n_column_additions_v)
            .def_rw("bauer", &ReductionTimings::bauer, "Bauer-trick fill of cleared V columns (only when V materialized under clearing)")
            .def_rw("restore_elz", &ReductionTimings::restore_elz, "ELZ-restore phase (only if dims_to_restore_elz set)")
            .def_rw("copy_back", &ReductionTimings::copy_back, "move working matrix back into r_data/v_data (parallel only)")
            .def_rw("copy_pivots", &ReductionTimings::copy_pivots, "copy pivots into the at-rest pivot array (parallel only)")
            .def_prop_ro("reduction_total", &ReductionTimings::reduction_total,
                    "Total reduction wall-clock across every phase -- comparable across serial and parallel paths.")
            .def_prop_ro("total", &ReductionTimings::total, "Synonym for reduction_total.")
            .def("n_column_additions",
                    &ReductionTimings::n_column_additions)
            .def("reset", &ReductionTimings::reset)
            .def("__repr__", [](const ReductionTimings& self) { std::stringstream ss; ss << self; return ss.str(); })
            .def("__getstate__", [](const ReductionTimings& t) -> TimingsStateTuple {
                return std::make_tuple(
                        t.prepare, t.reduce, t.elapsed_column_additions,
                        t.n_column_additions_r, t.n_column_additions_v,
                        t.bauer, t.restore_elz, t.copy_back, t.copy_pivots);
            })
            .def("__setstate__", [](ReductionTimings& t, const TimingsStateTuple& s) {
                new (&t) ReductionTimings();
                t.prepare     = std::get<0>(s);
                t.reduce      = std::get<1>(s);
                t.elapsed_column_additions = std::get<2>(s);
                t.n_column_additions_r = std::get<3>(s);
                t.n_column_additions_v = std::get<4>(s);
                t.bauer       = std::get<5>(s);
                t.restore_elz = std::get<6>(s);
                t.copy_back   = std::get<7>(s);
                t.copy_pivots = std::get<8>(s);
            })
            .def("__setstate__",
                    [](ReductionTimings& t,
                       const OldTimingsStateTuple& s) {
                        new (&t) ReductionTimings();
                        t.prepare = std::get<0>(s);
                        t.reduce = std::get<1>(s);
                        t.bauer = std::get<2>(s);
                        t.restore_elz = std::get<3>(s);
                        t.copy_back = std::get<4>(s);
                        t.copy_pivots = std::get<5>(s);
            });

    using UComputeTimings = oin::UComputeTimings;
    using UTimingsStateTuple = std::tuple<double, double, double, double>;

    nb::class_<UComputeTimings>(m, "UComputeTimings",
            "Per-phase wall-clock breakdown (seconds) of the last compute_u_* call. "
            "Only the fields the chosen strategy uses are nonzero: row-form "
            "(compute_full_u_rows / compute_partial_u_rows) fills transpose_v + "
            "row_solve; column-form (compute_u_from_v / compute_u_from_v_1) fills "
            "col_solve + col_to_row. total is the strategy-comparable U-compute time.")
            .def(nb::init<>())
            .def_rw("transpose_v", &UComputeTimings::transpose_v, "row-form Stage A: build V^T (parallel col->row transpose)")
            .def_rw("row_solve", &UComputeTimings::row_solve, "row-form Stage B: parallel per-row forward substitution")
            .def_rw("col_solve", &UComputeTimings::col_solve, "column-form: solve each U column in parallel")
            .def_rw("col_to_row", &UComputeTimings::col_to_row, "column-form: transpose column-form U into row form")
            .def_prop_ro("total", &UComputeTimings::total, "Total U-compute wall-clock across every phase -- comparable across strategies.")
            .def("reset", &UComputeTimings::reset)
            .def("__repr__", [](const UComputeTimings& self) { std::stringstream ss; ss << self; return ss.str(); })
            .def("__getstate__", [](const UComputeTimings& t) -> UTimingsStateTuple {
                return std::make_tuple(t.transpose_v, t.row_solve, t.col_solve, t.col_to_row);
            })
            .def("__setstate__", [](UComputeTimings& t, const UTimingsStateTuple& s) {
                new (&t) UComputeTimings();
                t.transpose_v = std::get<0>(s);
                t.row_solve   = std::get<1>(s);
                t.col_solve   = std::get<2>(s);
                t.col_to_row  = std::get<3>(s);
            });

    // kwargs ctor defaults are read off a default-constructed instance so the
    // C++ in-class defaults stay the single source of truth (they used to
    // silently differ from the no-arg ctor: n_threads 8 vs 1, chunk_size 256 vs 128)
    const ReductionParams def_rp{};

    nb::class_<RPAdvanced>(m, "ReductionParamsAdvanced",
            "Rarely-tuned reduction knobs, nested as ReductionParams.advanced. "
            "The reduce() kwargs layer still accepts them flat: "
            "dcmp.reduce(chunk_size=256) routes here.")
            .def(nb::init<>())
            .def("__init__",
                [](RPAdvanced* p, int chunk_size, oin::ColumnRepr col_repr, std::vector<dim_type> dims_to_restore_elz) {
                    new (p) RPAdvanced();
                    p->chunk_size = chunk_size;
                    p->col_repr = col_repr;
                    p->dims_to_restore_elz = dims_to_restore_elz;
                }, nb::arg("chunk_size")=def_rp.advanced.chunk_size, nb::arg("col_repr")=def_rp.advanced.col_repr, nb::arg("dims_to_restore_elz")=def_rp.advanced.dims_to_restore_elz)
            .def_rw("chunk_size", &RPAdvanced::chunk_size,
                    "number of columns each parallel worker claims at a time")
            .def_rw("col_repr", &RPAdvanced::col_repr,
                    "working-column data structure used during reduction (ColumnRepr)")
            .def_rw("dims_to_restore_elz", &RPAdvanced::dims_to_restore_elz,
                    "dimensions whose V columns are normalized to ELZ form after a clearing reduce")
            .def("__repr__", [](const RPAdvanced& self) { std::stringstream ss; ss << self; return ss.str(); })
            .def(nb::self == nb::self)
            .def(nb::self != nb::self)
            .def("__getstate__", [](const RPAdvanced& p) -> RPAdvancedTuple {
                    return std::make_tuple(p.chunk_size, static_cast<int>(p.col_repr), p.dims_to_restore_elz);
                })
            .def("__setstate__", [](RPAdvanced& p, const RPAdvancedTuple& t) {
                    new (&p) RPAdvanced();
                    p.chunk_size = std::get<0>(t);
                    p.col_repr = static_cast<oin::ColumnRepr>(std::get<1>(t));
                    p.dims_to_restore_elz = std::get<2>(t);
                });

    nb::class_<RPWarmStarts>(m, "WarmStartsParams",
            "Experimental controls for Luo-Nelson warm starts")
            .def(nb::init<>())
            .def("__init__",
                    [](RPWarmStarts* p, bool use_clearing,
                       bool ensure_v_triangular,
                       std::optional<oin::ColumnRepr> col_repr) {
                        new (p) RPWarmStarts();
                        p->use_clearing = use_clearing;
                        p->ensure_v_triangular = ensure_v_triangular;
                        p->col_repr = col_repr;
                    },
                    nb::arg("use_clearing")
                            = def_rp.warm_starts.use_clearing,
                    nb::arg("ensure_v_triangular")
                            = def_rp.warm_starts.ensure_v_triangular,
                    nb::arg("col_repr").none() = nb::none())
            .def_rw("use_clearing", &RPWarmStarts::use_clearing)
            .def_rw("ensure_v_triangular",
                    &RPWarmStarts::ensure_v_triangular)
            .def_rw("col_repr", &RPWarmStarts::col_repr)
            .def("__repr__", [](const RPWarmStarts& self) {
                std::stringstream ss;
                ss << self;
                return ss.str();
            })
            .def(nb::self == nb::self)
            .def(nb::self != nb::self)
            .def("__getstate__",
                    [](const RPWarmStarts& p) -> RPWarmStartsTuple {
                        return std::make_tuple(
                                p.use_clearing, p.ensure_v_triangular,
                                p.col_repr);
                    })
            .def("__setstate__",
                    [](RPWarmStarts& p, const RPWarmStartsTuple& t) {
                        new (&p) RPWarmStarts();
                        p.use_clearing = std::get<0>(t);
                        p.ensure_v_triangular = std::get<1>(t);
                        p.col_repr = std::get<2>(t);
                    });

    nb::class_<RPMoveSchedules>(m, "MoveSchedulesParams",
            "Experimental controls for persistence move schedules")
            .def(nb::init<>())
            .def("__init__",
                    [](RPMoveSchedules* p, oin::MoveScheduleStrategy strategy,
                       std::optional<oin::ColumnRepr> col_repr,
                       oin::MatrixTransposeStrategy transpose_strategy,
                       oin::MoveKernel kernel) {
                        new (p) RPMoveSchedules();
                        p->kernel = kernel;
                        p->strategy = strategy;
                        p->col_repr = col_repr;
                        p->transpose_strategy = transpose_strategy;
                    },
                    nb::arg("strategy")
                            = def_rp.move_schedules.strategy,
                    nb::arg("col_repr").none() = nb::none(),
                    nb::arg("transpose_strategy")
                            = def_rp.move_schedules.transpose_strategy,
                    nb::arg("kernel") = def_rp.move_schedules.kernel)
            .def_rw("kernel", &RPMoveSchedules::kernel)
            .def_rw("strategy", &RPMoveSchedules::strategy)
            .def_rw("col_repr", &RPMoveSchedules::col_repr)
            .def_rw("transpose_strategy",
                    &RPMoveSchedules::transpose_strategy)
            .def("__repr__", [](const RPMoveSchedules& self) {
                std::stringstream ss;
                ss << self;
                return ss.str();
            })
            .def(nb::self == nb::self)
            .def(nb::self != nb::self)
            .def("__getstate__",
                    [](const RPMoveSchedules& p) -> RPMoveSchedulesTuple {
                        return std::make_tuple(
                                static_cast<int>(p.strategy), p.col_repr,
                                static_cast<int>(p.transpose_strategy),
                                static_cast<int>(p.kernel));
                    })
            .def("__setstate__",
                    [](RPMoveSchedules& p,
                       const RPMoveSchedulesTuple& t) {
                        new (&p) RPMoveSchedules();
                        p.strategy = static_cast<oin::MoveScheduleStrategy>(
                                std::get<0>(t));
                        p.col_repr = std::get<1>(t);
                        p.transpose_strategy
                                = static_cast<oin::MatrixTransposeStrategy>(
                                        std::get<2>(t));
                        p.kernel = static_cast<oin::MoveKernel>(std::get<3>(t));
                    })
            .def("__setstate__",
                    [](RPMoveSchedules& p,
                       const OldRPMoveSchedulesTuple& t) {
                        new (&p) RPMoveSchedules();
                        p.strategy = static_cast<oin::MoveScheduleStrategy>(
                                std::get<0>(t));
                        p.col_repr = std::get<1>(t);
                        p.transpose_strategy
                                = static_cast<oin::MatrixTransposeStrategy>(
                                        std::get<2>(t));
                    });

    auto bind_transpose_params =
            [&](auto defaults, const char* name, const char* doc) {
                using Params = std::decay_t<decltype(defaults)>;
                nb::class_<Params>(m, name, doc)
                        .def(nb::init<>())
                        .def("__init__",
                                [](Params* p,
                                   std::optional<oin::ColumnRepr> col_repr,
                                   oin::MatrixTransposeStrategy
                                           transpose_strategy) {
                                    new (p) Params();
                                    p->col_repr = col_repr;
                                    p->transpose_strategy
                                            = transpose_strategy;
                                },
                                nb::arg("col_repr").none() = nb::none(),
                                nb::arg("transpose_strategy")
                                        = defaults.transpose_strategy)
                        .def_rw("col_repr", &Params::col_repr)
                        .def_rw("transpose_strategy",
                                &Params::transpose_strategy)
                        .def("__repr__", [](const Params& self) {
                            std::stringstream ss;
                            ss << self;
                            return ss.str();
                        })
                        .def(nb::self == nb::self)
                        .def(nb::self != nb::self)
                        .def("__getstate__",
                                [](const Params& p) -> RPTransposeTuple {
                                    return std::make_tuple(
                                            p.col_repr,
                                            static_cast<int>(
                                                    p.transpose_strategy));
                                })
                        .def("__setstate__",
                                [](Params& p, const RPTransposeTuple& t) {
                                    new (&p) Params();
                                    p.col_repr = std::get<0>(t);
                                    p.transpose_strategy = static_cast<
                                            oin::MatrixTransposeStrategy>(
                                            std::get<1>(t));
                                });
            };
    bind_transpose_params(
            def_rp.vineyards,
            "VineyardsParams",
            "Experimental controls for vineyards updates");
    nb::class_<RPSiRUP>(m, "SiRUPParams",
            "Experimental controls for SiRUP simplex removal")
            .def(nb::init<>())
            .def("__init__",
                    [](RPSiRUP* p,
                       std::optional<oin::ColumnRepr> col_repr,
                       oin::MatrixTransposeStrategy transpose_strategy,
                       bool in_place_compaction,
                       bool keep_tombstones) {
                        new (p) RPSiRUP();
                        p->col_repr = col_repr;
                        p->transpose_strategy = transpose_strategy;
                        p->in_place_compaction = in_place_compaction;
                        p->keep_tombstones = keep_tombstones;
                    },
                    nb::arg("col_repr").none() = nb::none(),
                    nb::arg("transpose_strategy")
                            = def_rp.sirup.transpose_strategy,
                    nb::arg("in_place_compaction")
                            = def_rp.sirup.in_place_compaction,
                    nb::arg("keep_tombstones")
                            = def_rp.sirup.keep_tombstones)
            .def_rw("col_repr", &RPSiRUP::col_repr)
            .def_rw("transpose_strategy",
                    &RPSiRUP::transpose_strategy)
            .def_rw("in_place_compaction",
                    &RPSiRUP::in_place_compaction)
            .def_rw("keep_tombstones",
                    &RPSiRUP::keep_tombstones)
            .def("__repr__", [](const RPSiRUP& self) {
                std::stringstream ss;
                ss << self;
                return ss.str();
            })
            .def(nb::self == nb::self)
            .def(nb::self != nb::self)
            .def("__getstate__",
                    [](const RPSiRUP& p) -> RPSiRUPTuple {
                        return std::make_tuple(
                                p.col_repr,
                                static_cast<int>(p.transpose_strategy),
                                p.in_place_compaction,
                                p.keep_tombstones);
                    })
            .def("__setstate__",
                    [](RPSiRUP& p, const RPSiRUPTuple& t) {
                        new (&p) RPSiRUP();
                        p.col_repr = std::get<0>(t);
                        p.transpose_strategy
                                = static_cast<oin::MatrixTransposeStrategy>(
                                        std::get<1>(t));
                        p.in_place_compaction = std::get<2>(t);
                        p.keep_tombstones = std::get<3>(t);
                    })
            .def("__setstate__",
                    [](RPSiRUP& p, const PreviousRPSiRUPTuple& t) {
                        new (&p) RPSiRUP();
                        p.col_repr = std::get<0>(t);
                        p.transpose_strategy
                                = static_cast<oin::MatrixTransposeStrategy>(
                                        std::get<1>(t));
                        p.in_place_compaction = std::get<2>(t);
                    })
            .def("__setstate__",
                    [](RPSiRUP& p, const RPTransposeTuple& t) {
                        new (&p) RPSiRUP();
                        p.col_repr = std::get<0>(t);
                        p.transpose_strategy
                                = static_cast<oin::MatrixTransposeStrategy>(
                                        std::get<1>(t));
                    });

    nb::class_<ReductionParams>(m, "ReductionParams",
            "Input recipe for a persistence reduction: basic knobs (n_threads, "
            "use_clearing, compute_v, compute_u, use_apparent_pairs, sanity_check, "
            "verbose), rarely-tuned ones under .advanced, and decomposition-"
            "manipulation controls under .vineyards, .move_schedules, "
            ".warm_starts, and .sirup. Pure input: timings "
            "live on the decomposition (dcmp.timings), so a recipe stays equal to "
            "itself after a run and can be shared between reductions.")
            .def(nb::init<>())
            .def("__init__",
                [apparent_from_py](ReductionParams* p, int n_threads, int chunk_size, bool use_clearing, bool compute_v, bool compute_u, std::vector<dim_type> dims_to_restore_elz, oin::ColumnRepr col_repr, bool verbose, std::optional<bool> use_apparent_pairs, const RPWarmStarts& warm_starts, const RPMoveSchedules& move_schedules, const RPVineyards& vineyards, const RPSiRUP& sirup) {
                    new (p) ReductionParams();
                    p->n_threads = n_threads;
                    p->advanced.chunk_size = chunk_size;
                    p->use_clearing = use_clearing;
                    p->compute_v = compute_v;
                    p->compute_u = compute_u;
                    p->advanced.dims_to_restore_elz = dims_to_restore_elz;
                    p->advanced.col_repr = col_repr;
                    p->verbose = verbose;
                    p->use_apparent_pairs = apparent_from_py(use_apparent_pairs);
                    p->warm_starts = warm_starts;
                    p->move_schedules = move_schedules;
                    p->vineyards = vineyards;
                    p->sirup = sirup;
                }, nb::arg("n_threads")=def_rp.n_threads, nb::arg("chunk_size")=def_rp.advanced.chunk_size, nb::arg("use_clearing")=def_rp.use_clearing, nb::arg("compute_v")=def_rp.compute_v, nb::arg("compute_u")=def_rp.compute_u, nb::arg("dims_to_restore_elz")=def_rp.advanced.dims_to_restore_elz, nb::arg("col_repr")=def_rp.advanced.col_repr, nb::arg("verbose")=def_rp.verbose, nb::arg("use_apparent_pairs").none()=nb::none(), nb::arg("warm_starts")=def_rp.warm_starts, nb::arg("move_schedules")=def_rp.move_schedules, nb::arg("vineyards")=def_rp.vineyards, nb::arg("sirup")=def_rp.sirup)
            .def_rw("n_threads", &ReductionParams::n_threads)
            .def_rw("use_clearing", &ReductionParams::use_clearing)
            .def_rw("compute_v", &ReductionParams::compute_v)
            .def_rw("compute_u", &ReductionParams::compute_u)
            .def_prop_rw("use_apparent_pairs",
                    [apparent_to_py](const ReductionParams& p) { return apparent_to_py(p.use_apparent_pairs); },
                    [apparent_from_py](ReductionParams& p, std::optional<bool> value) { p.use_apparent_pairs = apparent_from_py(value); },
                    nb::for_setter(nb::arg("value").none()),
                    "Apparent-pairs optimization, tri-state: None (default) = auto, "
                    "on only where measured as a pure win (parallel diagram-only "
                    "homology of a complete cubical grid); True = force on wherever "
                    "supported; False = off.")
            .def_rw("sanity_check", &ReductionParams::sanity_check)
            .def_rw("advanced", &ReductionParams::advanced)
            .def_rw("warm_starts", &ReductionParams::warm_starts)
            .def_rw("move_schedules", &ReductionParams::move_schedules)
            .def_rw("vineyards", &ReductionParams::vineyards)
            .def_rw("sirup", &ReductionParams::sirup)
            // back-compat aliases for the renamed fields (read+write, no warning)
            .def_prop_rw("clearing_opt",
                    [](const ReductionParams& p) { return p.use_clearing; },
                    [](ReductionParams& p, bool value) { p.use_clearing = value; },
                    "Deprecated alias for use_clearing.")
            .def_prop_rw("apparent_opt",
                    [apparent_to_py](const ReductionParams& p) { return apparent_to_py(p.use_apparent_pairs); },
                    [apparent_from_py](ReductionParams& p, std::optional<bool> value) { p.use_apparent_pairs = apparent_from_py(value); },
                    nb::for_setter(nb::arg("value").none()),
                    "Deprecated alias for use_apparent_pairs.")
            .def_prop_rw("do_sanity_check",
                    [](const ReductionParams& p) { return p.sanity_check; },
                    [](ReductionParams& p, bool value) { p.sanity_check = value; },
                    "Deprecated alias for sanity_check.")
            // timing outputs moved off the params: fail loudly with a pointer to the
            // new location instead of an AttributeError
            .def_prop_ro("elapsed", [](const ReductionParams&) -> double {
                    throw std::runtime_error("ReductionParams.elapsed was removed: reduce() no longer "
                            "writes timings back into the params. Read dcmp.timings.total (or the "
                            "per-phase fields of dcmp.timings) on the reduced Decomposition instead.");
                })
            .def_prop_ro("timings", [](const ReductionParams&) -> ReductionTimings {
                    throw std::runtime_error("ReductionParams.timings was removed: reduce() no longer "
                            "writes timings back into the params. Read dcmp.timings on the reduced "
                            "Decomposition instead.");
                })
            .def_rw("verbose", &ReductionParams::verbose)
            .def("__repr__", [](const ReductionParams& self) { std::stringstream ss; ss << self; return ss.str(); })
            .def(nb::self == nb::self)
            .def(nb::self != nb::self)
            .def("__getstate__", [](const ReductionParams& p) -> RedParamsTuple {
                      return std::make_tuple(p.n_threads,
                              p.use_clearing, p.compute_v, p.compute_u,
                              p.sanity_check, p.verbose,
                              static_cast<int>(p.use_apparent_pairs), p.advanced,
                              p.warm_starts, p.move_schedules, p.vineyards,
                              p.sirup);
                    })
            .def("__setstate__", [](ReductionParams& p, const RedParamsTuple& t) {
                    new (&p) ReductionParams();
                      p.n_threads       = std::get<0>(t);
                      p.use_clearing    = std::get<1>(t);
                      p.compute_v       = std::get<2>(t);
                      p.compute_u       = std::get<3>(t);
                      p.sanity_check    = std::get<4>(t);
                      p.verbose         = std::get<5>(t);
                      p.use_apparent_pairs = static_cast<oin::ApparentPairs>(std::get<6>(t));
                      p.advanced        = std::get<7>(t);
                      p.warm_starts     = std::get<8>(t);
                      p.move_schedules  = std::get<9>(t);
                      p.vineyards       = std::get<10>(t);
                      p.sirup           = std::get<11>(t);
                    })
            .def("__setstate__",
                    [](ReductionParams& p,
                       const LegacyRedParamsTuple& t) {
                      new (&p) ReductionParams();
                      p.n_threads       = std::get<0>(t);
                      p.use_clearing    = std::get<1>(t);
                      p.compute_v       = std::get<2>(t);
                      p.compute_u       = std::get<3>(t);
                      p.sanity_check    = std::get<4>(t);
                      p.verbose         = std::get<5>(t);
                      p.use_apparent_pairs
                              = static_cast<oin::ApparentPairs>(
                                      std::get<6>(t));
                      p.advanced        = std::get<7>(t);
                    })
    ;

    using KicrStateTuple = std::tuple<bool, bool, bool, bool, bool, bool, bool,
                                     int, ReductionParams, ReductionParams,
                                     ReductionParams, ReductionParams,
                                     ReductionParams>;

    nb::class_<KICRParams>(m, "KICRParams")
            .def(nb::init<>())
            .def("__init__",
                    [](KICRParams* p, bool codomain, bool kernel, bool image, bool cokernel,
                            bool include_zero_persistence, bool verbose, bool sanity_check,
                            int n_threads, const ReductionParams& params_f,
                            const ReductionParams& params_g, const ReductionParams& params_ker,
                            const ReductionParams& params_im, const ReductionParams& params_cok) {
                        new (p) KICRParams();
                        p->codomain = codomain;
                        p->kernel = kernel;
                        p->image = image;
                        p->cokernel = cokernel;
                        p->include_zero_persistence = include_zero_persistence;
                        p->verbose = verbose;
                        p->sanity_check = sanity_check;
                        p->n_threads = n_threads;
                        p->params_f = params_f;
                        p->params_g = params_g;
                        p->params_ker = params_ker;
                        p->params_im = params_im;
                        p->params_cok = params_cok;
                    },
                    nb::arg("codomain")=false,
                    nb::arg("kernel")=true,
                    nb::arg("image")=true,
                    nb::arg("cokernel")=true,
                    nb::arg("include_zero_persistence")=false,
                    nb::arg("verbose")=false,
                    nb::arg("sanity_check")=false,
                    nb::arg("n_threads")=1,
                    nb::arg("params_f")=ReductionParams(),
                    nb::arg("params_g")=ReductionParams(),
                    nb::arg("params_ker")=ReductionParams(),
                    nb::arg("params_im")=ReductionParams(),
                    nb::arg("params_cok")=ReductionParams())
            .def_rw("codomain", &KICRParams::codomain)
            .def_rw("kernel", &KICRParams::kernel)
            .def_rw("image", &KICRParams::image)
            .def_rw("cokernel", &KICRParams::cokernel)
            .def_rw("include_zero_persistence", &KICRParams::include_zero_persistence)
            .def_rw("verbose", &KICRParams::verbose)
            .def_rw("sanity_check", &KICRParams::sanity_check)
            .def_rw("n_threads", &KICRParams::n_threads)
            .def_rw("params_f", &KICRParams::params_f)
            .def_rw("params_g", &KICRParams::params_g)
            .def_rw("params_ker", &KICRParams::params_ker)
            .def_rw("params_im", &KICRParams::params_im)
            .def_rw("params_cok", &KICRParams::params_cok)
            .def("__repr__", [](const KICRParams& self) { std::stringstream ss; ss << self; return ss.str(); })
            .def(nb::self == nb::self)
            .def(nb::self != nb::self)
            .def("__getstate__", [](const KICRParams& p) {
                      return std::make_tuple(p.codomain, p.kernel, p.image, p.cokernel, p.include_zero_persistence, p.verbose, p.sanity_check,
                              p.n_threads, p.params_f, p.params_g, p.params_ker, p.params_im, p.params_cok);
                    })
            .def("__setstate__",
                    [](KICRParams& p, const KicrStateTuple& t) {
                          new (&p) KICRParams();
                          p.codomain = std::get<0>(t);
                          p.kernel = std::get<1>(t);
                          p.image = std::get<2>(t);
                          p.cokernel = std::get<3>(t);
                          p.include_zero_persistence = std::get<4>(t);
                          p.verbose = std::get<5>(t);
                          p.sanity_check = std::get<6>(t);
                          p.n_threads = std::get<7>(t);
                          p.params_f = std::get<8>(t);
                          p.params_g = std::get<9>(t);
                          p.params_ker = std::get<10>(t);
                          p.params_im = std::get<11>(t);
                          p.params_cok = std::get<12>(t);
                    })
    ;

    nb::enum_<DenoiseStrategy>(m, "DenoiseStrategy")
            .value("BirthBirth", DenoiseStrategy::BirthBirth, "(b, d) maps to (b, b)")
            .value("DeathDeath", DenoiseStrategy::DeathDeath, "(b, d) maps to (d, d)")
            .value("Midway", DenoiseStrategy::Midway, "((b, d) maps to ((b+d)/2, (b+d)/2)")
            .def("as_str", [](const DenoiseStrategy& self) { return denoise_strategy_to_string(self); });

    nb::enum_<ConflictStrategy>(m, "ConflictStrategy")
            .value("Max", ConflictStrategy::Max, "choose maximal displacement")
            .value("Avg", ConflictStrategy::Avg, "average gradients")
            .value("Sum", ConflictStrategy::Sum, "sum gradients")
            .value("FixCritAvg", ConflictStrategy::FixCritAvg, "use matching on critical, average gradients on other cells")
            .def("as_str", [](const ConflictStrategy& self) { return conflict_strategy_to_string(self); });

    nb::enum_<FiltrationKind>(m, "FiltrationKind",
            "Hint set by built-in filtration constructors. Lets oineus.diff "
            "pick reduction defaults and oineus.vis pick rendering "
            "(point cloud vs scalar field) automatically. User is the safe "
            "default for hand-built filtrations.")
            .value("User", FiltrationKind::User)
            .value("Vr", FiltrationKind::Vr)
            .value("Alpha", FiltrationKind::Alpha)
            .value("WeakAlpha", FiltrationKind::WeakAlpha)
            .value("CechDelaunay", FiltrationKind::CechDelaunay)
            .value("Cech", FiltrationKind::Cech)
            .value("Freudenthal", FiltrationKind::Freudenthal)
            .value("Cubical", FiltrationKind::Cubical)
            .value("MinFil", FiltrationKind::MinFil)
            .value("MappingCylinder", FiltrationKind::MappingCylinder)
            .def("as_str", [](const FiltrationKind& self) { return oin::to_string(self); });

    nb::enum_<DiagramPlaneDomain>(m, "DiagramPlaneDomain")
            .value("AboveDiagonal", DiagramPlaneDomain::AboveDiagonal)
            .value("BelowDiagonal", DiagramPlaneDomain::BelowDiagonal)
            .value("Mixed", DiagramPlaneDomain::Mixed)
            .def("as_str", [](const DiagramPlaneDomain& self) {
                switch (self) {
                case DiagramPlaneDomain::AboveDiagonal: return std::string("above");
                case DiagramPlaneDomain::BelowDiagonal: return std::string("below");
                case DiagramPlaneDomain::Mixed: return std::string("mixed");
                default: return std::string("unknown");
                }
            });

    nb::enum_<FrechetMeanInit>(m, "FrechetMeanInit")
            .value("Custom", FrechetMeanInit::Custom)
            .value("FirstDiagram", FrechetMeanInit::FirstDiagram)
            .value("MedoidDiagram", FrechetMeanInit::MedoidDiagram)
            .value("RandomDiagram", FrechetMeanInit::RandomDiagram)
            .value("Grid", FrechetMeanInit::Grid)
            .def("as_str", [](const FrechetMeanInit& self) {
                switch (self) {
                case FrechetMeanInit::Custom: return std::string("custom");
                case FrechetMeanInit::FirstDiagram: return std::string("first");
                case FrechetMeanInit::MedoidDiagram: return std::string("medoid");
                case FrechetMeanInit::RandomDiagram: return std::string("random");
                case FrechetMeanInit::Grid: return std::string("grid");
                default: return std::string("unknown");
                }
            });
}
