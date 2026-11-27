"""Tests for decomposition-manipulation methods (vineyards, moves, move
schedules, Luo-Nelson warm-start updates) and the DecompositionManipStats
struct. Correctness is checked at the index-pairing level against a from-scratch
reduction of the (permuted/edited) boundary matrix."""
import os
import pickle

import numpy as np
import pytest

import oineus as oin

ALL_REPRS = [
    oin.ColumnRepr.Set,
    oin.ColumnRepr.Heap,
    oin.ColumnRepr.Full,
    oin.ColumnRepr.BitTree,
]

ALL_TRANSPOSE_STRATEGIES = [
    oin.MatrixTransposeStrategy.Auto,
    oin.MatrixTransposeStrategy.Serial,
    oin.MatrixTransposeStrategy.Parallel,
    oin.MatrixTransposeStrategy.ParallelRow,
    oin.MatrixTransposeStrategy.Bucket,
]


def pairing(r_data):
    """Index persistence pairing { (low(R[c]), c) } of a reduced R."""
    return frozenset((max(col), c) for c, col in enumerate(r_data) if col)


def reduce_params(col_repr=oin.ColumnRepr.BitTree):
    p = oin.ReductionParams()
    p.compute_v = True
    p.n_threads = 1
    p.use_clearing = False
    p.advanced.col_repr = col_repr
    return p


def from_scratch_pairing(boundary):
    d = oin.Decomposition(boundary, len(boundary), False, True)
    d.reduce(reduce_params())
    return pairing(d.r_data)


def grid_decomposition(side=6, seed=0, col_repr=oin.ColumnRepr.BitTree):
    rng = np.random.default_rng(seed)
    data = rng.random((side, side))
    fil = oin.freudenthal_filtration(data, max_dim=2)
    dcmp = oin.Decomposition(fil, False)
    dcmp.reduce(reduce_params(col_repr))
    return dcmp


def within_dim_permutation(dcmp, seed):
    n = len(dcmp.d_data)
    df, dl = list(dcmp.dim_first), list(dcmp.dim_last)
    new_to_old = list(range(n))
    rng = np.random.default_rng(seed)
    for d in range(len(df)):
        block = list(range(df[d], dl[d] + 1))
        perm = block.copy()
        rng.shuffle(perm)
        for i, pos in enumerate(block):
            new_to_old[pos] = perm[i]
    return new_to_old


@pytest.mark.parametrize("method", ["transpose_to", "apply_move_schedule"])
def test_reorder_matches_full_recompute(method):
    base = grid_decomposition(seed=1)
    new_to_old = within_dim_permutation(base, seed=2)
    for _ in range(3):
        dcmp = grid_decomposition(seed=1)
        stats = oin.DecompositionManipStats()
        getattr(dcmp, method)(new_to_old, stats)
        assert pairing(dcmp.r_data) == from_scratch_pairing(dcmp.d_data)
        if method == "apply_move_schedule":
            assert stats.n_moves > 0
            assert stats.n_transpositions == 0


@pytest.mark.parametrize("col_repr", ALL_REPRS)
def test_move_schedule_uses_requested_column_representation(col_repr):
    dcmp = grid_decomposition(side=4, seed=13)
    new_to_old = within_dim_permutation(dcmp, seed=14)
    params = oin.ReductionParams()
    params.move_schedules.col_repr = col_repr
    stats = oin.DecompositionManipStats()
    dcmp.apply_move_schedule(new_to_old, stats, params)
    assert dcmp.is_reduced_consistent()
    assert pairing(dcmp.r_data) == from_scratch_pairing(dcmp.d_data)
    assert stats.move_schedules.column_repr == col_repr


@pytest.mark.parametrize("strategy", ALL_TRANSPOSE_STRATEGIES)
def test_vineyards_uses_requested_transpose_strategy(strategy):
    dcmp = grid_decomposition(side=3, seed=15)
    params = oin.ReductionParams()
    params.n_threads = 4
    params.vineyards.col_repr = oin.ColumnRepr.Full
    params.vineyards.transpose_strategy = strategy
    stats = oin.DecompositionManipStats()
    dcmp.transpose(list(dcmp.dim_first)[1], stats, params)

    s = stats.vineyards
    assert dcmp.is_reduced_consistent()
    assert pairing(dcmp.r_data) == from_scratch_pairing(dcmp.d_data)
    assert s.column_repr == oin.ColumnRepr.Full
    assert s.transpose_strategy == strategy
    assert s.elapsed_total >= s.elapsed_accounted() - 1e-9
    assert s.elapsed_unaccounted() >= -1e-9


def test_vineyards_rebuilds_cached_index_for_new_transpose_strategy():
    dcmp = grid_decomposition(side=3, seed=151)
    dcmp.make_dynamic(4, oin.MatrixTransposeStrategy.Serial)
    params = oin.ReductionParams()
    params.n_threads = 4
    params.vineyards.transpose_strategy = oin.MatrixTransposeStrategy.Bucket
    stats = oin.DecompositionManipStats()
    i = list(dcmp.dim_first)[1]

    dcmp.transpose(i, stats, params)
    assert stats.vineyards.n_row_index_builds == 1
    dcmp.transpose(i, stats, params)
    assert stats.vineyards.n_row_index_builds == 1


@pytest.mark.parametrize(
    "strategy",
    [
        oin.MoveScheduleStrategy.AscendingTarget,
        oin.MoveScheduleStrategy.SpearmanFootrule,
    ],
)
def test_move_schedule_strategies_are_minimal_and_correct(strategy):
    dcmp = grid_decomposition(side=3, seed=16)
    new_to_old = within_dim_permutation(dcmp, seed=17)
    params = oin.ReductionParams()
    params.move_schedules.strategy = strategy
    stats = oin.DecompositionManipStats()
    n_moves = dcmp.apply_move_schedule(new_to_old, stats, params)

    assert dcmp.is_reduced_consistent()
    assert pairing(dcmp.r_data) == from_scratch_pairing(dcmp.d_data)
    assert n_moves == stats.move_schedules.n_moves
    assert stats.move_schedules.final_footrule == 0
    if strategy == oin.MoveScheduleStrategy.SpearmanFootrule:
        expected_scores = n_moves * (n_moves + 1) // 2
        assert stats.move_schedules.n_candidate_scores == expected_scores
    else:
        assert stats.move_schedules.n_candidate_scores == 0


def test_move_schedule_rejects_cross_dimension_permutation():
    dcmp = grid_decomposition(side=3, seed=21)
    new_to_old = list(range(len(dcmp.d_data)))
    boundary = list(dcmp.dim_last)[0]
    new_to_old[boundary], new_to_old[boundary + 1] = (
        new_to_old[boundary + 1], new_to_old[boundary]
    )
    with pytest.raises(RuntimeError, match="must preserve dimension blocks"):
        dcmp.apply_move_schedule(new_to_old)


def test_update_with_permutation_rejects_incompatible_switches():
    dcmp = grid_decomposition(seed=3)
    new_to_old = within_dim_permutation(dcmp, seed=4)
    d_before = [list(col) for col in dcmp.d_data]
    r_before = [list(col) for col in dcmp.r_data]
    v_before = [list(col) for col in dcmp.v_data]

    dcmp.make_dynamic()
    with pytest.raises(
        RuntimeError,
        match="use_clearing=true requires upper-triangular V",
    ):
        dcmp.update_with_permutation(new_to_old)

    assert [list(col) for col in dcmp.d_data] == d_before
    assert [list(col) for col in dcmp.r_data] == r_before
    assert [list(col) for col in dcmp.v_data] == v_before
    assert dcmp.is_dynamic()
    assert dcmp.is_reduced_consistent()


def test_update_with_permutation_uses_warm_start_params():
    dcmp = grid_decomposition(side=4, seed=18)
    new_to_old = within_dim_permutation(dcmp, seed=19)
    params = oin.ReductionParams()
    params.warm_starts.use_clearing = True
    params.warm_starts.ensure_v_triangular = True
    params.warm_starts.col_repr = oin.ColumnRepr.Set
    stats = oin.DecompositionManipStats()

    dcmp.update_with_permutation(new_to_old, stats, params)

    s = stats.warm_starts
    assert dcmp.is_reduced_consistent()
    assert pairing(dcmp.r_data) == from_scratch_pairing(dcmp.d_data)
    assert s.column_repr == oin.ColumnRepr.Set
    assert s.elapsed_make_upper_triangular >= 0.0
    assert s.elapsed_total >= s.elapsed_accounted() - 1e-9
    assert s.elapsed_unaccounted() >= -1e-9


def test_update_with_edits_delete_and_insert():
    base = grid_decomposition(seed=5)
    D0 = [list(col) for col in base.d_data]
    n_old = len(D0)
    df, dl = list(base.dim_first), list(base.dim_last)
    top_dim = len(df) - 1
    top_lo = df[top_dim]

    def cell_dim(o):
        return next(d for d in range(len(df)) if df[d] <= o <= dl[d])

    # Delete the last top-dimensional cell and append a cell with another valid
    # top-cell boundary. This keeps D^2 = 0 and the order dimension-blocked.
    new_to_old = list(range(n_old - 1)) + [-1]
    new_boundary = [list(col) for col in D0[:n_old - 1]]
    new_boundary.append(D0[top_lo])

    dims = [cell_dim(o) for o in range(n_old - 1)] + [top_dim]
    ndf = [dims.index(d) for d in range(top_dim + 1)]
    ndl = [max(k for k, dd in enumerate(dims) if dd == d) for d in range(top_dim + 1)]

    dcmp = grid_decomposition(seed=5)
    stats = oin.DecompositionManipStats()
    dcmp.update_with_edits(new_to_old, new_boundary, ndf, ndl, stats)

    assert len(dcmp.r_data) == n_old
    assert dcmp.sanity_check()
    assert [list(c) for c in dcmp.d_data] == new_boundary
    assert list(dcmp.dim_first) == ndf and list(dcmp.dim_last) == ndl
    assert pairing(dcmp.r_data) == from_scratch_pairing(dcmp.d_data)


def test_transpose_single():
    dcmp = grid_decomposition(seed=6)
    df, dl = list(dcmp.dim_first), list(dcmp.dim_last)
    # a same-dimension adjacent pair inside the edge block
    i = df[1]
    dcmp.transpose(i)
    assert dcmp.sanity_check()
    assert pairing(dcmp.r_data) == from_scratch_pairing(dcmp.d_data)


def test_stats_pickle_and_counters():
    base = oin.ManipulationStatsBase()
    base.elapsed_total = 1.25
    base.elapsed_column_additions = 0.75
    base.column_repr = oin.ColumnRepr.Heap
    base_back = pickle.loads(pickle.dumps(base))
    assert base_back.elapsed_total == 1.25
    assert base_back.elapsed_column_additions == 0.75
    assert base_back.column_repr == oin.ColumnRepr.Heap

    dcmp = grid_decomposition(seed=7)
    new_to_old = within_dim_permutation(dcmp, seed=8)
    stats = oin.DecompositionManipStats()
    assert stats.collect_nnz
    dcmp.transpose_to(new_to_old, stats)
    vineyard_stats = stats.vineyards
    assert stats.n_transpositions > 0
    assert stats.n_column_additions() == stats.n_column_additions_r + stats.n_column_additions_v
    assert stats.elapsed_transpose >= 0.0
    assert vineyard_stats.elapsed_column_additions >= 0.0
    assert vineyard_stats.elapsed_total >= vineyard_stats.elapsed_accounted() - 1e-9
    assert vineyard_stats.elapsed_unaccounted() >= -1e-9

    blob = pickle.dumps(stats)
    s2 = pickle.loads(blob)
    assert s2.collect_nnz
    assert s2.n_transpositions == stats.n_transpositions
    assert s2.n_column_additions_r == stats.n_column_additions_r
    assert s2.n_column_additions_v == stats.n_column_additions_v
    assert s2.vineyards.n_transpositions == vineyard_stats.n_transpositions
    assert (
        s2.vineyards.elapsed_column_additions
        == vineyard_stats.elapsed_column_additions
    )
    assert s2.nnz_r_before == stats.nnz_r_before
    assert s2.nnz_v_after == stats.nnz_v_after

    custom = oin.DecompositionManipStats()
    custom.elapsed_total = 12.5
    custom.n_moves = 100
    custom.n_column_additions_r = 200
    custom.nnz_v_after = 17
    custom = pickle.loads(pickle.dumps(custom))
    assert custom.elapsed_total == 12.5
    assert custom.n_moves == 100
    assert custom.n_column_additions_r == 200
    assert custom.nnz_v_after == 17

    custom_dcmp = grid_decomposition(seed=71)
    custom_order = within_dim_permutation(custom_dcmp, seed=72)
    n_new_moves = custom_dcmp.apply_move_schedule(custom_order, custom)
    assert custom.n_moves == 100 + n_new_moves
    assert (
        custom.n_column_additions_r
        == 200 + custom.move_schedules.n_column_additions_r
    )
    assert custom.elapsed_total >= 12.5

    legacy = oin.DecompositionManipStats.__new__(
        oin.DecompositionManipStats
    )
    legacy.__setstate__(
        (
            1.0,
            0.1,
            0.2,
            0.3,
            0.4,
            0.5,
            0.6,
            7,
            8,
            9,
            10,
            11,
            12,
            13,
            14,
            15,
            16,
        )
    )
    assert legacy.elapsed_total == 1.0
    assert legacy.n_moves == 8
    assert legacy.n_column_additions() == 19
    assert legacy.nnz_v_after == 16
    legacy.nnz_v_after = 17
    assert legacy.nnz_v_after == 17

    stats.reset()
    assert stats.collect_nnz
    assert stats.n_transpositions == 0
    assert stats.n_column_additions() == 0


def test_old_method_stats_pickle_states():
    old_base_state = (
        1.0,
        2.0,
        3,
        4,
        5,
        6,
        7,
        8,
        9,
        10,
        11,
        0,
        0,
    )

    base = oin.ManipulationStatsBase.__new__(
        oin.ManipulationStatsBase
    )
    base.__setstate__(old_base_state)
    assert base.elapsed_total == 1.0
    assert base.elapsed_row_index_build == 2.0
    assert base.elapsed_column_additions == 0.0
    assert base.n_column_additions() == 9
    assert base.nnz_v_after == 11

    vineyards = oin.VineyardsStats.__new__(oin.VineyardsStats)
    vineyards.__setstate__((old_base_state, 12.0, 13))
    assert vineyards.elapsed_column_additions == 0.0
    assert vineyards.elapsed_transpose == 12.0
    assert vineyards.n_transpositions == 13

    moves = oin.MoveSchedulesStats.__new__(oin.MoveSchedulesStats)
    moves.__setstate__(
        (old_base_state, 12.0, 13.0, 14.0, 15, 16, 17, 18)
    )
    assert moves.elapsed_column_additions == 0.0
    assert moves.elapsed_schedule_build == 12.0
    assert moves.final_footrule == 18

    warm = oin.WarmStartsStats.__new__(oin.WarmStartsStats)
    warm.__setstate__(
        (old_base_state, 12.0, 13.0, 14.0, 15.0, 16)
    )
    assert warm.elapsed_column_additions == 0.0
    assert warm.elapsed_permute == 12.0
    assert warm.n_cleared == 16

    sirup = oin.SiRUPStats.__new__(oin.SiRUPStats)
    sirup.__setstate__((old_base_state, 12.0, 13.0, 14))
    assert sirup.elapsed_column_additions == 0.0
    assert sirup.elapsed_update == 12.0
    assert sirup.n_removed == 14
    assert sirup.n_compaction_survivor_columns == 0
    assert sirup.n_compaction_column_moves == 0
    assert sirup.n_compaction_column_copies == 0

    previous_sirup = oin.SiRUPStats.__new__(oin.SiRUPStats)
    previous_sirup.__setstate__(
        (base.__getstate__(), 12.0, 13.0, 14)
    )
    assert previous_sirup.elapsed_update == 12.0
    assert previous_sirup.n_removed == 14
    assert previous_sirup.n_compaction_survivor_columns == 0
    assert previous_sirup.n_compaction_entries_r == 0

    sirup.n_compaction_survivor_columns = 15
    sirup.n_compaction_entries_r = 16
    sirup.n_compaction_entries_v = 17
    sirup.n_compaction_entries_d = 18
    sirup.n_compaction_column_moves = 19
    sirup.n_compaction_column_copies = 20
    sirup_back = pickle.loads(pickle.dumps(sirup))
    assert sirup_back.n_compaction_survivor_columns == 15
    assert sirup_back.n_compaction_entries_r == 16
    assert sirup_back.n_compaction_entries_v == 17
    assert sirup_back.n_compaction_entries_d == 18
    assert sirup_back.n_compaction_column_moves == 19
    assert sirup_back.n_compaction_column_copies == 20


def test_stats_can_skip_nnz_collection():
    dcmp = grid_decomposition(seed=73)
    stats = oin.DecompositionManipStats()
    stats.collect_nnz = False

    i = list(dcmp.dim_first)[1]
    stats.vineyards.nnz_r_before = 101
    stats.vineyards.nnz_r_after = 102
    stats.vineyards.nnz_v_before = 103
    stats.vineyards.nnz_v_after = 104
    dcmp.transpose(i, stats)

    assert stats.vineyards.n_transpositions == 1
    assert stats.vineyards.nnz_r_before == 101
    assert stats.vineyards.nnz_r_after == 102
    assert stats.vineyards.nnz_v_before == 103
    assert stats.vineyards.nnz_v_after == 104

    stats.reset()
    assert not stats.collect_nnz
    assert stats.vineyards.n_transpositions == 0

    restored = pickle.loads(pickle.dumps(stats))
    assert not restored.collect_nnz


def _coh_dgm_keys(dcmp, fil, max_dim=2):
    out = []
    for d in range(max_dim + 1):
        a = dcmp.diagram(fil, include_inf_points=True).in_dimension(d)
        a = a[np.isfinite(a).all(axis=1)] if len(a) else a
        out.append(np.round(np.sort(a, axis=0), 6) if len(a) else np.zeros((0, 2)))
    return out


def _keys_equal(a, b):
    return len(a) == len(b) and all(x.shape == y.shape and np.allclose(x, y) for x, y in zip(a, b))


@pytest.mark.parametrize("method", ["transpose_to", "apply_move_schedule"])
def test_cohomology_reorder_matches_full_recompute(method):
    # Cohomology (dualize=True) is supported. The matrix is the antitransposed
    # boundary in reversed filtration order, so a filtration reorder is handed to
    # the matrix-space methods as the reversal-conjugate permutation. The warm
    # cohomology diagram must match the from-scratch dualize reduction (and the
    # homology diagram).
    rng = np.random.default_rng(11)
    d0 = np.ascontiguousarray(rng.random((8, 8)))
    d1 = d0.copy()
    for _ in range(5):
        r, c = rng.integers(0, 8, 2)
        d1[r, c] = rng.random()
    f0 = oin.freudenthal_filtration(d0, max_dim=2)
    f1 = oin.freudenthal_filtration(np.ascontiguousarray(d1), max_dim=2)
    n = f0.size()
    o0 = {c.uid: c.sorted_id for c in f0.cells()}
    nto_fil = [o0[c.uid] for c in f1.cells()]
    nto_mat = [(n - 1) - nto_fil[(n - 1) - k] for k in range(n)]   # reversal-conjugate

    scratch = oin.Decomposition(f1, True)
    scratch.reduce(reduce_params())
    key = _coh_dgm_keys(scratch, f1)

    dcmp = oin.Decomposition(f0, True)
    dcmp.reduce(reduce_params())
    getattr(dcmp, method)(nto_mat)
    assert _keys_equal(_coh_dgm_keys(dcmp, f1), key)


@pytest.mark.parametrize("method", ["transpose_to", "apply_move_schedule", "update_with_permutation"])
def test_cohomology_restore_elz_after_reorder_is_exact(method):
    # After a cohomology reorder, restore_elz() (all dimensions) must reach the
    # unique ELZ factors of the target, including the vertex block, which is the
    # LAST block of the reversed matrix layout.
    def vr(x):
        return oin.vr_filtration(np.ascontiguousarray(x), max_dim=2, max_diameter=float("inf"))

    for seed in range(8):
        rng = np.random.default_rng(seed)
        x0 = rng.random((14, 2))
        x1 = x0 + 0.08 * rng.standard_normal(x0.shape)
        f0 = vr(x0)
        n = f0.size()
        # carry f0's cells to the moved points: same cells, new diameters
        f1 = pickle.loads(pickle.dumps(f0))
        cells = f0.cells()
        vals = [max((np.linalg.norm(x1[a] - x1[b]) for a in c.vertices for b in c.vertices), default=0.0)
                for c in cells]
        f1.set_values(vals)
        nto_fil = list(f1.inv_sorting_permutation())
        nto_mat = [(n - 1) - nto_fil[(n - 1) - k] for k in range(n)]

        exact = oin.Decomposition(f1, True)
        exact.reduce(reduce_params())

        dcmp = oin.Decomposition(f0, True)
        dcmp.reduce(reduce_params())
        params = oin.ReductionParams()
        params.warm_starts.ensure_v_triangular = True
        getattr(dcmp, method)(nto_mat, oin.DecompositionManipStats(), params)
        dcmp.restore_elz()
        assert dcmp.n_elz_violators(1) == 0
        assert dcmp.r_data == exact.r_data
        assert dcmp.v_data == exact.v_data


@pytest.mark.skipif(os.name == "nt", reason="SIGINT delivery via os.kill is POSIX-only")
@pytest.mark.parametrize("method", ["transpose_to", "apply_move_schedule"])
def test_interrupted_reorder_marks_decomposition_unusable(method):
    # A reorder stopped by Ctrl-C leaves a valid R = DV for an intermediate
    # order; the decomposition must refuse further manipulation instead of
    # silently composing a retried permutation with the partial one.
    import signal
    import threading

    dcmp = grid_decomposition(side=30, seed=21)
    new_to_old = within_dim_permutation(dcmp, seed=22)
    timer = threading.Timer(0.2, lambda: os.kill(os.getpid(), signal.SIGINT))
    timer.start()
    try:
        getattr(dcmp, method)(new_to_old)
    except KeyboardInterrupt:
        pass
    else:
        pytest.skip("the reorder finished before the interrupt arrived")
    finally:
        timer.cancel()
        timer.join()
    with pytest.raises(RuntimeError, match="reduced"):
        getattr(dcmp, method)(new_to_old)


def test_update_with_edits_dualize_raises():
    # Edits (insert/delete) under the reversed cohomology layout are not handled.
    f = oin.freudenthal_filtration(np.random.default_rng(9).random((6, 6)), max_dim=2)
    dcmp_coh = oin.Decomposition(f, True)
    dcmp_coh.reduce(reduce_params())
    n = len(dcmp_coh.d_data)
    with pytest.raises(Exception):
        dcmp_coh.update_with_edits(list(range(n)), [list(c) for c in dcmp_coh.d_data],
                                   list(dcmp_coh.dim_first), list(dcmp_coh.dim_last))


@pytest.mark.parametrize("n_threads", [1, 4])
def test_manip_on_fused_decomposition_raises_not_segfaults(n_threads):
    # The manipulation API needs the original boundary D, which the fused
    # oin.reduce path never retains. Feeding a fused decomposition to it used
    # to index an empty d_data and SIGSEGV; it must now raise a clear error.
    # Covers serial and parallel, and the lazy-materialized keep-working state.
    rng = np.random.default_rng(0)
    fil = oin.freudenthal_filtration(np.ascontiguousarray(rng.random((10, 10))), max_dim=2)
    p = oin.ReductionParams()
    p.compute_v = True
    p.n_threads = n_threads
    dcmp = oin.reduce(fil, p)
    i = list(dcmp.dim_first)[1]

    with pytest.raises(RuntimeError, match="boundary matrix D is required"):
        dcmp.transpose(i)

    # Forcing materialization of R/V does not bring D back; still must raise.
    _ = dcmp.r_data
    _ = dcmp.v_data
    with pytest.raises(RuntimeError, match="boundary matrix D is required"):
        dcmp.transpose(i)

    # Same guard on the other manip entry points (move and make_dynamic).
    with pytest.raises(RuntimeError, match="boundary matrix D is required"):
        dcmp.move(i, i + 1)
    with pytest.raises(RuntimeError, match="boundary matrix D is required"):
        dcmp.make_dynamic(n_threads)
