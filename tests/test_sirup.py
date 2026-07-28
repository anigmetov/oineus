"""Tests for SiRUP simplex removal (Decomposition.remove_simplices,
Filtration.star_closure / is_up_closed / without_cells, and the high-level
oin.remove_simplices convenience).

Correctness is checked against a from-scratch reduction of the survivor
filtration: the updated diagram must match in every dimension, and for the
clearing-off case the updated R = D V must hold exactly (is_reduced_consistent).
"""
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


def reduce_params(clearing, col_repr=oin.ColumnRepr.BitTree):
    p = oin.ReductionParams()
    p.compute_v = True
    p.n_threads = 1
    p.use_clearing = clearing
    p.advanced.col_repr = col_repr
    return p


def diagram_dict(dgm, max_dim=4):
    """Per-dimension multiset of (birth, death) points, as sorted rounded tuples."""
    out = {}
    for d in range(max_dim):
        try:
            arr = dgm.in_dimension(d)
        except IndexError:
            arr = np.empty((0, 2))
        pts = sorted((round(float(b), 7), round(float(de), 7)) for b, de in arr)
        out[d] = pts
    return out


def reduced(fil, clearing, col_repr=oin.ColumnRepr.BitTree):
    dcmp = oin.Decomposition(fil, False)
    dcmp.reduce(reduce_params(clearing, col_repr))
    return dcmp


def freudenthal_fil(side=6, seed=0):
    rng = np.random.default_rng(seed)
    return oin.freudenthal_filtration(rng.random((side, side)), max_dim=2)


def vr_fil(n_pts=15, seed=0):
    rng = np.random.default_rng(seed)
    pts = rng.random((n_pts, 2))
    return oin.vr_filtration(pts, max_dim=2, max_diameter=2.0)


def cube_fil(side=6, seed=0):
    rng = np.random.default_rng(seed)
    return oin.cube_filtration(rng.random((side, side)), max_dim=2)


def make_fil(kind, seed):
    if kind == "freudenthal":
        return freudenthal_fil(seed=seed)
    if kind == "vr":
        return vr_fil(seed=seed)
    if kind == "cube":
        return cube_fil(seed=seed)
    raise ValueError(kind)


def project_live_matrix(matrix, deleted):
    old_to_new = [-1] * len(matrix)
    live = []
    for old_index in range(len(matrix)):
        if not deleted[old_index]:
            old_to_new[old_index] = len(live)
            live.append(old_index)
    return [
        [old_to_new[row] for row in matrix[old_index]]
        for old_index in live
    ]


def check_removal(
    fil, seeds, clearing, col_repr=oin.ColumnRepr.BitTree
):
    """SiRUP via oin.remove_simplices vs a from-scratch reduction of survivors."""
    L = list(fil.star_closure(seeds))
    assert fil.is_up_closed(L)

    dcmp = reduced(fil, clearing, col_repr)
    stats = oin.DecompositionManipStats()
    new_fil = oin.remove_simplices(fil, dcmp, seeds, stats=stats)

    assert len(new_fil) == len(fil) - len(L)
    got = diagram_dict(dcmp.diagram(new_fil, include_inf_points=True))

    ref_dcmp = reduced(new_fil, clearing)
    want = diagram_dict(ref_dcmp.diagram(new_fil, include_inf_points=True))
    assert got == want

    assert stats.n_column_additions_r >= 0 and stats.n_column_additions_v >= 0
    assert stats.n_queries > 0
    assert stats.n_columns_scanned > 0
    if not clearing:
        assert dcmp.is_reduced_consistent()
    return L


@pytest.mark.parametrize("col_repr", ALL_REPRS)
def test_requested_column_representation(col_repr):
    fil = freudenthal_fil(side=5, seed=91)
    check_removal(fil, [0, len(fil) // 2], False, col_repr)


@pytest.mark.parametrize("strategy", ALL_TRANSPOSE_STRATEGIES)
def test_sirup_manipulation_params_and_transpose_strategies(strategy):
    fil = freudenthal_fil(side=4, seed=92)
    seeds = [0, len(fil) // 2]
    dcmp = reduced(fil, False)
    params = oin.ReductionParams()
    params.sirup.col_repr = oin.ColumnRepr.Heap
    params.sirup.transpose_strategy = strategy
    stats = oin.DecompositionManipStats()

    new_fil = oin.remove_simplices(
        fil,
        dcmp,
        seeds,
        stats=stats,
        n_threads=4,
        params=params,
    )
    reference = reduced(new_fil, False)

    assert diagram_dict(dcmp.diagram(new_fil, include_inf_points=True)) == diagram_dict(
        reference.diagram(new_fil, include_inf_points=True)
    )
    s = stats.sirup
    assert s.column_repr == oin.ColumnRepr.Heap
    assert s.transpose_strategy == strategy
    assert s.n_removed > 0
    assert s.elapsed_total >= s.elapsed_accounted() - 1e-9
    assert s.elapsed_unaccounted() >= -1e-9


def test_empty_removal_preserves_dynamic_cache():
    fil = freudenthal_fil(side=4, seed=93)
    dcmp = reduced(fil, False)
    dcmp.make_dynamic(4, oin.MatrixTransposeStrategy.Serial)
    r_before = [list(col) for col in dcmp.r_data]
    v_before = [list(col) for col in dcmp.v_data]
    stats = oin.DecompositionManipStats()
    params = oin.ReductionParams()
    params.sirup.transpose_strategy = oin.MatrixTransposeStrategy.Bucket

    dcmp.remove_simplices([], stats, 4, params)

    assert dcmp.is_dynamic()
    assert [list(col) for col in dcmp.r_data] == r_before
    assert [list(col) for col in dcmp.v_data] == v_before
    assert stats.sirup.n_removed == 0
    assert stats.sirup.n_row_index_builds == 0
    assert stats.sirup.n_columns_scanned == 0
    assert stats.sirup.elapsed_total >= 0.0


@pytest.mark.parametrize("clearing", [False, True])
def test_in_place_compaction_matches_rebuild(clearing):
    fil = freudenthal_fil(side=6, seed=94)
    seeds = [0, len(fil) // 3, len(fil) // 2]
    cells = list(fil.star_closure(seeds))
    new_fil = fil.without_cells(cells)
    base = reduced(fil, clearing)
    rebuild = base.clone()
    in_place = base.clone()

    rebuild_params = oin.ReductionParams()
    rebuild_params.sirup.in_place_compaction = False
    rebuild_stats = oin.DecompositionManipStats()
    rebuild.remove_simplices(
        cells, rebuild_stats, 1, rebuild_params
    )

    in_place_params = oin.ReductionParams()
    in_place_params.sirup.in_place_compaction = True
    in_place_stats = oin.DecompositionManipStats()
    in_place.remove_simplices(
        cells, in_place_stats, 1, in_place_params
    )

    assert in_place == rebuild
    assert rebuild_stats.sirup.n_removed == len(cells)
    assert in_place_stats.sirup.n_removed == len(cells)
    n_survivors = len(fil) - len(cells)
    assert (
        rebuild_stats.sirup.n_compaction_survivor_columns
        == n_survivors
    )
    assert (
        in_place_stats.sirup.n_compaction_survivor_columns
        == n_survivors
    )
    assert (
        in_place_stats.sirup.n_compaction_entries_r
        == rebuild_stats.sirup.n_compaction_entries_r
    )
    assert (
        in_place_stats.sirup.n_compaction_entries_v
        == rebuild_stats.sirup.n_compaction_entries_v
    )
    assert (
        in_place_stats.sirup.n_compaction_entries_d
        == rebuild_stats.sirup.n_compaction_entries_d
    )
    assert rebuild_stats.sirup.n_compaction_column_moves == 0
    assert (
        rebuild_stats.sirup.n_compaction_column_copies
        == 3 * n_survivors
    )
    assert (
        in_place_stats.sirup.n_compaction_column_moves
        == 3 * n_survivors
    )
    assert in_place_stats.sirup.n_compaction_column_copies == 0
    assert diagram_dict(
        in_place.diagram(new_fil, include_inf_points=True)
    ) == diagram_dict(rebuild.diagram(new_fil, include_inf_points=True))
    if not clearing:
        assert in_place.is_reduced_consistent()


@pytest.mark.parametrize("clearing", [False, True])
def test_tombstones_match_dense_compaction_and_copy_safely(clearing):
    fil = freudenthal_fil(side=6, seed=95)
    cells = list(
        fil.star_closure([0, len(fil) // 3, len(fil) // 2])
    )
    deleted = [False] * len(fil)
    for index in cells:
        deleted[index] = True

    base = reduced(fil, clearing)
    dense = base.clone()
    tombstones = base.clone()

    dense_params = oin.ReductionParams()
    dense_params.sirup.in_place_compaction = True
    dense_stats = oin.DecompositionManipStats()
    dense.remove_simplices(cells, dense_stats, 1, dense_params)

    tombstone_params = oin.ReductionParams()
    tombstone_params.sirup.keep_tombstones = True
    tombstone_stats = oin.DecompositionManipStats()
    tombstones.remove_simplices(
        cells, tombstone_stats, 1, tombstone_params
    )

    assert tombstones.has_tombstones()
    assert tombstones.n_deleted() == len(cells)
    assert len(tombstones.r_data) == len(fil)
    assert not tombstones.is_reduced
    assert tombstones.is_reduced_consistent()
    assert [
        tombstones.is_deleted(index) for index in range(len(fil))
    ] == deleted

    assert project_live_matrix(tombstones.d_data, deleted) == dense.d_data
    assert project_live_matrix(tombstones.r_data, deleted) == dense.r_data
    assert project_live_matrix(tombstones.v_data, deleted) == dense.v_data

    stats = tombstone_stats.sirup
    assert stats.n_removed == len(cells)
    assert stats.n_compaction_survivor_columns == 0
    assert stats.n_compaction_entries_r == 0
    assert stats.n_compaction_entries_v == 0
    assert stats.n_compaction_entries_d == 0
    assert stats.n_compaction_column_moves == 0
    assert stats.n_compaction_column_copies == 0

    cloned = tombstones.clone()
    assert cloned == tombstones
    assert cloned.has_tombstones()
    assert cloned.n_deleted() == len(cells)
    source_r = tombstones.r_data
    cloned_r = cloned.r_data
    cloned_r[0] = [] if cloned_r[0] else [0]
    cloned.r_data = cloned_r
    assert tombstones.r_data == source_r
    assert cloned.r_data != source_r

    restored = pickle.loads(pickle.dumps(tombstones))
    assert restored == tombstones
    assert restored.has_tombstones()
    assert restored.n_deleted() == len(cells)

    with pytest.raises(RuntimeError, match="tombstoned"):
        tombstones.remove_simplices([], None, 1, tombstone_params)
    with pytest.raises(RuntimeError, match="tombstoned"):
        tombstones.reduce(oin.ReductionParams())
    with pytest.raises(RuntimeError, match="tombstoned"):
        tombstones.restore_elz()


@pytest.mark.parametrize("kind", ["freudenthal", "vr", "cube"])
@pytest.mark.parametrize("clearing", [False, True])
def test_random_star_removals(kind, clearing):
    for seed in range(6):
        fil = make_fil(kind, seed)
        n = len(fil)
        rng = np.random.default_rng(1000 + seed)
        seeds = sorted(set(int(x) for x in rng.integers(0, n, size=3)))
        check_removal(fil, seeds, clearing)


@pytest.mark.parametrize("clearing", [False, True])
def test_remove_single_cells(clearing):
    fil = freudenthal_fil(side=5, seed=3)
    n = len(fil)
    for c in range(0, n, max(1, n // 12)):
        check_removal(fil, [c], clearing)


def test_explicit_L_and_close_star_false():
    """The explicit-set path (close_star=False) on an already-closed L matches."""
    fil = freudenthal_fil(seed=2)
    L = list(fil.star_closure([len(fil) // 2]))

    dcmp = reduced(fil, False)
    new_fil = oin.remove_simplices(fil, dcmp, L, close_star=False)
    got = diagram_dict(dcmp.diagram(new_fil, include_inf_points=True))

    ref = reduced(new_fil, False)
    want = diagram_dict(ref.diagram(new_fil, include_inf_points=True))
    assert got == want
    assert dcmp.is_reduced_consistent()


def test_low_level_remove_simplices_matches_convenience():
    fil = freudenthal_fil(seed=4)
    L = list(fil.star_closure([7, 30]))

    dcmp = reduced(fil, False)
    dcmp.remove_simplices(L)            # low-level, mutates dcmp in place
    new_fil = fil.without_cells(L)

    ref = reduced(new_fil, False)
    assert diagram_dict(dcmp.diagram(new_fil)) == diagram_dict(ref.diagram(new_fil))


def test_repeated_successive_removals():
    fil = freudenthal_fil(seed=5)
    dcmp = reduced(fil, False)
    rng = np.random.default_rng(11)
    for _ in range(4):
        if len(fil) <= 3:
            break
        seed_cell = int(rng.integers(0, len(fil)))
        fil = oin.remove_simplices(fil, dcmp, [seed_cell])
        ref = reduced(fil, False)
        assert diagram_dict(dcmp.diagram(fil)) == diagram_dict(ref.diagram(fil))
        assert dcmp.is_reduced_consistent()


def test_star_closure_of_vertex_is_all_cofaces():
    # tetra boundary: star of vertex 0 = every simplex containing vertex 0
    simplices = [
        oin.Simplex([0], 0.0), oin.Simplex([1], 0.1), oin.Simplex([2], 0.2), oin.Simplex([3], 0.3),
        oin.Simplex([0, 1], 0.4), oin.Simplex([0, 2], 0.5), oin.Simplex([0, 3], 0.6),
        oin.Simplex([1, 2], 0.7), oin.Simplex([1, 3], 0.8), oin.Simplex([2, 3], 0.9),
        oin.Simplex([0, 1, 2], 1.0), oin.Simplex([0, 1, 3], 1.1),
        oin.Simplex([0, 2, 3], 1.2), oin.Simplex([1, 2, 3], 1.3),
        oin.Simplex([0, 1, 2, 3], 1.4),
    ]
    fil = oin.Filtration(simplices, negate=False, n_threads=1)
    v0_sid = fil.sorted_id_by_id(0)
    star = set(fil.star_closure([v0_sid]))
    expected = {fil.sorted_id_by_id(i) for i, s in enumerate(simplices)
                if 0 in list(s.vertices)}
    assert star == expected
    assert fil.is_up_closed(list(star))


def test_is_up_closed_rejects_open_set():
    fil = freudenthal_fil(seed=1)
    # an edge that has at least one triangle coface is not up-closed by itself
    edge = next(c for c in range(len(fil)) if fil[c].dim == 1
                and len(fil.star_closure([c])) > 1)
    assert not fil.is_up_closed([edge])


def test_remove_simplices_rejects_non_closed_set():
    fil = freudenthal_fil(seed=1)
    edge = next(c for c in range(len(fil)) if fil[c].dim == 1
                and len(fil.star_closure([c])) > 1)
    dcmp = reduced(fil, False)
    with pytest.raises(Exception):
        dcmp.remove_simplices([edge])


def test_negate_filtration_essential_points():
    # negate=True exercises infinity()/neg_infinity() signs in the survivor
    # filtration; without_cells must inherit negate_ so essential points match.
    rng = np.random.default_rng(2)
    fil = oin.freudenthal_filtration(rng.random((6, 6)), negate=True, max_dim=2)
    n = len(fil)
    seeds = sorted(set(int(x) for x in np.random.default_rng(9).integers(0, n, size=3)))
    dcmp = reduced(fil, False)
    new_fil = oin.remove_simplices(fil, dcmp, seeds)
    got = diagram_dict(dcmp.diagram(new_fil, include_inf_points=True))
    ref = reduced(new_fil, False)
    want = diagram_dict(ref.diagram(new_fil, include_inf_points=True))
    assert got == want


def test_remove_simplices_rejects_cohomology():
    fil = freudenthal_fil(seed=1)
    dcmp = oin.Decomposition(fil, True)        # dualize = cohomology
    dcmp.reduce(reduce_params(False))
    with pytest.raises(Exception):
        dcmp.remove_simplices([0])
