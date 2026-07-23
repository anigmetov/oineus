"""Tests for decomposition-manipulation methods (vineyards, moves, move
schedules, Luo-Nelson warm-start updates) and the DecompositionManipStats
struct. Correctness is checked at the index-pairing level against a from-scratch
reduction of the (permuted/edited) boundary matrix."""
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
    dcmp = grid_decomposition(side=4, seed=13, col_repr=col_repr)
    new_to_old = within_dim_permutation(dcmp, seed=14)
    dcmp.apply_move_schedule(new_to_old)
    assert dcmp.is_reduced_consistent()
    assert pairing(dcmp.r_data) == from_scratch_pairing(dcmp.d_data)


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
    dcmp = grid_decomposition(seed=7)
    new_to_old = within_dim_permutation(dcmp, seed=8)
    stats = oin.DecompositionManipStats()
    dcmp.transpose_to(new_to_old, stats)
    assert stats.n_transpositions > 0
    assert stats.n_column_additions() == stats.n_column_additions_r + stats.n_column_additions_v
    assert stats.elapsed_transpose >= 0.0

    blob = pickle.dumps(stats)
    s2 = pickle.loads(blob)
    assert s2.n_transpositions == stats.n_transpositions
    assert s2.n_column_additions_r == stats.n_column_additions_r
    assert s2.n_column_additions_v == stats.n_column_additions_v

    stats.reset()
    assert stats.n_transpositions == 0
    assert stats.n_column_additions() == 0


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
