import os
import pickle
import random

import numpy as np
import pytest

import oineus as oin
from data_utils import get_pointcloud_data


def _build_filtration():
    random.seed(42)
    np.random.seed(42)
    points = get_pointcloud_data("two_circles", dim=2, n_units=2, n_points_per_unit=8)
    return oin.vr_filtration(points, max_dim=2, n_threads=1)


def _matrix_as_python_lists(matrix):
    return [list(col) for col in matrix]


def _reduce_and_capture(filtration, dualize, params, decomp_threads):
    dcmp = oin.Decomposition(filtration, dualize=dualize, n_threads=decomp_threads)
    dcmp.reduce(params)
    return dcmp, _matrix_as_python_lists(dcmp.r_data), _matrix_as_python_lists(dcmp.v_data)


@pytest.mark.parametrize("dualize", [False, True])
def test_restore_elz_serial_matches_serial_no_clearing(dualize):
    filtration = _build_filtration()

    params_parallel = oin.ReductionParams()
    params_parallel.n_threads = 4
    params_parallel.use_clearing = True
    params_parallel.compute_v = True
    params_parallel.advanced.dims_to_restore_elz = []

    dcmp_parallel, _, _ = _reduce_and_capture(filtration, dualize, params_parallel, decomp_threads=4)
    dcmp_parallel.restore_elz(v_only=False, n_threads=1)

    params_serial = oin.ReductionParams()
    params_serial.n_threads = 1
    params_serial.use_clearing = False
    params_serial.compute_v = True
    params_serial.advanced.dims_to_restore_elz = []

    _, r_serial, v_serial = _reduce_and_capture(filtration, dualize, params_serial, decomp_threads=1)

    assert _matrix_as_python_lists(dcmp_parallel.r_data) == r_serial
    assert _matrix_as_python_lists(dcmp_parallel.v_data) == v_serial


@pytest.mark.parametrize("dualize", [False, True])
def test_restore_elz_parallel_matches_serial_restore_and_serial_no_clearing(dualize):
    filtration = _build_filtration()

    params_parallel_restore = oin.ReductionParams()
    params_parallel_restore.n_threads = 4
    params_parallel_restore.use_clearing = True
    params_parallel_restore.compute_v = True
    params_parallel_restore.advanced.dims_to_restore_elz = [0, 1, 2]

    _, r_parallel_restore, v_parallel_restore = _reduce_and_capture(
            filtration, dualize, params_parallel_restore, decomp_threads=4)

    params_parallel_then_serial_restore = oin.ReductionParams()
    params_parallel_then_serial_restore.n_threads = 4
    params_parallel_then_serial_restore.use_clearing = True
    params_parallel_then_serial_restore.compute_v = True
    params_parallel_then_serial_restore.advanced.dims_to_restore_elz = []

    dcmp_serial_restore, _, _ = _reduce_and_capture(
            filtration, dualize, params_parallel_then_serial_restore, decomp_threads=4)
    dcmp_serial_restore.restore_elz(v_only=False, n_threads=1)
    r_parallel_then_serial = _matrix_as_python_lists(dcmp_serial_restore.r_data)
    v_parallel_then_serial = _matrix_as_python_lists(dcmp_serial_restore.v_data)

    params_serial = oin.ReductionParams()
    params_serial.n_threads = 1
    params_serial.use_clearing = False
    params_serial.compute_v = True
    params_serial.advanced.dims_to_restore_elz = []

    _, r_serial, v_serial = _reduce_and_capture(filtration, dualize, params_serial, decomp_threads=1)

    assert r_parallel_restore == r_parallel_then_serial == r_serial
    assert v_parallel_restore == v_parallel_then_serial == v_serial


def test_restore_elz_fused_keep_working():
    # oin.reduce (fused RV) keeps the working columns; restore_elz used to pass
    # its has_matrix_v gate and index the empty at-rest r_data/v_data (segfault).
    # It must materialize first, restore, and enable the row-form U solve.
    np.random.seed(1)
    fil = oin.freudenthal_filtration(np.random.rand(12, 12))
    dcmp = oin.reduce(fil, oin.ReductionParams(compute_v=True, n_threads=4), False)

    dcmp.restore_elz()

    assert dcmp.n_elz_violators(n_threads=1) == 0
    dcmp.compute_partial_u_rows(fil, rows=[0], bounds=[1e9], dim=0, cmp="above")

    # the solved U row satisfies U[0] * V == e_0 over Z/2
    u = dcmp.u_as_csr()
    v = dcmp.v_as_csc()
    row = np.asarray((u[[0], :] @ v).todense()).ravel() % 2
    expected = np.zeros(fil.size())
    expected[0] = 1
    assert np.array_equal(row, expected)


def test_restore_elz_default_dim_records_flags_under_dualize():
    # The all-dims default restore_elz() used to push the k_all_dims sentinel
    # through the dualize dim remap and record is_elz_in_dim_ key n_dims(),
    # which no checker reads -- so the row-form U solve rejected the V it had
    # just restored. The sentinel must set the flags every checker reads.
    np.random.seed(1)
    fil = oin.freudenthal_filtration(np.random.rand(12, 12))
    params = oin.ReductionParams(compute_v=True, n_threads=4)

    dcmp = oin.Decomposition(fil, dualize=True)
    dcmp.reduce(params)
    dcmp.restore_elz()

    assert all(dcmp.n_elz_violators_in_dim(d, n_threads=1) == 0 for d in range(3))

    # rejected with 'V is not known to be in ELZ form' before the fix
    dcmp.compute_partial_u_rows(fil, rows=[0], bounds=[1e9], dim=0, cmp="below")

    # a genuine dim-0 block row (last matrix index is a vertex under dualize):
    # the solved row must satisfy U[r] * V == e_r over Z/2
    r = fil.size() - 1
    dcmp.compute_partial_u_rows(fil, rows=[r], bounds=[1e9], dim=0, cmp="below")
    u = dcmp.u_as_csr()
    v = dcmp.v_as_csc()
    row = np.asarray((u[[r], :] @ v).todense()).ravel() % 2
    expected = np.zeros(fil.size())
    expected[r] = 1
    assert np.array_equal(row, expected)

    dcmp.compute_partial_u_rows(fil, rows=[200], bounds=[1e9], dim=1, cmp="below")


def test_restore_elz_explicit_dim_records_only_that_dim_under_dualize():
    np.random.seed(1)
    fil = oin.freudenthal_filtration(np.random.rand(12, 12))
    params = oin.ReductionParams(compute_v=True, n_threads=4)

    dcmp = oin.Decomposition(fil, dualize=True)
    dcmp.reduce(params)
    dcmp.restore_elz(1)

    dcmp.compute_partial_u_rows(fil, rows=[200], bounds=[1e9], dim=1, cmp="below")
    with pytest.raises(RuntimeError, match="ELZ"):
        dcmp.compute_partial_u_rows(fil, rows=[0], bounds=[1e9], dim=0, cmp="below")


def test_restore_elz_requires_compute_v():
    filtration = _build_filtration()
    dcmp = oin.Decomposition(filtration, dualize=False, n_threads=2)

    params = oin.ReductionParams()
    params.n_threads = 2
    params.compute_v = False
    params.advanced.dims_to_restore_elz = [0, 1, 2]

    with pytest.raises(RuntimeError, match="without V matrix"):
        dcmp.reduce(params)


def test_parallel_reduction_timing_fields():
    filtration = _build_filtration()

    params_no_restore = oin.ReductionParams()
    params_no_restore.n_threads = 4
    params_no_restore.use_clearing = True
    params_no_restore.compute_v = True
    params_no_restore.advanced.dims_to_restore_elz = []

    dcmp = oin.Decomposition(filtration, dualize=False, n_threads=4)
    dcmp.reduce(params_no_restore)

    assert dcmp.timings.total >= 0.0
    assert dcmp.timings.restore_elz == 0.0
    assert dcmp.timings.copy_back >= 0.0
    assert dcmp.timings.copy_pivots >= 0.0

    params_with_restore = oin.ReductionParams()
    params_with_restore.n_threads = 4
    params_with_restore.use_clearing = True
    params_with_restore.compute_v = True
    params_with_restore.advanced.dims_to_restore_elz = [0, 1, 2]

    dcmp2 = oin.Decomposition(filtration, dualize=False, n_threads=4)
    dcmp2.reduce(params_with_restore)

    assert dcmp2.timings.total >= 0.0
    assert dcmp2.timings.restore_elz >= 0.0
    assert dcmp2.timings.copy_back >= 0.0
    assert dcmp2.timings.copy_pivots >= 0.0

    params_r_only = oin.ReductionParams()
    params_r_only.n_threads = 4
    params_r_only.use_clearing = True
    params_r_only.compute_v = False
    params_r_only.advanced.dims_to_restore_elz = []

    dcmp3 = oin.Decomposition(filtration, dualize=False, n_threads=4)
    dcmp3.reduce(params_r_only)

    assert dcmp3.timings.total >= 0.0
    assert dcmp3.timings.restore_elz == 0.0
    assert dcmp3.timings.copy_back >= 0.0
    assert dcmp3.timings.copy_pivots >= 0.0


def test_serial_without_clearing_ignores_restore_elz():
    filtration = _build_filtration()
    dcmp = oin.Decomposition(filtration, dualize=False, n_threads=1)

    params = oin.ReductionParams()
    params.n_threads = 1
    params.use_clearing = False
    params.compute_v = False
    params.advanced.dims_to_restore_elz = [0, 1, 2]

    dcmp.reduce(params)
    assert dcmp.timings.restore_elz == 0.0


# restore_elz from non-ELZ starting points. The ELZ factors R, V of a filtration
# are unique -- those of the serial reduction without clearing -- and
# restore_elz must reach them from any decomposition R = D V with R reduced and
# V unit upper-triangular.

ALL_REPRS = [oin.ColumnRepr.Set, oin.ColumnRepr.Heap, oin.ColumnRepr.Full, oin.ColumnRepr.BitTree]


def full_vr(points):
    # infinite cutoff: moving the points changes the values, not the cells
    return oin.vr_filtration(np.ascontiguousarray(points), max_dim=2, max_diameter=float("inf"))


def exact_params(col_repr=oin.ColumnRepr.BitTree, compute_u=False):
    params = oin.ReductionParams()
    params.n_threads = 1
    params.use_clearing = False
    params.compute_v = True
    params.compute_u = compute_u
    params.advanced.col_repr = col_repr
    return params


def filtration_pair(family, seed):
    """Two filtrations on the same cells, and the new_to_old map between their orders."""
    rng = np.random.default_rng(seed)
    if family == "vr":
        x0 = rng.random((14, 2))
        x1 = x0 + 0.08 * rng.standard_normal(x0.shape)
        f0 = full_vr(x0)
        f1 = pickle.loads(pickle.dumps(f0))
        f1.set_values([max((np.linalg.norm(x1[a] - x1[b]) for a in c.vertices for b in c.vertices), default=0.0)
                       for c in f0.cells()])
        return f0, f1, list(f1.inv_sorting_permutation())
    d0 = rng.random((8, 8))
    d1 = d0.copy()
    for _ in range(6):
        r, c = rng.integers(0, 8, 2)
        d1[r, c] = rng.random()
    f0 = oin.freudenthal_filtration(d0, max_dim=2)
    f1 = oin.freudenthal_filtration(np.ascontiguousarray(d1), max_dim=2)
    old_index = {c.uid: c.sorted_id for c in f0.cells()}
    return f0, f1, [old_index[c.uid] for c in f1.cells()]


def matrix_space(new_to_old, dualize):
    """A new_to_old map of filtration indices as the decomposition's matrix indices."""
    n = len(new_to_old)
    if not dualize:
        return list(new_to_old)
    # cohomology stores filtration index f at matrix index n - 1 - f
    return [(n - 1) - new_to_old[(n - 1) - k] for k in range(n)]


def parallel_params(clearing, col_repr=oin.ColumnRepr.BitTree):
    params = oin.ReductionParams()
    params.n_threads = 8
    params.use_clearing = clearing
    params.compute_v = True
    params.advanced.col_repr = col_repr
    # small chunks interleave the threads more, which leaves more violations
    params.advanced.chunk_size = 16
    return params


def unrestored_start(start, family, seed, dualize, col_repr=oin.ColumnRepr.BitTree):
    """A decomposition R = D V that is in general not ELZ, and the filtration it decomposes.

    parallel-clearing / parallel: 8-thread reduction with V, with or without clearing;
    warm: serial exact reduction of one filtration, warm-started to the other.
    """
    f0, f1, new_to_old = filtration_pair(family, seed)
    dcmp = oin.Decomposition(f0, dualize)
    if start == "warm":
        dcmp.reduce(exact_params(col_repr))
        params = oin.ReductionParams()
        params.warm_starts.ensure_v_triangular = True
        dcmp.update_with_permutation(matrix_space(new_to_old, dualize), oin.DecompositionManipStats(), params)
        return dcmp, f1
    dcmp.reduce(parallel_params(start == "parallel-clearing", col_repr))
    return dcmp, f0


def to_masks(cols):
    return [sum(1 << i for i in col) for col in cols]


def from_masks(masks):
    cols = []
    for m in masks:
        col = []
        while m:
            lowest = m & -m
            col.append(lowest.bit_length() - 1)
            m ^= lowest
        cols.append(col)
    return cols


def inverse_rows(v_cols):
    """Rows of V^{-1} over Z/2, for a unit upper-triangular V given by sorted columns."""
    masks = to_masks(v_cols)
    rows = [[] for _ in v_cols]
    for j in range(len(v_cols)):
        # back substitution for V x = e_j; x is column j of V^{-1}
        rest = 1 << j
        while rest:
            k = rest.bit_length() - 1
            rows[k].append(j)
            rest ^= masks[k]
    return rows


def restored_blocks(dcmp, n, dualize):
    """Matrix index range [lo, hi] of every dimension with at least two cells that
    restore_elz() covers: all of them in cohomology, all but the vertices in homology."""
    blocks = []
    for d, (lo, hi) in enumerate(zip(dcmp.dim_first, dcmp.dim_last)):
        if dualize:
            lo, hi = n - 1 - hi, n - 1 - lo
        elif d == 0:
            continue
        if hi > lo:
            blocks.append((lo, hi))
    return blocks


def scrambled_factors(r_cols, v_cols, u_rows, blocks, seed, n_additions):
    """ELZ factors R, V, U with n_additions random column additions that ELZ forbids.

    Adding column i to column j > i of the same dimension, when R[i] == 0 or
    0 <= low(R[i]) < low(R[j]), keeps R = D V reduced with the same lows and V
    unit upper-triangular; U = V^{-1} follows by adding row j to row i.
    """
    rng = random.Random(seed)
    low = [col[-1] if col else -1 for col in r_cols]
    r, v, u = to_masks(r_cols), to_masks(v_cols), to_masks(u_rows)
    n_done = 0
    while n_done < n_additions:
        lo, hi = rng.choice(blocks)
        i, j = sorted(rng.sample(range(lo, hi + 1), 2))
        if low[i] >= 0:
            if not low[i] < low[j]:
                continue
            r[j] ^= r[i]
        v[j] ^= v[i]
        u[i] ^= u[j]
        n_done += 1
    return from_masks(r), from_masks(v), from_masks(u)


@pytest.mark.parametrize("start", ["parallel-clearing", "parallel", "warm"])
@pytest.mark.parametrize("family", ["vr", "grid"])
@pytest.mark.parametrize("dualize", [False, True])
def test_restore_elz_reaches_exact_factors(dualize, family, start):
    n_violators_before = 0
    for seed in range(4):
        dcmp, fil = unrestored_start(start, family, seed, dualize)
        n_violators_before += dcmp.n_elz_violators(1)
        dcmp.restore_elz()
        _, r_exact, v_exact = _reduce_and_capture(fil, dualize, exact_params(), decomp_threads=1)
        assert dcmp.n_elz_violators(1) == 0
        assert dcmp.r_data == r_exact
        assert dcmp.v_data == v_exact
    # an uncleared parallel reduction of these small inputs is often ELZ already
    if start != "parallel":
        assert n_violators_before > 0


@pytest.mark.parametrize("start", ["parallel-clearing", "warm"])
@pytest.mark.parametrize("dualize", [False, True])
def test_restore_elz_updates_held_u(dualize, start):
    # U = V^{-1} is held by rows (u_data_t). Undoing the addition of column i to
    # column j adds row j of U to row i, so after the restore U is the inverse of
    # the ELZ V: the U of the serial reduction without clearing.
    for seed in range(3):
        dcmp, fil = unrestored_start(start, "vr", seed, dualize)
        u_before = inverse_rows(dcmp.v_data)
        dcmp.u_data_t = u_before
        dcmp.restore_elz()
        exact, _, v_exact = _reduce_and_capture(fil, dualize, exact_params(compute_u=True), decomp_threads=1)
        assert dcmp.v_data == v_exact
        assert dcmp.u_data_t != u_before
        assert dcmp.u_data_t == exact.u_data_t
        assert dcmp.u_data_t == inverse_rows(dcmp.v_data)


@pytest.mark.parametrize("start", ["parallel-clearing", "warm"])
@pytest.mark.parametrize("dualize", [False, True])
def test_restore_elz_same_result_for_every_column_representation(dualize, start):
    # restore_elz adds columns in working columns of the col_repr that reduce()
    # recorded. From the same unrestored R, V every representation must reach the
    # exact factors.
    for seed in range(2):
        src, fil = unrestored_start(start, "grid", seed, dualize)
        r_start, v_start = src.r_data, src.v_data
        _, r_exact, v_exact = _reduce_and_capture(fil, dualize, exact_params(), decomp_threads=1)
        assert v_start != v_exact
        for col_repr in ALL_REPRS:
            dcmp = oin.Decomposition(fil, dualize)
            dcmp.reduce(exact_params(col_repr))
            dcmp.r_data = r_start
            dcmp.v_data = v_start
            dcmp.restore_elz()
            assert dcmp.r_data == r_exact
            assert dcmp.v_data == v_exact


@pytest.mark.parametrize("col_repr", ALL_REPRS)
@pytest.mark.parametrize("family", ["vr", "grid"])
@pytest.mark.parametrize("dualize", [False, True])
def test_restore_elz_undoes_scrambled_exact_factors(dualize, family, col_repr):
    # Deterministic starts with many violations of both kinds (zero columns and
    # columns with a smaller low), chained through earlier scrambled columns.
    # The full restore brings R, V and the held U back to the ELZ factors;
    # v_only brings back V and leaves R and U as they were.
    fil, _, _ = filtration_pair(family, 5)
    dcmp, r_exact, v_exact = _reduce_and_capture(fil, dualize, exact_params(col_repr, compute_u=True),
                                                 decomp_threads=1)
    u_exact = dcmp.u_data_t
    blocks = restored_blocks(dcmp, fil.size(), dualize)
    for seed in range(3):
        r_s, v_s, u_s = scrambled_factors(r_exact, v_exact, u_exact, blocks, seed, fil.size())
        assert r_s != r_exact and v_s != v_exact
        for v_only in (True, False):
            dcmp.r_data, dcmp.v_data, dcmp.u_data_t = r_s, v_s, u_s
            assert dcmp.n_elz_violators(1) > 0
            dcmp.restore_elz(v_only=v_only)
            assert dcmp.v_data == v_exact
            if v_only:
                assert dcmp.r_data == r_s
                assert dcmp.u_data_t == u_s
            else:
                assert dcmp.r_data == r_exact
                assert dcmp.u_data_t == u_exact


@pytest.mark.parametrize("dualize", [False, True])
def test_restore_elz_v_only_changes_only_v(dualize):
    # v_only: V reaches the ELZ V; R and the held U^T are left as they were. These
    # warm starts have R != exact R, so the full restore would change R.
    for seed in range(3):
        dcmp, fil = unrestored_start("warm", "vr", seed, dualize)
        r_before = dcmp.r_data
        u_before = inverse_rows(dcmp.v_data)
        dcmp.u_data_t = u_before
        dcmp.restore_elz(v_only=True)
        _, r_exact, v_exact = _reduce_and_capture(fil, dualize, exact_params(), decomp_threads=1)
        assert r_before != r_exact
        assert dcmp.v_data == v_exact
        assert dcmp.r_data == r_before
        assert dcmp.u_data_t == u_before


@pytest.mark.parametrize("dualize", [False, True])
def test_restore_elz_by_dimension(dualize):
    # restore_elz(d) changes only the matrix block of dimension d; restoring each
    # dimension in turn reaches the exact factors
    dcmp, fil = unrestored_start("warm", "vr", 1, dualize)
    assert dcmp.n_elz_violators(1) > 0
    n = fil.size()
    for d in (1, 2, 0):
        lo, hi = dcmp.dim_first[d], dcmp.dim_last[d]
        if dualize:
            lo, hi = n - 1 - hi, n - 1 - lo
        r_before, v_before = dcmp.r_data, dcmp.v_data
        dcmp.restore_elz(d)
        r_after, v_after = dcmp.r_data, dcmp.v_data
        assert dcmp.n_elz_violators_in_dim(d, 1) == 0
        assert all(r_after[k] == r_before[k] and v_after[k] == v_before[k]
                   for k in range(n) if not lo <= k <= hi)
    _, r_exact, v_exact = _reduce_and_capture(fil, dualize, exact_params(), decomp_threads=1)
    assert dcmp.r_data == r_exact
    assert dcmp.v_data == v_exact


@pytest.mark.parametrize("dualize", [False, True])
def test_serial_reduction_with_clearing_restores_requested_dims(dualize):
    # the serial reduction with clearing calls restore_elz on dims_to_restore_elz
    for family in ("vr", "grid"):
        fil, _, _ = filtration_pair(family, 3)
        _, r_exact, v_exact = _reduce_and_capture(fil, dualize, exact_params(), decomp_threads=1)
        params = oin.ReductionParams()
        params.n_threads = 1
        params.use_clearing = True
        params.compute_v = True
        _, _, v_unrestored = _reduce_and_capture(fil, dualize, params, decomp_threads=1)
        assert v_unrestored != v_exact
        params.advanced.dims_to_restore_elz = [0, 1, 2]
        _, r_restored, v_restored = _reduce_and_capture(fil, dualize, params, decomp_threads=1)
        assert r_restored == r_exact
        assert v_restored == v_exact


def pairing(r_cols):
    return {(col[-1], c) for c, col in enumerate(r_cols) if col}


@pytest.mark.parametrize("method", ["apply_move_schedule", "transpose_to"])
@pytest.mark.parametrize("family", ["vr", "grid"])
@pytest.mark.parametrize("dualize", [False, True])
def test_restore_elz_drops_the_stale_row_index(dualize, family, method):
    # make_dynamic builds the row indices of R and V that the reorders reuse.
    # restore_elz rewrites columns, so it must drop them: with a stale index,
    # apply_move_schedule broke R = D V and transpose_to crashed.
    n_violators_before = 0
    for seed in range(3):
        f0, f1, new_to_old = filtration_pair(family, seed)
        dcmp = oin.Decomposition(f0, dualize)
        dcmp.reduce(parallel_params(clearing=True))
        n_violators = dcmp.n_elz_violators(1)
        n_violators_before += n_violators
        dcmp.make_dynamic()
        assert dcmp.is_dynamic()
        dcmp.restore_elz()
        if n_violators > 0:
            assert not dcmp.is_dynamic()
        getattr(dcmp, method)(matrix_space(new_to_old, dualize))
        assert dcmp.is_reduced_consistent()
        _, r_exact, v_exact = _reduce_and_capture(f1, dualize, exact_params(), decomp_threads=1)
        assert pairing(dcmp.r_data) == pairing(r_exact)
        dcmp.restore_elz()
        assert dcmp.r_data == r_exact
        assert dcmp.v_data == v_exact
    assert n_violators_before > 0


@pytest.mark.parametrize("dualize", [False, True])
def test_restore_elz_keeps_the_row_index_when_nothing_changes(dualize):
    fil, _, _ = filtration_pair("grid", 0)
    dcmp = oin.Decomposition(fil, dualize)
    dcmp.reduce(exact_params())
    dcmp.make_dynamic()
    dcmp.restore_elz()
    assert dcmp.is_dynamic()


@pytest.mark.parametrize("family", ["vr", "grid"])
@pytest.mark.parametrize("dualize", [False, True])
def test_restore_elz_rejects_a_non_triangular_v(dualize, family):
    # A warm start with neither ensure_v_triangular nor clearing can leave V not
    # upper-triangular. restore_elz must raise before changing anything; the old
    # kernel looped forever on some of these and set the ELZ flags on others.
    n_rejected = 0
    for seed in range(4):
        f0, _, new_to_old = filtration_pair(family, seed)
        dcmp = oin.Decomposition(f0, dualize)
        dcmp.reduce(exact_params())
        params = oin.ReductionParams()
        params.warm_starts.ensure_v_triangular = False
        params.warm_starts.use_clearing = False
        dcmp.update_with_permutation(matrix_space(new_to_old, dualize), oin.DecompositionManipStats(), params)
        r_before, v_before = dcmp.r_data, dcmp.v_data
        if all(col and col[-1] == c for c, col in enumerate(v_before)):
            continue
        n_rejected += 1
        dcmp.make_dynamic()
        with pytest.raises(RuntimeError, match="unit upper-triangular"):
            dcmp.restore_elz()
        assert dcmp.r_data == r_before
        assert dcmp.v_data == v_before
        assert dcmp.is_dynamic()
    assert n_rejected > 0


def dense(cols, n):
    m = np.zeros((n, n), dtype=np.float32)
    for j, col in enumerate(cols):
        m[col, j] = 1
    return m


def staircase_decomposition(n, seed, col_repr):
    """A raw decomposition far from ELZ, holding U = V^{-1}.

    D[i] = rows 0..i is reduced, so its ELZ factors are R = D and V = U = I; the
    decomposition holds R = D V for a dense random unit upper-triangular V
    instead. Every off-diagonal entry of V is a violation, and the restore costs
    about n^3 / 12 flips.
    """
    rng = np.random.default_rng(seed)
    v = np.triu(rng.random((n, n)) < 0.5, 1) | np.eye(n, dtype=bool)
    # (D V)[i, j] is the sum of V[k, j] over k >= i
    r = np.cumsum(v[::-1, :], axis=0)[::-1, :] % 2 == 1
    dcmp = oin.Decomposition([list(range(i + 1)) for i in range(n)], n)
    dcmp.reduce(exact_params(col_repr, compute_u=True))
    dcmp.v_data = [np.flatnonzero(v[:, j]).tolist() for j in range(n)]
    dcmp.r_data = [np.flatnonzero(r[:, j]).tolist() for j in range(n)]
    dcmp.u_data_t = inverse_rows(dcmp.v_data)
    return dcmp


@pytest.mark.skipif(os.name == "nt", reason="SIGINT delivery via os.kill is POSIX-only")
@pytest.mark.parametrize("col_repr", [oin.ColumnRepr.BitTree, oin.ColumnRepr.Set])
def test_interrupted_restore_elz_leaves_valid_factors(col_repr):
    # The binding releases the GIL and installs the SIGINT guard, so Ctrl-C stops
    # a long restore promptly. The columns before the interrupted one are
    # restored and the rest untouched: R = D V and U V = I still hold, the row
    # index is dropped, and a second call completes the restore.
    import signal
    import threading
    import time

    n = 1600
    dcmp = staircase_decomposition(n, 0, col_repr)
    d = dense(dcmp.d_data, n)
    n_violators_before = dcmp.n_elz_violators_in_dim(0, 1)
    dcmp.make_dynamic()
    fired = []

    def interrupt():
        fired.append(time.perf_counter())
        os.kill(os.getpid(), signal.SIGINT)

    timer = threading.Timer(0.2, interrupt)
    timer.start()
    try:
        dcmp.restore_elz(0)
    except KeyboardInterrupt:
        latency = time.perf_counter() - fired[0]
    else:
        latency = None
    finally:
        timer.cancel()
        timer.join()
    if latency is None:
        assert not fired, "the interrupt arrived but restore_elz did not stop"
        pytest.skip("restore_elz finished before the interrupt")
    assert latency < 0.5
    v = dense(dcmp.v_data, n)
    # the products are exact small integers; some BLAS builds (macOS Accelerate)
    # raise spurious floating-point flags in matmul
    with np.errstate(all="ignore"):
        assert np.array_equal((d @ v) % 2, dense(dcmp.r_data, n))
        assert np.array_equal((dense(dcmp.u_data_t, n).T @ v) % 2, np.eye(n))
    assert not dcmp.is_dynamic()
    assert 0 < dcmp.n_elz_violators_in_dim(0, 1) < n_violators_before
    dcmp.restore_elz(0)
    assert dcmp.r_data == [list(range(i + 1)) for i in range(n)]
    assert dcmp.v_data == [[j] for j in range(n)]
    assert dcmp.u_data_t == [[j] for j in range(n)]


def test_restore_elz_restores_every_column_of_a_raw_matrix():
    # A raw matrix is a single block: the default range (all dimensions) read
    # past the end of the block list instead of starting at column 0. Release
    # builds happened to read 0 there, so only a sanitizer build sees the bug.
    n = 40
    for col_repr in ALL_REPRS:
        dcmp = staircase_decomposition(n, 3, col_repr)
        assert dcmp.n_elz_violators_in_dim(0, 1) > 0
        dcmp.restore_elz()
        assert dcmp.r_data == [list(range(i + 1)) for i in range(n)]
        assert dcmp.v_data == [[j] for j in range(n)]
        assert dcmp.u_data_t == [[j] for j in range(n)]


def raw_columns(n_rows, n_cols, seed):
    rng = np.random.default_rng(seed)
    return [sorted(rng.choice(n_rows, size=rng.integers(0, min(n_rows, 4) + 1), replace=False).tolist())
            for _ in range(n_cols)]


def raw_reduction(cols, n_rows, n_threads, compute_v, col_repr=oin.ColumnRepr.BitTree, restore=False):
    """Default params otherwise; small chunks so that several workers run."""
    dcmp = oin.Decomposition(cols, n_rows)
    params = oin.ReductionParams()
    params.n_threads = n_threads
    params.compute_v = compute_v
    params.advanced.col_repr = col_repr
    params.advanced.chunk_size = 16
    if restore:
        params.advanced.dims_to_restore_elz = [0]
    dcmp.reduce(params)
    return dcmp


@pytest.mark.parametrize("compute_v", [False, True])
@pytest.mark.parametrize("n_threads", [1, 4])
@pytest.mark.parametrize("col_repr", ALL_REPRS)
@pytest.mark.parametrize("shape", [(3, 200), (200, 60)])
def test_reduction_of_a_non_square_raw_matrix(shape, col_repr, n_threads, compute_v):
    # More columns than rows: V indices exceed the row count, which sized the
    # working V column, and clearing (on by default) and the parallel copy of
    # the pivots read past the pivots. More rows than columns: the parallel
    # copy truncated the pivots, and the restore inside the parallel reduction
    # sized its R working column by the columns. The factors must be the
    # serial exact ones (with V) or have their pairing (without).
    n_rows, n_cols = shape
    cols = raw_columns(n_rows, n_cols, 4)
    restore = compute_v and n_threads > 1
    dcmp = raw_reduction(cols, n_rows, n_threads, compute_v, col_repr, restore)
    exact = oin.Decomposition(cols, n_rows)
    exact.reduce(exact_params(col_repr))
    if compute_v:
        assert dcmp.r_data == exact.r_data
        assert dcmp.v_data == exact.v_data
    else:
        assert pairing(dcmp.r_data) == pairing(exact.r_data)


@pytest.mark.parametrize("n_threads", [1, 4])
@pytest.mark.parametrize("shape", [(3, 200), (200, 60)])
def test_u_of_a_non_square_raw_matrix(shape, n_threads):
    # the column-form U solve holds rows of D, which can exceed the columns,
    # and reads the pivots, which the parallel reduction copied by column.
    # It presumes that V has no entry off the diagonal in the row of a zero
    # column of R, as the left-to-right reduction and the ELZ restoration
    # give; a parallel reduction without restoration may not, depending on
    # the interleaving.
    n_rows, n_cols = shape
    cols = raw_columns(n_rows, n_cols, 5)
    dcmp = raw_reduction(cols, n_rows, n_threads, compute_v=True, restore=n_threads > 1)
    dcmp.compute_u_from_v()
    assert dcmp.u_data_t == inverse_rows(dcmp.v_data)


@pytest.mark.parametrize("n_threads", [1, 4])
def test_u_solve_reports_an_error_in_a_worker(n_threads):
    # an exception escaping a worker thread terminated the interpreter; it
    # must reach the caller and leave U as it was (compute_u_from_v_1 solves
    # from V alone and has no such error to provoke)
    fil = oin.freudenthal_filtration(np.random.default_rng(3).random((12, 12)), max_dim=2)
    dcmp = oin.Decomposition(fil, False)
    dcmp.reduce(exact_params())
    dcmp.compute_u_from_v()
    u_before = dcmp.u_data_t
    r = dcmp.r_data
    # a positive edge: its D reduces to zero by earlier columns, so a nonzero
    # R there leaves the solve without a diagonal entry
    c = next(i for i in range(dcmp.dim_first[1], dcmp.dim_last[1] + 1) if not r[i])
    r[c] = [0]
    dcmp.r_data = r
    with pytest.raises(RuntimeError, match="diagonal problem"):
        dcmp.compute_u_from_v(n_threads=n_threads)
    assert dcmp.u_data_t == u_before


@pytest.mark.parametrize("n_threads", [1, 4])
def test_reduction_of_a_raw_matrix_does_not_clear(n_threads):
    # Clearing presumes a filtration boundary matrix; on this raw matrix it
    # cleared column 1 and broke R = D V
    dcmp = oin.Decomposition([[1], [0, 1]], 2)
    params = oin.ReductionParams()
    params.n_threads = n_threads
    params.compute_v = True
    dcmp.reduce(params)
    assert dcmp.is_reduced_consistent()
    assert dcmp.r_data == [[1], [0]]
    assert dcmp.v_data == [[0], [0, 1]]


def test_warm_start_of_a_raw_matrix_does_not_clear():
    # the warm starts clear by default; on this raw matrix they cleared
    # column 1 and broke R = D V
    dcmp = oin.Decomposition([[1], [0, 1]], 2)
    dcmp.reduce(exact_params())
    dcmp.update_with_permutation([0, 1], oin.DecompositionManipStats(), oin.ReductionParams())
    assert dcmp.is_reduced_consistent()
    assert dcmp.r_data == [[1], [0]]
    assert dcmp.v_data == [[0], [0, 1]]


MANIPULATIONS = {
    "make_dynamic": lambda d, n: d.make_dynamic(),
    "transpose": lambda d, n: d.transpose(0),
    "transpose_to": lambda d, n: d.transpose_to(list(range(n))),
    "move": lambda d, n: d.move(0, 1),
    "apply_move_schedule": lambda d, n: d.apply_move_schedule(list(range(n))),
    "update_with_permutation": lambda d, n: d.update_with_permutation(list(range(n))),
    "update_with_edits": lambda d, n: d.update_with_edits(list(range(n)), d.d_data, [0], [n - 1]),
    "remove_simplices": lambda d, n: d.remove_simplices([n - 1]),
}


@pytest.mark.parametrize("method", sorted(MANIPULATIONS))
@pytest.mark.parametrize("shape", [(3, 200), (200, 60)])
def test_manipulations_reject_a_non_square_matrix(shape, method):
    # Manipulations reorder cells and SiRUP removes them; cells index both
    # the rows and the columns, so on these matrices the rows overran R, V,
    # D or SiRUP's removal marks (a crash, an endless loop, or R != D V)
    n_rows, n_cols = shape
    dcmp = raw_reduction(raw_columns(n_rows, n_cols, 6), n_rows, 1, compute_v=True)
    r_before, v_before = dcmp.r_data, dcmp.v_data
    with pytest.raises(RuntimeError, match="square boundary matrix"):
        MANIPULATIONS[method](dcmp, n_cols)
    assert dcmp.r_data == r_before
    assert dcmp.v_data == v_before
    assert not dcmp.is_dynamic()


def test_parallel_reduction_of_a_boundary_matrix_in_one_block():
    # a filtration boundary matrix given as a raw matrix is one block; the
    # parallel reduction cleared within it and filled V from pivot columns
    # that were not reduced yet ("V column is not 1-diag" in nearly every run)
    fil = oin.freudenthal_filtration(np.random.default_rng(8).random((24, 24)), max_dim=2)
    n = fil.size()
    serial = oin.Decomposition(fil.boundary_matrix(), n)
    serial.reduce(exact_params())
    dcmp = oin.Decomposition(fil.boundary_matrix(), n)
    params = oin.ReductionParams()
    params.n_threads = 8
    params.compute_v = True
    dcmp.reduce(params)
    assert dcmp.is_reduced_consistent()
    assert pairing(dcmp.r_data) == pairing(serial.r_data)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_parallel_kernel_image_cokernel_matches_serial(seed):
    # kernel/image/cokernel reduce the boundary matrices of K and L as raw
    # matrices (one block); with the cokernel the reduction of L computes V,
    # and the parallel reduction cleared within the block ("V column is not
    # 1-diag"). L is K minus the stars of a random tenth of the edges, so
    # that all three diagrams have points.
    K = oin.freudenthal_filtration(np.random.default_rng(seed).random((12, 12)), max_dim=2)
    edges = [i for i in range(K.size()) if K.cell(i).dim == 1]
    pick = np.random.default_rng(seed + 100).random(len(edges)) < 0.1
    L = K.without_cells(K.star_closure([e for e, p in zip(edges, pick) if p]))
    dgms = []
    for n_threads in (1, 4):
        params = oin.KICRParams(kernel=True, image=True, cokernel=True)
        params.n_threads = n_threads
        kicr = oin.compute_kernel_image_cokernel_reduction(K, L, params)
        dgms.append({f: [sorted(map(tuple, np.asarray(getattr(kicr, f + "_diagrams")().in_dimension(q)).tolist()))
                         for q in range(3)] for f in ("kernel", "image", "cokernel")})
    assert all(any(dgms[0][f]) for f in dgms[0])
    assert dgms[0] == dgms[1]


@pytest.mark.parametrize("dualize", [False, True])
def test_parallel_restore_skips_dimensions_above_the_top(dualize):
    # dims_to_restore_elz may list dimensions the filtration lacks, as in the
    # serial reduction; the parallel one indexed past the dimension blocks
    points = np.random.default_rng(7).random((40, 2))
    fil = oin.vr_filtration(points, max_dim=1, max_diameter=float("inf"))
    params = parallel_params(clearing=True)
    params.advanced.dims_to_restore_elz = [0, 1, 2]
    dcmp, r_exact, v_exact = _reduce_and_capture(fil, dualize, exact_params(), decomp_threads=1)
    par = oin.Decomposition(fil, dualize)
    par.reduce(params)
    assert par.r_data == r_exact
    assert par.v_data == v_exact


def test_restore_elz_rejects_a_held_u_of_the_wrong_size():
    fil, _, _ = filtration_pair("grid", 0)
    dcmp = oin.Decomposition(fil, False)
    dcmp.reduce(parallel_params(clearing=True))
    dcmp.u_data_t = [[0]]
    v_before = dcmp.v_data
    with pytest.raises(RuntimeError, match="U\\^T has 1 rows"):
        dcmp.restore_elz()
    assert dcmp.v_data == v_before


@pytest.mark.parametrize("name", ["r_data", "v_data"])
def test_restore_elz_rejects_factors_of_the_wrong_size(name):
    fil, _, _ = filtration_pair("grid", 0)
    dcmp = oin.Decomposition(fil, False)
    dcmp.reduce(parallel_params(clearing=True))
    setattr(dcmp, name, getattr(dcmp, name)[:-1])
    with pytest.raises(RuntimeError, match="R has"):
        dcmp.restore_elz()
