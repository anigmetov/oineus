"""Exact mod-2 factor and work tests for the opt-in direct kernel.

The independent set-column reference uses the printed strict donor and the
authors' *global* duplicate-pivot search for left moves. It has no row indices,
dimension windows, detached-column swaps, or reused pivot map.
"""
from itertools import combinations
import pickle
import random

import oineus as oin
import pytest


PAPER = oin.MoveKernel.PaperCorrected
LEGACY = oin.MoveKernel.Legacy


def params(kernel=PAPER, clear=False):
    return oin.ReductionParams(compute_v=True, use_clearing=clear, n_threads=1,
                               move_schedules=oin.MoveSchedulesParams(kernel=kernel))


def raw(columns):
    dc = oin.Decomposition(columns, len(columns), False, True)
    dc.reduce(params())
    return dc


def cols(matrix):
    return [set(c) for c in matrix]


def low(c):
    return max(c, default=-1)


def permuted(matrix, order):
    return [{order.index(row) for row in matrix[c]} for c in order]


def order_for(n, i, j):
    order = list(range(n))
    order.insert(j, order.pop(i))
    return order


def reference_move(r0, v0, i, j):
    r, v = cols(r0), cols(v0)
    order = order_for(len(r), i, j)
    count = 0

    def right_pass(indices):
        nonlocal count
        donor = r[indices[0]].copy(), v[indices[0]].copy()
        for k in indices[1:]:
            prev = r[k].copy(), v[k].copy()
            r[k] ^= donor[0]
            v[k] ^= donor[1]
            count += 1
            if low(prev[0]) < low(donor[0]):
                donor = prev
        return donor

    if i < j:
        a = [k for k in range(i, j + 1) if i in v[k]]
        b = [k for k in range(len(r)) if i <= low(r[k]) <= j and i in r[k]]
        dr, dv = right_pass(a)
        if b:
            right_pass(b)
        r, v = permuted(r, order), permuted(v, order)
        r[j], v[j] = ({order.index(k) for k in d} for d in (dr, dv))
    elif i > j:
        for k in reversed(range(j, i)):
            if k in v[i]:
                r[i] ^= r[k]
                v[i] ^= v[k]
                count += 1
        r, v = permuted(r, order), permuted(v, order)
        # First (l,r) at the largest repeated nonzero low. Search the entire
        # matrix after every XOR, as in peekxc/pbsig's reference move_left.
        while True:
            lows = [low(c) for c in r]
            pairs = [(a, b) for a, b in combinations(range(len(r)), 2)
                     if lows[a] >= 0 and lows[a] == lows[b]]
            if not pairs:
                break
            a, b = max(pairs, key=lambda pair: lows[pair[0]])
            r[b] ^= r[a]
            v[b] ^= v[a]
            count += 1
    return r, v, count


def assert_factors(dc, expected_d):
    d, r, v = map(cols, (dc.d_data, dc.r_data, dc.v_data))
    assert d == expected_d
    # Independent cold index-pair oracle (zero-length pairs included).
    cold, owners = cols(d), {}
    for k, col in enumerate(cold):
        while col and low(col) in owners:
            col ^= cold[owners[low(col)]]
        if col:
            owners[low(col)] = k
    assert [low(col) for col in r] == [low(col) for col in cold]
    # The diagram API and the next local update use the maintained owner map,
    # not lows recomputed from r_data. Exposed in the decomposition pickle.
    assert list(dc.__getstate__()[6]) == [owners.get(k, -1) for k in range(len(d))]
    for k, (rc, vc) in enumerate(zip(r, v)):
        assert low(vc) == k
        product = set()
        for col in vc:
            product ^= d[col]
        assert rc == product
    assert dc.is_reduced_consistent()


def check_move(dc, i, j, method='move', p=None):
    r, v, count = reference_move(dc.r_data, dc.v_data, i, j)
    target = permuted(cols(dc.d_data), order_for(len(r), i, j))
    stats = oin.DecompositionManipStats()
    getattr(dc, method)(i, j, stats, p or params())
    assert cols(dc.r_data) == r and cols(dc.v_data) == v
    assert_factors(dc, target)
    s = stats.move_schedules
    assert s.n_column_additions_r == s.n_column_additions_v == count
    assert s.kernel == PAPER and s.n_moves == int(i != j)
    assert stats.vineyards.n_transpositions == 0
    return s


def test_right_zero_donor_tie_distinguishes_kernel_and_schedule():
    # Isolated vertices; legal, noncanonical initial basis. Replacing a zero
    # donor by a different zero donor preserves the barcode but changes V.
    dc = raw([[], [], []])
    dc.v_data = [[0], [0, 1], [0, 2]]
    for method in ('move', 'move_right', 'apply_move_schedule'):
        for kernel in (None, LEGACY, PAPER):
            moved = dc.clone()
            stats = oin.DecompositionManipStats()
            args = ([1, 2, 0],) if method == 'apply_move_schedule' else (0, 2)
            if kernel is None:
                getattr(moved, method)(*args, stats)
            else:
                getattr(moved, method)(*args, stats, params(kernel))
            assert moved.v_data == ([[0], [1], [2]] if kernel == PAPER
                                    else [[0], [0, 1], [1, 2]])
            assert stats.move_schedules.kernel == (LEGACY if kernel is None else kernel)
            assert stats.move_schedules.n_moves == 1
            assert stats.vineyards.n_transpositions == 0


def test_right_strict_nonzero_minima():
    # Old edge pivots 3,2,1 are strictly decreasing: replace the donor twice.
    dc = raw([[], [], [], [], [0, 3], [2, 3], [1, 3]])
    assert check_move(dc, 4, 6, 'move_right').n_column_additions_r == 2


def test_published_example_2_3():
    # Edge order a=02,b=12,c=01. Donor low falls from 2 to 1 to empty.
    dc = raw([[], [], [], [0, 2], [1, 2], [0, 1]])
    assert check_move(dc, 3, 5).n_column_additions_r == 2
    assert dc.r_data[3:] == [[1, 2], [0, 1], []]
    assert dc.v_data[3:] == [[3], [4], [3, 4, 5]]


def test_identity_moves_do_not_build_indices():
    dc = raw([[], [], [0, 1]])
    for method in ('move', 'move_left', 'move_right'):
        assert check_move(dc, 0, 0, method).n_row_index_builds == 0


@pytest.mark.parametrize('d,i,j,xors,visits', [
    # Without destination j in I the triangle graph keeps a duplicate low.
    ([[], [], [], [0, 1], [0, 2], [1, 2]], 5, 3, 4, 0),
    # The duplicated post-rotation low is 2; neither column meets row i=3.
    ([[], [], [], [], [0, 1], [1, 3]], 3, 0, 1, 2),
    # Two successive row-degree collisions, including a transfer of ownership.
    ([[], [], [], [], [2, 3], [1, 2], [0, 1]], 3, 0, 2, 3),
])
def test_left_corrections(d, i, j, xors, visits):
    s = check_move(raw(d), i, j, 'move_left')
    assert s.n_column_additions_r == xors
    assert s.n_left_restore_j_columns == visits


def test_local_restore_work_is_independent_of_unrelated_columns():
    measurements = []
    for padding in (0, 128):
        d = [[], [], [], [], [0, 1], [1, 3]] + [[] for _ in range(padding)]
        dc = raw(d)
        dc.make_dynamic()
        legacy = dc.clone()
        stats = oin.DecompositionManipStats()
        legacy.move_left(3, 0, stats)
        assert stats.move_schedules.n_left_restore_j_columns == len(d)
        paper = check_move(dc, 3, 0, 'move_left')
        assert paper.n_row_index_builds == 0
        assert paper.n_left_restore_j_columns == 2
        measurements.append((paper.n_queries, paper.n_columns_scanned))
    assert measurements[0] == measurements[1]


def test_paper_rejects_rectangular_raw_decomposition():
    dc = oin.Decomposition([[], [], [0, 1]], 4)
    dc.reduce(params())
    for method, args in [('move', (0, 1)), ('move_right', (0, 1)),
                         ('move_left', (1, 0)), ('apply_move_schedule', ([1, 0, 2],))]:
        with pytest.raises(RuntimeError, match='square boundary matrix'):
            getattr(dc, method)(*args, params=params())


@pytest.mark.parametrize('i,j', [(1, 2), (2, 0)])
def test_paper_rejects_inadmissible_raw_move_without_changing_factors(i, j):
    dc = raw([[], [], [0, 1]])
    before = dc.d_data, dc.r_data, dc.v_data
    with pytest.raises(RuntimeError, match='cannot cross'):
        dc.move(i, j, params=params())
    assert (dc.d_data, dc.r_data, dc.v_data) == before


@pytest.mark.parametrize('dual', [False, True])
@pytest.mark.parametrize('clear', [False, True])
@pytest.mark.parametrize('representation', list(oin.ColumnRepr))
def test_random_repeated_moves_and_schedule(dual, clear, representation):
    rng = random.Random(1709)
    # Random order within each degree, seven triangles on the complete graph.
    groups = [list(combinations(range(5), k)) for k in (1, 2, 3)]
    for group in groups:
        rng.shuffle(group)
    groups[-1] = groups[-1][:7]
    cells = [cell for group in groups for cell in group]
    fil = oin.Filtration([oin.Simplex(list(c), float(k)) for k, c in enumerate(cells)])
    dc = oin.Decomposition(fil, dualize=dual)
    p = params(clear=clear)
    p.move_schedules.col_repr = representation
    dc.reduce(p)
    blocks = []
    for start, end in zip(dc.dim_first, dc.dim_last):
        lo, hi = ((len(cells) - 1 - end, len(cells) - start)
                  if dual else (start, end + 1))
        blocks.append(list(range(lo, hi)))
    for _ in range(36):
        i, j = rng.sample(rng.choice(blocks), 2)
        check_move(dc, i, j, p=p)

    for strategy in oin.MoveScheduleStrategy:
        moved = dc.clone()
        order = list(range(len(cells)))
        for block in blocks:
            shuffled = rng.sample(block, len(block))
            for k, cell in zip(block, shuffled):
                order[k] = cell
        target = permuted(cols(dc.d_data), order)
        s = oin.DecompositionManipStats()
        p.move_schedules.strategy = strategy
        count = moved.apply_move_schedule(order, s, p)
        assert count == s.move_schedules.n_moves > 0
        assert s.move_schedules.kernel == PAPER
        assert s.vineyards.n_transpositions == 0
        assert_factors(moved, target)


def test_interleaved_legal_raw_moves():
    # No grading hints: arbitrary, admissible cross-degree moves. Reuse the
    # same warm state so stale incidence or pivot-map updates cannot hide.
    dc = raw([[], [], [0, 1], [], [], [1, 4], [3, 4], [0, 3], [1, 3]])
    rng = random.Random(4790)
    for _ in range(100):
        d = cols(dc.d_data)
        legal = []
        for i, j in combinations(range(len(d)), 2):
            if all(i not in c for c in d[i+1:j+1]):
                legal.append((i, j))
            if not (d[j] & set(range(i, j))):
                legal.append((j, i))
        check_move(dc, *rng.choice(legal))


def test_kernel_pickle_and_previous_states():
    p = params()
    assert pickle.loads(pickle.dumps(p)).move_schedules.kernel == PAPER
    old = oin.MoveSchedulesParams.__new__(oin.MoveSchedulesParams)
    old.__setstate__((1, None, 0))
    assert old == oin.MoveSchedulesParams() and old.kernel == LEGACY
    s = check_move(raw([[], [], [], [0, 1], [1, 2]]), 2, 0)
    assert pickle.loads(pickle.dumps(s)).kernel == PAPER
    assert pickle.loads(pickle.dumps(s)).n_left_restore_j_columns == 2
    old_stats = oin.MoveSchedulesStats.__new__(oin.MoveSchedulesStats)
    old_stats.__setstate__(s.__getstate__()[:8])
    assert old_stats.kernel == LEGACY and old_stats.n_left_restore_j_columns == 0
