"""Exact sequential restriction oracle and cold barcode checks for CoF-SiRUP."""
from itertools import combinations
import random

import pytest

import oineus as oin


def sba(r, v=None):
    r = [set(col) for col in r]
    v = None if v is None else [set(col) for col in v]
    owners = {}
    adds = 0
    for c, col in enumerate(r):
        while col and max(col) in owners:
            src = owners[max(col)]
            col ^= r[src]
            if v is not None:
                v[c] ^= v[src]
            adds += 1
        if col:
            owners[max(col)] = c
    return r, v, adds


def restrict(matrix, removed):
    survivors = [k for k in range(len(matrix)) if k not in removed]
    new_index = {k: p for p, k in enumerate(survivors)}
    return [{new_index[row] for row in matrix[c] if row in new_index}
            for c in survivors]


def ref_repair(r, v, removed):
    """Physically shrink after every deletion and rerun SBA on restricted R."""
    n_add = max_chain = 0
    for position, cell in enumerate(sorted(set(removed))):
        i = cell - position
        r, v, adds = sba(restrict(r, {i}),
                         None if v is None else restrict(v, {i}))
        n_add += adds
        max_chain = max(max_chain, adds)
    return r, v, n_add, max_chain


def pairs(r):
    return [(max(col), c) for c, col in enumerate(r) if col]


def to_list(cols):
    return [sorted(col) for col in cols]


def reduction_params(track_v=False, clear=False):
    return oin.ReductionParams(n_threads=1, compute_v=track_v, use_clearing=clear)


def raw(d, track_v=False, dual=True):
    dc = oin.Decomposition(d, len(d), dual)
    dc.reduce(reduction_params(track_v))
    return dc


def assert_updated(dc, removal, *, imported=False, col_repr=None):
    original_d = dc.d_data
    previous_r, previous_v = dc.r_data, dc.v_data or None
    expected_d = restrict(original_d, set(removal)) if original_d else None
    r, v, count, chain = ref_repair(previous_r, previous_v, removal)
    s = dc.remove_simplices_cohomology(removal, assume_triangular=previous_v is None,
                                     assume_coface_closed=imported, col_repr=col_repr)
    assert dc.r_data == to_list(r)
    assert dc.v_data == ([] if v is None else to_list(v))
    assert s.n_column_additions_r == count
    assert s.n_column_additions_v == (count if v is not None else 0)
    assert s.n_removed == len(set(removal))
    assert s.max_repair_chain == chain
    assert s.elapsed_total >= s.elapsed_validation + s.elapsed_update + s.elapsed_compaction
    owner = dict(pairs(r))
    assert list(dc.__getstate__()[6]) == [owner.get(k, -1) for k in range(len(r))]
    if expected_d is not None:
        assert dc.d_data == to_list(expected_d)
        assert pairs(r) == pairs(sba(expected_d)[0])
        if v is not None:
            assert all(max(col) == c for c, col in enumerate(v))
            assert dc.is_reduced_consistent()
    return s


@pytest.mark.parametrize('k', [2, 3, 12])
@pytest.mark.parametrize('track_v', [False, True])
def test_single_deletion_changes_arbitrarily_many_active_columns(k, track_v):
    # Path z-v1-v2-..-vk. Reverse filtration order has decreasing suffix
    # edges followed by zv1 (mat index k-1), then v1 .. vk, z.
    edges = [(i, i + 1) for i in reversed(range(k))]
    # Edge (0,1) is z-v1; use vertex order 1,2,...,k,0.
    d = [[] for _ in edges] + [[p for p, ends in enumerate(edges) if i in ends]
                              for i in [*range(1, k + 1), 0]]
    dc = raw(d, track_v)
    s = assert_updated(dc, [k-1])
    assert s.n_pivot_losses == 1
    assert s.max_repair_chain == k - 1
    assert s.n_column_additions_r == k - 1


@pytest.mark.parametrize('repr', list(oin.ColumnRepr))
@pytest.mark.parametrize('track_v', [False, True])
def test_repair_cache_handoff_and_reuse(repr, track_v):
    d = ([[] for _ in range(8)]
         + [[0, 4, 6, 7], [2, 3, 4], [5, 7], [1, 2, 6], [0, 1, 3, 5]])
    dc = raw(d, track_v)
    # Deleting row 7 triggers 8 -> 10, 10 -> 11, then 9 -> 11.
    # Column 10 must be flushed before serving as a donor. Column 11
    # receives two additions and then exposes the already deleted row 3.
    stats = assert_updated(dc, [3, 7], col_repr=repr)
    assert stats.n_column_additions_r == stats.max_repair_chain == 3
    assert stats.n_lazy_row_erases == 2
    assert dc.r_data[6:] == [[0, 3, 5], [2, 3], [4], [0, 1], []]


@pytest.mark.parametrize('track_v', [False, True])
def test_batch_is_sequential_and_future_removed_donors_stay_live(track_v):
    d = [[], [], [], [], [], [], [2, 3, 5], [1, 4, 5], [0, 1, 3], [0, 2, 4]]
    dc = raw(d, track_v)
    before = dc.r_data
    s = assert_updated(dc, [5, 4, 4])  # Unsorted, duplicates are idempotent.
    assert s.n_column_additions_r == 2
    batch_r = sba(restrict(before, {4, 5}))[0]
    assert dc.r_data[6] == [0, 2] and batch_r[6] == {0, 1, 2}
    assert pairs(dc.r_data) == pairs(batch_r)

    d = [[], [], [], [], [0, 2, 3], [1, 3], [0, 1], [2]]
    dc = raw(d, track_v)
    s = assert_updated(dc, [1, 2, 3, 5, 7])
    assert s.n_column_additions_r == 2
    assert dc.r_data == [[], [0], []]


def test_dead_interior_row_is_popped_when_its_column_loses_the_next_pivot():
    # Order bc, ab, b, a, c. The two edges can both be removed. Row bc
    # survives physically below the low of R_b until deleting edge ab.
    dc = raw([[], [], [0, 1], [1], [0]], True)
    assert dc.r_data[2] == [0, 1]
    s = assert_updated(dc, [0, 1])
    assert s.n_pivot_losses == 2
    assert s.n_lazy_row_erases == 3
    assert dc.r_data == [[], [], []]


def test_track_v_uses_principal_restriction_not_nrc_cleanup():
    dc = raw([[], [], [1], [0, 1], [0]], True)
    s = assert_updated(dc, [0, 1, 3])  # Edge bc, edge ab, and vertex b.
    assert s.n_column_additions_r == s.n_column_additions_v == 0
    assert dc.r_data == [[], []]
    assert dc.v_data == [[0], [0, 1]]  # NRC returns identity on this input.


def test_nontriangular_rank_equivalent_input_is_not_accepted():
    d = [[], [], [1], [0, 1], [0]]  # path a-b-c
    dc = raw(d, True)
    before_pairs = pairs(dc.r_data)
    dc.r_data = [[], [], [0, 1], [0], []]
    dc.v_data = [[0], [1], [3], [2, 3], [2, 3, 4]]
    assert dc.is_reduced_consistent() and pairs(dc.r_data) == before_pairs
    with pytest.raises(RuntimeError, match='unit upper triangular'):
        dc.remove_simplices_cohomology([1], assume_triangular=True)
    imported = oin.Decomposition.from_reduced_coboundary(dc.r_data)
    with pytest.raises(RuntimeError, match='assume_triangular'):
        imported.remove_simplices_cohomology([1], assume_coface_closed=True)


def test_import_checks_columns_pivots_and_dimensions():
    for invalid_r in ([[0]], [[], [1]], [[], [0, 0]], [[], [], [1, 0]],
                      [[], [-1]]):
        with pytest.raises(RuntimeError, match='sorted, unique, strictly upper'):
            oin.Decomposition.from_reduced_coboundary(invalid_r)
    with pytest.raises(RuntimeError, match='duplicate pivot'):
        oin.Decomposition.from_reduced_coboundary([[], [0], [0]])
    with pytest.raises(RuntimeError, match='dimension sizes'):
        oin.Decomposition.from_reduced_coboundary([[], [0]], [1])
    dc = oin.Decomposition.from_reduced_coboundary([[], [0]], [1, 1])
    with pytest.raises(RuntimeError, match='assume_coface_closed'):
        dc.remove_simplices_cohomology([0], assume_triangular=True)


def test_invalid_inputs_before_kernel_mutation_empty_update():
    d = [[], [], [1], [0, 1], [0]]
    dc = raw(d, True)
    before = dc.clone()
    with pytest.raises(RuntimeError, match='coface-closed'):
        dc.remove_simplices_cohomology([3], assume_coface_closed=True)
    with pytest.raises(RuntimeError, match='out of range'):
        dc.remove_simplices_cohomology([len(d)])
    s = dc.remove_simplices_cohomology([])
    assert s.n_removed == s.n_column_additions_r == s.n_column_additions_v == 0
    assert dc == before
    with pytest.raises(RuntimeError, match='reverse-order coboundary'):
        raw([[], [], [0, 1]], True, dual=False).remove_simplices_cohomology([2])
    with pytest.raises(RuntimeError, match='cohomology'):
        dc.remove_simplices([0])
    with pytest.raises(RuntimeError, match='assume_triangular'):
        raw(d).remove_simplices_cohomology([0])


def diagram(dc, fil):
    pd = dc.diagram(fil, include_inf_points=True)
    return [sorted(map(tuple, pd.in_dimension(k))) for k in range(len(dc.dim_first))]


def geometric_sizes(fil):
    return [sum(len(c.vertices) == k for c in fil)
            for k in range(1, max(len(c.vertices) for c in fil) + 1)]


@pytest.mark.parametrize('repr', list(oin.ColumnRepr))
@pytest.mark.parametrize('mode', ['R', 'RV', 'imported'])
@pytest.mark.parametrize('clear', [False, True])
@pytest.mark.parametrize('tied', [False, True])
def test_repeated_stars_against_cold_homology_and_cohomology(repr, mode, clear, tied):
    rng = random.Random(91207)
    cells = []
    for k in range(1, 4):
        dimension = list(combinations(range(10), k))
        rng.shuffle(dimension)
        cells += dimension if k < 3 else dimension[:35]
    fil = oin.Filtration([oin.Simplex(list(vertices), float(len(vertices) if tied else i))
                          for i, vertices in enumerate(cells)])
    dc = oin.Decomposition(fil, True)
    dc.reduce(reduction_params(mode == 'RV', clear))
    imported = mode == 'imported'
    if imported:
        dc = oin.Decomposition.from_reduced_coboundary(dc.r_data, geometric_sizes(fil))
    for step in range(6):
        seeds = rng.sample(range(len(fil)), 2)
        removal = fil.star_closure(seeds)
        reverse_ids = [len(fil) - 1 - p for p in removal]
        stats = assert_updated(dc, reverse_ids, imported=imported, col_repr=repr)
        assert stats.column_repr == repr
        fil = fil.without_cells(removal)
        d = oin.Decomposition(fil, True)
        d.reduce(reduction_params())
        h = oin.Decomposition(fil, False)
        h.reduce(reduction_params())
        assert dc.dim_first == d.dim_first and dc.dim_last == d.dim_last
        assert diagram(dc, fil) == diagram(d, fil) == diagram(h, fil)
        assert pairs(dc.r_data) == pairs(d.r_data)

    assert_updated(dc, list(range(len(fil))), imported=imported, col_repr=repr)
    assert dc.r_data == dc.v_data == dc.d_data == []
