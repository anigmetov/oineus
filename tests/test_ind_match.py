#!python3

import collections
import itertools
import math

import numpy as np
import pytest

import oineus as oin

def test_ind_match():
    v0 = oin.Simplex([0], 0.2)
    v1 = oin.Simplex([1], 0.1)
    v2 = oin.Simplex([2], 0.3)

    # indices of vertices should be sorted
    e1 = oin.Simplex([0, 1], 0.9)
    e2 = oin.Simplex([0, 2], 0.5)
    e3 = oin.Simplex([1, 2], 0.8)

    t = oin.Simplex([0, 1, 2], 1.0)

    simplices = [v0, v1, v2, e1, e2, e3, t]

    negate = False
    n_threads = 1

    fil_codomain = oin.Filtration(simplices, negate, n_threads)

    v0 = oin.Simplex([0], 0.5)
    v1 = oin.Simplex([1], 0.2)
    v2 = oin.Simplex([2], 0.6)

    # indices of vertices should be sorted
    e1 = oin.Simplex([0, 1], 0.9)
    e2 = oin.Simplex([0, 2], 0.7)
    e3 = oin.Simplex([1, 2], 0.91)

    t = oin.Simplex([0, 1, 2], 1.2)

    simplices = [v0, v1, v2, e1, e2, e3, t]
    fil_domain = oin.Filtration(simplices, negate, n_threads)

    m = oin.get_induced_matching(fil_domain, fil_codomain)

    # v2 is born at 0.6 in the domain, but edge 02 (0.5 in the codomain) has already merged it
    # into v0's component there: its image class is born dead, so [0.6, 0.7) is unmatched
    assert(len(m[0]) == 2)
    assert(len(m[1]) == 1)


# --- independent oracle -----------------------------------------------------------------------
#
# The image of H(F) -> H(G) (F_s = {f <= s}, G_t = {g <= t}, g <= f) has rank function
# r(s, t) = rank(H(F_s) -> H(G_t)); its barcode follows by inclusion-exclusion. The induced
# matching (Bauer-Lesnick) matches domain to image bars with the same birth and image to
# codomain bars with the same death, longest first. Z2 linear algebra on int bitmasks.


def _add_to_basis(basis, v):
    while v:
        h = v.bit_length() - 1
        if h not in basis:
            basis[h] = v
            return True
        v ^= basis[h]
    return False


def _cycles(cells, bdry, members, d):
    # basis of Z_d of the subcomplex `members` (a set of cell indices)
    reduced, cycles = {}, []
    for i in members:
        if len(cells[i]) != d + 1:
            continue
        v, comb = bdry[i], 1 << i
        while v:
            h = v.bit_length() - 1
            if h not in reduced:
                reduced[h] = (v, comb)
                break
            v ^= reduced[h][0]
            comb ^= reduced[h][1]
        if not v:
            cycles.append(comb)
    return cycles


def _barcodes(cells, f, g):
    """Barcodes of the image of H(F) -> H(G), per dimension, as Counters of (birth, death)."""
    index = {c: i for i, c in enumerate(cells)}
    bdry = [sum(1 << index[c[:j] + c[j + 1:]] for j in range(len(c))) if len(c) > 1 else 0
            for c in cells]
    grid = sorted(set(f) | set(g))
    by_g = sorted(range(len(cells)), key=lambda i: g[i])
    max_dim = max(len(c) for c in cells) - 1
    result = {}
    for d in range(max_dim + 1):
        # rank of B_d(G_t) for every grid value t
        killers = [i for i in by_g if len(cells[i]) == d + 2]
        rank_b, basis, k = [], {}, 0
        for t in grid:
            while k < len(killers) and g[killers[k]] <= t:
                _add_to_basis(basis, bdry[killers[k]])
                k += 1
            rank_b.append(len(basis))
        r = np.zeros((len(grid) + 1, len(grid)), dtype=int)       # row 0: s below the grid
        for si, s in enumerate(grid):
            basis = {}
            for z in _cycles(cells, bdry, [i for i in range(len(cells)) if f[i] <= s], d):
                _add_to_basis(basis, z)
            k = 0
            for ti in range(len(grid)):
                while k < len(killers) and g[killers[k]] <= grid[ti]:
                    _add_to_basis(basis, bdry[killers[k]])
                    k += 1
                if ti >= si:
                    r[si + 1, ti] = len(basis) - rank_b[ti]
        bars = collections.Counter()
        top = len(grid) - 1
        for i in range(len(grid)):
            for j in range(i + 1, len(grid)):
                mu = r[i + 1, j - 1] - r[i, j - 1] - r[i + 1, j] + r[i, j]
                assert mu >= 0
                if mu:
                    bars[(grid[i], grid[j])] += mu
            mu = r[i + 1, top] - r[i, top]
            assert mu >= 0
            if mu:
                bars[(grid[i], math.inf)] += mu
        result[d] = bars
    return result


def _expected_matching(cells, f, g):
    dom, im, cod = _barcodes(cells, f, f), _barcodes(cells, f, g), _barcodes(cells, g, g)
    result = {}
    for d in dom:
        def groups(bars, key, order):
            out = collections.defaultdict(list)
            for bar in sorted(bars.elements(), key=order):
                out[key(bar)].append(bar)
            return out
        # longest first: latest death within a birth group, earliest birth within a death group
        dom_b = groups(dom[d], lambda b: b[0], lambda b: -b[1])
        im_b = groups(im[d], lambda b: b[0], lambda b: -b[1])
        im_d = groups(im[d], lambda b: b[1], lambda b: b[0])
        cod_d = groups(cod[d], lambda b: b[1], lambda b: b[0])
        dom_to_im = [(p, q) for b in dom_b for p, q in zip(dom_b[b], im_b.get(b, []))]
        im_to_cod = {}
        for e in im_d:
            for p, q in zip(im_d[e], cod_d.get(e, [])):
                im_to_cod.setdefault(p, []).append(q)
        pairs = collections.Counter()
        for p, q in dom_to_im:
            if im_to_cod.get(q):
                pairs[(p, im_to_cod[q].pop(0))] += 1
        if pairs:
            result[d] = pairs
    return result


def _matching(m, sign=1.0):
    return {d: collections.Counter(((sign * p.birth, sign * p.death), (sign * q.birth, sign * q.death))
                                   for p, q in pairs.items())
            for d, pairs in m.items() if pairs}


def _fil(cells, values, negate=False):
    return oin.Filtration([oin.Simplex(list(c), float(v)) for c, v in zip(cells, values)], negate)


def _closure(top_cells):
    cells = set()
    for c in top_cells:
        for k in range(1, len(c) + 1):
            cells.update(itertools.combinations(c, k))
    return sorted(cells, key=lambda c: (len(c), c))


def _monotone_values(cells, rng, ties=False):
    # each cell gets a value above all its facets: all values distinct (a.s.), or small
    # integers with many ties
    val = {}
    for c in cells:
        faces = [val[c[:j] + c[j + 1:]] for j in range(len(c))] if len(c) > 1 else [0.0]
        val[c] = max(faces) + (float(rng.integers(0, 3)) if ties else rng.uniform(0.05, 1.0))
    return [val[c] for c in cells]


# the reviewer's example: the cycle 0-1-2 is closed by edge 02 at 5 in f and at 3 in g, and the
# third edge in g's order is not the third edge in f's order
_REVIEW_CELLS = [(0,), (1,), (2,), (3,), (4,), (0, 1), (1, 2), (2, 3), (3, 4), (2, 4), (0, 2),
                 (2, 3, 4)]
_REVIEW_F = [0, 0, 0, 0, 0, 1, 2, 4, 6, 7, 5, 8]
_REVIEW_G = [0, 0, 0, 0, 0, 1, 2, 4, 6, 7, 3, 8]


def test_ind_match_essential_bar_with_different_orders():
    m = _matching(oin.get_induced_matching(_fil(_REVIEW_CELLS, _REVIEW_F), _fil(_REVIEW_CELLS, _REVIEW_G)))
    assert m[1][((5.0, math.inf), (3.0, math.inf))] == 1
    assert m == _expected_matching(_REVIEW_CELLS, _REVIEW_F, _REVIEW_G)


def test_ind_match_essential_bar_fat_to_packed():
    f = _fil(_REVIEW_CELLS, _REVIEW_F)
    g_fat = _fil(_REVIEW_CELLS, _REVIEW_G)
    template = oin.vr_filtration(np.random.default_rng(0).random((5, 2)), max_dim=2)
    assert "Packed" in type(template).__name__
    g = oin._oineus._convert_filtration(g_fat, template)
    assert type(g) is type(template)
    with pytest.warns(oin.EncodingConversionWarning):
        m = _matching(oin.get_induced_matching(f, g))
    assert m == _matching(oin.get_induced_matching(f, g_fat))
    assert m[1][((5.0, math.inf), (3.0, math.inf))] == 1


def test_ind_match_top_dimension():
    # a hollow triangle: the H1 class lives in the top dimension
    cells = [(0,), (1,), (2,), (0, 1), (1, 2), (0, 2)]
    f, g = [0, 0, 0, 1, 2, 5], [0, 0, 0, 1, 2, 3]
    m = _matching(oin.get_induced_matching(_fil(cells, f), _fil(cells, g)))
    assert m[1] == collections.Counter({((5.0, math.inf), (3.0, math.inf)): 1})
    assert m == _expected_matching(cells, f, g)


def test_ind_match_drops_empty_image_bars():
    # f(v) = 5 > g(e) = 1: the domain bar [5, 6) of v maps to a class that is already dead
    cells = [(0,), (1,), (0, 1)]
    f, g = [0, 5, 6], [0, 0, 1]
    m = _matching(oin.get_induced_matching(_fil(cells, f), _fil(cells, g)))
    assert m == {0: collections.Counter({((0.0, math.inf), (0.0, math.inf)): 1})}
    assert m == _expected_matching(cells, f, g)


def test_ind_match_several_essential_bars():
    # two essential H1 classes, born in a different order in f and g
    cells = _closure([(0, 1), (1, 2), (0, 2), (2, 3), (0, 3)])
    #        0  1  2  3  01 02 03 12 23
    f = [0, 0, 0, 0, 1, 9, 6, 2, 3]
    g = [0, 0, 0, 0, 1, 4, 5, 2, 3]
    assert [len(c) for c in cells] == [1] * 4 + [2] * 5
    m = _matching(oin.get_induced_matching(_fil(cells, f), _fil(cells, g)))
    assert m == _expected_matching(cells, f, g)
    assert m[1] == collections.Counter({((6.0, math.inf), (4.0, math.inf)): 1,
                                        ((9.0, math.inf), (5.0, math.inf)): 1})


# Two bars of one group (same death, or same birth) whose lengths round to the same double:
# 2 - 0.3 == 2 - (0.1 + 0.2) and 0.3 + 3 == (0.1 + 0.2) + 3. The longer bar must come first.
# Sorting by length broke the tie by birth, then death, both descending: wrong for "same
# death" in sublevel and for "same birth" in superlevel, right in the other orientation.
_ROUNDING_CELLS = [(0,), (1,), (2,), (0, 1), (0, 2)]
_ROUNDING_CASES = {
    # codomain bars [0.3, 2) and [0.1 + 0.2, 2): the image bar [0.3, 2) maps to the first
    "same death": ([0, 0.3, 5, 2, 5], [0, 0.3, 0.1 + 0.2, 2, 2], ((0.3, 2.0), (0.3, 2.0))),
    # domain bars [-3, 0.3) and [-3, 0.1 + 0.2): the longer maps to the image bar [-3, 0.3)
    "same birth": ([-10, -3, -3, 0.3, 0.1 + 0.2], [-10, -3, -3, 0.3, 0.1], ((-3.0, 0.1 + 0.2), (-3.0, 0.3))),
}


@pytest.mark.parametrize("case", sorted(_ROUNDING_CASES))
@pytest.mark.parametrize("negate", [False, True])
def test_ind_match_lengths_that_round_equal(case, negate):
    f, g, pair = _ROUNDING_CASES[case]
    sign = -1.0 if negate else 1.0
    m = _matching(oin.get_induced_matching(_fil(_ROUNDING_CELLS, [sign * x for x in f], negate),
                                           _fil(_ROUNDING_CELLS, [sign * x for x in g], negate)), sign)
    assert m[0][pair] == 1
    assert m == _expected_matching(_ROUNDING_CELLS, f, g)


@pytest.mark.parametrize("negate", [False, True])
def test_ind_match_rejects_a_containing_filtration_that_enters_later(negate):
    # g(0) > f(0); the two orders differ, so comparing cells at equal sorted_ids would pass
    cells = [(0,), (1,), (2,)]
    sign = -1.0 if negate else 1.0
    f, g = [0, 1, 2], [1.5, 0, 0]
    with pytest.raises(RuntimeError, match="no later than the included one"):
        oin.get_induced_matching(_fil(cells, [sign * x for x in f], negate),
                                 _fil(cells, [sign * x for x in g], negate))


def test_ind_match_identity_matches_every_bar():
    rng = np.random.default_rng(1)
    pts = rng.random((12, 2))
    f = oin.vr_filtration(pts, max_dim=2, max_diameter=0.6)
    m = oin.get_induced_matching(f, f)
    dcmp = oin.Decomposition(f, False)
    dcmp.reduce(oin.ReductionParams())
    dgm = dcmp.diagram(f, include_inf_points=True)
    for d in range(3):
        bars = collections.Counter((p.birth, p.death) for p in dgm.in_dimension(d, as_numpy=False))
        got = _matching({d: m.get(d, {})}).get(d, collections.Counter())
        assert got == collections.Counter({(b, b): k for b, k in bars.items()}), d


def _random_pair(seed, ties=False):
    rng = np.random.default_rng(seed)
    n = 6
    tris = [t for t in itertools.combinations(range(n), 3) if rng.random() < 0.35]
    tets = [t for t in itertools.combinations(range(n), 4)
            if all(s in tris for s in itertools.combinations(t, 3)) and rng.random() < 0.5]
    edges = [e for e in itertools.combinations(range(n), 2) if rng.random() < 0.5]
    cells = _closure(tris + tets + edges + [(v,) for v in range(n)])
    f = _monotone_values(cells, rng, ties)
    g = [min(a, b) for a, b in zip(f, _monotone_values(cells, rng, ties))]
    return cells, f, g


# with ties, bars share endpoints and the longest-first rule decides the matching
@pytest.mark.parametrize("seed,ties", [(s, False) for s in range(12)] + [(s, True) for s in range(24)])
def test_ind_match_random_against_oracle(seed, ties):
    cells, f, g = _random_pair(seed, ties)
    expected = _expected_matching(cells, f, g)
    m = oin.get_induced_matching(_fil(cells, f), _fil(cells, g))
    assert _matching(m) == expected
    # superlevel version of the same pair: every bar negated
    m = oin.get_induced_matching(_fil(cells, [-x for x in f], True), _fil(cells, [-x for x in g], True))
    assert _matching(m, sign=-1.0) == expected


def test_ind_match_threads():
    # large enough for the reductions to use several threads (one per 128 columns)
    rng = np.random.default_rng(7)
    pts = rng.random((30, 2))
    f = oin.vr_filtration(pts, max_dim=2, max_diameter=0.5, packed=False)
    assert f.size() > 512
    h = oin.vr_filtration(pts + 0.02 * rng.standard_normal(pts.shape), max_dim=2, max_diameter=0.5,
                          packed=False)
    cells = [tuple(c.vertices) for c in f.cells()]
    h_value = {tuple(c.vertices): c.value for c in h.cells()}
    f_values = [c.value for c in f.cells()]
    g_values = [min(a, h_value.get(c, a)) for c, a in zip(cells, f_values)]
    matchings = [_matching(oin.get_induced_matching(_fil(cells, f_values), _fil(cells, g_values),
                                                    n_threads=n)) for n in (1, 4)]
    assert matchings[0] == matchings[1] == _expected_matching(cells, f_values, g_values)
    assert sum(map(len, matchings[0].values())) > 10


if __name__ == "__main__":
    test_ind_match()
