"""Matching the cells of two filtrations by vertex set.

KICR, relative diagrams, min_filtration and the induced matching find the cells of one
filtration in another. Raw uids are internal to an encoding: bit-packed filtrations whose
fields have different widths pack the same vertex ids differently, so comparing their raw
uids aliases cells (L's edge [0, 1] at 2 bits is K's vertex [4] at 5 bits). The builders
now fill the whole word, so packed filtrations with the same word and max_dim share a
width; widths still differ for a different max_dim, and in filtrations pickled before
that change, which _with_bits reproduces. These
tests check that the packed results equal the fat ones, the vertex_map relabelling, the
grid cases, and the error messages.
"""
import itertools

import numpy as np
import pytest

import oineus as oin


FAMILIES = ("kernel", "image", "cokernel")


def _dgms(dgms, max_dim):
    # value diagrams per dimension, as sorted lists of rounded (birth, death) tuples
    return {d: sorted(map(tuple, np.round(np.asarray(dgms.in_dimension(d)), 10).tolist()))
            for d in range(max_dim + 1)}


def _kicr(K, L, vertex_map=None, **flags):
    params = oin.KICRParams(kernel=True, image=True, cokernel=True, **flags)
    r = oin.compute_kernel_image_cokernel_reduction(K, L, params, vertex_map=vertex_map)
    max_dim = int(K.max_dim)
    return {fam: _dgms(getattr(r, fam + "_diagrams")(), max_dim) for fam in FAMILIES}


def _packed_bits(fil):
    # the last element of a packed filtration's pickle state is its PackedGeom bits
    return fil.__getstate__()[-1]


def _with_bits(fil, bits):
    # the same packed filtration with another field width, e.g. the minimal one used before
    # the builders filled the word (old pickles still store it)
    state = list(fil.__getstate__())
    state[-1] = bits
    narrow = type(fil).__new__(type(fil))
    narrow.__setstate__(tuple(state))
    return narrow


def test_packed_builders_fill_the_word():
    rng = np.random.default_rng(10)
    # same word and max_dim -> same field width, whatever the number of points
    for max_dim, bits in ((0, 63), (1, 32), (2, 21), (3, 16)):
        small = oin.vr_filtration(rng.random((5, 2)), max_dim=max_dim, max_diameter=1e-9)
        large = oin.vr_filtration(rng.random((300, 2)), max_dim=max_dim, max_diameter=1e-9)
        assert type(small).__name__ == type(large).__name__ == "_PackedSimplexFiltration_64"
        assert _packed_bits(small) == _packed_bits(large) == bits
    # the 128-bit tier: 100 points need 7 bits, 10 fields of 7 do not fit 64 bits
    f128 = oin.vr_filtration(rng.random((100, 2)), max_dim=9, max_diameter=1e-9)
    assert type(f128).__name__ == "_PackedSimplexFiltration_128"
    assert _packed_bits(f128) == 128 // 10
    # the packed array builder's default width (no bits passed): filled for the top dim,
    # and an error, not an overflow, when the ids do not fit
    verts = [np.array([[0], [1], [2]], dtype=np.int64), np.array([[0, 1], [1, 2]], dtype=np.int64)]
    assert _packed_bits(oin._oineus._filtration_from_arrays_packed64(verts)) == 32
    too_big = [np.array([[0], [1 << 40]], dtype=np.int64), np.array([[0, 1 << 40]], dtype=np.int64)]
    with pytest.raises(RuntimeError, match="do not fit"):
        oin._oineus._filtration_from_arrays_packed64(too_big)
    # alpha goes through the packed array builder: 2D Delaunay has 3 fields
    if oin._HAS_DIODE_ARRAYS:
        a_small = oin.alpha_filtration(rng.random((10, 2)), packed=True)
        a_large = oin.alpha_filtration(rng.random((500, 2)), packed=True)
        assert _packed_bits(a_small) == _packed_bits(a_large) == 64 // 3


@pytest.mark.parametrize("n_a,n_b,max_dim", [
    (4, 16, 1),     # the triage repro: 2-bit L, 5-bit K; aliased silently before
    (3, 14, 2),     # 2-bit L, 5-bit K, with triangles
    (8, 1, 1),      # 3 bits vs 4 bits, right at the boundary
    (16, 1, 2),     # 4 bits vs 5 bits
])
def test_kicr_packed_on_different_point_counts_matches_fat(n_a, n_b, max_dim):
    rng = np.random.default_rng(n_a * 100 + n_b)
    A = rng.random((n_a, 2))
    AB = np.vstack([A, rng.random((n_b, 2))])
    kw = dict(max_dim=max_dim, max_diameter=0.7)

    L = oin.vr_filtration(A, **kw)
    K = oin.vr_filtration(AB, **kw)
    assert type(L) is type(K)
    assert _packed_bits(L) == _packed_bits(K)       # filled words: raw uids comparable

    L_fat = oin.vr_filtration(A, packed=False, **kw)
    K_fat = oin.vr_filtration(AB, packed=False, **kw)
    expected = _kicr(K_fat, L_fat)
    assert _kicr(K, L) == expected
    # minimal widths, as before filled words: the case that used to alias silently
    L_narrow, K_narrow = _with_bits(L, oin._packed_bits(n_a)), _with_bits(K, oin._packed_bits(n_a + n_b))
    assert _packed_bits(L_narrow) != _packed_bits(K_narrow)
    assert _kicr(K_narrow, L_narrow) == expected
    assert _kicr(K, L_narrow) == expected


def test_kicr_parallel_mapping_matches_serial():
    rng = np.random.default_rng(1)
    A = rng.random((20, 2))
    AB = np.vstack([A, rng.random((30, 2))])
    kw = dict(max_dim=2, max_diameter=0.4)
    # a narrower L, so the parallel mapping decodes and re-encodes instead of comparing raw uids
    K, L = oin.vr_filtration(AB, **kw), _with_bits(oin.vr_filtration(A, **kw), 5)
    serial = _kicr(K, L)
    params = oin.KICRParams(kernel=True, image=True, cokernel=True, n_threads=4)
    r = oin.compute_kernel_image_cokernel_reduction(K, L, params)
    assert {fam: _dgms(getattr(r, fam + "_diagrams")(), 2) for fam in FAMILIES} == serial


@pytest.mark.parametrize("packed", [True, False])
def test_kicr_vertex_map_permuted_subsample(packed):
    rng = np.random.default_rng(2)
    X = rng.random((15, 2))
    idx = rng.permutation(15)[:7]
    kw = dict(max_dim=2, max_diameter=0.6, packed=packed)

    K = oin.vr_filtration(X, **kw)
    L = oin.vr_filtration(X[idx], **kw)          # L's vertex v is X[idx[v]]

    # reference: the induced subcomplex of the fat K on idx, which is VR(X[idx]) in K's numbering
    K_fat = oin.vr_filtration(X, max_dim=2, max_diameter=0.6, packed=False)
    in_idx = set(int(i) for i in idx)
    L_ref = K_fat.subfiltration(lambda s: all(v in in_idx for v in s.vertices))

    expected = _kicr(K_fat, L_ref)
    assert _kicr(K, L, vertex_map=idx) == expected
    assert _kicr(K, L, vertex_map=list(idx), check_vertex_map=True) == expected

    # the permutation breaks L's tie order among vertices (all at value 0), so the reduction
    # re-sorts its own copy of L into K's order; the caller's L is untouched
    L_before = [(list(c.vertices), c.value) for c in L.cells()]
    r = oin.compute_kernel_image_cokernel_reduction(K, L, oin.KICRParams(), vertex_map=idx)
    assert np.all(np.diff(np.asarray(r.sorted_L_to_sorted_K())) > 0)
    assert [(list(c.vertices), c.value) for c in L.cells()] == L_before
    L_copy = [(list(c.vertices), c.value) for c in r.fil_L.cells()]
    assert L_copy != L_before                                  # the copy was re-sorted
    assert sorted((tuple(v), x) for v, x in L_copy) == sorted((tuple(v), x) for v, x in L_before)

    # without the map L's vertices are read as K's vertices 0..6: L's cells are then either
    # missing from K or carry different values there
    with pytest.raises(RuntimeError, match="not a subcomplex|different values"):
        _kicr(K, L, check_shared_values=True)


def test_kicr_resort_and_value_sync():
    # check_shared_values is on by default, so noisy values on L are rejected; when explicitly
    # disabled (check_shared_values=False), KICR syncs its private copy of L to K's values and
    # re-sorts into K's order, matching the induced subcomplex of K
    rng = np.random.default_rng(8)
    X = rng.random((10, 2))
    idx = np.array([3, 1, 7, 0, 5])
    kw = dict(max_dim=1, max_diameter=10.0)
    K = oin.vr_filtration(X, **kw)
    L_noisy = oin.vr_filtration(X[idx] + 0.1 * rng.standard_normal((5, 2)), **kw)
    with pytest.raises(RuntimeError, match="different values"):
        _kicr(K, L_noisy, vertex_map=idx)
    in_idx = np.zeros(len(X), dtype=bool)
    in_idx[idx] = True
    L_ref = K.induced_subfiltration(in_idx)
    assert _kicr(K, L_noisy, vertex_map=idx, check_shared_values=False) == _kicr(K, L_ref)

    # last-ulp noise that flips two near-tied cells passes check_shared_values and re-sorts cleanly
    K_tie = oin.list_to_filtration([(0, [0], 0.0), (1, [1], 0.0), (2, [2], 0.0),
                                    (3, [0, 1], 1.0), (4, [1, 2], np.nextafter(1.0, 2.0))])
    L_tie = oin.list_to_filtration([(0, [0], 0.0), (1, [1], 0.0), (2, [2], 0.0),
                                    (3, [0, 1], np.nextafter(1.0, 2.0)), (4, [1, 2], 1.0)])
    r_tie = oin.compute_kernel_image_cokernel_reduction(K_tie, L_tie)
    assert [c.value for c in r_tie.fil_L.cells()] == [c.value for c in K_tie.cells()]


def test_kicr_vertex_map_on_cropped_grid():
    rng = np.random.default_rng(3)
    a = rng.random((6, 7))
    crop = a[1:5, 2:6]
    K = oin.freudenthal_filtration(a, max_dim=2)
    L = oin.freudenthal_filtration(crop, max_dim=2)

    # lower-star values are distinct, so a vertex is identified by its value
    k_vertex = {c.value: c.vertices[0] for c in K.cells() if c.dim == 0}
    l_vertices = sorted((c.vertices[0], c.value) for c in L.cells() if c.dim == 0)
    vertex_map = [k_vertex[val] for _, val in l_vertices]

    # different grids: without a map, equal vertex ids are not the same vertex
    with pytest.raises(RuntimeError, match="different grids"):
        _kicr(K, L)

    # reference: the Freudenthal triangulation is translation invariant, so the crop's
    # complex is the subcomplex of the full grid's complex spanned by the crop's vertices
    K_fat = oin.freudenthal_filtration(a, max_dim=2, slim=False)
    in_crop = set(vertex_map)
    L_ref = K_fat.subfiltration(lambda s: all(v in in_crop for v in s.vertices))
    assert _kicr(K, L, vertex_map=vertex_map) == _kicr(K_fat, L_ref)


@pytest.mark.parametrize("shape,crop", [((4,), (slice(1, 3),)), ((6, 6), (slice(1, 4), slice(2, 5)))])
def test_converted_grid_crop_is_partial(shape, crop):
    # a fat Freudenthal crop converted into K's slim encoding lives on K's grid, where it is not
    # complete: its reductions must not detect apparent pairs, which look up cofacets
    # enumerated from the grid
    a = np.random.default_rng(5).random(shape)
    K = oin.freudenthal_filtration(a, max_dim=len(shape))
    L = oin.freudenthal_filtration(a[crop], max_dim=len(shape), slim=False)
    k_vertex = {c.value: c.vertices[0] for c in K.cells() if c.dim == 0}
    vertex_map = [k_vertex[val] for _, val in sorted((c.vertices[0], c.value) for c in L.cells() if c.dim == 0)]
    with pytest.warns(oin.EncodingConversionWarning):
        r = oin.compute_kernel_image_cokernel_reduction(K, L, vertex_map=vertex_map)
    assert type(r.fil_L) is type(K)
    max_dim = len(shape)
    for dualize in (False, True):
        expected = _dgms(oin.reduce(L, dualize=dualize).diagram(L), max_dim)
        for n_threads in (1, 2):
            for apparent in (False, True):
                for compute_v in (False, True):
                    d = oin.reduce(r.fil_L, dualize=dualize, n_threads=n_threads, compute_v=compute_v,
                                   use_apparent_pairs=apparent)
                    assert _dgms(d.diagram(r.fil_L), max_dim) == expected


def test_converted_non_complex_is_rejected():
    # a triangle without one of its edges is not a complex; converting it for KICR must not
    # hide the missing facet
    rng = np.random.default_rng(6)
    K = oin.vr_filtration(rng.random((5, 2)), max_dim=2, max_diameter=10.0)
    assert "Packed" in type(K).__name__
    L = oin.list_to_filtration([(0, [0], 0.0), (1, [1], 0.0), (2, [2], 0.0), (3, [0, 1], 1.0),
                                (4, [1, 2], 1.0), (5, [0, 1, 2], 2.0)])
    with pytest.raises(IndexError):
        oin.reduce(L)
    with pytest.warns(oin.EncodingConversionWarning), pytest.raises(IndexError):
        _kicr(K, L, check_shared_values=False)
    # the same into a slim Freudenthal K (apparent-pair completeness is checked from cell count,
    # so is_subfiltration stays false and missing facets raise IndexError consistently)
    K = oin.freudenthal_filtration(rng.random((3, 3)), max_dim=2)
    t = [c for c in K.cells() if c.dim == 2][0].vertices
    L = oin.list_to_filtration([(0, [t[0]], 0.0), (1, [t[1]], 0.0), (2, [t[2]], 0.0),
                                (3, [t[0], t[1]], 1.0), (4, [t[1], t[2]], 1.0), (5, list(t), 2.0)])
    with pytest.warns(oin.EncodingConversionWarning), pytest.raises(IndexError):
        _kicr(K, L, check_shared_values=False)


def test_kicr_errors():
    rng = np.random.default_rng(4)
    A = rng.random((5, 2))
    AB = np.vstack([A, rng.random((10, 2))])
    kw = dict(max_dim=1, max_diameter=2.0)
    K, L = oin.vr_filtration(AB, **kw), oin.vr_filtration(A, **kw)

    # L has edges that K lacks (K uses a smaller threshold)
    K_sparse = oin.vr_filtration(AB, max_dim=1, max_diameter=0.2)
    with pytest.raises(RuntimeError, match="not a subcomplex"):
        _kicr(K_sparse, L)

    with pytest.raises(ValueError, match="no entry for vertex"):
        _kicr(K, L, vertex_map=[0, 1, 2])
    with pytest.raises(ValueError, match="no entry for vertex"):
        _kicr(K, L, vertex_map=[0, 1, 2], n_threads=4)           # parallel error path
    with pytest.raises(ValueError, match="negative"):
        _kicr(K, L, vertex_map=[0, 1, 2, 3, -1])
    # two vertices of an edge sent to one vertex
    with pytest.raises(ValueError, match="not injective"):
        _kicr(K, L, vertex_map=[0, 1, 2, 3, 3])

    # a map that merges two vertices that share no cell is caught when their cells collide
    iso = dict(max_dim=1, max_diameter=1e-9)        # vertices only
    K_iso, L_iso = oin.vr_filtration(AB, **iso), oin.vr_filtration(A, **iso)
    with pytest.raises(ValueError, match="same cell of K"):
        _kicr(K_iso, L_iso, vertex_map=[0, 1, 2, 3, 3])
    # ... also when the map permutes, which would otherwise trigger the re-sort first
    with pytest.raises(ValueError, match="same cell of K"):
        _kicr(K_iso, L_iso, vertex_map=[4, 1, 2, 3, 1])
    # ... and up front with check_vertex_map
    with pytest.raises(ValueError, match="not injective"):
        _kicr(K_iso, L_iso, vertex_map=[0, 1, 2, 3, 3], check_vertex_map=True)
    with pytest.raises(ValueError, match="not a vertex"):
        _kicr(K, L, vertex_map=[0, 1, 2, 3, 100], check_vertex_map=True)

    with pytest.raises(TypeError, match="vertex_map"):
        _kicr(K, L, vertex_map=[0.0, 1.0, 2.0, 3.0, 4.0])

    # K and L must agree on the filtration direction
    cells = [oin.Simplex([0], 0.0), oin.Simplex([1], 0.0), oin.Simplex([0, 1], 1.0)]
    with pytest.raises(RuntimeError, match="same negate"):
        _kicr(oin.Filtration(cells), oin.Filtration(cells, negate=True))

    # cubes: no vertex relabelling
    a = rng.random((4, 4))
    K_cube = oin.cube_filtration(a)
    with pytest.raises(ValueError, match="only for simplicial"):
        _kicr(K_cube, K_cube, vertex_map=list(range(16)))


def test_kicr_check_shared_values():
    rng = np.random.default_rng(5)
    A = rng.random((5, 2))
    AB = np.vstack([A, rng.random((5, 2))])
    kw = dict(max_dim=1, max_diameter=10.0)
    K = oin.vr_filtration(AB, **kw)
    L_scaled = oin.vr_filtration(2.0 * A, **kw)     # same cells, different values

    # on by default: rejects mismatched values (including B stacked second without vertex_map)
    with pytest.raises(RuntimeError, match="different values"):
        _kicr(K, L_scaled)
    pts_b = np.array([[0.0, 0.0], [1.0, 0.0]])
    K_second = oin.vr_filtration(np.vstack([np.array([[0.0, 0.0], [0.1, 0.0], [5.0, 5.0]]), pts_b]), **kw)
    L_second = oin.vr_filtration(pts_b, **kw)
    with pytest.raises(RuntimeError, match="different values"):
        _kicr(K_second, L_second)

    L = oin.vr_filtration(A, **kw)
    assert _kicr(K, L_scaled, check_shared_values=False) == _kicr(K, L)
    assert _kicr(K, L, check_shared_values=True) == _kicr(K, L)

    # last-ulp noise within tolerance is accepted and synced to K's exact values
    L_ulp = oin.vr_filtration(A, **kw)
    vals_ulp = [L_ulp.cell_value_by_sorted_id(i) for i in range(L_ulp.size())]
    vals_ulp[-1] = np.nextafter(vals_ulp[-1], np.inf)
    L_ulp.set_values(vals_ulp)
    r_ulp = oin.compute_kernel_image_cokernel_reduction(K, L_ulp)
    L2K = r_ulp.sorted_L_to_sorted_K()
    for i in range(r_ulp.fil_L.size()):
        assert r_ulp.fil_L.cell_value_by_sorted_id(i) == K.cell_value_by_sorted_id(int(L2K[i]))

    # +-inf and NaN mismatches are rejected; identical -inf (as on mapping cylinders) is accepted
    K_inf = oin.Filtration([oin.Simplex([0], -np.inf), oin.Simplex([1], 0.5)])
    assert _kicr(K_inf, oin.Filtration([oin.Simplex([0], -np.inf)])) is not None
    with pytest.raises(RuntimeError, match="different values"):
        _kicr(K_inf, oin.Filtration([oin.Simplex([0], 0.0)]))
    with pytest.raises(RuntimeError, match="different values"):
        _kicr(K_inf, oin.Filtration([oin.Simplex([0], np.inf)]))
    with pytest.raises(RuntimeError, match="different values"):
        _kicr(K_inf, oin.Filtration([oin.Simplex([0], np.nan)]))

    # superlevel (negate=True) check and sync
    g = rng.random((4, 4))
    K_sup = oin.freudenthal_filtration(g, negate=True)
    mask_sup = np.zeros(16, dtype=bool)
    mask_sup[:6] = True
    L_sup = K_sup.induced_subfiltration(mask_sup)
    assert _kicr(K_sup, L_sup) is not None
    L_sup_bad = oin.freudenthal_filtration(g + 1.0, negate=True).induced_subfiltration(mask_sup)
    with pytest.raises(RuntimeError, match="different values"):
        _kicr(K_sup, L_sup_bad)
    assert _kicr(K_sup, L_sup_bad, check_shared_values=False) == _kicr(K_sup, L_sup)

    # float32 tolerance and value sync
    if hasattr(oin._oineus, "_f32"):
        A32 = A.astype(np.float32)
        AB32 = AB.astype(np.float32)
        K32 = oin.vr_filtration(AB32, **kw)
        L32 = oin.vr_filtration(A32, **kw)
        vals32 = np.array([L32.cell_value_by_sorted_id(i) for i in range(L32.size())], dtype=np.float32)
        vals32[-1] = np.nextafter(vals32[-1], np.float32(np.inf))
        L32.set_values(vals32)
        r32 = oin.compute_kernel_image_cokernel_reduction(K32, L32)
        L2K32 = r32.sorted_L_to_sorted_K()
        for i in range(r32.fil_L.size()):
            assert r32.fil_L.cell_value_by_sorted_id(i) == K32.cell_value_by_sorted_id(int(L2K32[i]))
        L32_bad = oin.vr_filtration((2.0 * A).astype(np.float32), **kw)
        with pytest.raises(RuntimeError, match="different values"):
            _kicr(K32, L32_bad)


def test_relative_diagrams_packed_on_different_point_counts():
    rng = np.random.default_rng(6)
    X = rng.random((12, 2))
    kw = dict(max_dim=2, max_diameter=0.6)
    fil, rel = oin.vr_filtration(X, **kw), _with_bits(oin.vr_filtration(X[:5], **kw), 3)
    assert _packed_bits(fil) != _packed_bits(rel)
    fil_fat, rel_fat = oin.vr_filtration(X, packed=False, **kw), oin.vr_filtration(X[:5], packed=False, **kw)

    expected = _dgms(oin.compute_relative_diagrams(fil_fat, rel_fat), 2)
    assert _dgms(oin.compute_relative_diagrams(fil, rel), 2) == expected

    # the same subcomplex, built from permuted points and relabelled back
    perm = np.array([3, 0, 4, 1, 2])
    rel_perm = oin.vr_filtration(X[perm], **kw)
    assert _dgms(oin.compute_relative_diagrams(fil, rel_perm, vertex_map=perm), 2) == expected

    # rel has edges that fil lacks (rel uses a larger threshold)
    with pytest.raises(RuntimeError, match="not a subcomplex"):
        oin.compute_relative_diagrams(fil, oin.vr_filtration(X[:5], max_dim=2, max_diameter=2.0))

    # a map that merges vertices sharing no cell of rel (rel has no edges here)
    rel_vertices = oin.vr_filtration(X[:3], max_dim=1, max_diameter=1e-9)
    with pytest.raises(ValueError, match="not injective"):
        oin.compute_relative_diagrams(fil, rel_vertices, vertex_map=[0, 1, 1])


def test_min_filtration_and_induced_matching_reject_different_complexes():
    # same size, different complexes: edge [0, 1] vs edge [0, 2]
    f1 = oin.list_to_filtration([(0, [0], 0.0), (1, [1], 0.0), (2, [2], 0.0), (3, [0, 1], 1.0)])
    f2 = oin.list_to_filtration([(0, [0], 0.0), (1, [1], 0.0), (2, [2], 0.0), (3, [0, 2], 1.0)])
    with pytest.raises(RuntimeError, match="same complex"):
        oin.min_filtration(f1, f2)
    with pytest.raises(RuntimeError, match="same complex"):
        oin.min_filtration(f1, f2, with_indices=True)
    with pytest.raises(RuntimeError, match="same complex"):
        oin.get_induced_matching(f1, f2)

    # grid filtrations on different grids of the same size: equal vertex ids are not the
    # same vertex, so this is an error rather than a silent mismatch
    rng = np.random.default_rng(9)
    g1 = oin.freudenthal_filtration(rng.random((4, 6)), max_dim=2)
    g2 = oin.freudenthal_filtration(rng.random((6, 4)), max_dim=2)
    assert g1.size() == g2.size()
    with pytest.raises(RuntimeError, match="different grids"):
        oin.min_filtration(g1, g2)
    with pytest.raises(RuntimeError, match="different grids"):
        oin.get_induced_matching(g1, g2)

    # the same complex with larger values is fine
    f3 = oin.list_to_filtration([(0, [0], 0.0), (1, [1], 0.0), (2, [2], 0.0), (3, [0, 1], 2.0)])
    assert oin.min_filtration(f1, f3).size() == 4
    assert len(oin.get_induced_matching(f3, f1)) >= 1


def _cell_set(fil):
    return sorted((tuple(c.vertices), round(c.value, 12)) for c in fil.cells())


def test_induced_subfiltration_vr_is_vr_of_the_subset():
    rng = np.random.default_rng(11)
    X = rng.random((30, 2))
    kw = dict(max_dim=2, max_diameter=0.4)
    K = oin.vr_filtration(X, **kw)
    in_A = np.zeros(30, dtype=bool)
    in_A[:12] = True
    L = K.induced_subfiltration(in_A)
    assert type(L) is type(K)
    assert _cell_set(L) == _cell_set(oin.vr_filtration(X[:12], **kw))
    assert _cell_set(K.induced_subfiltration(in_A.tolist(), n_threads=4)) == _cell_set(L)
    # strided masks: a column of a 2-D array, and a negative stride
    mask2d = np.zeros((30, 2), dtype=bool)
    mask2d[:, 0] = in_A
    assert _cell_set(K.induced_subfiltration(mask2d[:, 0])) == _cell_set(L)
    assert _cell_set(K.induced_subfiltration(np.ascontiguousarray(in_A[::-1])[::-1])) == _cell_set(L)
    # restricted from K: same encoding, same values, and K's order on ties, so KICR needs no
    # re-encoding or re-sorting
    in_K = np.asarray(K.sorted_ids_by_raw_uids(L.raw_uids()))
    assert np.all(in_K >= 0) and np.all(np.diff(in_K) > 0)
    assert _kicr(K, L) == _kicr(oin.vr_filtration(X, packed=False, **kw),
                                oin.vr_filtration(X[:12], packed=False, **kw))

    with pytest.raises(ValueError, match="no entry for vertex"):
        K.induced_subfiltration(in_A[:10])
    with pytest.raises(TypeError):
        K.induced_subfiltration(np.arange(30))              # not a mask

    # no vertices: an empty filtration with the usual empty dimension ranges
    empty = K.induced_subfiltration(np.zeros(30, dtype=bool))
    assert empty.size() == 0 and list(empty.dim_first) == [0] and list(empty.dim_last) == [-1]


def test_induced_subfiltration_grids():
    rng = np.random.default_rng(12)
    a = rng.random((5, 6))
    # vertex ids are C-order linear indices of the grid points
    in_crop = np.zeros(a.shape, dtype=bool)
    in_crop[1:4, 2:5] = True
    in_crop = in_crop.ravel()
    for name, build in (("freudenthal", oin.freudenthal_filtration), ("cube", oin.cube_filtration)):
        K = build(a)
        L = K.induced_subfiltration(in_crop)
        vertex_values = sorted(c.value for c in L.cells() if c.dim == 0)
        assert vertex_values == sorted(a[1:4, 2:5].ravel().tolist()), name
        crop_fil = build(a[1:4, 2:5])
        assert L.size() == crop_fil.size(), name
        assert sorted(c.value for c in L.cells()) == sorted(c.value for c in crop_fil.cells()), name
        assert L.size() == K.induced_subfiltration(in_crop, n_threads=3).size()


def _one_conversion_warning(record):
    # exactly one EncodingConversionWarning, reported at the caller (this file)
    ours = [w for w in record if issubclass(w.category, oin.EncodingConversionWarning)]
    assert len(ours) == 1
    assert ours[0].filename == __file__


def _matching(m):
    return {d: sorted((k.birth, k.death, v.birth, v.death) for k, v in pairs.items())
            for d, pairs in m.items()}


def test_mixed_cell_types_are_converted_with_a_warning():
    import warnings
    rng = np.random.default_rng(13)
    A = rng.random((8, 2))
    AB = np.vstack([A, rng.random((12, 2))])
    kw = dict(max_dim=2, max_diameter=0.5)
    K_fat, L_fat = oin.vr_filtration(AB, packed=False, **kw), oin.vr_filtration(A, packed=False, **kw)
    K_p, L_p = oin.vr_filtration(AB, **kw), oin.vr_filtration(A, **kw)
    expected = _kicr(K_fat, L_fat)
    for K, L in ((K_p, L_fat), (K_fat, L_p)):
        with pytest.warns(oin.EncodingConversionWarning) as record:
            assert _kicr(K, L) == expected
        _one_conversion_warning(record)
    # the class constructor itself stays strict: conversions go through the facade, which warns
    with pytest.raises(TypeError):
        oin.KerImCokReduced(K_fat, L_p, oin.KICRParams())
    with pytest.warns(oin.EncodingConversionWarning):
        r = oin.compute_kernel_image_cokernel_reduction(K_p, L_fat, oin.KICRParams())
    assert type(r.fil_L) is type(K_p)                       # the reduction's own converted copy

    # 128-bit K, 64-bit L: 100 points need 7 bits, 10 fields of 7 bits do not fit 64
    X = rng.random((100, 2))
    kw128 = dict(max_dim=9, max_diameter=0.12)
    K128, L64 = oin.vr_filtration(X, **kw128), oin.vr_filtration(X[:50], **kw128)
    assert type(K128).__name__ == "_PackedSimplexFiltration_128"
    assert type(L64).__name__ == "_PackedSimplexFiltration_64"
    K128_fat, L64_fat = oin.vr_filtration(X, packed=False, **kw128), oin.vr_filtration(X[:50], packed=False, **kw128)
    expected128 = _kicr(K128_fat, L64_fat)
    for K, L in ((K128, L64), (K128, L64_fat), (K128_fat, L64)):
        with pytest.warns(oin.EncodingConversionWarning) as record:
            assert _kicr(K, L) == expected128
        _one_conversion_warning(record)
    with pytest.warns(oin.EncodingConversionWarning):           # parallel conversion
        assert _kicr(K128, L64, n_threads=4) == expected128
    in_50 = np.zeros(100, dtype=bool)
    in_50[:50] = True
    L128 = K128.induced_subfiltration(in_50)                       # packed-128 L into a fat K
    with pytest.warns(oin.EncodingConversionWarning):
        assert _kicr(K128_fat, L128) == expected128
    # packed-128 L into a packed-64 K: 60 points need 6 bits, 10 fields of 6 fit 64
    K64 = oin.vr_filtration(X[:60], **kw128)
    assert type(K64).__name__ == "_PackedSimplexFiltration_64"
    L128_small = oin._oineus._convert_filtration(L64, K128)
    assert type(L128_small).__name__ == "_PackedSimplexFiltration_128"
    with pytest.warns(oin.EncodingConversionWarning):
        assert _kicr(K64, L128_small) == _kicr(oin.vr_filtration(X[:60], packed=False, **kw128), L64_fat)

    # relative diagrams, min_filtration, induced matching
    with pytest.warns(oin.EncodingConversionWarning) as record:
        rel = _dgms(oin.compute_relative_diagrams(K_p, L_fat), 2)
    _one_conversion_warning(record)
    assert rel == _dgms(oin.compute_relative_diagrams(K_fat, L_fat), 2)
    K_fat_up = oin.vr_filtration(AB + 0.0, packed=False, **kw)
    K_fat_up.set_values([2.0 * c.value for c in K_fat_up.cells()])
    with pytest.warns(oin.EncodingConversionWarning) as record:
        mn = oin.min_filtration(K_p, K_fat_up)
    _one_conversion_warning(record)
    assert sorted(c.value for c in mn.cells()) == sorted(c.value for c in K_fat.cells())
    with pytest.warns(oin.EncodingConversionWarning) as record:
        m = _matching(oin.get_induced_matching(K_fat_up, K_p))
    _one_conversion_warning(record)
    assert m == _matching(oin.get_induced_matching(K_fat_up, K_fat))

    # a permuting vertex_map through a conversion: packed K, fat L on a permuted subsample;
    # the converted copy of L is re-sorted into K's order
    idx = rng.permutation(len(AB))[:7]
    L_perm = oin.vr_filtration(AB[idx], packed=False, **kw)
    in_idx = set(int(i) for i in idx)
    L_ref = K_fat.subfiltration(lambda c: all(v in in_idx for v in c.vertices))
    with pytest.warns(oin.EncodingConversionWarning) as record:
        assert _kicr(K_p, L_perm, vertex_map=idx) == _kicr(K_fat, L_ref)
    _one_conversion_warning(record)

    # Freudenthal K with a fat L on the same grid
    a = rng.random((5, 6))
    K_fr, K_fr_fat = oin.freudenthal_filtration(a, max_dim=2), oin.freudenthal_filtration(a, max_dim=2, slim=False)
    in_crop = np.zeros(a.shape, dtype=bool)
    in_crop[1:4, 2:5] = True
    L_fr_fat = K_fr_fat.induced_subfiltration(in_crop.ravel())
    expected_fr = _kicr(K_fr_fat, L_fr_fat)
    with pytest.warns(oin.EncodingConversionWarning):
        assert _kicr(K_fr, L_fr_fat) == expected_fr
    with pytest.warns(oin.EncodingConversionWarning):
        assert _kicr(K_fr_fat, K_fr.induced_subfiltration(in_crop.ravel())) == expected_fr

    # conversion with a vertex_map: a fat Freudenthal L on the crop itself, relabelled into
    # the full grid while it is converted
    L_crop_fat = oin.freudenthal_filtration(a[1:4, 2:5], max_dim=2, slim=False)
    vertex_map = np.flatnonzero(in_crop.ravel())             # crop vertex v -> grid vertex
    with pytest.warns(oin.EncodingConversionWarning):
        assert _kicr(K_fr, L_crop_fat, vertex_map=vertex_map) == expected_fr
    with pytest.warns(oin.EncodingConversionWarning):
        assert _kicr(K_fr, L_crop_fat, vertex_map=vertex_map, check_vertex_map=True) == expected_fr
    with pytest.warns(oin.EncodingConversionWarning):          # the reverse: slim crop into fat K
        L_crop_slim = oin.freudenthal_filtration(a[1:4, 2:5], max_dim=2)
        assert _kicr(K_fr_fat, L_crop_slim, vertex_map=vertex_map) == expected_fr
    with pytest.warns(oin.EncodingConversionWarning) as record:
        rel = _dgms(oin.compute_relative_diagrams(K_fr, L_crop_fat, vertex_map=vertex_map), 2)
    _one_conversion_warning(record)
    assert rel == _dgms(oin.compute_relative_diagrams(K_fr_fat, L_fr_fat), 2)

    # strict mode through the warnings filter
    with warnings.catch_warnings():
        warnings.simplefilter("error", oin.EncodingConversionWarning)
        with pytest.raises(oin.EncodingConversionWarning):
            _kicr(K_p, L_fat)


def test_fat_uid_capacity():
    # vertex sets the fat uid cannot encode are rejected instead of aliasing another cell
    import itertools
    a = 2 ** 60
    # the review's example: L's edge mapped to [3a, 6a] is not in K, but its rank overflowed
    # into the size tag and matched K's edge [a, 2a]
    K = oin.Filtration([oin.Simplex(0, [a], 0.0), oin.Simplex(1, [2 * a], 0.0),
                        oin.Simplex(2, [3 * a], 0.0), oin.Simplex(3, [6 * a], 0.0),
                        oin.Simplex(4, [a, 2 * a], 1.0)])
    L = oin.list_to_filtration([(0, [0], 0.0), (1, [1], 0.0), (2, [0, 1], 1.0)])
    with pytest.raises(RuntimeError, match="not a subcomplex"):
        _kicr(K, L, vertex_map=[3 * a, 6 * a])

    def closure(top):
        return [np.array(list(itertools.combinations(top, q + 1)), dtype=np.int64)
                for q in range(len(top))]

    # a 4-simplex on ids near 1e8 (beyond about 7.6e7), and 15 vertices
    for top in (range(10**8 - 5, 10**8), range(15)):
        with pytest.raises(RuntimeError, match="cannot encode"):
            oin._oineus._filtration_from_arrays(closure(list(top)), None, n_threads=1)
    assert oin._oineus._filtration_from_arrays(closure(range(7 * 10**7 - 5, 7 * 10**7)), None,
                                               n_threads=1).size() == 31

    # Cech labels near 2^62: edges fit, triangles do not
    pts = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    b = 2 ** 62
    assert oin.cech_filtration(pts, max_dim=1, vertex_ids=np.array([b, b + 1, b + 2])).size() == 6
    with pytest.raises(RuntimeError, match="cannot encode"):
        oin.cech_filtration(pts, max_dim=2, vertex_ids=np.array([b, b + 1, b + 2]))


def test_packed_cells_beyond_the_fat_uid():
    # a packed VR filtration holds simplices with more than 14 vertices; their Python uid
    # (the fat encoding) does not exist, everything else works
    import pickle
    pts = np.random.default_rng(0).random((17, 2))
    K = oin.vr_filtration(pts, max_dim=16, max_diameter=10.0)
    assert "Packed" in type(K).__name__ and K.size() == 2 ** 17 - 1
    top = K.cell(K.size() - 1)
    assert len(top.vertices) == 17
    with pytest.raises(ValueError, match="no uid"):
        top.uid
    with pytest.raises(ValueError, match="no uid"):
        top.boundary()
    # nor can it be a factor of a product cell (keywords select the overloads taking cells)
    p = oin.Simplex([100], 0.0)
    for factor, other in ((top, p), (top.combinatorial_cell, p.combinatorial_cell)):
        with pytest.raises(ValueError, match="a factor has no uid"):
            oin.ProdSimplex(cell_1=factor, cell_2=other, value=1.0)
        with pytest.raises(ValueError, match="a factor has no uid"):
            oin.ProdSimplex(cell_1=other, cell_2=factor, value=1.0)
    # nor be restored as one from a pickle state
    prod_type = type(oin.ProdSimplex(cell_1=p, cell_2=p, value=1.0).combinatorial_cell)
    with pytest.raises(ValueError, match="a factor has no uid"):
        prod_type.__new__(prod_type).__setstate__((0, top.combinatorial_cell, p.combinatorial_cell))
    small = K.cell(K.size_in_dimension(0) + 1)
    assert K.sorted_id_by_uid(small.uid) == small.sorted_id
    K2 = pickle.loads(pickle.dumps(K))
    assert K2.raw_uids() == K.raw_uids()
    # a fat filtration of the same cells cannot be built
    with pytest.raises(RuntimeError, match="cannot encode"):
        oin.Filtration(K.cells())
    # the packed boundary of every cell above the fat limit is the set of its facets
    first = sum(K.size_in_dimension(d) for d in range(13))
    sorted_id = {tuple(K.cell(i).vertices): i for i in range(first, K.size())}
    bdry = K.boundary_matrix()
    for i in range(first + K.size_in_dimension(13), K.size()):
        vs = tuple(K.cell(i).vertices)
        assert sorted(bdry[i]) == sorted(sorted_id[f] for f in itertools.combinations(vs, len(vs) - 1))


@pytest.mark.parametrize("dualize", [False, True])
def test_packed_reduction_beyond_the_fat_uid(dualize):
    # the full simplex on 17 points at one distance, up to dimension 16, where no cell above
    # dimension 13 has a fat uid: exact diagrams, 16 finite H0 bars [0, 1) and one essential
    K = oin.vr_filtration(1.0 - np.eye(17), from_pwdists=True, max_dim=16, max_diameter=10.0)
    assert "Packed" in type(K).__name__ and K.size() == 2 ** 17 - 1
    dcmp = oin.Decomposition(K, dualize)
    dcmp.reduce(oin.ReductionParams())
    dgm = dcmp.diagram(K, include_inf_points=True)
    h0 = dgm.in_dimension(0)
    assert len(h0) == 17 and np.isinf(h0[:, 1]).sum() == 1
    assert np.all(h0[:, 0] == 0.0) and np.all(h0[np.isfinite(h0[:, 1]), 1] == 1.0)
    for d in range(1, 17):
        assert len(dgm.in_dimension(d)) == 0, d


def test_uncombinable_cell_types():
    rng = np.random.default_rng(14)
    a = rng.random((4, 5))
    with pytest.raises(TypeError, match="cannot combine a 2D cubical filtration with a 2D slim Freudenthal filtration"):
        _kicr(oin.cube_filtration(a), oin.freudenthal_filtration(a))
    X = rng.random((10, 2))
    with pytest.raises(TypeError, match="cannot combine a float64 .* with a float32"):
        oin.min_filtration(oin.vr_filtration(X, max_dim=1), oin.vr_filtration(X.astype(np.float32), max_dim=1))
    with pytest.raises(TypeError, match="expected an oineus.Filtration, got ndarray"):
        oin.compute_kernel_image_cokernel_reduction(X, X)
    with pytest.raises(TypeError, match="expected an oineus.Filtration, got ndarray"):
        oin.TopologyOptimizer(X)
    # a fat L whose vertex ids do not fit K's packing cannot be one of K's cells
    K = oin.vr_filtration(X, max_dim=1)
    L = oin.list_to_filtration([(0, [1 << 40], 0.0)])
    with pytest.warns(oin.EncodingConversionWarning, match="copying the fat simplicial filtration into a 64-bit packed simplicial filtration"):
        with pytest.raises(RuntimeError, match="cannot convert"):
            _kicr(K, L)
    # after a conversion applied the vertex_map, errors say the cells are in K's numbering
    # and say "Check vertex_map" rather than the contradictory "pass vertex_map otherwise"
    L_two = oin.list_to_filtration([(0, [0], 0.0), (1, [1], 0.0)])
    with pytest.warns(oin.EncodingConversionWarning):
        with pytest.raises(RuntimeError) as exc_info:
            _kicr(K, L_two, vertex_map=[0, 1000])
    assert "relabelled through vertex_map first" in str(exc_info.value)
    assert "Check vertex_map" in str(exc_info.value)
    assert "pass vertex_map otherwise" not in str(exc_info.value)
    # a fat uid records at most 14 vertices: a larger packed simplex has no fat form
    big = oin.vr_filtration(rng.random((17, 2)) * 1e-3, max_dim=16, max_diameter=1.0)
    assert type(big).__name__ == "_PackedSimplexFiltration_128"
    with pytest.warns(oin.EncodingConversionWarning):
        with pytest.raises(RuntimeError, match="cannot convert"):
            oin.min_filtration(oin.vr_filtration(rng.random((3, 2)), max_dim=1, packed=False), big)


def test_min_filtration_preserves_subfiltrations_and_missing_dims():
    rng = np.random.default_rng(15)
    K = oin.vr_filtration(rng.random((4, 2)), max_dim=2, max_diameter=10.0, packed=False)

    # missing intermediate dimension (vertices + triangles, no edges)
    S_gap = K.subfiltration(lambda c: c.dim != 1)
    M_gap = oin.min_filtration(S_gap, S_gap)
    M_gap_idx, _, _ = oin.min_filtration(S_gap, S_gap, with_indices=True)
    assert M_gap.size() == M_gap_idx.size() == S_gap.size()
    assert _dgms(oin.reduce(M_gap).diagram(M_gap), 2) == _dgms(oin.reduce(S_gap).diagram(S_gap), 2)

    # missing dimension 0 (edges + triangles, no vertices: dim_last(0) == -1)
    S_no0 = K.subfiltration(lambda c: c.dim >= 1)
    M_no0 = oin.min_filtration(S_no0, S_no0)
    for n_threads in (1, 2):
        for dualize in (False, True):
            d_s = oin.reduce(S_no0, n_threads=n_threads, dualize=dualize)
            d_m = oin.reduce(M_no0, n_threads=n_threads, dualize=dualize)
            assert _dgms(d_m.diagram(M_no0), 2) == _dgms(d_s.diagram(S_no0), 2)
    assert M_no0.boundary_matrix() == S_no0.boundary_matrix()
    assert any(len(col) > 0 for col in M_no0.boundary_matrix())

    # missing facet (all dims present, edge [0, 1] dropped)
    S_open = K.subfiltration(lambda c: list(c.vertices) != [0, 1])
    M_open = oin.min_filtration(S_open, S_open)
    assert _dgms(oin.reduce(M_open).diagram(M_open), 2) == _dgms(oin.reduce(S_open).diagram(S_open), 2)

    # incomplete grid crops where is_subfiltration is False must still disable apparent-pair
    # shortcuts (has_complete_grid_geometry() == False)
    dom = oin.GridDomain_2D(3, 3)
    c_v0 = oin.Cube_2D(anchor_vertex=[0, 0], spanning_dims=[], domain=dom, value=0.0)
    c_v1 = oin.Cube_2D(anchor_vertex=[1, 0], spanning_dims=[], domain=dom, value=0.1)
    c_e01 = oin.Cube_2D(anchor_vertex=[0, 0], spanning_dims=[0], domain=dom, value=0.5)
    cube_crop = oin.Filtration([c_v0, c_v1, c_e01])
    cube_min = oin.min_filtration(cube_crop, cube_crop)
    for dualize in (False, True):
        ref = _dgms(oin.reduce(cube_min, n_threads=1, dualize=dualize, use_apparent_pairs=False).diagram(cube_min), 1)
        par = _dgms(oin.reduce(cube_min, n_threads=2, dualize=dualize, use_apparent_pairs=True).diagram(cube_min), 1)
        assert par == ref

    fr_full = oin.freudenthal_filtration(rng.random((4, 4)), max_dim=2)
    fat_crop = oin.Filtration([oin.Simplex([0], 0.0), oin.Simplex([1], 0.1), oin.Simplex([5], 0.2),
                               oin.Simplex([0, 1], 0.3), oin.Simplex([1, 5], 0.4), oin.Simplex([0, 5], 0.5),
                               oin.Simplex([0, 1, 5], 0.6)])
    with pytest.warns(oin.EncodingConversionWarning):
        r_crop = oin.compute_kernel_image_cokernel_reduction(fr_full, fat_crop,
                                                             params=oin.KICRParams(check_shared_values=False))
    for dualize in (False, True):
        ref = _dgms(oin.reduce(r_crop.fil_L, n_threads=1, dualize=dualize, use_apparent_pairs=False).diagram(r_crop.fil_L), 2)
        par = _dgms(oin.reduce(r_crop.fil_L, n_threads=2, dualize=dualize, use_apparent_pairs=True).diagram(r_crop.fil_L), 2)
        assert par == ref


def test_mapping_cylinder_checks_freudenthal_grids_and_subcomplex():
    rng = np.random.default_rng(16)
    v0 = oin.CombinatorialSimplex(1000, [1000])
    v1 = oin.CombinatorialSimplex(1001, [1001])

    g_full = oin.freudenthal_filtration(np.array([0.5, 0.8, 1.0, 2.0]))
    g_crop = oin.freudenthal_filtration(np.array([0.8, 1.0]))
    with pytest.raises(RuntimeError, match="different grids"):
        oin.mapping_cylinder(g_crop, g_full, v0, v1)

    g_4x6 = oin.freudenthal_filtration(rng.random((4, 6)), max_dim=2)
    g_6x4 = oin.freudenthal_filtration(rng.random((6, 4)), max_dim=2)
    with pytest.raises(RuntimeError, match="different grids"):
        oin.mapping_cylinder(g_4x6, g_6x4, v0, v1)

    # default-constructed empty cubical filtration domain is zero-initialized
    assert list(oin._oineus._CubeFiltration_2D([]).domain.shape) == [0, 0]

    # differentiable mapping_cylinder_filtration rejects mismatched slim Freudenthal grids too
    try:
        import torch
        import oineus.diff as od
    except ImportError:
        torch = None
    if torch is not None:
        df_crop = od.freudenthal_filtration(torch.tensor([0.8, 1.0], dtype=torch.float64), slim=True)
        df_full = od.freudenthal_filtration(torch.tensor([0.5, 0.8, 1.0, 2.0], dtype=torch.float64), slim=True)
        with pytest.raises(RuntimeError, match="different grids"):
            od.mapping_cylinder_filtration(df_crop, df_full, v0, v1)

    # non-subcomplex gives a clear RuntimeError instead of a bare uid IndexError
    f_dom = oin.list_to_filtration([(0, [0], 0.0), (1, [1], 0.0), (2, [0, 1], 1.0)])
    f_cod = oin.list_to_filtration([(0, [0], 0.0), (1, [1], 0.0)])
    with pytest.raises(RuntimeError, match="not a subcomplex"):
        oin.mapping_cylinder(f_dom, f_cod, v0, v1)

    # multiply_filtration and mapping_cylinder preserve subfiltration state (missing dims/facets)
    K = oin.vr_filtration(rng.random((4, 2)), max_dim=2, max_diameter=10.0, packed=False)
    S_gap = K.subfiltration(lambda c: c.dim != 1)
    S_open = K.subfiltration(lambda c: list(c.vertices) != [0, 1])
    P_gap = oin.multiply_filtration(S_gap, v0)
    assert P_gap.size() == S_gap.size()
    P_open = oin.multiply_filtration(S_open, v0)
    C_open = oin.mapping_cylinder(S_open, S_open, v0, v1)
    assert oin.reduce(P_open).diagram(P_open) is not None
    assert oin.reduce(C_open).diagram(C_open) is not None


def test_reset_ids_to_sorted_ids_on_subfiltrations():
    rng = np.random.default_rng(17)
    mask_vr = np.zeros(10, dtype=bool)
    mask_vr[:4] = True
    mask_grid = np.zeros(16, dtype=bool)
    mask_grid[:6] = True
    for fil in (
        oin.vr_filtration(rng.random((10, 2)), max_dim=2, packed=False).induced_subfiltration(mask_vr),
        oin.vr_filtration(rng.random((10, 2)), max_dim=2, packed=True).induced_subfiltration(mask_vr),
        oin.freudenthal_filtration(rng.random((4, 4))).induced_subfiltration(mask_grid),
        oin.cube_filtration(rng.random((4, 4))).induced_subfiltration(mask_grid),
    ):
        fil.reset_ids_to_sorted_ids()
        assert list(fil.sorting_permutation()) == list(range(fil.size()))
        assert list(fil.inv_sorting_permutation()) == list(range(fil.size()))
        assert [fil.id_by_sorted_id(i) for i in range(fil.size())] == list(range(fil.size()))
        assert [fil.sorted_id_by_id(i) for i in range(fil.size())] == list(range(fil.size()))
        assert [c.id for c in fil.cells()] == list(range(fil.size()))


def test_packed_setstate_rejects_invalid_or_narrow_bit_widths():
    rng = np.random.default_rng(18)
    K64 = oin.vr_filtration(rng.random((5, 2)), max_dim=0)
    K128 = oin.vr_filtration(rng.random((17, 2)) * 1e-3, max_dim=16, max_diameter=1e-9)
    assert type(K64).__name__ == "_PackedSimplexFiltration_64"
    assert type(K128).__name__ == "_PackedSimplexFiltration_128"
    K64_empty = K64.without_cells(list(range(K64.size())))
    assert K64_empty.size() == 0

    for K in (K64, K128):
        base_state = list(K.__getstate__())
        for bad_bits, exc in ((0, ValueError), (-3, ValueError), (64, ValueError),
                              (1, RuntimeError), (2, RuntimeError)):
            st = list(base_state)
            st[-1] = bad_bits
            obj = type(K).__new__(type(K))
            with pytest.raises(exc):
                obj.__setstate__(tuple(st))

    # empty packed filtration must also reject invalid geom.bits up front
    empty_state = list(K64_empty.__getstate__())
    for bad_bits in (0, -3, 64, 128):
        st = list(empty_state)
        st[-1] = bad_bits
        obj = type(K64_empty).__new__(type(K64_empty))
        with pytest.raises(ValueError):
            obj.__setstate__(tuple(st))
