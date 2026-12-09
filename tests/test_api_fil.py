import pickle

import pytest

import oineus as oin


def _make_simplex_filtration():
    v0 = oin.Simplex([0], 0.0)
    v1 = oin.Simplex([1], 0.1)
    v2 = oin.Simplex([2], 0.2)
    v3 = oin.Simplex([3], 0.3)

    e01 = oin.Simplex([0, 1], 0.4)
    e02 = oin.Simplex([0, 2], 0.5)
    e03 = oin.Simplex([0, 3], 0.6)
    e12 = oin.Simplex([1, 2], 0.7)
    e13 = oin.Simplex([1, 3], 0.8)
    e23 = oin.Simplex([2, 3], 0.9)

    t012 = oin.Simplex([0, 1, 2], 1.0)
    t013 = oin.Simplex([0, 1, 3], 1.1)
    t023 = oin.Simplex([0, 2, 3], 1.2)
    t123 = oin.Simplex([1, 2, 3], 1.3)

    tet = oin.Simplex([0, 1, 2, 3], 1.4)

    simplices = [v0, v1, v2, v3, e01, e02, e03, e12, e13, e23, t012, t013, t023, t123, tet]
    return oin.Filtration(simplices, negate=False, n_threads=1)


def test_filtration_dispatches_on_cell_type():
    # oin.Filtration(cells) is a facade that dispatches on the fat cell type: a list of
    # Simplex builds the simplicial filtration, a list of Cube_ND builds the cubical one,
    # ProdSimplex the product one. isinstance(x, oin.Filtration) is true for any filtration
    # the library produces (incl. factory-built ones whose concrete type is internal).
    import numpy as np

    fs = oin.Filtration([oin.Simplex([0], 0.0), oin.Simplex([1], 0.0), oin.Simplex([0, 1], 1.0)])
    assert type(fs).__name__ == "_Filtration"
    assert isinstance(fs, oin.Filtration)

    dom = oin.GridDomain_2D(2, 2)
    cubes = [oin.Cube_2D(anchor_vertex=[0, 0], spanning_dims=[], domain=dom, value=0.0),
             oin.Cube_2D(anchor_vertex=[0, 0], spanning_dims=[0], domain=dom, value=0.5)]
    fc = oin.Filtration(cubes)
    assert type(fc).__name__ == "_CubeFiltration_2D"
    assert isinstance(fc, oin.Filtration)

    fp = oin.Filtration([oin.ProdSimplex(oin.Simplex([0], 0.0), oin.Simplex([1], 0.1), 0.2)])
    assert type(fp).__name__ == "_ProdFiltration"
    assert isinstance(fp, oin.Filtration)

    # factory-built filtrations are recognized as Filtrations even though their concrete
    # C++ type is an internal (possibly slim/packed) detail
    vr = oin.vr_filtration(np.ascontiguousarray(np.random.default_rng(0).random((8, 3))),
                           max_dim=2, max_diameter=1.0)
    assert isinstance(vr, oin.Filtration)

    # the (vertices, value)-tuple constructor of the universal simplicial filtration still works
    ft = oin.Filtration([([0], 0.0), ([1], 0.0), ([0, 1], 1.0)])
    assert type(ft).__name__ == "_Filtration" and ft.size() == 3

    # empty -> the universal (fat Simplex) filtration; a non-cell list -> clear error
    assert oin.Filtration([]).size() == 0
    try:
        oin.Filtration([42])
        assert False, "expected TypeError"
    except TypeError:
        pass


def _make_prod_filtration():
    v0 = oin.Simplex([0], 0.0)
    v1 = oin.Simplex([1], 0.1)
    p01 = oin.ProdSimplex(v0, v1, 0.2)
    p10 = oin.ProdSimplex(v1, v0, 0.3)
    return oin.Filtration([p01, p10], negate=False, n_threads=1)


def _make_cube_filtration_1d():
    dom = oin.GridDomain_1D(2)
    v0 = oin.Cube_1D(anchor_vertex=[0], spanning_dims=[], domain=dom, value=0.0)
    e01 = oin.Cube_1D(anchor_vertex=[0], spanning_dims=[0], domain=dom, value=0.5)
    return oin.Filtration([v0, e01], negate=False, n_threads=1)


def _make_cube_filtration_2d():
    dom = oin.GridDomain_2D(2, 2)
    v00 = oin.Cube_2D(anchor_vertex=[0, 0], spanning_dims=[], domain=dom, value=0.0)
    e00 = oin.Cube_2D(anchor_vertex=[0, 0], spanning_dims=[0], domain=dom, value=0.2)
    return oin.Filtration([v00, e00], negate=False, n_threads=1)


def _make_cube_filtration_3d():
    dom = oin.GridDomain_3D(2, 2, 2)
    v000 = oin.Cube_3D(anchor_vertex=[0, 0, 0], spanning_dims=[], domain=dom, value=0.0)
    e000 = oin.Cube_3D(anchor_vertex=[0, 0, 0], spanning_dims=[0], domain=dom, value=0.2)
    return oin.Filtration([v000, e000], negate=False, n_threads=1)


def test_filtration_api():
    fil = _make_simplex_filtration()

    assert len(fil) == fil.size()
    _ = list(iter(fil))
    _ = fil[0]
    _ = fil[-1]

    _ = fil.negate
    _ = fil.max_dim
    _ = fil.cells()
    _ = fil.simplices()
    _ = fil.size()
    _ = fil.size_in_dimension(0)
    _ = fil.n_vertices()

    fil.reset_ids_to_sorted_ids()
    _ = fil.simplex_value_by_sorted_id(0)
    _ = fil.id_by_sorted_id(0)
    id0 = fil.id_by_sorted_id(0)
    _ = fil.sorted_id_by_id(id0)
    _ = fil.cell(0)
    _ = fil.simplex(0)

    _ = fil.dim_first
    _ = fil.dim_last
    _ = fil.sorting_permutation()
    _ = fil.inv_sorting_permutation()

    _ = fil.value_by_uid(fil[0].uid)
    _ = fil.sorted_id_by_uid(fil[0].uid)
    _ = fil.cell_by_uid(fil[0].uid)

    _ = fil.boundary_matrix(n_threads=1)
    _ = fil.boundary_matrix_in_dimension(0, n_threads=1)
    _ = fil.coboundary_matrix(n_threads=1)
    # _ = fil.boundary_matrix_rel(set())

    fil.set_values([float(i) for i in range(fil.size())], n_threads=1)
    fil.set_values([float(i) for i in range(fil.size())])

    _ = fil.subfiltration(lambda s: s.dim == 0)

    assert fil == fil
    _ = fil.get_vertices()
    _ = fil.get_edges()
    _ = fil.get_triangles()
    _ = fil.get_tetrahedra()
    _ = fil.get_simplices_as_arr(0)
    _ = repr(fil)

    fil_back = pickle.loads(pickle.dumps(fil))
    assert fil_back == fil


def test_prod_filtration_api():
    fil = _make_prod_filtration()

    assert len(fil) == fil.size()
    _ = list(iter(fil))
    _ = fil[0]

    _ = fil.negate
    _ = fil.max_dim
    _ = fil.cells()
    _ = fil.size()
    _ = fil.dim_first
    _ = fil.dim_last
    _ = fil.size_in_dimension(0)

    fil.reset_ids_to_sorted_ids()
    _ = fil.cell_value_by_sorted_id(0)
    _ = fil.get_id_by_sorted_id(0)
    _ = fil.get_sorted_id_by_id(fil[0].id)
    _ = fil.get_cell(0)

    _ = fil.get_sorting_permutation()
    _ = fil.get_inv_sorting_permutation()

    # unprefixed aliases matching every other filtration binding; must agree with the
    # get_-prefixed forms (kept for backward compatibility)
    assert fil.id_by_sorted_id(0) == fil.get_id_by_sorted_id(0)
    assert fil.sorted_id_by_id(fil[0].id) == fil.get_sorted_id_by_id(fil[0].id)
    assert fil.cell(0).uid == fil.get_cell(0).uid
    assert list(fil.sorting_permutation()) == list(fil.get_sorting_permutation())
    assert list(fil.inv_sorting_permutation()) == list(fil.get_inv_sorting_permutation())

    _ = fil.boundary_matrix(n_threads=1)
    _ = fil.boundary_matrix_in_dimension(0, n_threads=1)
    _ = fil.coboundary_matrix(n_threads=1)

    fil.set_values([0.2, 0.3])

    assert fil == fil
    _ = repr(fil)

    fil_back = pickle.loads(pickle.dumps(fil))
    assert fil_back == fil


def test_cube_filtration_1d_api():
    fil = _make_cube_filtration_1d()

    assert len(fil) == fil.size()
    _ = list(iter(fil))
    _ = fil[0]
    _ = fil[-1]

    _ = fil.negate
    _ = fil.max_dim
    _ = fil.cells()
    _ = fil.cubes()
    _ = fil.size()
    _ = fil.size_in_dimension(0)
    _ = fil.n_vertices()
    #
    # fil.reset_ids_to_sorted_ids()
    # _ = fil.cube_value_by_sorted_id(0)
    # _ = fil.id_by_sorted_id(0)
    # id0 = fil.id_by_sorted_id(0)
    # _ = fil.sorted_id_by_id(id0)
    # _ = fil.cell(0)
    # _ = fil.cube(0)

    # _ = fil.dim_first
    # _ = fil.dim_last
    # _ = fil.sorting_permutation()
    # _ = fil.inv_sorting_permutation()
    #
    # _ = fil.value_by_uid(fil[0].uid)
    # _ = fil.sorted_id_by_uid(fil[0].uid)
    # _ = fil.cell_by_uid(fil[0].uid)
    #
    # _ = fil.boundary_matrix(n_threads=1)
    # _ = fil.boundary_matrix_in_dimension(0, n_threads=1)
    # _ = fil.coboundary_matrix(n_threads=1)
    # _ = fil.boundary_matrix_rel(set())
    #
    # fil.set_values([0.0, 0.5])
    #
    # assert fil == fil
    # _ = repr(fil)
    #
    # fil_back = pickle.loads(pickle.dumps(fil))
    # assert fil_back == fil


# def test_cube_filtration_2d_api():
#     fil = _make_cube_filtration_2d()
#
#     assert len(fil) == fil.size()
#     _ = list(iter(fil))
#     _ = fil[0]
#
#     _ = fil.negate
#     _ = fil.max_dim
#     _ = fil.cells()
#     _ = fil.cubes()
#     _ = fil.size()
#     _ = fil.size_in_dimension(0)
#     _ = fil.n_vertices()
#
#     fil.reset_ids_to_sorted_ids()
#     _ = fil.cube_value_by_sorted_id(0)
#     _ = fil.id_by_sorted_id(0)
#     id0 = fil.id_by_sorted_id(0)
#     _ = fil.sorted_id_by_id(id0)
#     _ = fil.cell(0)
#     _ = fil.cube(0)
#
#     _ = fil.dim_first
#     _ = fil.dim_last
#     _ = fil.sorting_permutation()
#     _ = fil.inv_sorting_permutation()
#
#     _ = fil.value_by_uid(fil[0].uid)
#     _ = fil.sorted_id_by_uid(fil[0].uid)
#     _ = fil.cell_by_uid(fil[0].uid)
#
#     _ = fil.boundary_matrix(n_threads=1)
#     _ = fil.boundary_matrix_in_dimension(0, n_threads=1)
#     _ = fil.coboundary_matrix(n_threads=1)
#     _ = fil.boundary_matrix_rel(set())
#
#     fil.set_values([0.0, 0.2])
#
#     assert fil == fil
#     _ = repr(fil)
#
#     fil_back = pickle.loads(pickle.dumps(fil))
#     assert fil_back == fil


# def test_cube_filtration_3d_api():
#     fil = _make_cube_filtration_3d()
#
#     assert len(fil) == fil.size()
#     _ = list(iter(fil))
#     _ = fil[0]
#
#     _ = fil.negate
#     _ = fil.max_dim
#     _ = fil.cells()
#     _ = fil.cubes()
#     _ = fil.size()
#     _ = fil.size_in_dimension(0)
#     _ = fil.n_vertices()
#
#     fil.reset_ids_to_sorted_ids()
#     _ = fil.cube_value_by_sorted_id(0)
#     _ = fil.id_by_sorted_id(0)
#     _ = fil.sorted_id_by_id(fil[0].id)
#     _ = fil.cell(0)
#     _ = fil.cube(0)
#
#     _ = fil.dim_first
#     _ = fil.dim_last
#     _ = fil.sorting_permutation()
#     _ = fil.inv_sorting_permutation()
#
#     _ = fil.value_by_uid(fil[0].uid)
#     _ = fil.sorted_id_by_uid(fil[0].uid)
#     _ = fil.cell_by_uid(fil[0].uid)
#
#     _ = fil.boundary_matrix(n_threads=1)
#     _ = fil.boundary_matrix_in_dimension(0, n_threads=1)
#     _ = fil.coboundary_matrix(n_threads=1)
#     _ = fil.boundary_matrix_rel(set())
#
#     fil.set_values([0.0, 0.2])
#
#     assert fil == fil
#     _ = repr(fil)
#
#     fil_back = pickle.loads(pickle.dumps(fil))
#     assert fil_back == fil

def test_min_filtration_rejects_mismatched_sizes():
    # min_filtration and min_filtration(..., with_indices=True) must both reject two
    # filtrations of different sizes cleanly. The with_indices path used to guard this
    # with an assert() (a silent no-op in release builds) -- it now throws like the
    # plain path. The check lives in the shared C++ template, so the fat Simplex case
    # below pins it for every cell type.
    K = oin.list_to_filtration([[0, [0], 0.0], [1, [1], 1.0], [2, [0, 1], 2.0]])
    L = oin.list_to_filtration([[0, [0], 0.0], [1, [1], 1.0]])
    with pytest.raises(RuntimeError):
        oin.min_filtration(K, L)
    with pytest.raises(RuntimeError):
        oin.min_filtration(K, L, with_indices=True)


def test_filtration_facade_reflexive_subclass_and_generator_input():
    # the facade metaclasses were non-reflexive: issubclass(Filtration, Filtration)
    # returned False because the facade is not itself a concrete C++ type.
    assert issubclass(oin.Filtration, oin.Filtration)
    assert issubclass(oin.ProdFiltration, oin.ProdFiltration)

    # Filtration(...) accepts a generator, not only an indexable sequence.
    cells = [oin.Simplex([0], 0.0), oin.Simplex([1], 0.1), oin.Simplex([0, 1], 0.5)]
    fil_gen = oin.Filtration(c for c in cells)
    fil_list = oin.Filtration(cells)
    assert fil_gen.size() == fil_list.size() == 3
    assert isinstance(fil_gen, oin.Filtration)


def test_raw_uids_every_encoding():
    import numpy as np
    rng = np.random.default_rng(0)
    pts = rng.random((12, 2))
    fils = {
        "fat": oin.vr_filtration(pts, max_dim=2, max_diameter=0.5, packed=False),
        "packed64": oin.vr_filtration(pts, max_dim=2, max_diameter=0.5),
        # 100 points need 7 bits, and 10 fields of 7 bits do not fit 64
        "packed128": oin.vr_filtration(rng.random((100, 2)), max_dim=9, max_diameter=0.1),
        "freudenthal": oin.freudenthal_filtration(rng.random((4, 5))),
        "cube": oin.cube_filtration(rng.random((4, 5))),
    }
    assert type(fils["packed128"]).__name__ == "_PackedSimplexFiltration_128"
    for name, fil in fils.items():
        raw = fil.raw_uids()
        assert isinstance(raw, list) and len(raw) == fil.size(), name
        assert all(isinstance(u, int) for u in raw), name
        assert fil.sorted_ids_by_raw_uids(raw) == list(range(fil.size())), name
        assert fil.sorted_ids_by_raw_uids([max(raw) + 1]) == [-1], name
        if name in ("fat", "cube"):
            assert raw == [c.uid for c in fil.cells()], name      # raw == portable here
    # bit-packed raw uids are the packed words, not the portable combinatorial uids
    packed = fils["packed64"]
    assert packed.raw_uids() != [c.uid for c in packed.cells()]
    # a subfiltration keeps the encoding, so raw uids carry over
    sub = packed.without_cells([packed.size() - 1])
    assert packed.sorted_ids_by_raw_uids(sub.raw_uids()) == list(range(sub.size()))

    # product cells: a raw uid is the pair of the factors' uids
    prod = oin.multiply_filtration(fils["fat"], oin.CombinatorialSimplex(100, [100]))
    raw = prod.raw_uids()
    assert all(isinstance(u, tuple) and len(u) == 2 for u in raw)
    assert prod.sorted_ids_by_raw_uids(raw) == list(range(prod.size()))

    # grid encodings index uids by a flat array: a uid inside its range can still be absent
    cube = fils["cube"]
    raw = cube.raw_uids()
    top = [i for i, c in enumerate(cube.cells()) if c.dim == cube.max_dim]
    victim = min(top, key=lambda i: raw[i])                   # a top cell, not the largest uid
    sub = cube.without_cells([victim])
    assert max(sub.raw_uids()) > raw[victim]                  # inside sub's index range
    assert sub.sorted_ids_by_raw_uids([raw[victim]]) == [-1]
    assert cube.sorted_ids_by_raw_uids([-1]) == [-1]

    # the float32 backend has the same API
    f32 = oin.vr_filtration(pts.astype(np.float32), max_dim=2, max_diameter=0.5)
    assert f32.sorted_ids_by_raw_uids(f32.raw_uids()) == list(range(f32.size()))


def test_universal_uid_api_and_uniform_contracts():
    import numpy as np
    rng = np.random.default_rng(1)
    pts = rng.random((12, 2))
    fat = oin.vr_filtration(pts, max_dim=2, max_diameter=0.5, packed=False)
    packed64 = oin.vr_filtration(pts, max_dim=2, max_diameter=0.5, packed=True)
    packed128 = oin.vr_filtration(rng.random((100, 2)), max_dim=9, max_diameter=0.1)
    fr = oin.freudenthal_filtration(rng.random((4, 5)))
    cube = oin.cube_filtration(rng.random((4, 5)))
    prod = oin.multiply_filtration(fat, oin.CombinatorialSimplex(100, [100]))

    scalar_fils = {
        "fat": fat,
        "packed64": packed64,
        "packed128": packed128,
        "freudenthal": fr,
        "cube": cube,
    }
    if hasattr(oin._oineus, "_f32"):
        scalar_fils["packed64_f32"] = oin.vr_filtration(pts.astype(np.float32), max_dim=2, max_diameter=0.5)

    # Cross-encoding lookup via universal cell.uid (bulk sorted_ids_by_uids and scalar *_by_uid)
    fat_uids = [c.uid for c in fat.cells()]
    assert packed64.sorted_ids_by_uids(fat_uids) == list(range(packed64.size()))
    assert fat.sorted_ids_by_uids([c.uid for c in packed64.cells()]) == list(range(fat.size()))

    for name, fil in scalar_fils.items():
        uids = [c.uid for c in fil.cells()]
        assert fil.sorted_ids_by_uids(uids) == list(range(fil.size())), name
        assert fil.sorted_ids_by_uids(u for u in uids) == list(range(fil.size())), name

        # single-cell accessors accept Python int and numpy integer scalars when uid fits 64 bits
        u0 = uids[0]
        assert fil.sorted_id_by_uid(u0) == 0, name
        assert fil.value_by_uid(u0) == fil.cell_value_by_sorted_id(0), name
        assert fil.cell_by_uid(u0).uid == u0, name
        if u0 < (1 << 63):
            assert fil.sorted_id_by_uid(np.int64(u0)) == 0, name
            assert fil.sorted_id_by_uid(np.uint64(u0)) == 0, name
            arr_i64 = np.array([u0, -1, 1 << 62], dtype=np.int64)
            assert fil.sorted_ids_by_uids(arr_i64)[0] == 0, name
            assert fil.sorted_ids_by_uids(arr_i64)[1] == -1, name

        # out-of-range / absent integers raise IndexError on *_by_uid and give -1 in bulk lookups
        absent_ints = [-1, -(1 << 150), 1 << 70, 1 << 124, 1 << 130, np.int64(-5)]
        if name != "cube":
            absent_ints.extend([0, np.int64(0), np.uint64(0)])
        for bad in absent_ints:
            with pytest.raises(IndexError):
                fil.sorted_id_by_uid(bad)
            with pytest.raises(IndexError):
                fil.value_by_uid(bad)
            with pytest.raises(IndexError):
                fil.cell_by_uid(bad)
        assert fil.sorted_ids_by_uids(absent_ints) == [-1] * len(absent_ints), name
        raw_absent = [-1, -(1 << 150), 1 << 130, np.int64(-5)]
        assert fil.sorted_ids_by_raw_uids(raw_absent) == [-1] * len(raw_absent), name

        # non-integers (including bool, numpy.bool_, and boolean mask arrays) raise TypeError
        for non_int in (1.5, "0", None, (1, 2), True, False, np.bool_(True), np.bool_(False)):
            with pytest.raises(TypeError):
                fil.sorted_id_by_uid(non_int)
            with pytest.raises(TypeError):
                fil.value_by_uid(non_int)
            with pytest.raises(TypeError):
                fil.cell_by_uid(non_int)
            with pytest.raises(TypeError):
                fil.sorted_ids_by_uids([non_int])
            with pytest.raises(TypeError):
                fil.sorted_ids_by_raw_uids([non_int])
        bool_mask = np.array([True, False], dtype=bool)
        for bad_seq in ("abc", b"abc", 42, None, bool_mask):
            with pytest.raises(TypeError):
                fil.sorted_ids_by_uids(bad_seq)
            with pytest.raises(TypeError):
                fil.sorted_ids_by_raw_uids(bad_seq)

    # exceptions raised by user iterables/generators propagate without turning into TypeError
    def _broken_gen():
        yield fat[0].uid
        raise RuntimeError("boom in generator")

    class _BrokenIter:
        def __iter__(self):
            raise RuntimeError("boom in __iter__")

    with pytest.raises(RuntimeError, match="boom in generator"):
        fat.sorted_ids_by_uids(_broken_gen())
    with pytest.raises(RuntimeError, match="boom in __iter__"):
        fat.sorted_ids_by_uids(_BrokenIter())
    with pytest.raises(RuntimeError, match="boom in generator"):
        prod.sorted_id_by_uid(_broken_gen())
    with pytest.raises(RuntimeError, match="boom in generator"):
        prod.sorted_ids_by_uids([_broken_gen()])

    # _ProdFiltration parity: *_by_uid, sorted_ids_by_uids, negative __getitem__, default n_threads
    prod_uids = [c.uid for c in prod.cells()]
    assert prod[-1] == prod.cell(prod.size() - 1)
    assert prod.boundary_matrix() == prod.boundary_matrix(n_threads=1)
    assert prod.sorted_ids_by_uids(prod_uids) == list(range(prod.size()))
    assert prod.sorted_id_by_uid(prod_uids[0]) == 0
    assert prod.sorted_id_by_uid(list(prod_uids[0])) == 0
    assert prod.value_by_uid(prod_uids[0]) == prod.cell_value_by_sorted_id(0)
    assert prod.cell_by_uid(prod_uids[0]).uid == prod_uids[0]
    for bad_pair in ((-1, 0), (0, -1), (1 << 130, prod_uids[0][1]), (0, 0)):
        with pytest.raises(IndexError):
            prod.sorted_id_by_uid(bad_pair)
        with pytest.raises(IndexError):
            prod.value_by_uid(bad_pair)
        with pytest.raises(IndexError):
            prod.cell_by_uid(bad_pair)
    assert prod.sorted_ids_by_uids([(-1, 0), (1 << 130, 0), (0, 0)]) == [-1, -1, -1]
    assert prod.sorted_ids_by_raw_uids([(-1, 0), (1 << 130, 0)]) == [-1, -1]
    for non_pair in (42, "ab", (1,), (1, 2, 3), (-1, "bad"), (1.5, 2)):
        with pytest.raises(TypeError):
            prod.sorted_id_by_uid(non_pair)
        with pytest.raises(TypeError):
            prod.sorted_ids_by_uids([non_pair])
        with pytest.raises(TypeError):
            prod.sorted_ids_by_raw_uids([non_pair])


def test_subfiltration_valued_cells_every_encoding():
    import numpy as np
    rng = np.random.default_rng(2)
    pts = rng.random((10, 2))
    for fil in (
        oin.vr_filtration(pts, max_dim=2, max_diameter=1.0, packed=False),
        oin.vr_filtration(pts, max_dim=2, max_diameter=1.0, packed=True),
        oin.freudenthal_filtration(rng.random((4, 4))),
        oin.cube_filtration(rng.random((4, 4))),
        oin.multiply_filtration(oin.vr_filtration(pts[:4], max_dim=1, packed=False),
                                oin.Simplex([99], 0.0)),
    ):
        vals = [fil.cell_value_by_sorted_id(i) for i in range(fil.size())]
        thr = float(np.median(vals))
        sub = fil.subfiltration(lambda c, t=thr: np.bool_(c.value <= t))
        expected_uids = [c.uid for c in fil.cells() if c.value <= thr]
        assert [c.uid for c in sub.cells()] == expected_uids
        assert oin.reduce(sub).diagram(sub) is not None


if __name__ == "__main__":
    test_prod_filtration_api()
