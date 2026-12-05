import base64
import pickle
import zlib

import numpy as np
import pytest

import oineus as oin


def _assert_roundtrip(obj):
    obj_back = pickle.loads(pickle.dumps(obj))
    assert obj_back == obj
    assert not (obj_back != obj)
    return obj_back


def _make_simplex_filtration():
    simplices = [
        oin.Simplex([0], 0.0),
        oin.Simplex([1], 0.1),
        oin.Simplex([2], 0.2),
        oin.Simplex([0, 1], 0.3),
        oin.Simplex([0, 2], 0.4),
        oin.Simplex([1, 2], 0.5),
        oin.Simplex([0, 1, 2], 0.6),
    ]
    return oin.Filtration(simplices, negate=False, n_threads=1)


def _make_prod_filtration():
    v0 = oin.Simplex([0], 0.0)
    v1 = oin.Simplex([1], 0.1)
    p01 = oin.ProdSimplex(v0, v1, 0.2)
    p10 = oin.ProdSimplex(v1, v0, 0.3)
    return oin.Filtration([p01, p10], negate=False, n_threads=1)


def test_cells():
    vs = [0, 1, 2]
    _assert_roundtrip(oin.CombinatorialSimplex(vs))
    _assert_roundtrip(oin.Simplex(vs, 1.0))
    dom = _assert_roundtrip(oin.GridDomain_2D(10, 10))
    _assert_roundtrip(oin.CombinatorialCube_2D([1, 2], [0], dom))


def test_filtrations():
    n_pts = 20
    dim = 3
    pts = np.random.normal(0.0, 1.0, n_pts * dim).reshape(n_pts, dim)
    vr_fil = oin.vr_filtration(pts)
    _ = pickle.loads(pickle.dumps(vr_fil.cells()))
    _assert_roundtrip(vr_fil)


# Filtration pickles in the earlier layout, which also stored the uid index (written by commit
# 9d2ce0b; the released wheels 0.9.32 and 0.9.38 write the same layout). They still load; the
# index is rebuilt from the cells.
_OLD_PICKLES = {
    "fat": (
        "eNprYJm6kYkBDHr48jPzUkuL9eIh9JQe7ni3zJySosSSzPy8KZOnaDZO0eiMnaKRwdDDHpyZW5CTWgERdbffORME"
        "ZnkzAOVEnPNzkzLzEkvyizITc1AUejN2CTAyoACFWKBoYvuUJCDKYAMbdhJqGGMGJ0gPQ5cAA6YeBlQ9l43BwJsJ"
        "ooepS4AJUw8Tqp4HEBlvZogeFgy3GQA9683gzZSKou0l1HksEG2sGFaBtTGia3tzBgTOerNCtDFj+ApqGyOqtg9Q"
        "R7JBtLFhaHOAaoPbl9pZO0UD01Eg/6HbCHI8up+xuMwBZC16eILCGD1esMWvN0MpJDyAAenN6s3szeLNlooQYQGL"
        "QUQY4CyQSrZUYGLiQ6RA78y8FGAy8mZonRI0pWRKkh4AQDuiiQ=="
    ),
    "product": (
        "eNprYJnaz8IABj18+Zl5qaXFevEQekoPf3xAUX6KW2ZOSVFiSWZ+3pTJUzQbp2h0xk7RyGDo4QZJBmfmFuSkVkBk"
        "3O13zgSBWd4MQHkJ5/zcpMy8xJL8oszEHAzFYDUiKGpQ5Rm7BBgZUIBCLFA0sX1KUgYPSAFXlwAXpgIukAIIymAD"
        "O+ok1FGMGZxgcyG6GboEGDB1M5Bu/GVjMPBmghjPBNHN1CXAhKmbiXTjH0AkvZkhxjNDdLNgBI4BMFa8GbyZUkm2"
        "4SU0fFggNrBAdLNieABsAyM5Nrw5AwJnvVkhNrBCdDNjxADUD4yk2/ABGkpsEBvYILrZMGxwgNpAki9SO2unaGA6"
        "FlNbGzjYGIlRh+l5B6zq2DCjAas6Fsz0hlUdE2ayx6oOS+7Dqo6hFB6i3szeLN6s3mypuESYoSwmsBgw+/Mhyhbv"
        "zLwUYMb3ZmidEjSlZEqSHgAd8gC+"
    ),
    "cube": (
        "eNqVks9KxDAQxpM2m0bQRcUHEE/rZRFfQGEX9zA371JaNtDAbgO1exT0IFrozfh+voE+gpNM8c9FNyGQ4ZvvNxOS"
        "uRev7wkLqx9bU+vN7TSn0/WH+WxT6iuzapuiNbbOz+fuxZ0+uEl34yYV6zOf/1IXF29UCRjmjmZ2XZq6aG1jitUv"
        "I5yBQsfeojHLuV0X5kdlLAwJJJpOrp+71pVPYVcyNPkYmvBqx9fy3Xa3Ii/ZQCZE7oPYllQDmRJ5DDK2pyASzbHk"
        "iMgDDCJvK4nk+FSRZEbkCQaRpCIyxaf6j9TdnfMyBwkCFKZHyGXAglnhzwrMeJWjmgbVaypE3qk0jtH4e0DB1Euc"
        "I5CP7tr90R/39BPQZ+Pl"
    ),
    "freudenthal": (
        "eNp1ks1KAzEQxzfZ74JlD168eayXIr6ABUuL5KbnsuzSwAb2Q9YteBH0INqlN+P7+Qh9BKc7qXVNGgKB+ec3M/9k"
        "XpyvW9vq1mZYiZKvHscxnnJzFs9qvlryssmSfCbypk4aUZXx1VR+yotXOVov5CizNv69KB5y/oTR+fU3JmQWaKc3"
        "VZGKMmmqWiR57yKz20jV3q/zBUSTd5nCzrwu2VYlI1m4Y6w2snTG6jETpTCKDGkjojOkzwSKsZGhbUR1hpp7c5Bx"
        "NT+X8EAMcnJjey5ijmZJYcSMeYj5beQYMPK/2t6Yj5inPYaqRs1YgFjQRq4Bo8e8hYgNtGoT5e1YmwMEQ+39FXio"
        "yNfPEh1DDBSXOcxnHgvYgIV8p9hdIWpQ4M9+70CUw6QODxPORLmEGWXum7yTIJ3Ma7GcVkUi/gw/2qccT8I/1o1M"
        "YY9/ADmqxxw="
    ),
}


def _old_pickle_sources():
    fat = oin.list_to_filtration([(0, [0], 0.2), (1, [1], 0.1), (2, [2], 0.3), (3, [0, 1], 0.9),
                                  (4, [0, 2], 0.5), (5, [1, 2], 0.8), (6, [0, 1, 2], 1.0)])
    a = np.array([[1.0, 2.0], [3.0, 0.5]])
    return {"fat": fat,
            "product": oin.multiply_filtration(fat, oin.Simplex([10], 0.0)),
            "cube": oin.cube_filtration(a),
            "freudenthal": oin.freudenthal_filtration(a, max_dim=2)}


@pytest.mark.parametrize("name", sorted(_OLD_PICKLES))
def test_old_filtration_pickles_still_load(name):
    fil = _old_pickle_sources()[name]
    old = pickle.loads(zlib.decompress(base64.b64decode(_OLD_PICKLES[name])))
    assert type(old) is type(fil)
    assert old == fil
    # the current state has no uid index
    assert len(fil.__getstate__()) == {"fat": 8, "product": 8, "cube": 9, "freudenthal": 9}[name]
    _assert_roundtrip(fil)


def test_common_types():
    edge = oin.VREdge(1, 2)
    _assert_roundtrip(edge)

    params = oin.ReductionParams()
    params.n_threads = 2
    params.advanced.chunk_size = 8
    params.compute_v = True
    params.compute_u = True
    _assert_roundtrip(params)

    kicr_params = oin.KICRParams()
    kicr_params.codomain = True
    kicr_params.kernel = True
    kicr_params.image = True
    kicr_params.cokernel = True
    kicr_params.n_threads = 1
    kicr_params.params_im.compute_v = True
    kicr_params.params_cok.compute_u = True
    _assert_roundtrip(kicr_params)


def test_diagram_types():
    point = oin.DiagramPoint(0.1, 0.9)
    point.birth_index = 2
    point.death_index = 5
    _assert_roundtrip(point)

    _assert_roundtrip(oin.IndexDiagramPoint(2, 5))

    fil = _make_simplex_filtration()
    dcmp = oin.Decomposition(fil, dualize=False, n_threads=1)
    params = oin.ReductionParams()
    params.compute_v = True
    dcmp.reduce(params)
    _assert_roundtrip(dcmp.diagram(fil, include_inf_points=True))
    _assert_roundtrip(oin.Diagrams(2))


def test_decomposition_pickle():
    fil = _make_simplex_filtration()

    dcmp = oin.Decomposition(fil, dualize=False, n_threads=1)
    _assert_roundtrip(dcmp)

    params = oin.ReductionParams()
    params.compute_v = True
    params.compute_u = True
    dcmp.reduce(params)
    _assert_roundtrip(dcmp)

    # repr is a bounded one-line summary -- no per-entry matrix dump (that would
    # hang a REPL on a million-column decomposition).
    r = repr(dcmp)
    assert "Decomposition(n_rows=" in r
    assert "Matrix D[" not in r
    # the full per-entry dump of D, R, V, U is opt-in via to_str_debug.
    d = dcmp.to_str_debug()
    assert "Matrix D[" in d
    assert "Matrix R[" in d
    assert "Matrix V[" in d
    assert "Matrix U[" in d


def test_decomposition_pickle_preserves_col_repr_and_timings():
    np.random.seed(1)
    fil = oin.freudenthal_filtration(np.random.rand(12, 12))

    # Heap reductions use a BitTree residual for row-form U solves. The
    # resulting rows and that behavioral choice survive a pickle round-trip.
    params = oin.ReductionParams(compute_v=True, use_clearing=False, n_threads=1)
    params.advanced.col_repr = oin.ColumnRepr.Heap
    dcmp = oin.Decomposition(fil, dualize=False, n_threads=1)
    dcmp.reduce(params)
    dcmp.compute_full_u_rows(fil, dim=0)

    dcmp_back = pickle.loads(pickle.dumps(dcmp))
    dcmp_back.compute_full_u_rows(fil, dim=0)
    for row in range(dcmp.dim_first[0], dcmp.dim_last[0] + 1):
        assert list(dcmp_back.u_row(row)) == list(dcmp.u_row(row))

    # timings, u_timings and restore thread times survive the round-trip
    dcmp2 = oin.Decomposition(fil, dualize=False, n_threads=4)
    dcmp2.reduce(oin.ReductionParams(compute_u=True, n_threads=4))
    assert dcmp2.timings.compute_u > 0
    assert dcmp2.timings.reduction_total > 0
    assert dcmp2.u_timings.total > 0

    dcmp2_back = pickle.loads(pickle.dumps(dcmp2))
    assert dcmp2_back.timings.reduction_total == dcmp2.timings.reduction_total
    assert dcmp2_back.timings.compute_u == dcmp2.timings.compute_u
    assert dcmp2_back.u_timings.total == dcmp2.u_timings.total

    params3 = oin.ReductionParams(compute_v=True, n_threads=4)
    params3.advanced.dims_to_restore_elz = [0, 1]
    dcmp3 = oin.Decomposition(fil, dualize=False, n_threads=4)
    dcmp3.reduce(params3)
    assert len(dcmp3.restore_thread_times) > 0
    dcmp3_back = pickle.loads(pickle.dumps(dcmp3))
    assert dcmp3_back.restore_thread_times == dcmp3.restore_thread_times


def test_topology_optimizer_pickle():
    fil = _make_simplex_filtration()
    opt = oin.TopologyOptimizer(fil)
    opt.reduce_all()
    _assert_roundtrip(opt)

    indvals = opt.combine_loss(opt.singletons([3], [0.35]), oin.ConflictStrategy.Max)
    _assert_roundtrip(indvals)

    prod_fil = _make_prod_filtration()
    prod_opt = oin.TopologyOptimizerProd(prod_fil)
    prod_opt.reduce_all()
    _assert_roundtrip(prod_opt)

    prod_indvals = prod_opt.combine_loss(prod_opt.singletons([0], [0.15]), oin.ConflictStrategy.Max)
    _assert_roundtrip(prod_indvals)


def test_topology_optimizer_pickle_lazy_states():
    """Pickle round-trip across the lazy-construction states the
    refactor introduces: (a) never-touched, (b) only one side reduced."""
    fil = _make_simplex_filtration()

    # (a) Neither side built. boundary_data_ has been computed eagerly
    # but no decomposition has been materialized.
    opt_a = oin.TopologyOptimizer(fil)
    assert not opt_a.is_hom_built
    assert not opt_a.is_coh_built
    _assert_roundtrip(opt_a)

    # (b) Only the hom side has been reduced.
    opt_b = oin.TopologyOptimizer(fil)
    opt_b.ensure_hom_reduced()
    assert opt_b.is_hom_built
    assert not opt_b.is_coh_built
    _assert_roundtrip(opt_b)

    # (c) Only the coh side has been reduced.
    opt_c = oin.TopologyOptimizer(fil)
    opt_c.ensure_coh_reduced()
    assert not opt_c.is_hom_built
    assert opt_c.is_coh_built
    _assert_roundtrip(opt_c)


def test_kicr_pickle():
    fil = _make_simplex_filtration()
    params = oin.KICRParams(kernel=True, image=True, cokernel=True, codomain=True, n_threads=1)
    _assert_roundtrip(oin.KerImCokReduced(fil, fil, params))

    prod_fil = _make_prod_filtration()
    prod_params = oin.KICRParams(kernel=True, image=True, cokernel=True, n_threads=1)
    _assert_roundtrip(oin.KerImCokReducedProd(prod_fil, prod_fil, prod_params))


def test_wasserstein_matching_pickle():
    rng = np.random.default_rng(0)
    dgm_a = rng.uniform(0, 1, size=(8, 2)).astype(np.float64)
    dgm_a.sort(axis=1)
    dgm_b = rng.uniform(0, 1, size=(6, 2)).astype(np.float64)
    dgm_b.sort(axis=1)
    _assert_roundtrip(oin.wasserstein_matching(dgm_a, dgm_b, q=2.0))


def test_bottleneck_matching_pickle():
    rng = np.random.default_rng(1)
    dgm_a = rng.uniform(0, 1, size=(5, 2)).astype(np.float64)
    dgm_a.sort(axis=1)
    dgm_b = rng.uniform(0, 1, size=(7, 2)).astype(np.float64)
    dgm_b.sort(axis=1)
    _assert_roundtrip(oin.bottleneck_matching(dgm_a, dgm_b, delta=0.0))


def test_longest_edge_struct_pickle():
    rng = np.random.default_rng(2)
    dgm_a = rng.uniform(0, 1, size=(4, 2)).astype(np.float64)
    dgm_a.sort(axis=1)
    dgm_b = rng.uniform(0, 1, size=(4, 2)).astype(np.float64)
    dgm_b.sort(axis=1)
    m = oin.bottleneck_matching(dgm_a, dgm_b, delta=0.0)
    if m.longest.finite:
        _assert_roundtrip(m.longest.finite[0])
