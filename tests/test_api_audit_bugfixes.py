"""Regression tests for the bugs fixed from plans/API_USABILITY_AUDIT.md.

One test (or parametrized family) per fix, so a regression points back to
the originating audit item.
"""
import itertools
import threading
import warnings

import numpy as np
import pytest

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

import oineus as oin

needs_torch = pytest.mark.skipif(not HAS_TORCH, reason="requires torch")


def _circle(n=24, noise=0.05, seed=0):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.stack([np.cos(t), np.sin(t)], axis=1) + noise * rng.standard_normal((n, 2))


def _vr_pair(seed=3):
    rng = np.random.default_rng(seed)
    A = rng.random((8, 2))
    B = rng.random((6, 2))
    L = oin.vr_filtration(A, max_dim=2, max_diameter=1.0, packed=False)
    K = oin.vr_filtration(np.vstack([A, B]), max_dim=2, max_diameter=1.0, packed=False)
    return K, L


# ---------------------------------------------------------------------------
# diff builders: gather values in the filtration's tie order (torch.sort is
# unstable, so a per-dim sort attached gradients to the wrong tied simplex)
# ---------------------------------------------------------------------------

def _grid_points(n=12):
    xs, ys = np.meshgrid(np.arange(float(n)), np.arange(float(n)))
    return np.stack([xs.ravel(), ys.ravel()], axis=1)


def _builders():
    import oineus.diff as od
    out = [("cech", lambda p: od.cech_filtration(p, max_dim=1, max_radius=0.8))]
    if oin._HAS_DIODE:
        out += [("weak_alpha", lambda p: od.weak_alpha_filtration(p)),
                ("cech_delaunay", lambda p: od.cech_delaunay_filtration(p))]
    return out


@needs_torch
@pytest.mark.parametrize("name", ["cech", "weak_alpha", "cech_delaunay"])
def test_diff_tied_values_attach_gradient_to_own_simplex(name):
    builders = dict(_builders())
    if name not in builders:
        pytest.skip("requires diode")
    pts = torch.tensor(_grid_points(), requires_grad=True)
    dfil = builders[name](pts)
    fil = dfil.under_fil
    lo = fil.size_in_dimension(0)
    for sid in range(lo, lo + 150):
        g, = torch.autograd.grad(dfil.values[sid], pts, retain_graph=True)
        rows = set(np.nonzero(g.abs().sum(1).numpy())[0].tolist())
        assert rows and rows <= set(fil[sid].vertices), sid


# ---------------------------------------------------------------------------
# TopologyOptimizer.match accepts internal_p=np.inf (Hera spells L_inf as -1)
# ---------------------------------------------------------------------------

def test_match_internal_p_inf_is_l_inf():
    fil = oin.vr_filtration(_circle(30), max_dim=2)
    tmpl = [oin.DiagramPoint(0.1, 0.3)]
    _, d_hera = oin.TopologyOptimizer(fil).match(tmpl, 1, return_wasserstein_distance=True, internal_p=-1.0)
    _, d_inf = oin.TopologyOptimizer(fil).match(tmpl, 1, return_wasserstein_distance=True, internal_p=np.inf)
    assert d_inf == pytest.approx(d_hera)


# ---------------------------------------------------------------------------
# diff.wasserstein_cost: symmetric L_inf diagonal gradient; empty diagrams
# (also sliced Wasserstein) keep grad_fn
# ---------------------------------------------------------------------------

@needs_torch
def test_wasserstein_cost_linf_diagonal_gradient_is_symmetric():
    import oineus.diff as od
    a = torch.tensor([[0.0, 1.0]], dtype=torch.float64, requires_grad=True)
    b = torch.zeros((0, 2), dtype=torch.float64)
    cost = od.wasserstein_cost(a, b, internal_p=np.inf)
    cost.backward()
    assert float(cost) == pytest.approx(0.5)
    np.testing.assert_allclose(a.grad.numpy(), [[-0.5, 0.5]])


@needs_torch
def test_wasserstein_cost_linf_finite_tie_splits_gradient():
    import oineus.diff as od
    a = torch.tensor([[0.0, 1.0]], dtype=torch.float64, requires_grad=True)
    b = torch.tensor([[0.25, 1.25]], dtype=torch.float64)    # |db| == |dd|: L_inf tie
    od.wasserstein_cost(a, b, internal_p=np.inf).backward()
    np.testing.assert_allclose(a.grad.numpy(), [[-0.5, -0.5]])


@needs_torch
@pytest.mark.parametrize("loss", ["wasserstein_cost", "sliced_wasserstein_distance",
                                  "sliced_wasserstein_distance_diag_corrected"])
def test_empty_diagram_loss_backprops(loss):
    import oineus.diff as od
    a = torch.zeros((0, 2), dtype=torch.float64, requires_grad=True)
    b = torch.zeros((0, 2), dtype=torch.float64)
    cost = getattr(od, loss)(a, b)
    cost.backward()
    assert float(cost) == 0.0
    assert a.grad is not None and a.grad.shape == (0, 2)


# ---------------------------------------------------------------------------
# compute_diagrams_ls: max_dim is the diagram dimension
# ---------------------------------------------------------------------------

def test_compute_diagrams_ls_max_dim_is_diagram_dim():
    img = np.random.default_rng(0).random((8, 8))
    full = oin.compute_diagrams_ls(img)
    assert len(full) == 2                      # 2D grid: H_0, H_1
    d0 = oin.compute_diagrams_ls(img, max_dim=0)
    assert len(d0) == 1
    np.testing.assert_array_equal(d0[0], full[0])
    # periodic: the 2-torus has an essential H_2 class
    torus = oin.compute_diagrams_ls(img, wrap=True)
    assert len(torus) == 3 and torus[2].shape == (1, 2) and np.isinf(torus[2][0, 1])


def test_compute_diagrams_ls_too_high_max_dim_warns_and_pads():
    img = np.random.default_rng(0).random((8, 8))
    with pytest.warns(UserWarning, match="max_dim=3"):
        dgms = oin.compute_diagrams_ls(img, max_dim=3)
    assert len(dgms) == 4
    full = oin.compute_diagrams_ls(img)
    for d in range(2):
        np.testing.assert_array_equal(dgms[d], full[d])
    assert dgms[2].shape == (0, 2) and dgms[3].shape == (0, 2)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        oin.compute_diagrams_ls(np.random.default_rng(1).random(10), wrap=True, max_dim=1)  # S^1


def test_compute_diagrams_ls_negative_max_dim_is_default():
    img = np.random.default_rng(0).random((8, 8))
    neg, full = oin.compute_diagrams_ls(img, max_dim=-1), oin.compute_diagrams_ls(img)
    assert len(neg) == len(full)
    for d in range(len(full)):
        np.testing.assert_array_equal(neg[d], full[d])


# ---------------------------------------------------------------------------
# ELZ checkers on the optimizer's kept-working decomposition
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("check", ["is_elz", "n_elz_violators_in_dim", "is_column_elz"])
def test_elz_checkers_on_kept_working_decomposition(check):
    fil = oin.vr_filtration(_circle(60, noise=0.1), max_dim=2)
    opt = oin.TopologyOptimizer(fil, n_threads=4)
    opt.ensure_hom_reduced()
    calls = {
        "is_elz": lambda d: d.is_elz(n_threads=1),
        "n_elz_violators_in_dim": lambda d: d.n_elz_violators_in_dim(1, n_threads=1),
        "is_column_elz": lambda d: [d.is_column_elz(i) for i in range(0, len(fil), 7)],
    }
    # check the ref FIRST: it is still in working form (R/V not materialized);
    # taking the copy below materializes the source too
    got = calls[check](opt.homology_decomposition_ref())
    expected = calls[check](opt.homology_decomposition)
    assert got == expected
    if check == "is_elz":
        assert expected is False      # a vacuous True was the bug
    elif check == "is_column_elz":
        assert any(value is True for value in got)
        assert any(value is False for value in got)


def _kept_working_ref():
    opt = oin.TopologyOptimizer(oin.vr_filtration(_circle(60, noise=0.1), max_dim=2), n_threads=4)
    opt.ensure_hom_reduced()
    return opt, opt.homology_decomposition_ref()


@pytest.mark.parametrize("query", ["is_elz", "n_elz_violators", "clone"])
def test_concurrent_queries_on_kept_working_decomposition(query):
    # the lazy materialization used to run with the GIL released: two threads
    # deleted the working columns twice (segfault)
    opt, ref = _kept_working_ref()
    calls = {"is_elz": lambda: ref.is_elz(n_threads=1),
             "n_elz_violators": lambda: ref.n_elz_violators(n_threads=1),
             "clone": lambda: ref.clone().is_elz(n_threads=1)}
    barrier = threading.Barrier(2)
    results = [None, None]

    def run(i):
        barrier.wait()
        results[i] = calls[query]()

    threads = [threading.Thread(target=run, args=(i,)) for i in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert results[0] == results[1] == calls[query]()


def test_is_reduced_consistent_needs_d():
    _, ref = _kept_working_ref()      # fused reduce: no D held (was vacuously True)
    with pytest.raises(RuntimeError, match="does not hold R and D"):
        ref.is_reduced_consistent()
    fil = oin.vr_filtration(_circle(30), max_dim=2)
    pivots_only = oin.reduce(fil, oin.ReductionParams(n_threads=4))   # diagram-only: R freed
    with pytest.raises(RuntimeError, match="does not hold R and D"):
        pivots_only.is_reduced_consistent()
    dcmp = oin.Decomposition(fil, False)
    dcmp.reduce(oin.ReductionParams(compute_v=True))
    assert dcmp.is_reduced_consistent()


def test_is_column_elz_validates_input():
    fil = oin.vr_filtration(_circle(30), max_dim=2)
    dcmp = oin.Decomposition(fil, False)
    dcmp.reduce(oin.ReductionParams(compute_v=True))
    with pytest.raises(IndexError):
        dcmp.is_column_elz(len(fil))
    no_v = oin.Decomposition(fil, False)
    no_v.reduce(oin.ReductionParams())
    with pytest.raises(RuntimeError, match="without V"):
        no_v.is_column_elz(0)


# ---------------------------------------------------------------------------
# IndexDiagramPoint / DiagramPoint index fields
# ---------------------------------------------------------------------------

def test_index_diagram_point_defects():
    fil = oin.vr_filtration(np.array([[0., 0.], [1., 0.], [0., 1.], [5., 5.]]), max_dim=1, max_diameter=10.0)
    dcmp = oin.Decomposition(fil, False)
    dcmp.reduce(oin.ReductionParams())
    dgms = dcmp.diagram(fil)
    ips = dgms.index_diagram_in_dimension(0, as_numpy=False)
    essential = [p for p in ips if p.death == 2 ** 64 - 1]
    finite = [p for p in ips if p.death != 2 ** 64 - 1]
    assert len(essential) == 1 and finite
    q = finite[0]
    assert essential[0].is_inf() and not essential[0].is_diagonal()
    assert not q.is_inf() and not q.is_diagonal()
    diagonal = oin.IndexDiagramPoint(0, 0)
    assert diagonal.is_diagonal() and not diagonal.is_inf()
    assert oin.IndexDiagramPoint(birth=q.birth, death=q.death) == q
    assert q.persistence == abs(q.death - q.birth)
    assert essential[0].persistence == np.inf
    assert "-inf" not in repr(essential[0])     # birth index 0 is not -inf
    pts = dgms.in_dimension(0, as_numpy=False)
    assert [p.index_persistence for p in pts if np.isinf(p.death)] == [np.inf]
    assert all(p.index_persistence == p.death_index - p.birth_index for p in pts if not np.isinf(p.death))
    assert oin.DiagramPoint(0.1, 0.5).index_persistence is None     # no indices
    moved = oin.IndexDiagramPoint(0, 2)
    moved.birth, moved.death = 1, 3
    assert moved == oin.IndexDiagramPoint(1, 3) and hash(moved) == hash(oin.IndexDiagramPoint(1, 3))


# ---------------------------------------------------------------------------
# KICR: caller params not mutated; sanity_check runs without verbose;
# codomain error names the right flag
# ---------------------------------------------------------------------------

def test_kicr_does_not_mutate_caller_params():
    K, L = _vr_pair()
    p = oin.KICRParams(kernel=True, image=True, cokernel=True)
    before = repr(p)
    oin.compute_kernel_image_cokernel_reduction(K, L, params=p, reduction_params=oin.ReductionParams(n_threads=2))
    assert repr(p) == before


@pytest.mark.parametrize("kernel,image,cokernel,codomain",
                         [c for c in itertools.product([False, True], repeat=4) if any(c[:3])])
def test_kicr_sanity_check_without_verbose(capfd, kernel, image, cokernel, codomain):
    # sanity_check now runs without verbose (it used to be skipped), so every
    # family combination must survive it -- (vi) read R_ker with kernel=False
    K, L = _vr_pair()
    p = oin.KICRParams(kernel=kernel, image=image, cokernel=cokernel)
    p.codomain = codomain
    p.sanity_check = True
    oin.compute_kernel_image_cokernel_reduction(K, L, params=p)
    assert capfd.readouterr().err == ""


def test_kicr_codomain_error_names_codomain():
    K, L = _vr_pair()
    kicr = oin.compute_kernel_image_cokernel_reduction(K, L)
    with pytest.raises(RuntimeError, match="params.codomain"):
        kicr.codomain_diagrams()


# ---------------------------------------------------------------------------
# mixup: negative max_diameter is the enclosing-radius sentinel; iteration
# ---------------------------------------------------------------------------

def test_mixup_negative_max_diameter_is_default():
    A = np.array([[0.0, 0.0], [10.0, 0.0]])
    B = np.array([[5.0, 0.0]])     # enclosing radius of A u B < that of A
    ref = oin.mixup_barcodes(A, B, max_dim=0)
    neg = oin.mixup_barcodes(A, B, max_dim=0, max_diameter=-1.0)
    np.testing.assert_array_equal(neg[0], ref[0])


@needs_torch
def test_diff_mixup_negative_max_diameter_is_default():
    import oineus.diff as od
    A = torch.tensor([[0.0, 0.0], [10.0, 0.0]], dtype=torch.float64)
    B = torch.tensor([[5.0, 0.0]], dtype=torch.float64)
    ref = od.mixup_barcodes(A, B, max_dim=0)
    neg = od.mixup_barcodes(A, B, max_dim=0, max_diameter=-1.0)
    np.testing.assert_array_equal(neg[0].detach().numpy(), ref[0].detach().numpy())


def test_mixup_barcodes_iterate_over_dims():
    rng = np.random.default_rng(0)
    mb = oin.mixup_barcodes(rng.random((10, 2)), rng.random((5, 2)), max_dim=1)
    assert list(mb) == [0, 1]


@needs_torch
def test_diff_mixup_barcodes_iterate_over_dims():
    import oineus.diff as od
    rng = np.random.default_rng(0)
    mb = od.mixup_barcodes(torch.tensor(rng.random((10, 2))), torch.tensor(rng.random((5, 2))), max_dim=1)
    assert list(mb) == [0, 1]


# ---------------------------------------------------------------------------
# diff: gradient_method validated at forward; empty-container max_dim;
# cochain content losses on an accelerator
# ---------------------------------------------------------------------------

@needs_torch
def test_gradient_method_typo_raises_at_forward():
    import oineus.diff as od
    fil = od.vr_filtration(torch.tensor(_circle(20)), max_dim=1)
    with pytest.raises(ValueError, match="gradient_method"):
        od.persistence_diagram(fil, gradient_method="crit_sets")


@needs_torch
def test_persistence_diagram_max_dim_of_vertex_only_filtration():
    import oineus.diff as od
    fil = od.vr_filtration(torch.tensor(_circle(5)), max_dim=0)
    assert od.persistence_diagram(fil).max_dim == -1


def _accelerator():
    if not HAS_TORCH:
        return None
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return None


@pytest.mark.skipif(_accelerator() is None, reason="requires a CUDA or MPS device")
@pytest.mark.parametrize("content", ["birth_content", "death_content"])
def test_cochain_contents_on_accelerator(content):
    import oineus.diff as od
    pts = torch.tensor(_circle(24), dtype=torch.float32).to(_accelerator()).requires_grad_(True)
    fil = od.vr_filtration(pts, max_dim=2)
    c = getattr(od, content)(fil, dim=1)
    c.backward()
    assert torch.isfinite(pts.grad).all()


# ---------------------------------------------------------------------------
# vis
# ---------------------------------------------------------------------------

def _hollow_tetrahedron_diagrams():
    simplices = [([0], 0.), ([1], 0.), ([2], 0.), ([3], 0.)]
    simplices += [(e, 1.) for e in ([0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3])]
    simplices += [(t, 1.) for t in ([0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3])]
    fil = oin.Filtration([oin.Simplex(v, x) for v, x in simplices])
    dcmp = oin.Decomposition(fil, False)
    dcmp.reduce(oin.ReductionParams())
    return dcmp.diagram(fil)


def test_plot_diagram_keeps_h2_when_h1_empty():
    pytest.importorskip("matplotlib")
    from oineus.vis import _common
    dgms = _hollow_tetrahedron_diagrams()
    assert dgms[1].shape == (0, 2) and dgms[2].shape == (1, 2)
    assert sorted(_common._to_dim_diagrams(dgms, None, None)) == [0, 2]


def test_plot_chain_recognizes_float32_cubical():
    pytest.importorskip("matplotlib")
    from oineus.vis import _matplotlib as vm
    img = np.random.default_rng(0).random((5, 5))
    assert vm._is_cubical_filtration(oin.cube_filtration(img.astype(np.float32)))
    assert vm._is_cubical_filtration(oin.cube_filtration(img))


def test_plot_diagram_gradient_min_persistence_superlevel():
    mpl = pytest.importorskip("matplotlib")
    mpl.use("Agg")
    from matplotlib.quiver import Quiver
    dgm = np.array([[0.9, 0.5], [0.8, 0.2]])     # negate=True: death < birth
    ax = oin.plot_diagram_gradient(dgm, np.ones_like(dgm), min_persistence=0.1)
    quivers = [c for c in ax.collections if isinstance(c, Quiver)]
    assert quivers and quivers[0].N == 2
    import matplotlib.pyplot as plt
    plt.close(ax.figure)


# ---------------------------------------------------------------------------
# small API fixes
# ---------------------------------------------------------------------------

def test_reduction_params_sanity_check_kwarg():
    assert oin.ReductionParams(sanity_check=True).sanity_check
    assert not oin.ReductionParams().sanity_check


def test_unbuilt_optimizer_decompositions_are_attribute_errors():
    opt = oin.TopologyOptimizer(oin.vr_filtration(_circle(10), max_dim=2))
    assert not hasattr(opt, "homology_decomposition")
    assert not hasattr(opt, "cohomology_decomposition")


def test_indices_values_repr_and_birth_kwarg():
    fil = oin.vr_filtration(_circle(20), max_dim=2)
    opt = oin.TopologyOptimizer(fil)
    opt.reduce_all()
    r = repr(opt.simplify(0.05, oin.DenoiseStrategy.BirthBirth, 1))
    assert r.startswith("IndicesValues(") and r.endswith(")")
    birth_sid = int(opt.compute_diagram(False).index_diagram_in_dimension(1)[0, 0])
    assert isinstance(opt.increase_birth(positive_simplex_idx=birth_sid), list)
    assert isinstance(opt.decrease_birth(positive_simplex_idx=birth_sid), list)
