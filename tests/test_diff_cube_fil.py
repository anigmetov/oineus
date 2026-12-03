"""Tests for oineus.diff.cube_filtration and its interaction with TopologyOptimizer."""
import numpy as np
import pytest

import oineus as oin
import oineus.diff as od
from oineus._dtype import REAL_DTYPE

try:
    import torch
    HAS_TORCH = True
    TORCH_DTYPE = torch.float32 if REAL_DTYPE == np.float32 else torch.float64
except ImportError:
    HAS_TORCH = False
    TORCH_DTYPE = None

# Tolerances follow Real precision: float32 FD has ~1e-3 truncation noise.
if REAL_DTYPE == np.float32:
    FD_EPS = 1e-3
    FD_ATOL = 1e-2
    FD_RTOL = 1e-2
else:
    FD_EPS = 1e-6
    FD_ATOL = 1e-5
    FD_RTOL = 1e-5


def _random_grid(rng, shape):
    return rng.uniform(-1.0, 1.0, size=shape).astype(REAL_DTYPE)


@pytest.mark.parametrize("shape", [(7,), (4, 5), (3, 4, 3)])
@pytest.mark.parametrize("values_on", ["vertices", "cells"])
@pytest.mark.parametrize("negate", [False, True])
def test_values_match_under_fil(shape, values_on, negate):
    """diff.values[i] must equal under_fil.cube_value_by_sorted_id(i) for every cube."""
    data = _random_grid(np.random.default_rng(0), shape)
    df = od.cube_filtration(data, negate=negate, values_on=values_on, max_dim=len(shape))
    for i in range(df.size()):
        assert df.under_fil.cube_value_by_sorted_id(i) == pytest.approx(float(df.values[i]))


@pytest.mark.parametrize("shape", [(7,), (4, 5), (3, 4, 3)])
@pytest.mark.parametrize("values_on", ["vertices", "cells"])
@pytest.mark.parametrize("negate", [False, True])
def test_fil_equivalent_to_non_diff(shape, values_on, negate):
    """The underlying filtration is the same (value sequence) as the non-diff cube_filtration."""
    data = _random_grid(np.random.default_rng(1), shape)
    fil_nd = oin.cube_filtration(data, negate=negate, values_on=values_on, max_dim=len(shape))
    df = od.cube_filtration(data, negate=negate, values_on=values_on, max_dim=len(shape))

    assert fil_nd.size() == df.size()
    nd_values = sorted(fil_nd.cube_value_by_sorted_id(i) for i in range(fil_nd.size()))
    df_values = sorted(float(df.values[i]) for i in range(df.size()))
    for a, b in zip(nd_values, df_values):
        assert a == pytest.approx(b)


def test_wrap_rejected():
    data = np.zeros((3, 3), dtype=REAL_DTYPE)
    with pytest.raises(RuntimeError, match="wrap"):
        od.cube_filtration(data, wrap=True)


def test_unsupported_ndim_rejected():
    # grids up to 4D are supported now; 5D still falls through to the error
    data = np.zeros((2, 2, 2, 2, 2), dtype=REAL_DTYPE)
    with pytest.raises(RuntimeError, match="ndim"):
        od.cube_filtration(data)


@pytest.mark.skipif(not HAS_TORCH, reason="requires torch")
def test_torch_autograd_sum_of_values():
    """Summing all cube values should produce gradients equal to per-element critical counts."""
    data = torch.tensor(_random_grid(np.random.default_rng(2), (4, 4)), requires_grad=True)
    df = od.cube_filtration(data, max_dim=2)
    loss = df.values.sum()
    loss.backward()

    # Sanity: total gradient == number of cubes (each cube contributes 1 to exactly one data element)
    assert float(data.grad.sum()) == pytest.approx(df.size())


@pytest.mark.skipif(not HAS_TORCH, reason="requires torch")
def test_torch_autograd_finite_difference():
    """Finite-difference check against autograd on a small 2D grid."""
    rng = np.random.default_rng(3)
    data_np = _random_grid(rng, (3, 3))
    data = torch.tensor(data_np, requires_grad=True)
    df = od.cube_filtration(data, max_dim=2)
    loss = (df.values ** 2).sum()
    loss.backward()
    grad_auto = data.grad.clone().detach().numpy()

    grad_fd = np.zeros_like(data_np)
    for idx in np.ndindex(data_np.shape):
        base = data_np.copy()
        base[idx] += FD_EPS
        hi = float((od.cube_filtration(base, max_dim=2).values ** 2).sum())
        base[idx] -= 2 * FD_EPS
        lo = float((od.cube_filtration(base, max_dim=2).values ** 2).sum())
        grad_fd[idx] = (hi - lo) / (2 * FD_EPS)

    np.testing.assert_allclose(grad_auto, grad_fd, atol=FD_ATOL, rtol=FD_RTOL)


@pytest.mark.skipif(not HAS_TORCH, reason="requires torch")
@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_topology_optimizer_dispatch(ndim):
    """TopologyOptimizer must pick the correct cube-specific C++ class by ndim."""
    shape = tuple(3 + i for i in range(ndim))
    data = torch.tensor(_random_grid(np.random.default_rng(4), shape), requires_grad=True)
    df = od.cube_filtration(data, max_dim=ndim)
    opt = od.TopologyOptimizer(df, with_crit_sets=True)
    expected_cls_name = f"TopologyOptimizerCube_{ndim}D"
    assert type(opt.under_opt).__name__ == expected_cls_name

    opt.ensure_hom_reduced()
    dgms = opt.compute_diagram(include_inf_points=True)
    assert dgms.in_dimension(0).shape[1] == 2


@pytest.mark.skipif(not HAS_TORCH, reason="requires torch")
def test_topology_optimizer_simplify_runs():
    """simplify(epsilon) should run end-to-end on a cubical filtration."""
    data = torch.tensor(_random_grid(np.random.default_rng(5), (5, 5)), requires_grad=True)
    df = od.cube_filtration(data, max_dim=2)
    opt = od.TopologyOptimizer(df, with_crit_sets=True)
    opt.ensure_hom_reduced()
    iv = opt.simplify(epsilon=0.1, strategy=oin.DenoiseStrategy.BirthBirth, dim=0)
    # IndicesValues is a (indices, values) pair; lengths must agree.
    assert len(list(iv[0])) == len(list(iv[1]))


@pytest.mark.skipif(not HAS_TORCH, reason="requires torch")
@pytest.mark.parametrize("values_on", ["vertices", "cells"])
@pytest.mark.parametrize("negate", [False, True])
@pytest.mark.parametrize("n_threads", [1, 4])
def test_diff_cube_filtration_respects_max_dim(values_on, negate, n_threads):
    """Differentiable cube_filtration must truncate to max_dim < ndim and keep gradients exact."""
    rng = np.random.default_rng(7)
    data_np = _random_grid(rng, (5, 5, 5))
    data_trunc = torch.tensor(data_np, requires_grad=True)
    data_full = torch.tensor(data_np, requires_grad=True)

    df_trunc = od.cube_filtration(data_trunc, negate=negate, max_dim=2, values_on=values_on, n_threads=n_threads)
    fil_nd = oin.cube_filtration(data_np, negate=negate, max_dim=2, values_on=values_on, n_threads=n_threads)
    df_full = od.cube_filtration(data_full, negate=negate, max_dim=3, values_on=values_on, n_threads=1)

    assert df_trunc.under_fil.max_dim == 2
    assert len(df_trunc) == len(fil_nd)
    nd_values = np.array([fil_nd.cube_value_by_sorted_id(i) for i in range(len(fil_nd))])
    np.testing.assert_allclose(df_trunc.values.detach().numpy(), nd_values, atol=0.0, rtol=0.0)

    dgms_trunc = od.persistence_diagram(df_trunc, include_inf_points=False)
    dgms_full = od.persistence_diagram(df_full, include_inf_points=False)
    assert dgms_trunc[0].shape[0] > 0 and dgms_trunc[1].shape[0] > 0
    (dgms_trunc[0].sum() + dgms_trunc[1].sum()).backward()
    (dgms_full[0].sum() + dgms_full[1].sum()).backward()

    assert data_trunc.grad is not None
    assert torch.isfinite(data_trunc.grad).all()
    assert torch.any(data_trunc.grad != 0)
    np.testing.assert_allclose(
        data_trunc.grad.detach().numpy(),
        data_full.grad.detach().numpy(),
        atol=1e-12,
        rtol=0.0,
    )
