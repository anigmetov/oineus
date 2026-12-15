"""Differentiable mixup barcodes (torch and jax).

Differentiable variant of oineus.mixup_barcodes (Wagner, Arustamyan,
Wheeler, Bubenik, arXiv:2402.15058): the mixup triples (birth,
image_death, death) in every degree, and all the summary statistics
derived from them (total mixup, total / mean mixup percentage), are
differentiable with respect to the coordinates of both point clouds A
and B.

Gradient story: each finite mixup triple is identified by the sorted ids
of its (birth, image death, death) cells in the full filtration
K = VR(A u B), so the triples tensor is a pure gather
values_K[index_triples] into the values of the differentiable VR
filtration of the union -- exactly the dgm-loss mechanism of
oineus.diff.kicr_diagrams -- and gradients flow through the framework's
native autograd of the gather to the critical-edge distances and hence
to the coordinates of A and B. The statistics are smooth functions of
the triples (sums, ratios, means with a fixed bar count), so they are
differentiable wherever the underlying pairing is locally constant
(the generic situation, as with ordinary persistence).

Only finite triples are returned (mirroring oineus.diff.kicr_diagrams);
the statistics of the non-differentiable variant are computed over the
finite triples as well, so the two agree in value.

Note: like oineus.diff.vr_filtration, cell values are computed as
sqrt(dist^2 + eps), so degree-0 births are sqrt(eps) instead of 0 and
all values carry an O(eps) shift; reduce eps if this matters.
"""


from .. import mixup as _mixup
from ._backend import infer_backend
from ._tensor_utils import real_dtype_for_tensor, tensor_to_real_numpy
from .kicr import gather_diagram
from .vietoris_rips import vr_filtration as diff_vr_filtration

__all__ = ["DiffMixupBarcodes", "mixup_barcodes"]


class DiffMixupBarcodes:
    """Differentiable mixup barcodes: dict-like dim -> (n, 3) tensor.

    Each row of in_dimension(dim) / self[dim] is a finite mixup triple
    (birth, image_death, death) with birth <= image_death <= death,
    differentiable with respect to the coordinates of A and B. The
    integer pairing behind each tensor (sorted ids in the union VR
    filtration) is available via index_triples_in_dimension.

    Statistics (per degree, differentiable scalars of the backend;
    a zero constant when the barcode in that degree is empty):

    * total_persistence(dim) = sum(death - birth)
    * total_mixup(dim) = sum(death - image_death)
    * total_mixup_percentage(dim) = sum((death - image_death) / (death - birth))
    * mean_mixup_percentage(dim) = their mean, in [0, 1]

    Essential bars are not represented (they carry zero mixup with the
    default truncation); the non-differentiable oineus.mixup_barcodes
    computes its statistics over the finite triples as well, so the
    statistics agree in value.
    """

    def __init__(self, diagrams, index_triples, backend, max_dim):
        self._diagrams = diagrams
        self._index_triples = index_triples
        self._backend = backend
        self.max_dim = max_dim

    def in_dimension(self, dim):
        """Finite mixup triples in the given degree as an (n, 3) tensor."""
        if dim not in self._diagrams:
            raise KeyError(f"no mixup barcode in dimension {dim}; "
                           f"available: {sorted(self._diagrams)}")
        return self._diagrams[dim]

    def __getitem__(self, dim):
        return self.in_dimension(dim)

    def __contains__(self, dim):
        return dim in self._diagrams

    def __iter__(self):
        return iter(self.keys())

    def __len__(self):
        return len(self._diagrams)

    def keys(self):
        return sorted(self._diagrams)

    def index_triples_in_dimension(self, dim):
        """Sorted ids in the union VR filtration of the (birth, image death,
        death) cells, an (n, 3) int64 numpy array (a copy)."""
        if dim not in self._index_triples:
            raise KeyError(f"no mixup index triples in dimension {dim}; "
                           f"available: {sorted(self._index_triples)}")
        return self._index_triples[dim].copy()

    # No special zero constants are needed for empty degrees: a sum over an
    # empty tensor is already a zero scalar of the right dtype (and device,
    # for torch). Such a constant carries no autograd history, so calling
    # backward()/grad on an empty-degree statistic ALONE fails in torch;
    # summed with any non-empty term it is harmless.

    def _percentages(self, t):
        # NaN-safe (d - d') / (d - b): the eps-smoothed gathered values of a
        # positive-persistence bar can collide (near-duplicate points in
        # float32), so guard the division -- a collapsed bar contributes 0
        # without poisoning gradients
        num = t[:, 2] - t[:, 1]
        denom = t[:, 2] - t[:, 0]
        pos = denom > 0
        safe_denom = denom + (~pos) * 1.0
        return num / safe_denom * pos

    def total_persistence(self, dim):
        """Sum of death - birth over the finite triples (differentiable scalar)."""
        t = self.in_dimension(dim)
        return (t[:, 2] - t[:, 0]).sum()

    def total_mixup(self, dim):
        """Sum of the mixups death - image_death (differentiable scalar)."""
        t = self.in_dimension(dim)
        return (t[:, 2] - t[:, 1]).sum()

    def total_mixup_percentage(self, dim):
        """Sum of the per-bar mixup percentages (differentiable scalar).
        A bar whose gathered eps-smoothed persistence collapses to zero
        contributes 0."""
        return self._percentages(self.in_dimension(dim)).sum()

    def mean_mixup_percentage(self, dim):
        """Mean of the per-bar mixup percentages (differentiable scalar);
        a zero constant if the barcode is empty. A bar whose gathered
        eps-smoothed persistence collapses to zero contributes 0."""
        t = self.in_dimension(dim)
        if not len(t):
            return t.sum()  # zero scalar of the right dtype/device
        return self._percentages(t).mean()

    def __repr__(self):
        sizes = {d: len(self._index_triples[d]) for d in sorted(self._index_triples)}
        return f"DiffMixupBarcodes(backend={self._backend!r}, max_dim={self.max_dim}, bars={sizes})"


def mixup_barcodes(A, B, max_dim=1, max_diameter=None, eps=1e-6, n_threads=1):
    """Differentiable mixup barcodes of the point cloud A included into A u B.

    Same construction as oineus.mixup_barcodes -- Vietoris-Rips filtrations
    L = VR(A) and K = VR(A u B) over a common range of scales, mixup triples
    (birth, image_death, death) per degree from the induced matching between
    the barcode of L and the image barcode of H(L) -> H(K) -- but A and B
    are torch tensors or jax arrays (same framework for both) and the
    returned triples and statistics are differentiable with respect to the
    coordinates of both A and B.

    Args:
        A: (n_A, d) tensor, the point cloud whose features are tracked.
        B: (n_B, d) tensor of the same framework, mixed into A; may be None
            or empty (all mixup sub-bars empty, statistics zero).
        max_dim: largest homological degree; simplices up to dimension
            max_dim + 1 are enumerated. Default 1.
        max_diameter: common truncation threshold for both filtrations;
            default (None or negative): the enclosing radius of A (every finite bar of VR(A)
            and every image death lies below it).
        eps: smoothing constant of the differentiable VR values
            sqrt(dist^2 + eps) (see oineus.diff.vr_filtration).
        n_threads: parallelism of the underlying reductions.

    Returns:
        DiffMixupBarcodes with dict-like access to the (n, 3) triple tensors
        and differentiable statistics. Only finite triples are represented.

    JAX usage: an eager boundary, like oineus.diff.persistence_diagram --
    diagram sizes are data-dependent, so do not jit/vmap through this call;
    use it inside the function passed to jax.grad.
    """
    from .. import max_distance
    import eagerpy as epy
    import numpy as np

    backend = infer_backend(A)
    if backend is None:
        raise TypeError(
            "A must be a torch.Tensor or a jax array for differentiable "
            f"mixup barcodes, got {type(A).__name__}")
    if B is not None and len(B) and infer_backend(B) != backend:
        raise TypeError(
            f"A and B must belong to the same framework, got {backend!r} "
            f"and {infer_backend(B)!r}")
    if max_dim < 0:
        raise ValueError("max_dim must be non-negative")

    if A.ndim != 2:
        raise ValueError("A must be a 2D tensor of shape (n, d)")

    if len(A) == 0:
        empty_idx = _mixup.empty_dim_triples()[1]
        empty_t = {d: gather_diagram(A.reshape(-1), empty_idx, backend)
                   for d in range(max_dim + 1)}
        empty_i = {d: empty_idx.copy() for d in range(max_dim + 1)}
        return DiffMixupBarcodes(empty_t, empty_i, backend, max_dim)

    have_B = B is not None and len(B) > 0
    if have_B:
        if backend == "torch":
            import torch
            union = torch.cat([A, B], dim=0)
        else:
            import jax.numpy as jnp
            union = jnp.concatenate([A, B], axis=0)
    else:
        union = A

    # A as numpy in the Real of the union filtration K (float32 tensors run the
    # whole pipeline in float32; if concatenation promoted a mixed-dtype A, B
    # pair, A follows the promoted dtype), for the default threshold
    A_np = tensor_to_real_numpy(epy.astensor(A),
                                dtype=real_dtype_for_tensor(epy.astensor(union)))

    if max_diameter is None or max_diameter < 0:
        max_diameter = float(max_distance(A_np)) if len(A_np) >= 2 else 0.0

    # differentiable filtration of the union; L = its subcomplex spanned by A's points (= VR(A),
    # same threshold), restricted from K's own filtration so it has K's cell type and values
    # (see oineus.mixup)
    K = diff_vr_filtration(union, max_dim=max_dim + 1, max_diameter=max_diameter,
                           eps=eps, packed=True, n_threads=n_threads)
    if have_B:
        in_A = np.zeros(K.under_fil.n_vertices(), dtype=bool)
        in_A[:len(A_np)] = True
        L = K.under_fil.induced_subfiltration(in_A, n_threads=n_threads)
    else:
        L = K.under_fil

    # the non-diff core runs the KICR reduction and the birth-cell matching;
    # only its index triples are used here -- the values are re-gathered
    # from the differentiable filtration of the union
    mb = _mixup.mixup_barcodes_of_filtrations(K.under_fil, L, max_dim=max_dim,
                                              n_threads=n_threads)

    diagrams, index_triples = {}, {}
    for dim in range(max_dim + 1):
        finite_idx = mb.index_triples_in_dimension(dim)
        diagrams[dim] = gather_diagram(K.values, finite_idx, backend)
        index_triples[dim] = finite_idx

    return DiffMixupBarcodes(diagrams, index_triples, backend, max_dim)
