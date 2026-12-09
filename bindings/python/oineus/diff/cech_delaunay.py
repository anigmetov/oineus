import time
import numpy as np

try:
    import torch
except ImportError:  # torch-only module; guarded at call time
    torch = None

from .. import _delaunay_combinatorics, _periodic_delaunay_combinatorics, _oineus
from ._backend import require_torch
from ._tensor_utils import real_buffer_for
from .diff_filtration import DiffFiltration

def triangle_meb(p0, p1, p2, eps=1e-12):
    """
    Compute minimum enclosing ball center and radius squared for triangles.

    torch-only for now: raises ImportError without torch and TypeError for
    non-torch (e.g. jax) inputs.

    Args:
        p0, p1, p2: Tensor of shape (n, d) for n triangles in d dimensions
        eps: Small value for numerical stability

    Returns:
        centers: Tensor of shape (n, d) - MEB centers
        radii_sq: Tensor of shape (n,) - MEB radii squared
    """
    require_torch(p0, "triangle_meb")
    a = p1 - p0
    b = p2 - p0
    c = p2 - p1

    a_sq = torch.sum(a ** 2, dim=1)
    b_sq = torch.sum(b ** 2, dim=1)
    c_sq = torch.sum(c ** 2, dim=1)

    abc_sq = torch.stack((a_sq, b_sq, c_sq), dim=0)
    s_abc_sq, sort_idx = torch.sort(abc_sq, dim=0)
    obtuse_mask = s_abc_sq[2, :] > s_abc_sq[0, :] + s_abc_sq[1, :]

    d = p0.shape[1]
    if d == 2:
        cross = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
        area_2_sq = cross ** 2
    else:
        cross = torch.cross(a, b, dim=1)
        area_2_sq = torch.sum(cross ** 2, dim=1)

    # obtuse rows get a dummy denominator of 1 BEFORE the division: their
    # circumball values are overwritten by the diametral branch below, but a
    # 0-denominator (exactly degenerate triangle, which is always obtuse)
    # would poison backward through the overwritten entries (chain rule
    # multiplies the zeroed upstream gradient by inf/nan). Degenerate
    # non-obtuse triangles require duplicate points, which are unsupported.
    one = torch.ones_like(area_2_sq)
    circum_radii_sq = (a_sq * b_sq * c_sq + eps) / torch.where(obtuse_mask, one, 4 * area_2_sq + eps)

    if d == 3:
        cross_ab = cross
        cross_ab_sq = area_2_sq.unsqueeze(1)
        a_dot_a = a_sq.unsqueeze(1)
        b_dot_b = b_sq.unsqueeze(1)
        b_cross_axb = torch.cross(b, cross_ab, dim=1)
        axb_cross_a = torch.cross(cross_ab, a, dim=1)
        center_denom = torch.where(obtuse_mask.unsqueeze(1), one.unsqueeze(1), 2 * cross_ab_sq + eps)
        circum_centers = p0 + (a_dot_a * b_cross_axb + b_dot_b * axb_cross_a) / center_denom
    else:
        a_dot_a = a_sq.unsqueeze(1)
        b_dot_b = b_sq.unsqueeze(1)
        D = 2 * (a[:, 0:1] * b[:, 1:2] - a[:, 1:2] * b[:, 0:1])
        center_denom = torch.where(obtuse_mask.unsqueeze(1), one.unsqueeze(1), D + eps)
        ux = (b[:, 1:2] * a_dot_a - a[:, 1:2] * b_dot_b) / center_denom
        uy = (a[:, 0:1] * b_dot_b - b[:, 0:1] * a_dot_a) / center_denom
        circum_centers = p0 + torch.cat([ux, uy], dim=1)

    longest_edge_idx = sort_idx[2, :]

    midpoint_a = (p0 + p1) / 2
    midpoint_b = (p0 + p2) / 2
    midpoint_c = (p1 + p2) / 2

    centers = circum_centers.clone()
    radii_sq = circum_radii_sq.clone()

    if obtuse_mask.any():
        obtuse_longest = longest_edge_idx[obtuse_mask]
        mask_a = obtuse_longest == 0
        mask_b = obtuse_longest == 1
        mask_c = obtuse_longest == 2
        obtuse_indices = torch.where(obtuse_mask)[0]

        if mask_a.any():
            centers[obtuse_indices[mask_a]] = midpoint_a[obtuse_mask][mask_a]
        if mask_b.any():
            centers[obtuse_indices[mask_b]] = midpoint_b[obtuse_mask][mask_b]
        if mask_c.any():
            centers[obtuse_indices[mask_c]] = midpoint_c[obtuse_mask][mask_c]

        radii_sq[obtuse_mask] = s_abc_sq[2, obtuse_mask] / 4

    return centers, radii_sq


def tetrahedron_meb(p0, p1, p2, p3, eps=1e-12, return_centers=False, flat_tol=1e-9):
    """
    Compute minimum enclosing ball center and radius squared for tetrahedra.

    The MEB of a tetrahedron is one of:
    1. The circumsphere (all 4 vertices on boundary)
    2. A face's MEB (if opposite vertex is inside that MEB)
    3. An edge's MEB (if other two vertices are inside that MEB)

    Handles arbitrary tetrahedra, including the (near-)flat ones that occur
    in full Cech complexes (the alpha/Delaunay path never produces them):
    for tets whose volume is below flat_tol relative to their edge lengths
    the ill-conditioned circumsphere candidate is discarded, which is exact
    because the MEB of a flat 4-point set is always attained on a face.

    torch-only for now: raises ImportError without torch and TypeError for
    non-torch (e.g. jax) inputs.

    Args:
        p0, p1, p2, p3: Tensor of shape (n, 3) for n tetrahedra
        eps: Small value for numerical stability
        flat_tol: Relative flatness threshold; a tet is treated as flat when
            |6*volume| <= flat_tol * longest_edge**3

    Returns:
        centers: Tensor of shape (n, 3) - MEB centers
        radii_sq: Tensor of shape (n,) - MEB radii squared
    """
    require_torch(p0, "tetrahedron_meb")
    n = p0.shape[0]
    device = p0.device
    dtype = p0.dtype

    # Compute circumsphere of tetrahedron
    a = p1 - p0
    b = p2 - p0
    c = p3 - p0

    a_sq = torch.sum(a ** 2, dim=1, keepdim=True)
    b_sq = torch.sum(b ** 2, dim=1, keepdim=True)
    c_sq = torch.sum(c ** 2, dim=1, keepdim=True)

    cross_bc = torch.cross(b, c, dim=1)
    cross_ca = torch.cross(c, a, dim=1)
    cross_ab = torch.cross(a, b, dim=1)

    volume_6 = torch.sum(a * cross_bc, dim=1)

    # Near-flat tets make the circumsphere solve ill-conditioned, and a
    # degenerate one can even yield a spuriously SMALL radius. The MEB of a
    # flat 4-point set is always attained by a face candidate below, so
    # discarding the circumsphere for flat tets is exact. The mask only
    # selects a branch; it is computed from detached values.
    with torch.no_grad():
        e12_sq = torch.sum((p2 - p1) ** 2, dim=1)
        e13_sq = torch.sum((p3 - p1) ** 2, dim=1)
        e23_sq = torch.sum((p3 - p2) ** 2, dim=1)
        scale_sq = torch.max(torch.stack([
            a_sq.squeeze(1), b_sq.squeeze(1), c_sq.squeeze(1),
            e12_sq, e13_sq, e23_sq]), dim=0)[0]
        flat_mask = volume_6.abs() <= flat_tol * scale_sq ** 1.5

    numerator_vec = a_sq * cross_bc + b_sq * cross_ca + c_sq * cross_ab
    # copysign keeps eps from cancelling the denominator when volume_6 < 0,
    # and flat rows get a dummy denominator of 1 BEFORE the division: their
    # circumsphere candidate is discarded below, but a 0-denominator here
    # would poison backward through the unselected torch.where/min branches
    # (chain rule multiplies the zeroed upstream gradient by inf/nan).
    denom = 2 * volume_6 + torch.copysign(torch.full_like(volume_6, eps), volume_6)
    denom = torch.where(flat_mask, torch.ones_like(denom), denom)
    circum_disp = numerator_vec / denom.unsqueeze(1)
    circum_center = p0 + circum_disp
    circum_radii_sq = torch.sum(circum_disp ** 2, dim=1)

    # Compute MEB for each of the 4 faces
    face_centers_0, face_radii_sq_0 = triangle_meb(p1, p2, p3, eps)  # opposite to p0
    face_centers_1, face_radii_sq_1 = triangle_meb(p0, p2, p3, eps)  # opposite to p1
    face_centers_2, face_radii_sq_2 = triangle_meb(p0, p1, p3, eps)  # opposite to p2
    face_centers_3, face_radii_sq_3 = triangle_meb(p0, p1, p2, eps)  # opposite to p3

    # Check if opposite vertex is contained in face's MEB
    dist_sq_0 = torch.sum((p0 - face_centers_0) ** 2, dim=1)
    dist_sq_1 = torch.sum((p1 - face_centers_1) ** 2, dim=1)
    dist_sq_2 = torch.sum((p2 - face_centers_2) ** 2, dim=1)
    dist_sq_3 = torch.sum((p3 - face_centers_3) ** 2, dim=1)

    # Relative slack: for a flat tet (circumsphere masked out below) the true
    # MEB is a face ball whose contains-test compares a vertex lying ON the
    # ball with its radius -- a 1-ulp failure would leave no candidate at all
    rel_slack = 4 * torch.finfo(dtype).eps
    contains_0 = dist_sq_0 <= face_radii_sq_0 * (1 + rel_slack) + eps
    contains_1 = dist_sq_1 <= face_radii_sq_1 * (1 + rel_slack) + eps
    contains_2 = dist_sq_2 <= face_radii_sq_2 * (1 + rel_slack) + eps
    contains_3 = dist_sq_3 <= face_radii_sq_3 * (1 + rel_slack) + eps

    # Build candidate radii and centers
    inf_val = torch.tensor(float('inf'), dtype=dtype, device=device)

    # Candidates: circumsphere + the 4 contains-masked face MEBs. This set is
    # complete: the MEB support is 4 points (circumsphere), 3 points (an acute
    # face circumball, caught by the contains test), or 2 points (an edge's
    # diametral ball -- but then every face containing that edge has the same
    # ball as ITS MEB via the obtuse fallback in triangle_meb, so it already
    # appears here as a face candidate).
    all_radii_sq = torch.stack([
        torch.where(flat_mask, inf_val, circum_radii_sq),
        torch.where(contains_0, face_radii_sq_0, inf_val),
        torch.where(contains_1, face_radii_sq_1, inf_val),
        torch.where(contains_2, face_radii_sq_2, inf_val),
        torch.where(contains_3, face_radii_sq_3, inf_val),
    ], dim=0)

    # Find minimum radius for each tetrahedron
    min_radii_sq, min_idx = torch.min(all_radii_sq, dim=0)

    # Belt-and-suspenders for flat tets whose on-boundary vertex rounds
    # outside every face ball by more than rel_slack (all candidates inf):
    # grow the best face ball just enough to contain its opposite vertex.
    # Exact up to ulps in this tie case. Radii only -- centers gathered via
    # min_idx below are unreliable for such rows (return_centers callers
    # never see flat tets on the Delaunay path).
    no_candidate = torch.isinf(min_radii_sq)
    if no_candidate.any():
        grown = torch.min(torch.stack([
            torch.maximum(face_radii_sq_0, dist_sq_0),
            torch.maximum(face_radii_sq_1, dist_sq_1),
            torch.maximum(face_radii_sq_2, dist_sq_2),
            torch.maximum(face_radii_sq_3, dist_sq_3),
        ], dim=0), dim=0)[0]
        min_radii_sq = torch.where(no_candidate, grown, min_radii_sq)

    centers = None

    # Gather corresponding centers
    if return_centers:
        all_centers = torch.stack([
            circum_center,
            face_centers_0,
            face_centers_1,
            face_centers_2,
            face_centers_3,
        ], dim=0)
        centers = all_centers[min_idx, torch.arange(n)]

    return centers, min_radii_sq


def cech_delaunay_filtration(
    points,
    eps: float = 0.0,
    *,
    periodic: bool = False,
    bbox_min=None,
    bbox_max=None,
    exact: bool = False,
    packed: bool = True,
    print_time: bool = False,
):
    """Build a differentiable Cech-Delaunay filtration from a point cloud.

    The combinatorics of the alpha complex are computed via diode (CGAL); the
    filtration values are recomputed differentiably as squared minimum
    enclosing ball radii of each simplex, so gradients flow back to ``points``.

    torch-only for now: raises ImportError without torch and TypeError for
    non-torch (e.g. jax) point clouds.

    Args:
        points: ``(n, d)`` torch.Tensor with ``d in {2, 3}``. Differentiable.
        eps: Small value for numerical stability in the MEB computation.
        periodic: Use periodic Delaunay combinatorics and coherent simplex
            lifts on a flat torus.
        bbox_min, bbox_max: Fixed corners of the periodic axis-aligned box.
            Both are required when ``periodic=True``. Points must already be
            wrapped into the half-open domain ``[bbox_min, bbox_max)``.
        exact: Use diode's exact CGAL kernel for the detached combinatorics.
        packed: Use the compact bit-packed cell encoding (default True) for the
            Delaunay combinatorics when the vertex ids fit a 64/128-bit word.
            The values (and gradients) are recomputed here regardless of encoding.
        print_time: If True, print per-stage timings.

    Returns:
        DiffFiltration whose values are squared MEB radii.
    """
    require_torch(points, "cech_delaunay_filtration")
    if points.ndim != 2:
        raise ValueError("points must be a 2D tensor of shape (n_points, dim)")
    if points.shape[0] == 0:
        raise ValueError("points must be nonempty")
    if points.shape[1] not in (2, 3):
        raise ValueError("Cech-Delaunay only supports 2D and 3D point clouds")
    if not points.is_floating_point():
        raise TypeError("points must have a floating-point dtype")
    if not bool(torch.isfinite(points).all()):
        raise ValueError("points must be finite")

    box_width = None
    vertices_by_dim = None
    offsets_by_dim = None
    if periodic:
        if bbox_min is None or bbox_max is None:
            raise ValueError("bbox_min and bbox_max are required when periodic=True")
        bbox_min_tensor = torch.as_tensor(
            bbox_min, dtype=points.dtype, device=points.device
        ).detach()
        bbox_max_tensor = torch.as_tensor(
            bbox_max, dtype=points.dtype, device=points.device
        ).detach()
        expected_shape = (points.shape[1],)
        if bbox_min_tensor.shape != expected_shape or bbox_max_tensor.shape != expected_shape:
            raise ValueError(f"bbox_min and bbox_max must have shape {expected_shape}")
        bounds_are_finite = (
            bool(torch.isfinite(bbox_min_tensor).all())
            and bool(torch.isfinite(bbox_max_tensor).all())
        )
        if not bounds_are_finite:
            raise ValueError("bbox_min and bbox_max must be finite")
        box_width = bbox_max_tensor - bbox_min_tensor
        if not bool(torch.isfinite(box_width).all()):
            raise ValueError("bbox width must be finite in the points dtype")
        if not bool((box_width > 0).all()):
            raise ValueError("bbox_max must be greater than bbox_min on every axis")
        if not bool(((points >= bbox_min_tensor) & (points < bbox_max_tensor)).all()):
            raise ValueError("periodic points must lie in the half-open domain [bbox_min, bbox_max)")

    if print_time:
        start = time.time()

    points_np = points.detach().cpu().numpy()
    if periodic:
        alpha_fil, vertices_by_dim, offsets_by_dim = _periodic_delaunay_combinatorics(
            points_np,
            bbox_min_tensor.cpu().tolist(),
            bbox_max_tensor.cpu().tolist(),
            exact=exact,
            packed=packed,
        )
    else:
        alpha_fil = _delaunay_combinatorics(points_np, exact=exact, packed=packed)
    if print_time:
        elapsed = time.time() - start
        print(f"Delaunay construction elapsed: {elapsed:.3f}")

    if print_time:
        start = time.time()
    values_in_dim = [points.new_zeros(alpha_fil.size_in_dimension(0))]
    if print_time:
        elapsed = time.time() - start
        print(f"initialize dim-0 values elapsed: {elapsed:.3f}")

    for dim in range(1, alpha_fil.max_dim + 1):
        if print_time:
            start_dim = time.time()
        if dim == 1:
            if print_time:
                start = time.time()
            simplex_rows = vertices_by_dim[dim] if periodic else alpha_fil.get_edges()
            edges = torch.as_tensor(
                np.asarray(simplex_rows, dtype=np.int64),
                dtype=torch.long,
                device=points.device,
            )
            if periodic:
                offsets = torch.as_tensor(
                    offsets_by_dim[dim], dtype=points.dtype, device=points.device
                )
                edge_points = points[edges] + offsets * box_width
            else:
                edge_points = points[edges]
            if print_time:
                elapsed = time.time() - start
                print(f"dim 1 get edges elapsed: {elapsed:.3f}")

            if print_time:
                start = time.time()
            sqdists = torch.sum((edge_points[:, 0] - edge_points[:, 1]) ** 2, axis=1)
            radii_sq = 0.25 * sqdists
            if print_time:
                elapsed = time.time() - start
                print(f"dim 1 compute edge radii elapsed: {elapsed:.3f}")
            assert edges.shape[0] == radii_sq.shape[0]

        elif dim == 2:
            if print_time:
                start = time.time()
            simplex_rows = vertices_by_dim[dim] if periodic else alpha_fil.get_triangles()
            triangles = torch.as_tensor(
                np.asarray(simplex_rows, dtype=np.int64),
                dtype=torch.long,
                device=points.device,
            )
            if periodic:
                offsets = torch.as_tensor(
                    offsets_by_dim[dim], dtype=points.dtype, device=points.device
                )
                triangle_points = points[triangles] + offsets * box_width
            else:
                triangle_points = points[triangles]
            if print_time:
                elapsed = time.time() - start
                print(f"dim 2 get triangles elapsed: {elapsed:.3f}")

            if print_time:
                start = time.time()
            p0 = triangle_points[:, 0]
            p1 = triangle_points[:, 1]
            p2 = triangle_points[:, 2]
            if print_time:
                elapsed = time.time() - start
                print(f"dim 2 gather triangle points elapsed: {elapsed:.3f}")

            # ignore centers
            if print_time:
                start = time.time()
            _, radii_sq = triangle_meb(p0, p1, p2, eps)
            if print_time:
                elapsed = time.time() - start
                print(f"dim 2 triangle_meb elapsed: {elapsed:.3f}")

            assert triangles.shape[0] == radii_sq.shape[0]

        elif dim == 3:
            if print_time:
                start = time.time()
            simplex_rows = vertices_by_dim[dim] if periodic else alpha_fil.get_tetrahedra()
            tetra = torch.as_tensor(
                np.asarray(simplex_rows, dtype=np.int64),
                dtype=torch.long,
                device=points.device,
            )
            if periodic:
                offsets = torch.as_tensor(
                    offsets_by_dim[dim], dtype=points.dtype, device=points.device
                )
                tetra_points = points[tetra] + offsets * box_width
            else:
                tetra_points = points[tetra]
            if print_time:
                elapsed = time.time() - start
                print(f"dim 3 get tetrahedra elapsed: {elapsed:.3f}")

            if print_time:
                start = time.time()
            p0 = tetra_points[:, 0]
            p1 = tetra_points[:, 1]
            p2 = tetra_points[:, 2]
            p3 = tetra_points[:, 3]
            if print_time:
                elapsed = time.time() - start
                print(f"dim 3 gather tetra points elapsed: {elapsed:.3f}")

            if print_time:
                start = time.time()
            _, radii_sq = tetrahedron_meb(p0, p1, p2, p3, eps)
            if print_time:
                elapsed = time.time() - start
                print(f"dim 3 tetrahedron_meb elapsed: {elapsed:.3f}")

            assert tetra.shape[0] == radii_sq.shape[0]
        else:
            raise RuntimeError("Dimension not supported")

        if print_time:
            elapsed = time.time() - start_dim
            print(f"dim {dim} total elapsed: {elapsed:.3f}")

        if print_time:
            start = time.time()
        values_in_dim.append(radii_sq)
        if print_time:
            elapsed = time.time() - start
            print(f"append dim {dim} values elapsed: {elapsed:.3f}")

    # this will sort the simplices in the filtration correctly, cd_vals_np is not monotonic
    if print_time:
        start = time.time()
    cd_vals = torch.cat(values_in_dim)
    if print_time:
        elapsed = time.time() - start
        print(f"concatenate values elapsed: {elapsed:.3f}")

    if print_time:
        start = time.time()
    # contiguous buffer in the filtration's Real dtype -- read directly by set_values
    cd_vals_np = real_buffer_for(alpha_fil, cd_vals)
    if print_time:
        elapsed = time.time() - start
        print(f"convert values to buffer elapsed: {elapsed:.3f}")

    # set non-differentiable internal Oineus values:
    if print_time:
        start = time.time()
    alpha_fil.set_values(cd_vals_np)
    if print_time:
        elapsed = time.time() - start
        print(f"set alpha_fil values elapsed: {elapsed:.3f}")

    # gather in the filtration's sorted order: set_values breaks value ties by
    # buffer position, a per-dim (unstable) sort may permute ties differently
    # and attach a gradient to the wrong simplex
    if print_time:
        start = time.time()
    perm = torch.as_tensor(np.asarray(alpha_fil.inv_sorting_permutation(), dtype=np.int64), device=cd_vals.device)
    sorted_vals = cd_vals[perm]
    if print_time:
        elapsed = time.time() - start
        print(f"gather values elapsed: {elapsed:.3f}")

    if print_time:
        start = time.time()
    alpha_fil.kind = _oineus.FiltrationKind.CechDelaunay
    result = DiffFiltration(alpha_fil, sorted_vals)
    if print_time:
        elapsed = time.time() - start
        print(f"build DiffFiltration elapsed: {elapsed:.3f}")
    return result
