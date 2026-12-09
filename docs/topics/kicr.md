# Kernel, image, cokernel persistence

Given a simplicial map $f \colon L \hookrightarrow K$ (in Oineus, an
inclusion of one filtration into a larger one), the *map-induced
persistence module* decomposes into three new persistence modules: the
kernel, the image, and the cokernel. Their diagrams describe, respectively:
the classes in $L$ that die under the map, the classes in $K$ that are
hit by $L$, and the classes in $K$ that come from outside $L$. See
Cohen-Steiner-Edelsbrunner-Harer-Morozov for the foundations.

Oineus computes all three diagrams in one pass.

## Quick example

```{code-block} python
import oineus as oin

# K: a hollow square (4 vertices + 4 edges).
K = [
    [0, [0],    10.0],
    [1, [1],    10.0],
    [2, [2],    10.0],
    [3, [3],    10.0],
    [4, [0, 1], 10.0],
    [5, [1, 2], 10.0],
    [6, [0, 3], 10.0],
    [7, [2, 3], 10.0],
]

# L: a 2-edge subcomplex (vertices + two edges).
L = [
    [0, [0],    10.0],
    [1, [1],    10.0],
    [2, [2],    10.0],
    [3, [0, 1], 10.0],
    [4, [1, 2], 10.0],
]

kicr = oin.compute_kernel_image_cokernel_reduction(K, L)

print(kicr.kernel_diagrams().in_dimension(0))
print(kicr.image_diagrams().in_dimension(0))
print(kicr.cokernel_diagrams().in_dimension(0))
```

Either filtration can be passed as a Python list of
`(id, vertices, value)` triples (auto-converted via
{py:func}`oineus.list_to_filtration`) or as a pre-built
{py:class}`oineus.Filtration`. The vertex labels in $L$ must be a subset
of those in $K$, and every cell of $L$ must also be in $K$ at the same
filtration value -- this is what "inclusion" means.

## Reading the output

{py:func}`oineus.compute_kernel_image_cokernel_reduction` returns a
{py:class}`oineus.KerImCokReduced` object with five diagram accessors:

- `kicr.domain_diagrams()` -- persistence of $L$ alone.
- `kicr.codomain_diagrams()` -- persistence of $K$ alone.
- `kicr.kernel_diagrams()` -- diagram of $\ker f_*$.
- `kicr.image_diagrams()` -- diagram of $\mathrm{im}\, f_*$.
- `kicr.cokernel_diagrams()` -- diagram of $\mathrm{coker}\, f_*$.

Each accessor returns a {py:class}`oineus.Diagrams` object indexed by
homology dimension; use `.in_dimension(d)` to extract a 2D NumPy array.

## Configuring what gets computed

By default all three of kernel, image, and cokernel are computed. If you
only need one, pass a {py:class}`oineus.KICRParams`:

```{code-block} python
params = oin.KICRParams(kernel=True, image=False, cokernel=False)
kicr = oin.compute_kernel_image_cokernel_reduction(K, L, params=params)
```

Other useful `KICRParams` fields:

- `include_zero_persistence` -- include zero-persistence pairs in the
  output diagrams (default `False`). The analogue of
  `Decomposition.zero_pers_diagram(fil)` for KICR; see
  {doc}`decomposition`.
- `verbose`, `sanity_check` -- diagnostic flags.
- `n_threads` -- threads used for the reductions; defaults to the value
  used by the individual `ReductionParams` blocks below.
- `params_f`, `params_g`, `params_ker`, `params_im`, `params_cok` --
  per-stage {py:class}`oineus.ReductionParams`. Most users do not need to
  touch these. Pass a single `reduction_params=...` to
  `compute_kernel_image_cokernel_reduction` to populate all five with the
  same settings.

```{code-block} python
rp = oin.ReductionParams(n_threads=8, use_clearing=True)
kicr = oin.compute_kernel_image_cokernel_reduction(K, L, reduction_params=rp)
```

## Product filtrations

For map-induced persistence on a *mapping cylinder* of $f$ (rather than on
the inclusion $L \hookrightarrow K$ directly), Oineus has a separate
binding that operates on product filtrations:
{py:class}`oineus.KerImCokReducedProd`. The high-level helper
{py:func}`oineus.compute_ker_cok_reduction_cyl` wires together the two
inputs, builds the cylinder, and returns a `KerImCokReducedProd` -- see
{doc}`mapping_cylinder`.

`compute_kernel_image_cokernel_reduction` dispatches between the simplex
and product-simplex variants automatically by inspecting the cell type of
the first filtration.

## Building L

Oineus finds each cell of $L$ in $K$ by its vertex set, so by default (no
`vertex_map`, see below) $L$'s vertex `v` must be $K$'s vertex `v`: a
separately built $L$'s points must be the first points of $K$'s. The
simplest way to get a valid $L$ is to restrict $K$ to a set of vertices:

```{code-block} python
import numpy as np

X = np.vstack([A, B])
K = oin.vr_filtration(X, max_dim=2, max_diameter=r)
in_A = np.zeros(K.n_vertices(), dtype=bool)
in_A[:len(A)] = True
L = K.induced_subfiltration(in_A)  # = VR(A) at the same threshold
kicr = oin.compute_kernel_image_cokernel_reduction(K, L)
```

$L$ then has $K$'s cell encoding, values and order, so nothing is
converted or re-sorted. This works for Vietoris-Rips and Cech, but not
for alpha: the alpha complex of $A$ is not a subcomplex of the alpha
complex of $A \cup B$. For a Delaunay-sized nested pair use
{py:func}`oineus.function_delaunay_bifiltration`.

If $L$ numbers its vertices differently (a subsample `A = X[idx]`, or the
output of another tool), pass `vertex_map`: $L$'s vertex `v` is $K$'s
vertex `vertex_map[v]`.

```{code-block} python
L = oin.vr_filtration(X[idx], max_dim=2, max_diameter=r)
kicr = oin.compute_kernel_image_cokernel_reduction(K, L, vertex_map=idx)
```

`vertex_map` also relabels a Freudenthal $L$ on a crop of $K$'s grid.
Cubical filtrations do not support it.

$K$ and $L$ may also be built separately with different encodings.
Bit-packed filtrations with different field widths are matched directly.
For different cell types (fat vs bit-packed, 64- vs 128-bit packed words,
fat vs Freudenthal) the reduction copies $L$ into $K$'s cell type and
issues an {py:class}`oineus.EncodingConversionWarning`. Build both the
same way, for example with `induced_subfiltration`, to avoid the copy.
Other combinations (cubical vs simplicial, bit-packed vs Freudenthal,
float32 vs float64) raise a `TypeError`.

The algorithm requires $L$'s values to be $K$'s values restricted to $L$. Two
`KICRParams` fields validate the inputs:

- `check_shared_values` (default `True`) -- raise an error if $K$ and $L$
  assign different values to a shared cell beyond floating-point tolerance. The
  reduction also syncs its private copy of $L$ to $K$'s exact values so
  last-ULP noise cannot desynchronize domain diagrams or tie-breaking.
- `check_vertex_map` (default `False`) -- check up front that `vertex_map` is
  injective and sends every vertex to a vertex of $K$.

It also needs $L$'s order to be $K$'s order restricted to $L$, ties
included. If $L$ orders tied cells differently (for example under a
`vertex_map` that permutes vertices), the reduction re-sorts its own copy
of $L$ into $K$'s order. Your $L$ is never modified, but `kicr.fil_L`, the
indices of the domain diagrams and `kicr.sorted_L_to_sorted_K()` refer to
the reduction's copy: re-sorted in that case, and after a conversion in
$K$'s cell type (and, with a `vertex_map`, in $K$'s vertex numbering).

## When to reach for this vs. mapping cylinders

- **Use KICR directly** when the inclusion is a literal subcomplex of the
  same complex with the same filtration values on the shared cells. This
  is the case for thresholded VR / alpha at different radii, sublevel-set
  pairs at different thresholds, etc.
- **Use the mapping cylinder route** when the map is not an inclusion of
  the underlying complex but is some other simplicial map -- merging,
  collapsing, gluing. The cylinder construction turns a general
  simplicial map into an inclusion, after which KICR applies. The
  one-shot helper is {py:func}`oineus.compute_ker_cok_reduction_cyl`.

## See also

- {doc}`mapping_cylinder` -- how to handle non-inclusion simplicial maps.
- {doc}`relative_homology` -- relative diagrams of a pair $(K, L)$;
  related but algebraically different.
- {doc}`decomposition` -- the underlying reduction machinery; `KICRParams`
  carries one `ReductionParams` per sub-decomposition.
- `examples/python/example_kernel.py`, `tests/test_kicr.py`,
  `tests/test_api_kicr.py` -- runnable demos.
