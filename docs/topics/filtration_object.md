# Working with a filtration

Every builder in {doc}`filtrations` -- alpha, VR, Freudenthal, cubical, or
custom -- returns the same kind of thing: an opaque *filtration* object
that you hand off to a decomposition, a one-shot helper, or a
differentiable layer. Most of the time you do not need to do anything to
it before passing it along. When you do, this page collects the methods
worth knowing.

For brevity, examples below build a small simplicial filtration with
{py:func}`oineus.list_to_filtration`. The methods shown work identically
on filtrations produced by any other builder; the only differences for
cubical and product filtrations are noted at the end.

## A running example

```{code-block} python
import numpy as np
import oineus as oin

#   2 ---- 0.8 ---- 1
#    \              /
#     0.5        0.9
#       \        /
#        \      /
#         \    /
#          \  /
#           0
data = [
    (0, [0],       0.2),
    (1, [1],       0.1),
    (2, [2],       0.3),
    (3, [0, 1],    0.9),
    (4, [0, 2],    0.5),
    (5, [1, 2],    0.8),
    (6, [0, 1, 2], 1.0),
]
fil = oin.list_to_filtration(data)
```

## Inspecting cells

```{code-block} python
print(fil.size())                 # 7
print(fil.size_in_dimension(1))   # 3 edges
print(fil.max_dim)                # 2 (highest cell dimension)

for sigma in fil.cells():
    print(sigma)                  # human-readable form

first_cell = fil.cell(0)          # index in filtration order
print(first_cell.vertices, first_cell.value)
```

`cells()` returns a copy of every cell in filtration order. For
simplicial filtrations the alias `simplices()` is also available.

Indices into the filtration:

- `fil.cell(i)` -- cell at filtration-order index `i` (this is the
  `sorted_id`).
- `fil.cell_value_by_sorted_id(i)` -- just the filtration value.
- `fil.id_by_sorted_id(i)` -- the `id` you supplied when building.
- `fil.sorted_id_by_id(id)` -- inverse lookup.

Diagram points reference cells by their filtration-order index, so this
is the right side of every "which cell killed this class?" question.

## Filtering and subsetting

A *subfiltration* keeps a subset of cells (which must itself be a valid
filtration -- if you keep a triangle, you keep its edges and vertices).
Pass any Python callable that decides which cells survive:

```{code-block} python
# Keep cells with value <= 0.8.
sub = fil.subfiltration(lambda cell: cell.value <= 0.8)
print(sub.size())                 # 5 (drops the [0,1] edge and the triangle)
```

This is the natural way to slice a filtration at a threshold without
re-building from scratch. The result is itself a filtration with
`.is_subfiltration_` set internally; you can reduce it like any other.

To keep the subcomplex spanned by a set of vertices, use
`induced_subfiltration` with a boolean mask indexed by vertex id (one
entry per vertex id up to the largest; for builder-made filtrations the
ids are 0 .. n-1, except for `cech_filtration(..., vertex_ids=...)`,
whose ids are the given `vertex_ids`).
It runs in C++, works on every simplicial and cubical filtration, and
keeps the filtration's cell encoding:

```{code-block} python
in_A = np.zeros(fil.n_vertices(), dtype=bool)
in_A[[0, 2]] = True
sub = fil.induced_subfiltration(in_A)  # vertices 0, 2 and the edge [0, 2]
```

For a Vietoris-Rips or Cech filtration this is the filtration of the
chosen points at the same threshold (keeping this filtration's vertex
ids), which makes it the natural subcomplex $L$ for {doc}`kicr`. It is
not the alpha filtration of the chosen points: the alpha complex depends
on all of them. For cubical and Freudenthal
filtrations the vertex id is the C-order index of the grid point (for
cubes, of the grid of cube corners).

## Cell identity: `uid` and raw uids

Every cell has a `uid` (within the limits below), an integer (a pair of
integers for product cells) that identifies the cell by its vertex set. It does
not depend on how a filtration stores its cells, so the same simplex has the
same `uid` in every filtration on the same vertex numbering: fat or bit-packed,
built on any number of points. Use it to find cells of one filtration in
another:

```{code-block} python
sorted_id_in_K = K.sorted_id_by_uid(L.cell(i).uid)
val_in_K       = K.value_by_uid(L.cell(i).uid)
cell_in_K      = K.cell_by_uid(L.cell(i).uid)

# Bulk lookup (-1 where a uid is absent from K):
uids_in_L         = [c.uid for c in L.cells()]
sorted_ids_in_K   = K.sorted_ids_by_uids(uids_in_L)
```

This works identically across simplicial, cubical, and product filtrations
(taking `(uid_1, uid_2)` pairs for product cells). The single-cell accessors
raise `IndexError` when a `uid` is absent from the filtration; the bulk
`sorted_ids_by_uids` returns `-1` for absent cells.

A `uid` changes when the vertices are renumbered. For cubical and
Freudenthal filtrations the vertex numbering is the grid position, so a
`uid` is tied to the grid shape.

The `uid` of a simplex packs its rank in the combinatorial number
system and its number of vertices into 128 bits, so it exists only for
simplices with at most 14 vertices (dimension 13) and not too large
vertex ids: up to dimension 3 any id below 4e9 is fine; the largest ids
are about 7.6e7 in dimension 4, 5e6 in dimension 5, 7.3e5 in dimension
6, 1.7e5 in dimension 7, 2.4e4 in dimension 9 and 2.8e3 in dimension 13.
A filtration of fat simplices (`oineus.Simplex`) beyond these limits is
rejected with an error. `vr_filtration` stores fat simplices with
`packed=False`, or when no bit-packed word fits, for example with more
than 2.1e6 points at `max_dim=5`; `freudenthal_filtration` does with
`slim=False` or `wrap=True`. Bit-packed and slim Freudenthal filtrations
hold larger simplices, but reading `uid` from such a cell raises
`ValueError` (so does `boundary()` when its facets are beyond the
limits too); use the raw uids below for them.

Distinct cells of one filtration have distinct uids: a filtration given
the same cell twice is rejected.

Internally a filtration may key its cells differently: bit-packed
point-cloud filtrations pack the vertex ids into one 64- or 128-bit word,
and Freudenthal filtrations store an anchor vertex and a simplex type
(for fat and cubical filtrations the internal key is the `uid`).
`fil.raw_uids()` returns these internal keys in filtration order, and
`fil.sorted_ids_by_raw_uids(uids)` maps them back to sorted ids (`-1`
where a uid is absent). They are the fastest way to look cells up, but a
raw uid means something only for the filtration it came from and for
filtrations with the same encoding and geometry, such as its
subfiltrations. A raw uid taken from a filtration with another cell type,
grid shape, or `max_dim` at construction can silently match an unrelated
cell.

## Bulk value updates

Setting new filtration values on the existing cells (for example, after a
gradient step in a topology-optimization loop):

```{code-block} python
new_values = np.asarray([0.0, 0.0, 0.0, 0.7, 0.4, 0.6, 0.9])
fil.set_values(new_values, n_threads=1)
```

The array must have length `fil.size()` and is indexed by filtration
order (`sorted_id`). After `set_values`, the filtration is re-sorted to
keep the cells in non-decreasing value order, which means the old
filtration-order indices into `new_values` no longer point at the same
cells.

## Boundary and coboundary matrices

```{code-block} python
D    = fil.boundary_matrix(n_threads=1)            # full boundary matrix
D1   = fil.boundary_matrix_in_dimension(1)         # only the d_1 block
Dco  = fil.coboundary_matrix(n_threads=1)          # cohomology
```

Each returns a sparse Z_2 column matrix (a list of columns, each a list
of row indices). For SciPy-friendly views, use
{py:func}`oineus.to_scipy_matrix`. After reducing a {py:class}`oineus.Decomposition`
the matrices you typically want are `R`, `V`, `U` on the
`Decomposition` object itself (see {doc}`decomposition`); the methods here
are for accessing the unreduced boundary of the filtration.

## Filtration-order arithmetic

Building a mapping cylinder, a relative pair, or a product filtration
sometimes needs a "value that is strictly earlier (or later) than every
cell". Hard-coding `-inf` / `+inf` is wrong when the data already
contains `-inf`; use the filtration's sentinels:

```{code-block} python
fil.neg_infinity()      # earlier than every cell
fil.infinity()          # later than every cell
fil.fil_min(a, b)       # the one that enters earlier (respects negate)
fil.fil_max(a, b)       # the one that enters later
```

`fil_min` / `fil_max` know whether the filtration is sublevel or
superlevel, so they always return "the right one" rather than the
numerical min / max. {py:func}`oineus.mapping_cylinder` and
{py:func}`oineus.multiply_filtration` use these internally.

## Sorting permutations

```{code-block} python
perm     = fil.sorting_permutation()       # original_id -> sorted_id
inv_perm = fil.inv_sorting_permutation()   # sorted_id -> original_id
```

Mostly useful when you have parallel data (gradients, weights, ...)
indexed by the `id` you supplied at construction time and want to align
it with the filtration-order indices returned by the decomposition.

## Cubical filtrations

A cubical filtration built with {py:func}`oineus.cube_filtration` has the
same surface: `cells()`, `size()`, `size_in_dimension(d)`, `max_dim`,
`boundary_matrix(...)`, `subfiltration(predicate)`, `set_values(...)`,
`neg_infinity()` / `infinity()` / `fil_min` / `fil_max`. The only
difference is that the objects yielded by `cells()` are cubical cells
(with a vertex set living on the grid) rather than simplices.

```{code-block} python
import numpy as np
import oineus as oin

img = np.array([[1.0, 2.0, 1.5],
                [0.5, 3.0, 2.5],
                [2.0, 1.0, 0.8]])

fil = oin.cube_filtration(img, negate=False, values_on="vertices")
print(fil.size(), fil.max_dim)

low = fil.subfiltration(lambda c: c.value <= 1.5)
```

The decomposition machinery and the one-shot helpers work the same way
for cubical filtrations; nothing on the user side cares about the cell
type.

## Products of simplices

Product cells appear when you build a *mapping cylinder* (an inclusion
$L \hookrightarrow K$ as a simplicial subcomplex of $K \times [0, 1]$)
or when you multiply a filtration by a single auxiliary cell. The
factory functions hide the product-cell bookkeeping:

```{code-block} python
import oineus as oin

# Two simplicial filtrations on overlapping vertex sets.
fil_K = oin.list_to_filtration([
    (0, [0], 0.0), (1, [1], 0.0), (2, [2], 0.0),
    (3, [0, 1], 0.6), (4, [1, 2], 0.7), (5, [0, 2], 0.8),
])
fil_L = oin.list_to_filtration([
    (0, [0], 0.0), (1, [1], 0.0), (2, [2], 0.0),
    (3, [0, 1], 0.5),
])

# Two auxiliary vertices, used as the cone points of the cylinder.
v_top    = oin.Simplex([10], 0.0)
v_bottom = oin.Simplex([11], 0.0)

fil_cyl = oin.mapping_cylinder(fil_L, fil_K, v_top, v_bottom)
print(fil_cyl.size())
print(fil_cyl.cell(0))
```

You can also build a plain product of a filtration with a single
auxiliary simplex:

```{code-block} python
sigma = oin.Simplex([10], 0.0)
fil_prod = oin.multiply_filtration(fil_K, sigma)
```

The same methods used above (`cells()`, `size()`, `subfiltration(...)`,
`boundary_matrix(...)`, `neg_infinity()`, ...) all work here. For the
common kernel/cokernel-of-a-cylinder workflow, the high-level helper
{py:func}`oineus.compute_ker_cok_reduction_cyl` builds the cylinder, the
inclusion, and the KICR object in one call -- see {doc}`mapping_cylinder`
and {doc}`kicr`.

## See also

- {doc}`filtrations` -- which builder produces which filtration.
- {doc}`decomposition` -- once you have a filtration, the reduction
  pipeline.
- {doc}`mapping_cylinder` -- product cells and the cylinder construction
  in more depth.
