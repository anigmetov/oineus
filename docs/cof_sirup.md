# Corrected cohomological simplex removal over F₂

CoF-SiRUP updates a materialized reduced coboundary matrix after a
coface-closed deletion. It is separate from homological SiRUP
(`Decomposition.remove_simplices`), which is unchanged.

## Using an Oineus reduction

```python
import oineus as oin

p = oin.ReductionParams(n_threads=1, compute_v=False, use_clearing=False)
dc = oin.Decomposition(fil, True)  # classic path retains original D and R
dc.reduce(p)

old_ids = fil.star_closure(seed_sorted_ids)
reverse_ids = [len(fil) - 1 - k for k in old_ids]
s = dc.remove_simplices_cohomology(reverse_ids, assume_triangular=True)
fil = fil.without_cells(old_ids)
diagram = dc.diagram(fil)
```

The removal argument is a set (the method sorts and deduplicates), in **old
matrix order**, not ascending filtration order. On repeated edits generate
IDs against the current filtration. If using a raw matrix with
`Decomposition(D, n, True)`, pass the already antitransposed coboundary
matrix: the raw constructor does not change its orientation. A raw matrix
has one synthetic dimension block by default. The returned decomposition is
compact and reusable; diagrams take the corresponding survivor filtration.

The input must be reduced, and (R=DV) must hold for *some* unit upper
triangular (V). R-only clients explicitly assert that provenance with
`assume_triangular=True`. This is not a switch to repair arbitrary reduced
matrices. Preserving the old persistence pairs or lower-left ranks does not
suffice. Use classic reduction or a prepared materialized R; a fused
pivots-only result cannot be updated. Do not mutate the decomposition's
matrices or pivot table behind the API.

If the initial reduction stored V, the method checks its unit upper
triangular structure, takes its principal restriction, and mirrors the XORs
in V. It neither constructs V for R-only callers nor guarantees canonical
representatives for V-tracking callers. In particular, it does not do
NRC's preliminary basis clearing. Any cached U, dynamic row indices and ELZ
flags are invalidated after a nonempty update.

## Loading external R only

```python
# Input is sparse columns in matrix order. For diagrams, supply dimension
# sizes in ordinary geometric order (vertices, edges, triangles, ...).
dc = oin.Decomposition.from_reduced_coboundary(r_columns, dimension_sizes)
s = dc.remove_simplices_cohomology(
    reverse_ids, assume_triangular=True, assume_coface_closed=True
)
```

The factory checks sorted, unique, strictly upper entries, unique pivots,
and dimension sizes, then initializes the pivot table. It cannot certify R
against absent D. With retained D, the update always checks that **removed
coboundary columns have no surviving rows**, even if
`assume_coface_closed=True`. Without D, independently ensure coface closure
from the source filtration or incidence before giving this assertion.

## Local repair and timing

For each removed simplex in increasing matrix order, remove its pivot from
the owner table. If a column lost that pivot, follow just the active pivot
conflict. On a collision, add the earlier column to the later one, update
ownership and continue from the later column. A single deletion can change
many columns, though only one conflict is active at a time. The active low
strictly decreases on each repair.

Compaction is deferred, not the algebra of deletion: at every step all
previously removed rows are logically absent. When a removed row would
become a pivot, it is physically popped; interior entries are projected out
at compaction because projection commutes with XOR. Rows and columns queued
for later removal still participate until their own turn. This distinction
matters: restricting the entire batch and then doing a fresh reduction on
that matrix can give the same barcode but a different R and V.

`CoFSiRUPStats.elapsed_update` measures the local pivot repair, including its
scratch use. `elapsed_validation` includes structure/assumption checks,
sorting, closure checking, and any deferred materialization.
`elapsed_compaction` covers filtering/remapping matrix data, pivots and
dimensions. `elapsed_total` includes all three, but not factory
construction, file loading, making a survivor filtration, or extracting a
barcode. Report those separately for end-to-end comparisons. Counters record
R/V XORs, number of pivot losses and the longest repair chain.
