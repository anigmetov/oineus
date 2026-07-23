# Column representations in decomposition manipulation

## Scope

This note records the review and implementation status for working-column
representations in:

- Piekenbrock-Perea move schedules and vineyard transpositions
- Luo-Nelson warm starts
- Giunti-Lazovskis SiRUP simplex removal

The selected representation is
`ReductionParams::advanced.col_repr`: `Set`, `Heap`, `Full`, or `BitTree`.
Matrix columns remain canonical sorted sparse vectors at rest.

## Original finding

Initial reduction and the `compute_u_*` methods honored the requested
representation, but decomposition manipulation did not. Warm starts, moves,
vineyards, and SiRUP updated at-rest sparse vectors directly through
`SimpleSparseMatrixTraits::add_to_column`.

This was especially expensive in warm reduction, where one destination can
receive many pivot columns. Every addition merged and materialized the whole
sparse vector. `move_left` has similar repeated-destination phases. It also
made representation-ablation experiments invalid: the representation changed
setup reduction but not the update being measured.

## Implemented design

Manipulation now constructs runtime-selected working columns from the
decomposition's recorded `col_repr_`.

- A workspace owns reusable `R` and `V` working columns and reserves dense
  storage once.
- Vineyard and move schedules reuse one workspace for the whole schedule.
- Warm reduction and `MakeUpperTriangular` load a destination once, perform
  all pivot additions in the selected structure, and materialize once.
- `move_left` caches its repeatedly updated destination during subdiagonal
  clearing. It maintains the queried support delta locally and updates the
  row-incidence index only when the destination is flushed.
- `RestoreLeft` retains a destination across consecutive reductions and
  flushes before that column is needed as a donor or a different destination
  becomes active.
- SiRUP uses the selected representation for both `R` and `V` updates.

For indexed matrices, a flush materializes the canonical result and computes
the exact symmetric difference between the old and new supports. The
destination index is toggled only in changed row-incidence lists. This is
required for `HeapColumn`, whose internal heap may contain lazy duplicate
entries that do not describe the final support.

`RestoreRight` and most vineyard/SiRUP updates touch each destination only
once. They still use the selected working structure, but materialize after the
single update because subsequent algorithm steps query the live matrices or
row indices.

## SiRUP batch correctness

SiRUP processes removed cells in decreasing order. Its update set for row
`j` must exclude only `j` and columns already processed and cleared. It must
not exclude every column that belongs to the removal batch.

A lower-index cell scheduled for later removal can still be updated in the
current step and then serve as a donor in a later step. Filtering all
batch-dead columns is therefore incorrect when `V` is invertible but not upper
triangular. The implementation now leaves pending removed columns in the
update set. Previously processed columns are absent naturally because their
columns were cleared and removed from the `V` row-incidence index.

The regression case is a square triangulated by edge `{0,3}`. Starting from a
standard reduction, the elementary basis change `V[5] += V[7]`, with
`R[7] = 0`, preserves reduced `R` and `R = D V` while making `V`
non-upper-triangular. Batched removal of
`{0, 4, 5, 6, 9, 10}` now agrees with from-scratch reduction.

## Statistics

SiRUP now records its membership and pivot queries and its global/local scan
work in `DecompositionManipStats`. The scan count includes validation,
construction of the `V` row index, compaction, dimension rebuilding, and pivot
rebuilding. Column additions and before/after fill remain recorded separately.

These counters are not a replacement for wall time. Representation studies
should time manipulation separately from initial reduction and should report
at least column additions, queries/scans, and `R`/`V` fill.

## Test coverage

C++ tests exercise every representation for:

- vineyard transposition
- both move directions
- complete move schedules
- warm reduction with both clearing modes and `MakeUpperTriangular`
- SiRUP on the non-upper-triangular batch regression

The checks include `R = D V`, reducedness, persistence pairings against a
from-scratch reduction, unit triangularity where required, pivot maps, and
row-incidence maps. Existing randomized and exhaustive manipulation tests
remain in place, as do repeated SiRUP and warm-start tests.

Performance conclusions should still be based on representative empirical
workloads. In particular, benchmark both many short update chains and long
chains where the same decomposition accumulates fill-in.
