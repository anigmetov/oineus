# Column representations in decomposition manipulation

## Scope

This note records the review and implementation status for working-column
representations in:

- Piekenbrock-Perea move schedules and vineyard transpositions
- Luo-Nelson warm starts
- Giunti-Lazovskis SiRUP simplex removal

The initial reduction selects `ReductionParams::advanced.col_repr`: `Set`,
`Heap`, `Full`, or `BitTree`. Each manipulation method can inherit that choice
or override it independently:

- `params.vineyards.col_repr`
- `params.move_schedules.col_repr`
- `params.warm_starts.col_repr`
- `params.sirup.col_repr`

Each override is optional; `None`/`std::nullopt` inherits the representation
recorded by the preceding reduction. Matrix columns remain canonical sorted
sparse vectors at rest.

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
method-specific parameter, falling back to the decomposition's recorded
`col_repr_`.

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

## Move-schedule strategies

The default move scheduler now implements Piekenbrock-Perea's cost-aware
heuristic. A per-dimension LIS fixes a longest common subsequence, so every
schedule has the minimum number of moves. At each step, the scheduler forms
the closest valid move for every remaining cell and chooses the candidate
whose result has minimum Spearman-footrule distance to the target order.
Prefix sums make each candidate score constant-time after the current
permutation has been scanned.

The old deterministic ascending-target order remains available as
`MoveScheduleStrategy::AscendingTarget` for the planned ablation;
`SpearmanFootrule` is the default. The former adjacent-transposition
implementation of an individual move also remains in the source under
`if (false)` with an ablation comment, but is not exposed as a master-branch
parameter.

Scheduling is restricted to the changed window in each dimension block.
Writing `w` for the total changed-window size and `d` for the number of moves,
the scheduling work is `O(w log w + d*w + d^2)` plus the linear bookkeeping
needed to apply the chosen position moves. The matrix-update cost is measured
separately. `n_candidate_scores` records exactly `d(d+1)/2` evaluations for
the cost-aware strategy.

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

`DecompositionManipStats` is split into `vineyards`, `move_schedules`,
`warm_starts`, and `sirup` records. Each record contains the resolved column
representation, operation counters, fill before/after, phase timings, and an
`elapsed_total` measured directly by a `Timer` around the corresponding public
method. `elapsed_total` is deliberately not computed as a sum. The
`elapsed_accounted()` and `elapsed_unaccounted()` methods make phase gaps
visible in experiment output.

SiRUP records membership and pivot queries and its global/local scan work in
`stats.sirup`. The scan count includes validation, construction of the `V` row
index, compaction, dimension rebuilding, and pivot rebuilding. Column
additions and before/after fill remain recorded separately.

Vineyards, move schedules, and SiRUP also record the requested row-index
transpose strategy. `MatrixTransposeStrategy` exposes the serial, parallel
column-scatter, parallel row-scatter, and bucketed implementations; `Auto`
retains the calibrated production router. A full row-index cache records the
strategy that built it and is rebuilt when a later manipulation requests a
different strategy, so an earlier cache cannot silently invalidate a
transpose ablation. `n_row_index_builds` distinguishes a requested strategy
from a transpose that actually ran.

The pre-existing flat `DecompositionManipStats` fields remain synchronized as
a compatibility view, including the four `nnz_*` fields. New code should use
the method-specific records. Pickle loading accepts both the old flat state
and the new nested state.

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

The transpose strategies are checked against the serial row-format oracle and
through end-to-end manipulation tests. The move-schedule suite checks both the
cost-aware Spearman-footrule strategy and the `AscendingTarget`
cardinality-only ablation.

The checks include `R = D V`, reducedness, persistence pairings against a
from-scratch reduction, unit triangularity where required, pivot maps, and
row-incidence maps. Existing randomized and exhaustive manipulation tests
remain in place, as do repeated SiRUP and warm-start tests.

Performance conclusions should still be based on representative empirical
workloads. In particular, benchmark both many short update chains and long
chains where the same decomposition accumulates fill-in.
