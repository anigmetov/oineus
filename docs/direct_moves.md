# Direct persistence moves over F₂

The move kernel (how to update the factors) is independent of the planner
(which cells to move, in what order). On this branch both kernels do one cyclic
conjugation per move, not a vineyard update at each crossing.

```python
p = oin.ReductionParams()
p.move_schedules.kernel = oin.MoveKernel.PaperCorrected  # default: Legacy
p.move_schedules.strategy = oin.MoveScheduleStrategy.SpearmanFootrule
s = oin.DecompositionManipStats()
dc.move(i, j, stats=s, params=p)  # also move_left / move_right
# Or, instead of a single move:
# dc.apply_move_schedule(new_to_old, stats=s, params=p)
```

Inputs: a reduced square decomposition with the original boundary, tracked
unit upper triangular V, and consistent pivot ownership. Use matrix indices
(antitransposed/reversed order for cohomology). A filtration-backed schedule
preserves dimension blocks. A raw matrix has just one synthetic block: a
single move must respect face-before-coface order. PaperCorrected checks that
the moved cell does not cross an incident face/coface. For a raw *schedule*,
valid endpoint orders alone do not ensure admissible intermediate moves:
restrict to same-degree blocks or supply independently verified moves. An
inadmissible constituent throws, not a rollback of previous moves. No
representative-canonicality guarantee is made.

## What “PaperCorrected” refers to

- **MoveRight:** [Piekenbrock & Perea, Algorithm 1](https://doi.org/10.1007/s41468-023-00156-3)
  (following [Busaryev et al., §3.1](https://doi.org/10.1142/S1793830910000875)).
  Sweep the two sorted affected sets, keep the donor with *strictly* lowest
  pre-addition pivot (empty = −1 in zero-based indices), rotate, write the
  relabeled final donor from the first sweep. On a reduced input distinct
  nonempty columns cannot tie in pivot. A tie of two empty R columns can
  choose different V donors: with three isolated vertices, V columns
  {0}, {0,1}, {0,2}, move 0→2 gives identity V with PaperCorrected but
  {0}, {0,1}, {1,2} with Legacy. Both are valid.
- **MoveLeft:** not Algorithm 2 *verbatim*. As printed, the diagonal makes
  low of column i in V equal to i, yet the loop requires a smaller row.
  Interpret this as the largest offending *off-diagonal* entry. Clear in
  descending order with mirrored R/V XORs, then rotate. The printed first
  repair set misses the new destination j; for example, with vertices 0,1,2
  and edges 01,02,12, moving the last edge to the first edge position requires
  restoring its column. The printed second set's row-i predicate can miss
  both members of a duplicate: order the vertices 0,1,2,3, then edges 01,13;
  move vertex 3 to position 0. Both new edge pivots are 2 and neither column
  contains new row 3. These failures are independent of donor ties.
- **Reference for the left correction:** the
  [author implementation (pinned)](https://github.com/peekxc/pbsig/blob/ba4ee2b390685084a7e5d42801114a549331f020/src/pbsig/vineyards.py#L705-L767)
  performs the off-diagonal clear, rotates, then repeatedly cancels the
  largest duplicate nonempty pivot over *all* columns, earlier into later.
  PaperCorrected uses the same cancellations on bounded candidate sets,
  not the reference implementation's global enumeration or its runtime.
  The original Busaryev paper does not give left pseudocode.
- **Planner:** unchanged. The default selects one LIS per changed dimension
  window, greedily scores the resulting Spearman footrule for nearest
  anchor insertions (§3.4.2), and picks the first minimizing candidate in
  Oineus order. Appendix Algorithm 5 describes the general LCS schedule;
  neither the LIS/cost ties nor the planner's data structures necessarily
  reproduce an author software trace. AscendingTarget is the existing
  alternative, not the paper's greedy heuristic.

## Why the left repair stays local

For a move i→j, i>j, the new column at j and the shifted donors actually used
to clear it form the first candidate set. Before rotating rows, the cleared
column has support only on rows with indices <j: V no longer mixes
it with crossed columns, and D has no incident face in the crossed interval.
It is a combination of original columns with distinct nonempty lows. Thus
all its participating original columns have lows <j, and every nonempty sum
in this span has one of their lows. Repairing a duplicate within this set
cannot collide with an omitted owner. The column shift alone merely permutes
their labels.

In the other direction (row-induced collisions), collect columns with
**old** lows in [j,i] via the old pivot map and translate their column indices.
All old lows except i relabel monotonically on the other rows. Only the old
low-i owner can introduce a duplicate, and its new column has row j. Every
other old owner of [j,i) lacks that coefficient. Cancelling against one of
them leaves the new active column with row j and strictly smaller low, so
it cannot fall below j or revisit a parked owner. This chain and the first
repair use disjoint nonempty low ranges and can be performed independently.
Neither needs a sweep of the entire next dimension or a fresh reduction.

Legacy replaces a donor even on an empty/empty tie and checks the whole
following matrix-space dimension in its second left restoration (the full R
for a raw input). It remains the default. To distinguish scan work from XOR
count, `stats.move_schedules.n_left_restore_j_columns` sums the sizes of the
second left repair sets; it is **not** total memory traffic. Row-index
construction, row/column rotations, pivot remapping and optional nnz
collection cost extra. `stats.move_schedules.kernel` records the last call;
use separate stats per kernel.
