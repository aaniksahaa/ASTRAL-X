# ASTRAL-X configuration: benchmark evidence

Benchmarks of December 2026 (configuration study for the MBE revision). Every
dataset was run with all 12 combinations of search space (S1-S3) and
intersection method (I1-I4), one run at a time per machine, with per-phase
times, peak memory and the exact work counts of each method in the log.
Machines: RTX 4090 (two hosts), RTX 3070 (two hosts), an 8-thread CPU-only laptop.
These tables are refreshed from `experiments/autoconf/` (fit_models.py,
collect.py) when the benchmark grid is extended.

## Intersection methods

All four methods returned the identical species tree in every (dataset,
search space) group.

Weight-phase time on an RTX 4090, biological datasets (seconds; fastest bold):

| Dataset | n | k | Space | I1 | I2 | I3 | I4 |
|---|---|---|---|---|---|---|---|
| Angiosperms | 9,524 | 353 | S1 | 303 | 125 | **43** | not finished (run stopped at 785 s) |
| Avian-48 | 48 | 14,446 | S1 | 8.0 | 11.8 | 2.7 | **2.2** |
| Avian-48 | 48 | 14,446 | S2 | 140 | 152 | **28** | 41 |
| 1KP | 1,178 | 410 | S1 | 4.9 | **1.0** | 1.1 | 33 |
| 1KP | 1,178 | 410 | S2 | 10.7 | **2.1** | 2.1 | 93 |

Why the winners differ:

- **I2 prefix sums** has a cost per candidate of one block step per 256 leaves
  of each gene tree plus one per 256 of its unique tripartitions. In those
  units its rate is constant within +-10% across inputs, but:
  - each gene tree costs at least one block-wide synchronisation, so thousands
    of tiny gene trees (avian-48) make it the slowest method;
  - a thread block keeps two prefix rows of the largest gene tree in shared
    memory (8(L+1) bytes + 4 KB). At L = 9,354 (angiosperms) only one block
    fits per multiprocessor on an RTX 4090 instead of six, and the rate drops
    3.4x. Above ~12k leaves (on GPUs with 100 KB of shared memory per SM) the
    rows move to global memory. H100-class GPUs (228 KB per SM) fit twice as
    many blocks.
- **I3 postorder propagation** costs a nearly constant 5-9 ns per (candidate x
  gene-tree node) on an RTX 4090, whatever the tree size or count.
- **I1 smaller-side traversal** depends on tree shape: on caterpillar gene
  trees (n = 500) it was 9x slower than I2 in both S1 and S2.
- **I4 bitwise** is competitive only when n is small (one or two 64-bit words).

Automatic choice, validated by leaving each dataset family out of the fit
(RTX 4090, 118 dataset x search-space groups): the fastest method was chosen
in 75% of groups; time of the chosen method over the fastest: median 1.00,
90th percentile 1.05, worst 1.48 (avian-48, I4 chosen where I3 was fastest; a
close call by prediction). Always using I2 instead: worst 5.5x.

## Search spaces

Accuracy (normalized RF distance to the true species tree on simulated data,
to the published tree on biological data) by unseen-cluster mass u:

| Input | u | Missing | RF S1 / S2 / S3 | Time S2 / S1 |
|---|---|---|---|---|
| 27 simulated sets, complete trees | < 0.06 | 0 | identical in all | 1.2-1.7 (u < 0.04), 2.1-2.4 (u ~ 0.06) |
| SimPhy, 1000 taxa, 250 genes | 0.09 | 0 | 0.071 / 0.024 / 0.023 | 1.6 |
| SimPhy very high ILS, 1000 taxa, 200 genes | 0.21-0.25 | 0 | 0.075-0.163 / 0.036-0.060 / 0.036-0.053 | 1.6 |
| Balanced species tree, short branches | 0.28 | 0 | 0.10-0.21 / 0 / 0 | 2.5-2.8 |
| Caterpillar species tree, 1000 genes | 0.14 | 0 | 0 / 0 / 0 | 2.9-4.3 |
| SimPhy, 1000 taxa, 50% missing | 0.67 | 0.50 | 0.887 / 0.014 / 0.014 | 0.34 |
| 1KP | 0.65 | 0.24 | 0.398 / 0.070 / 0.071 | 1.3 |
| Angiosperms | 0.70 | 0.15 | 0.375 / 0.160 / - | 8.0 |
| Avian-48 (14,446 genes) | 0.43 | 0.03 | 0.156 / 0.178 / 0.178 | 8.5 |

Readings: saturated inputs (u below ~0.05, complete trees) gain nothing from
broader spaces; missing data is the strongest reason for S2/S3 (and S2 can be
faster than S1 there). On avian-48 the RF to the published tree is one edge
worse with S2/S3, but that tree was inferred by ASTRAL with its own search
space; by the objective S2/S3 are better (quartet score 1.231993e9 vs
1.229263e9, +0.22%). Biological RF values measure agreement with a published
tree, not accuracy.

Across 49 (machine, dataset) pairs: u < 0.05 with complete trees, 27 sets,
broader space never changed the tree; 0.05 <= u < 0.15, 9 sets, it helped in 1
(u = 0.089, 48 edges); u >= 0.15 or missing data, 13 sets, it improved the
objective in all 13. S3 over S2 costs a median 1.11x time (max 1.74x) and
changed the tree in 3 sets (better in 2, by 7 and 1 edges).

The paper's scale sweep (up to 40,000 taxa, 1,000 genes, moderate ILS) found
RF of S1, S2 and S3 within 0.0004 of each other at every size, while S2 took
3-3.5x the time of S1 at 30-40k taxa (40k: 1,124 s vs 319 s; 67 vs 36 GB).

## Memory

Host memory of S2/S3 over S1 comes from the n x n similarity matrix (four
double arrays below 46,341 taxa, packed triangles above), the UPGMA triangle,
and, for incomplete trees, the nearest-neighbour rows of tree completion:
36-40 bytes x n^2 below 46,341 taxa, 12-16 above. Measured peak RSS with a
generous heap overstates need; runs capped at the predicted heap are in
progress (memcheck).
