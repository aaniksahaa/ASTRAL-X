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
    3-6x. Above ~12.2k leaves (on GPUs with 100 KB of shared memory per SM) the
    rows move to global memory and the rate drops ~24x: on Yule gene trees
    with 15,000 leaves I2 took 122 s against 7.8 s for I1 and 12.5 s for I3
    (20,000 leaves: 383 s). H100-class GPUs (228 KB per SM) fit twice as many
    blocks and keep the shared path up to ~28k leaves.
- **I3 postorder propagation** costs a nearly constant 5-9 ns per (candidate x
  gene-tree node) on an RTX 4090, whatever the tree size or count.
- **I1 smaller-side traversal** depends on tree shape: on caterpillar gene
  trees (n = 500) it was 9x slower than I2 in both S1 and S2.
- **I4 bitwise** is competitive only when n is small (one or two 64-bit words).

Automatic choice, validated by leaving each dataset family out of the fit
(RTX 4090, 122 dataset x search-space groups): the fastest method was chosen
in 75% of groups; time of the chosen method over the fastest: median 1.00,
90th percentile 1.05, worst 1.48 (avian-48, I4 chosen where I3 was fastest; a
close call by prediction). Always using I2 instead: worst 5.5x. RTX 3070 (21
groups so far): worst 1.19. On the whole run's wall time (143 groups): median
1.00, worst 1.39; always I2: worst 4.7x.

## Search spaces

Accuracy (normalized RF distance to the true species tree on simulated data,
to the published tree on biological data) by unseen-cluster mass u:

| Input | u | Missing | RF S1 / S2 / S3 | Time S2 / S1 |
|---|---|---|---|---|
| 72 simulated sets, complete trees, < 3,000 taxa | < 0.04 | 0 | identical in all | 1.1-2.2 |
| ASTRAL-MP 10,000 taxa, 1,000 true gene trees (3 replicates) | 0.003 | 0 | 0.0036-0.0044 / 0.0012-0.0020 / 0.0011-0.0018 | 2.5-2.7 |
| SimPhy, 1000 taxa, 250 genes | 0.09 | 0 | 0.071 / 0.024 / 0.023 | 1.6 |
| SimPhy very high ILS, 1000 taxa, 200 genes | 0.21-0.25 | 0 | 0.075-0.163 / 0.036-0.060 / 0.036-0.053 | 1.6 |
| Balanced species tree, short branches | 0.28 | 0 | 0.10-0.21 / 0 / 0 | 2.5-2.8 |
| Caterpillar species tree, 1000 genes | 0.14 | 0 | 0 / 0 / 0 | 2.9-4.3 |
| SimPhy, 1000 taxa, 50% missing | 0.67 | 0.50 | 0.887 / 0.014 / 0.014 | 0.34 |
| 1KP | 0.65 | 0.24 | 0.398 / 0.070 / 0.071 | 1.3 |
| Angiosperms | 0.70 | 0.15 | 0.375 / 0.160 / - | 8.0 |
| Avian-48 (14,446 genes) | 0.43 | 0.03 | 0.156 / 0.178 / 0.178 | 8.5 |

Readings: missing data is the strongest reason for S2/S3 (and S2 can be
faster than S1 there). On avian-48 the RF to the published tree is one edge
worse with S2/S3, but that tree was inferred by ASTRAL with its own search
space; by the objective S2/S3 are better (quartet score 1.231993e9 vs
1.229263e9, +0.22%). Biological RF values measure agreement with a published
tree, not accuracy.

Quartet-score gain of the broader spaces by u, on 287 distinct benchmark
inputs with less than 5% missing data (RTX 3070 and RTX 4090; an input run on
two machines, or present under two names, counted once):

| u | inputs | gained > 1e-6 | largest gain |
|---|---|---|---|
| < 0.04 | 86 | 6 | 4.2% (ASTRAL-MP 10k true gene trees) |
| 0.04-0.05 | 11 | 1 | 1.6% (ASTRAL-II 500 taxa) |
| 0.05-0.12 | 64 | 27 | 10.1% (SimPhy 20,000 taxa, 200 genes) |
| >= 0.12 | 126 | 106 | 15.5% (201 taxa, 50 genes) |

All six gains below u = 0.04 were on inputs with 3,000 or more taxa (6 of 14
such inputs; 3-53 edges closer to the true tree): ASTRAL-MP 10,000-taxon true
gene trees (RF 0.0036-0.0044 with S1, 0.0011-0.0018 with S3), SimPhy 3,000 taxa
with 200 genes (53 edges) and 5,000 taxa with 1,000 genes (3 and 5 edges). Of
the 72 saturated inputs below 3,000 taxa, S1 returned the same tree as S3 on 71
and on the other a tree with a 1.5e-8 lower quartet score and the same RF
error; S3 took a median 1.5x and at most 6.3 s longer. Saturation of the clusters
does not imply saturation of the transitions: S1 takes how a cluster splits
into two children only from single gene trees.

Policies compared on 334 distinct inputs with a true or reference tree and
all three modes measured (mean RF; time relative to S1; inputs more than one
edge worse than always-S3, and than the best of the three):

| Policy | Mean RF | Median time | > 1 edge worse than S3 | > 1 edge worse than best |
|---|---|---|---|---|
| always S1 | 0.214 | 1.00 | 178 | 178 |
| always S2 | 0.064 | 1.37 | 79 | 80 |
| always S3 (the rule, fits permitting) | 0.0535 | 1.67 | 0 | 6 |
| saturated -> S1, else S3 (rule before v9) | 0.0536 | 1.45 | 6 | 12 |

The six inputs where S3 was more than one edge from the best are estimated
gene trees on which S2 or S1 landed nearer the true tree with an equal or lower
quartet score (at most 6 edges); no rule based on the input can foresee them.

S3 vs S2 (334 inputs): S3 raised the quartet score on 113, lowered it on one
(1KP, by 1.0e-6, because polytomies are refined for inference but kept for the
reported score), was at least one edge nearer the true tree on 79 and farther
on 5 (1-6 edges, each with an equal or higher quartet score), median 1.12x the
time, 90th percentile 1.53x. Biological
exception: archaea GTDB r220 (12,477 taxa, 52 gene trees, RTX 3070, automatic
method): S1 117 s, S2 149 s, S3 1,661 s (11x S2: consensus polytomy resolution
567 s, cross-tree transitions 886 s vs 20 s), quartet score +1.1% over S2.
Angiosperms (9,524 taxa, 353 genes, same machine and method choice, I3): S1
154 s, S2 980 s, S3 2,077 s (2.1x S2; the consensus had a polytomy of 4,599
groups, resolved in 438 s; cross-tree transitions 892 s vs 501 s), +0.83%. In the paper's
scale sweep (23 conditions, up to 75,000 taxa) S3 took 0.97-1.16x the time and
0.91-1.18x the memory of S2.

The paper's scale sweep (moderate ILS; up to 75,000 taxa with 1,000 genes and
up to 200,000 genes on 1,000 taxa; u = 0.0068 at 10,000 and 0.0072 at 50,000
taxa, i.e. saturated): S2/S3 lowered the RF rate of S1 by at most 0.0014 (1,000
taxa with 5,000 genes, about 1.4 edges, at 3.4x the time) and by at most 0.0003
at 25,000-75,000 taxa, where S2 took 3-5x the time of S1 (40k: 1,124 s vs
319 s; 75k: 6,463 s vs 1,238 s).

## Memory

Host memory of S2/S3 over S1 comes from the n x n similarity matrix (four
double arrays below 46,341 taxa, packed triangles above), the UPGMA triangle,
and, for incomplete trees, the nearest-neighbour rows of tree completion:
36-40 bytes x n^2 below 46,341 taxa, 12-16 above. Measured peak RSS with a
generous heap overstates need; runs capped at the predicted heap are in
progress (memcheck).
