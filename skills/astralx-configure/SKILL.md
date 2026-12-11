---
name: astralx-configure
description: Choose, explain or troubleshoot an ASTRAL-X configuration (search space S1/S2/S3, intersection method I1-I4, GPU or CPU, memory) for a set of gene trees on a given machine. Use when setting up or reviewing an ASTRAL-X run, when a run is slow or runs out of memory, or when someone asks which ASTRAL-X options to use and why.
---

# Configuring ASTRAL-X

ASTRAL-X infers a species tree from gene trees by dynamic programming over a set
of candidate clusters X. Two choices shape a run:

- the **search space** (which clusters and DP transitions are considered):
  S1 tree-local, S2 cross-tree-augmented, S3 expanded;
- the **intersection method** (how the quartet weights of the candidate
  tripartitions are counted): I1 smaller-side traversal, I2 prefix sums,
  I3 postorder propagation, I4 bitwise.

The search space can change the inferred tree; the intersection method never
does (all four compute identical weights; only time and memory differ).

This skill is knowledge to reason with, not a fixed procedure. ASTRAL-X already
chooses both settings itself by default; your job is usually to read its
report, check it against what the user cares about, and explain it.

## Start here

1. **Ask ASTRAL-X.** `astralx -i genes.tre --recommend --json` profiles the input
   on this machine and prints the choice it would make, the reasons, and the
   predicted time and memory of every option, without running the inference.
   It takes seconds to minutes (it builds the S1 candidate set). Add `--deep`
   to also build the chosen broader space, for exact method predictions.
2. **Read the profile** (see "What the numbers mean"). Decide whether the
   user's priorities differ from the defaults: accuracy at any cost, a time
   budget, a GPU shared with others, a pipeline that must be reproducible on
   other machines.
3. **Run.** With no `--search-space` / `--intersection-method` flags the run uses
   the automatic choices. Override only for a reason you can state.
4. **Report** the chosen search space and method, the main reason for each,
   the confidence label, and the expected time and memory. The run summary
   prints the choices actually made (`Search space`, `Intersection`).

For reproducible pipelines, record the chosen search space and pass it
explicitly in later runs: the automatic choice depends on free memory, so
another machine may choose a different space (and possibly a different tree).
Method choices are safe to leave on auto: they never change the result.

## The options

| Search space | Candidates | Extra cost | Pays off when |
|---|---|---|---|
| S1 tree-local | Clusters and transitions of the gene trees themselves (plus full-taxon complements for incomplete trees) | baseline | Saturated inputs when time matters: often the same tree as S3, but not always (see below). Never chosen automatically unless S2/S3 do not fit |
| S2 cross-tree-augmented | S1 + clusters of the completed gene trees and a UPGMA guide tree; transitions between any disjoint candidate pair whose union is a candidate | n x n similarity matrix (memory); S1 time x 1.1-2.2 when saturated below 3,000 taxa, x 1.8-3.8 above; x 1.2-3.2 for most other complete inputs; often faster than S1 with missing data (x 0.3-1.9) | Missing taxa; high discordance; candidates absent from individual trees |
| S3 expanded | S2 + consensus-guided expansion and further transitions | about the memory of S2; median 1.1x S2 time, but up to 11x when the gene-tree consensus has large polytomies (few gene trees on many taxa, see below) | The default whenever it fits: it raised the quartet score over S2 on 113 of 334 benchmark inputs and lowered it on one (by 1e-6) |

| Method | Dominant work (per candidate) | Strong when | Weak when |
|---|---|---|---|
| I1 smaller-side traversal | walk the smaller side of each tripartition; on GPU a warp waits for its slowest lane | balanced, repetitive gene trees | caterpillar-like trees (O(n^3 k^2) worst case; 9-10x slower in benchmarks) |
| I2 prefix sums | per gene tree: two prefix rows (ceil(L/256) block steps) + its unique tripartitions | general purpose, n up to a few thousand, moderate k | GPU with gene trees of thousands of leaves (fewer blocks fit in shared memory); thousands of tiny gene trees (one block synchronisation per tree) |
| I3 postorder propagation | one pass over the postorder tokens of all gene trees | very large gene trees; many gene trees; very stable cost per node | VRAM for cluster bitsets: (clusters + k) x ceil(n/64) x 8 bytes |
| I4 bitwise | popcounts over ceil(n/64)-word bitsets of all unique tripartitions | small n (one or two words) | n in the thousands (W words per test) |

## What the numbers mean (`--recommend --json`)

- `input.taxa` n, `gene_trees` k, `missing_fraction`: share of absent
  (gene, taxon) pairs; `incomplete_trees`; `polytomous_trees`;
  `mean_imbalance` (0 balanced, 1 caterpillar).
- `unseen_cluster_mass` u: Good-Turing estimate of the chance that a cluster
  of a new gene tree is absent from all trees at hand (share of cluster
  occurrences seen in only one tree). Small u: the trees saturate the candidate
  space. Large u: either undersampling (few genes, high discordance, missing
  data) or gene-tree estimation error (noisy trees each contribute unique
  clusters). In the benchmarks a broader space found a better-scoring tree in
  both cases (see the avian example below). Small u does not guarantee that
  S1 is enough: transitions, not only clusters, can be missing (see "Very
  large, saturated inputs").
- `search_space.options[]`: predicted peak host memory and rough time relative
  to S1 for each mode, and whether it fits the usable memory (90% of the
  smaller of the JVM heap and free RAM). `expected_time_s` is the expected run
  time: for the built space (S1, or the chosen one with `--deep`) it is the time
  measured up to the weight phase plus the predicted weight phase plus a small
  allowance for the rest (`search_space.expected_time` gives the parts); for
  the other modes (`expected_time_scaled: true`) it is scaled by the rough
  ratio, and `expected_time_range_s` gives the range that held for 80% of the
  benchmark inputs (0.65-1.5x the scaled time with complete gene trees,
  0.33-2.7x with 5% or more missing data; for a built mode the range is the
  value itself). It is rough when the GPU class has no measured constants, and it
  leaves out the exact scoring of unresolved nodes that S1 can produce on
  incomplete gene trees. Scaled values are the weak spot: in the benchmarks
  they were within 25% for only about half of the inputs. They can be several
  times too low with fewer than 0.05 or more than 50 gene trees per taxon
  (angiosperms, archaea, avian-48: 5-39x for S3; none of the 362 benchmark
  inputs in between took more than 4x). For such inputs
  `search_space.expected_time.scaled_time_calibrated` is false and the text report adds a
  caution. The GPU class matters too: S2's cross-tree transitions took 10x
  longer on an RTX 3070 than on an RTX 4090 for the angiosperms. If the
  decision depends on the time of a broader mode, run `--recommend --deep`,
  which builds it.
- `intersection_method.estimates[]`: predicted weight-phase time per method,
  GPU/host memory, and a note when a method is slowed or falls back to CPU.
  `confidence`: `clear` (runner-up predicted >= 2x slower), `likely`
  (>= 1.25x), `close call` (either is fine).
- `search_space.situation` and `confidence`: `unsaturated` inputs get `clear`
  (u >= 0.08 or >= 10% missing data) or `likely` (nearer the boundary): a
  broader mode is expected to matter. `saturated` inputs get `precautionary`:
  S3 is chosen because it is never worse, although S1 often gives the same
  tree faster. `forced` means S2 and S3 did not fit.

## How the automatic choices are made

**Search space** (decided right after parsing): the broadest mode that fits in
memory (90% of the smaller of the JVM heap and free RAM), S3, else S2, else S1.
The report says how much memory a broader mode would need.
`--auto-time-factor F` also rejects modes predicted (by the rough ratio) to
take more than F x S1, and, after S2/S3 is built, drops its cross-tree
transitions if the exact work counts say they would make the weight phase more
than F times longer than the transitions of the gene trees alone. Without the
option, a predicted weight phase over 30 minutes is logged with that comparison
(`[autoconf] crosstree ... ratio=`). For scale: in the benchmarks S3's weight
phase took a median 1.7x and at most 13x that of S1 (that input still gained
1.2% quartet score from S3). With very many gene trees the cross-tree
transitions cost far more (avian-363, 63,430 genes: candidates x37, weight
phase > 5.5 h on an RTX 4090, while the paper's S2 tree equalled its S1 tree).
Why S3 rather than S2: on 334 benchmark inputs S3 raised the quartet score over
S2 on 113, lowered it on one (1KP, by 1e-6), and took a median 1.1x the time
(the paper's scale sweep up to 75,000 taxa: 0.97-1.16x). The exception is an
input whose greedy consensus has large polytomies (few or poorly resolved gene
trees on many taxa): S3 resolves them and its candidate set grows, e.g. 11x
the S2 time on archaea (12,477 taxa, 52 gene trees; +1.1% quartet score). The
`--recommend` estimate for S3 does not foresee this unless `--deep` builds S3.
Why not S1 for saturated inputs: S1 found the same tree as S3 on 71 of the 72
saturated benchmark inputs below 3,000 taxa (on the other, a 1.5e-8 lower
score), saving at most 6.3 s, but on 6 of the 14 with 3,000 or more taxa S3 was
3-53 edges closer to the true tree. The gene trees can
contain every cluster of the species tree and still miss how a cluster splits
into two children, which S1 takes only from single gene trees.

**Intersection method** (decided at the start of each weight computation,
when the candidates are known exactly): predicted time = a + b|Y| + r_m x
(dominant operation count of method m), constants fitted per device class
(RTX 4090 and RTX 3070 measured; other GPUs scaled by SMs x clock; CPU
separately). Methods whose resident data exceed 80% of free VRAM are costed as
their CPU fallback. Fastest wins; within 10% of the fastest, prefix sums is kept.

## Situations

- **Incomplete gene trees (missing taxa).** S1 has no completion and can be
  far off (benchmarks: 50% missing data, RF 0.86-0.89 with S1 vs 0-0.014 with
  S2, and S2 was faster). Use S3 (or S2) whenever it fits.
- **Few genes, many taxa** (k/n well below 1, e.g. angiosperms 353 genes x
  9,524 taxa): u is high, so S3 if memory allows; the paper's angiosperm tree
  used S3 + I3. Expect S3 to cost far more than 1.1x S2 here: the greedy
  consensus of few gene trees has large polytomies, and S3 resolves them (log:
  `[autoconf] consensus ... maxD=`, then `Greedy consensus polytomy phase`).
  On angiosperms S3 took 2.1x and on archaea (12,477 taxa, 52 genes) 11x the
  S2 time, for +0.8% and +1.1% quartet score. If the user has a time budget, say so and offer S2, or measure with
  `--recommend --deep`.
- **Very large, saturated inputs** (e.g. 10,000-75,000 taxa with 1,000 genes,
  u < 0.01): auto picks S3 if it fits. S1 is the fast alternative, and whether
  it costs accuracy depends on the data. On the paper's 10,000-taxon ASTRAL-MP
  true gene trees (u = 0.003) S3 had an RF rate of 0.0014 against 0.0043 for S1,
  at about 3x the time (100 s vs 31 s). In the paper's moderate-ILS sweep at
  25,000-75,000 taxa S2 changed the RF rate by at most 0.0003, at 3-5x the
  time and 30-70 GB more memory. If the user has a time or memory budget, say
  this and offer `--search-space S1`; otherwise keep S3.
- **Many genes, few taxa** (e.g. avian-48: 14,446 genes x 48 taxa): u is high
  (0.43) because estimated gene trees are noisy. S2/S3 raised the quartet score
  by 0.22% over S1 (and moved one edge away from the published tree, which was
  itself inferred with ASTRAL's narrower search space), in 33-36 s vs 3.9 s.
  Auto picks S3. For the method, I3 or I4 (I2 is slowest here).
- **Host memory error (OutOfMemoryError).** Raise the JVM heap (`-Xmx`) if the
  machine has the RAM; otherwise use a narrower search space. S2/S3 need about
  36-40 bytes x n^2 on top of S1 for n <= 46,340 (12-16 bytes x n^2 above, packed
  matrices): 10k taxa ~ 4 GB, 30k ~ 36 GB, 100k ~ 160 GB.
- **GPU memory.** Each method's resident data is in the report. I3/I4 hold
  cluster bitsets and can exceed small GPUs at large n; auto then costs them as
  CPU fallback. A GPU shared with other jobs: free VRAM is measured at the
  moment of the decision.
- **Weight phase slow.** Check which method ran (`Intersection` in the summary,
  `[autoconf] method=` in the log) and compare with the `--recommend` ranking.
  A "close call" means the runner-up was predicted within 25%; trying it is
  cheap if the weight phase dominates the run.
- **No GPU.** On the CPU, I1 and I2 run the same code; I3/I4 are often faster
  for small n. Threads (`-t`) divide the kernel time.

## Evidence

Benchmark tables (methods by dataset and device, search-space accuracy by
coverage, memory checks) are in [reference.md](reference.md). Cite them when
explaining a choice.
