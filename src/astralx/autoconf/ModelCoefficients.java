package astralx.autoconf;

/**
 * Constants of the configuration models: the weight-phase cost model of
 * {@link CostModel} (fitted) and the search-space rules of
 * {@link SearchSpaceSelector}.
 *
 * <p>The block between the GENERATED markers is written by
 * experiments/autoconf/fit_models.py from the benchmark runs; regenerate it
 * rather than editing it by hand.
 *
 * <p>Weight-phase time of method m on a device (milliseconds):
 * <pre>
 *   a + b * |Y| + r[m] * units(m)        (GPU; units / threads on the CPU)
 * </pre>
 * with the work units of {@link CostModel#kernelUnits}.  Prefix-sum units on the
 * GPU are multiplied by a slowdown that depends on the largest gene tree (L
 * leaves): while the two prefix rows of a block fit shared memory, g(L) is
 * interpolated in log L between the knots psL/psG measured per device class;
 * above the per-block shared-memory limit the rows live in global memory and the
 * slowdown is the separately measured factor psGlobal.  Indices: 0 = I1
 * smaller-side, 1 = I2 prefix sums, 2 = I3 postorder propagation, 3 = I4 bitwise.
 */
final class ModelCoefficients {
    private ModelCoefficients() {}

    /** Fitted constants of one device class. */
    static final class Device {
        final String match;          // substring of the CUDA device name; "CPU" for the CPU path
        final double a, b;           // method-independent part: a + b*|Y| (ms)
        final double[] r;            // ms per work unit, per method
        final double[] psL;          // prefix sums: largest gene-tree size at the knots (leaves)
        final double[] psG;          // prefix sums: measured slowdown per block step at the knots
        final double psGlobal;       // prefix sums: slowdown per block step with rows in global memory
        Device(String match, double a, double b, double[] r, double[] psL, double[] psG,
               double psGlobal) {
            this.match = match; this.a = a; this.b = b; this.r = r; this.psL = psL; this.psG = psG;
            this.psGlobal = psGlobal;
        }
    }

    /**
     * Gene-tree sizes at which the shared-memory prefix-sum slowdown is tabulated
     * (leaves, on a device with 100 KB of shared memory per multiprocessor; the
     * shared-memory path ends at about 12.2k leaves there).
     */
    static final double[] PS_L = { 1024, 2048, 3072, 5120, 7680, 10240, 12288 };

    /** Used until CPU runs have been fitted. */
    static final Device CPU_PROVISIONAL = new Device("CPU", 300.0, 1.0e-3,
        new double[] { 2.0e-6, 2.0e-6, 4.0e-7, 1.5e-7 }, PS_L, new double[] { 1, 1, 1, 1, 1, 1, 1 }, 1.0);

    // BEGIN GENERATED (fit_models.py)
    static final String SOURCE = "fit_models.py, 2026-12-11: RTX 4090 506 runs, RTX 3070 610 runs";
    /** GPU classes with measured constants; the first is the reference for unknown devices. */
    static final Device[] GPU_DEVICES = {
        // RTX 4090: 506 runs, log-RMSE 0.156
        new Device("4090", 127.2, 1.1853e-03, new double[] { 3.0603e-09, 1.2489e-06, 6.3681e-09, 3.4499e-09 },
            PS_L, new double[] { 1, 1.38, 3.46, 4.42, 3.5, 4.4, 4.4 }, 23.8),
        // RTX 3070: 610 runs, log-RMSE 0.109
        new Device("3070", 118.9, 1.1256e-03, new double[] { 1.5198e-08, 6.5211e-06, 1.6410e-08, 1.1902e-08 },
            PS_L, new double[] { 1, 1.38, 3.46, 4.42, 3.5, 4.4, 4.4 }, 23.8),
    };
    /** CPU path (all methods; I1 and I2 share the smaller-side code): units per thread. */
    static final Device CPU = CPU_PROVISIONAL;
    // END GENERATED

    // ── Search space ──────────────────────────────────────────────────────
    // Saturation, reported but not acted on (the automatic choice is the broadest
    // mode that fits): below both, the gene trees contain most candidate
    // clusters.  No complete input below u = 0.04 with fewer than 3,000 taxa
    // gained more than one edge from a broader mode; 6 of 14 with 3,000 or more
    // taxa did (3-53 edges).  From u = 0.05 on, a broader mode raised the
    // quartet score of 136 of 195 complete inputs (by up to 15%).
    static final double U_SATURATED = 0.04;        // unseen-cluster mass N1/N
    static final double MISSING_SATURATED = 0.05;  // missing-data fraction

    // Host memory of the tree-local search space (bytes): B0 + BM * M, M = sum_i |L_i|.
    static final double S1_MEM_B0 = 600e6;
    static final double S1_MEM_BM = 1200;
    // Extra host memory of S2/S3 per taxon pair (bytes): the similarity matrix
    // (+ completion's nearest-neighbour rows, + the UPGMA triangle).
    static final double S2_PAIR_BYTES_UNPACKED = 36;   // n <= 46,340: four n x n doubles + UPGMA
    static final double S2_PAIR_BYTES_PACKED = 12;     // larger n: packed triangles
    static final double S2_PAIR_BYTES_COMPLETION = 4;  // int n x n nearest-neighbour rows
    // Rough time of S2 and S3 relative to S1 (for reports and --auto-time-factor):
    // ratio = C * n^E * exp(M * missing fraction), fitted on the time up to the
    // end of the weight phase of 380 benchmark inputs (experiments/autoconf/
    // fit_ratios.py; RTX 3070 and RTX 4090). With each dataset family held out,
    // observed / predicted S3 time had a 10%-90% range of 0.66-1.51 on complete
    // inputs and 0.35-2.7 on inputs with 5% or more missing data (S2: 0.74-1.52
    // and 0.33-2.3). --recommend prints scaled estimates with these ranges.
    // Missing data lowers the ratios: S1 handles incomplete gene trees with
    // full-taxon complements, which can make it slower than S2/S3.
    static final double S2_TIME_C = 1.155, S2_TIME_EXP = 0.0862, S2_TIME_MISS = -1.10;
    static final double S3_TIME_C = 1.271, S3_TIME_EXP = 0.1064, S3_TIME_MISS = -1.26;
    static final double SCALED_LO_COMPLETE = 0.65, SCALED_HI_COMPLETE = 1.5;
    static final double SCALED_LO_INCOMPLETE = 0.33, SCALED_HI_INCOMPLETE = 2.7;
    // The ratios are least reliable with very few or very many gene trees per
    // taxon. Of the 21 benchmark inputs with k/n below 0.05 or above 50, the
    // angiosperm, archaeal and avian-48 data (six runs) took 5-39x the scaled S3
    // time; none of the 362 inputs in between took more than 4x. --recommend
    // flags inputs outside this range.
    static final double SCALED_KN_LO = 0.05, SCALED_KN_HI = 50;

    // After Phase 5b of an automatic S2/S3 run, the weight phase is predicted
    // exactly (CrossTreeCheck). From this predicted length on, the local
    // transitions alone are also built (seconds) and the run log reports how
    // much longer the cross-tree transitions make the weight phase. Below it the
    // check costs nothing beyond the work counts the method choice needs anyway.
    static final double LONG_WEIGHT_PHASE_S = 1800;

    // Expected run time in --recommend: the measured time up to the weight phase,
    // plus the predicted weight phase, plus the stages after it. Those take about
    // AFTER_WEIGHT_S (inference DP, output) on binary input trees. Inputs with
    // polytomies are rescored natively at the end: the gene trees are parsed again
    // (the measured parse time) and scored, about RESCORE_EXTRA_S more. Fitted on
    // 778 auto-method runs (RTX 4090 and RTX 3070).
    static final double AFTER_WEIGHT_S = 0.15;
    static final double RESCORE_EXTRA_S = 0.3;
}
