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
 * Prefix-sum units on the GPU are multiplied by a slowdown g(L) that depends on
 * the largest gene tree (L leaves), interpolated in log L between the knots
 * psL/psG measured per device class.
 * with the work units of {@link CostModel#kernelUnits}.  Indices: 0 = I1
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
        Device(String match, double a, double b, double[] r, double[] psL, double[] psG) {
            this.match = match; this.a = a; this.b = b; this.r = r; this.psL = psL; this.psG = psG;
        }
    }

    /** Gene-tree sizes at which the prefix-sum slowdown is tabulated (leaves). */
    static final double[] PS_L = { 1024, 2048, 3072, 5120, 7680, 10240, 15360, 20480 };

    /** Used until CPU runs have been fitted. */
    static final Device CPU_PROVISIONAL = new Device("CPU", 300.0, 1.0e-3,
        new double[] { 2.0e-6, 2.0e-6, 4.0e-7, 1.5e-7 }, PS_L, new double[] { 1, 1, 1, 1, 1, 1, 1, 1 });

    // BEGIN GENERATED (fit_models.py)
    static final String SOURCE = "fit of 2026-12-11: 530 runs on RTX 4090 (rp, bk3) and RTX 3070 (bk1); CPU provisional";
    /** GPU classes with measured constants; the first is the reference for unknown devices. */
    static final Device[] GPU_DEVICES = {
        new Device("4090", 128.0, 1.129e-3, new double[] { 3.152e-9, 1.262e-6, 6.392e-9, 3.472e-9 },
            PS_L, new double[] { 1, 1.45, 3.55, 4.9, 3.15, 3.46, 3.46, 3.46 }),
        new Device("3070", 114.0, 1.0e-3, new double[] { 1.677e-8, 7.184e-6, 1.942e-8, 1.331e-8 },
            PS_L, new double[] { 1, 1.45, 3.55, 4.9, 3.15, 3.46, 3.46, 3.46 }),
    };
    /** CPU path (all methods; I1 and I2 share the smaller-side code): units per thread. */
    static final Device CPU = CPU_PROVISIONAL;
    // END GENERATED

    // ── Search space ──────────────────────────────────────────────────────
    // Saturation: below these, S1/S2/S3 returned the same tree in the benchmarks.
    static final double U_SATURATED = 0.05;        // unseen-cluster mass N1/N
    static final double MISSING_SATURATED = 0.05;  // missing-data fraction
    // Strong undersampling: S3 (expanded) preferred over S2 when affordable.
    static final double U_HIGH = 0.30;
    static final double MISSING_HIGH = 0.20;
    static final double K_OVER_N_LOW = 0.10;       // genes per taxon
    static final double POLYTOMOUS_TREES_HIGH = 0.50;

    // Host memory of the tree-local search space (bytes): B0 + BM * M, M = sum_i |L_i|.
    static final double S1_MEM_B0 = 600e6;
    static final double S1_MEM_BM = 1200;
    // Extra host memory of S2/S3 per taxon pair (bytes): the similarity matrix
    // (+ completion's nearest-neighbour rows, + the UPGMA triangle).
    static final double S2_PAIR_BYTES_UNPACKED = 36;   // n <= 46,340: four n x n doubles + UPGMA
    static final double S2_PAIR_BYTES_PACKED = 12;     // larger n: packed triangles
    static final double S2_PAIR_BYTES_COMPLETION = 4;  // int n x n nearest-neighbour rows
    // Rough time of S2 and S3 relative to S1 (for reports and --auto-time-factor).
    static final double S2_TIME_RATIO_A = 1.5, S2_TIME_RATIO_B = 8.0;   // ratio = A + B*u
    static final double S3_OVER_S2 = 1.2;
}
