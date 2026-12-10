package astralx.autoconf;

import java.util.Locale;

/**
 * Predicted time and memory of the four intersection-computation methods for
 * one weight-precomputation problem, from the exact work counts of
 * {@link WeightWorkProfile} and the constants of {@link ModelCoefficients}.
 *
 * <p>Each method's time is a fixed cost, plus a set-up term (building and
 * uploading its resident data), plus a kernel term (its dominant operation
 * count from the complexity analysis):
 * <ul>
 *   <li>I1 smaller-side traversal: taxon visits of the smaller-side walks; on
 *       the GPU the per-warp maximum, since a warp waits for its slowest lane;</li>
 *   <li>I2 prefix sums: |Y| x (leaves scanned + unique tripartitions evaluated);</li>
 *   <li>I3 postorder propagation: |Y| x (postorder tokens of all gene trees);</li>
 *   <li>I4 bitwise: |Y| x (bitset words per unique tripartition, W = ceil(n/64)).</li>
 * </ul>
 */
public final class CostModel {
    private CostModel() {}

    public static final String[] CODE = { "I1", "I2", "I3", "I4" };
    public static final String[] NAME = {
        "smaller-side traversal", "prefix sums", "postorder propagation", "bitwise" };

    /** One method's prediction. */
    public static final class Estimate {
        public final int method;          // 0..3 = I1..I4
        public final double ms;           // predicted weight-phase time
        public final boolean onGpu;       // false: CPU path (by choice or as fallback)
        public final long deviceBytes;    // resident GPU data
        public final long hostBytes;      // method-specific host memory beyond the common tables
        public final boolean feasible;    // false: would exhaust host memory
        public final String note;         // why it is slow or infeasible, if it is

        Estimate(int m, double ms, boolean onGpu, long dev, long host, boolean feasible, String note) {
            this.method = m; this.ms = ms; this.onGpu = onGpu; this.deviceBytes = dev;
            this.hostBytes = host; this.feasible = feasible; this.note = note;
        }
        public String code() { return CODE[method]; }
    }

    /** Resident GPU data of each method (bytes); batched candidate buffers come on top. */
    static long deviceBytes(WeightWorkProfile w, int m) {
        return switch (m) {
            case 0 -> w.memOrderings + w.memSsParts;
            case 1 -> w.memOrderings + w.memPsCsr;
            case 2 -> w.memTwResident;
            default -> w.memBsResident;
        };
    }

    /** Host memory specific to a method: the per-cluster bitsets of I3 and I4. */
    static long hostBytes(WeightWorkProfile w, int m) {
        return (m == 2 || m == 3) ? w.memBitsetHostClusterBits : 0L;
    }

    static double setupUnits(WeightWorkProfile w, int m) {
        double u = w.uniqueBinary + w.uniquePoly;
        return switch (m) {
            case 0 -> (double) w.numGpuTrees * w.n + u;
            case 1 -> (double) w.numGpuTrees * w.n + w.workTreeLeaves + u;
            case 2 -> (double) (w.distinctSplitClusters + w.k) * w.W + w.treeTokens;
            default -> (double) (w.distinctSplitClusters + w.k + 2L * w.uniqueBinary) * w.W;
        };
    }

    static double kernelUnits(WeightWorkProfile w, int m, boolean gpu) {
        double y = w.splits;
        return switch (m) {
            case 0, 1 -> gpu ? (m == 0 ? w.ssWarpMaxSum : y * w.psWorkPerSplit)
                             : w.ssWorkSum;          // CPU: I1 and I2 share smaller-side
            case 2 -> y * w.twWorkPerSplit;
            default -> y * w.bsWorkPerSplit;
        };
    }

    static double gpuMs(WeightWorkProfile w, int m, double speed) {
        return ModelCoefficients.GPU_C0[m]
             + ModelCoefficients.GPU_CSETUP[m] * setupUnits(w, m)
             + ModelCoefficients.GPU_CKERNEL[m] * kernelUnits(w, m, true) / Math.max(1e-3, speed);
    }

    static double cpuMs(WeightWorkProfile w, int m, int threads) {
        return ModelCoefficients.CPU_C0[m]
             + ModelCoefficients.CPU_CSETUP[m] * setupUnits(w, m)
             + ModelCoefficients.CPU_CKERNEL[m] * kernelUnits(w, m, false) / Math.max(1, threads);
    }

    /**
     * Predictions for all four methods.
     *
     * @param gpu          the weight phase will run on a CUDA device
     * @param vramFree     free device memory now (bytes), used only when gpu
     * @param gpuSpeed     device throughput relative to an RTX 4090
     * @param hostFree     host memory the JVM can still allocate (bytes)
     * @param threads      CPU worker threads
     */
    public static Estimate[] estimate(WeightWorkProfile w, boolean gpu, long vramFree,
                                      double gpuSpeed, long hostFree, int threads) {
        Estimate[] out = new Estimate[4];
        for (int m = 0; m < 4; m++) {
            long dev = gpu ? deviceBytes(w, m) : 0L;
            long host = hostBytes(w, m);
            boolean hostOk = host <= 0.8 * hostFree;
            String note = "";
            double ms;
            boolean onGpu = gpu;
            if (gpu && dev > 0.8 * vramFree) {
                // The GPU path cannot hold its resident data and falls back to the CPU.
                onGpu = false;
                ms = cpuMs(w, m, threads);
                note = String.format(Locale.ROOT, "resident data %.1f GB exceeds free VRAM %.1f GB: CPU fallback",
                    dev / 1e9, vramFree / 1e9);
            } else {
                ms = gpu ? gpuMs(w, m, gpuSpeed) : cpuMs(w, m, threads);
            }
            if (!hostOk) {
                note = String.format(Locale.ROOT, "needs %.1f GB of cluster bitsets, only %.1f GB free",
                    host / 1e9, hostFree / 1e9);
            }
            out[m] = new Estimate(m, ms, onGpu, dev, host, hostOk, note);
        }
        return out;
    }

    /**
     * Throughput of a CUDA device relative to an RTX 4090 for these integer,
     * memory-bound kernels.  Only absolute time predictions depend on it; the
     * ranking of methods on one device hardly does.  Unknown devices get 0.5.
     */
    public static double gpuSpeed(String name) {
        if (name == null) return 0.5;
        String s = name.toUpperCase(Locale.ROOT);
        String[][] table = {
            {"H200", "1.4"}, {"H100", "1.3"}, {"B200", "1.6"}, {"5090", "1.3"}, {"4090", "1.0"},
            {"L40", "0.9"}, {"A100", "0.8"}, {"5080", "0.85"}, {"4080", "0.75"}, {"A6000", "0.6"},
            {"3090", "0.55"}, {"4070", "0.55"}, {"A10", "0.45"}, {"3080", "0.5"}, {"V100", "0.45"},
            {"3070", "0.4"}, {"4060", "0.35"}, {"2080", "0.3"}, {"3060", "0.3"}, {"A4000", "0.35"},
            {"T4", "0.15"}, {"3050", "0.18"}, {"1080", "0.2"}, {"1660", "0.15"},
        };
        for (String[] e : table) if (s.contains(e[0])) return Double.parseDouble(e[1]);
        return 0.5;
    }
}
