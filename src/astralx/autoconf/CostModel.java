package astralx.autoconf;

import java.util.Locale;

/**
 * Predicted time and memory of the four intersection-computation methods for
 * one weight-precomputation problem, from the exact work counts of
 * {@link WeightWorkProfile} and the constants of {@link ModelCoefficients}.
 *
 * <p>Each method's time is a method-independent part (packing the candidates,
 * copying scores back: a + b|Y|) plus a kernel term, its dominant operation
 * count from the complexity analysis times a rate fitted per device:
 * <ul>
 *   <li>I1 smaller-side traversal: taxon visits of the smaller-side walks; on
 *       the GPU the per-warp maximum, since a warp waits for its slowest lane;</li>
 *   <li>I2 prefix sums: |Y| x (sequential block steps over all gene trees: leaves
 *       scanned and unique tripartitions evaluated, 256 at a time), slowed when
 *       large gene trees leave room for fewer thread blocks per multiprocessor;</li>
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

    // ── prefix-sum occupancy ────────────────────────────────────────────────
    // A prefix-sum thread block (256 threads) keeps two prefix rows of the
    // largest gene tree in shared memory, so the number of blocks resident on
    // one multiprocessor falls as gene trees grow; above the per-block limit
    // the rows spill to global memory.  Device limits by compute capability
    // (CUDA C Programming Guide, technical specifications).

    static final int WB_BLOCK = 256;

    static int smemPerSmKB(int cc) {
        return switch (cc) {
            case 70, 72 -> 96; case 75 -> 64; case 80, 87 -> 164; case 90, 100 -> 228;
            default -> 100;   // 8.6, 8.9, 12.0 and unknown
        };
    }

    static int smemOptinKB(int cc) {
        return switch (cc) {
            case 70, 72 -> 96; case 75 -> 64; case 80, 87 -> 163; case 90, 100 -> 227;
            default -> 99;
        };
    }

    static int maxThreadsPerSm(int cc) {
        return switch (cc) { case 75 -> 1024; case 86, 89, 120 -> 1536; default -> 2048; };
    }

    /** Resident prefix-sum blocks per multiprocessor; 0 = global-memory (large-tree) mode. */
    static int prefixBlocksPerSm(int maxLeaf, int cc) {
        long dyn = (2L * (maxLeaf + 1) + 2L * WB_BLOCK) * 4L;
        long stat = WB_BLOCK * 8L;
        if (dyn + stat > smemOptinKB(cc) * 1024L) return 0;
        long per = dyn + stat + 1024;
        return (int) Math.max(1, Math.min(maxThreadsPerSm(cc) / WB_BLOCK, smemPerSmKB(cc) * 1024L / per));
    }

    /**
     * Slowdown per block step of the prefix-sum kernel for gene trees of up to
     * maxLeaf leaves, measured on the benchmark (1 for trees of up to ~1,000
     * leaves).  While the prefix rows fit shared memory it reflects fewer resident
     * blocks per multiprocessor and longer per-thread chunks, and devices with more
     * shared memory per multiprocessor than the measured ones (100 KB) reach each
     * level at proportionally larger trees.  Above the per-block shared-memory
     * limit the kernel keeps the rows in global memory, a separate regime with its
     * own measured factor (about 20x on the RTX 4090).
     */
    static double prefixPenalty(int maxLeaf, int cc, ModelCoefficients.Device dev) {
        if (prefixBlocksPerSm(maxLeaf, cc) == 0) return dev.psGlobal;
        double l = maxLeaf * (100.0 / smemPerSmKB(cc));
        double[] x = dev.psL, g = dev.psG;
        if (l <= x[0]) return g[0];
        for (int i = 1; i < x.length; i++) {
            if (l <= x[i]) {
                double t = Math.log(l / x[i - 1]) / Math.log(x[i] / x[i - 1]);
                return Math.exp((1 - t) * Math.log(g[i - 1]) + t * Math.log(g[i]));
            }
        }
        return g[g.length - 1];
    }

    /**
     * Dominant operation count of method m (see the class comment).  Prefix
     * sums on the GPU: a block builds two prefix rows per gene tree and then
     * evaluates that tree's unique tripartitions, ceil(L_g/256) + ceil(U_g/256)
     * sequential steps per tree and candidate, scaled by the occupancy penalty.
     */
    static double kernelUnits(WeightWorkProfile w, int m, boolean gpu, int cc, ModelCoefficients.Device dev) {
        double y = w.splits;
        return switch (m) {
            case 0 -> gpu ? w.ssWarpMaxSum : w.ssWorkSum;
            case 1 -> gpu ? y * (w.workTreeBlockSteps + w.uniqueBlockSteps) * prefixPenalty(w.maxLeafCount, cc, dev)
                          : w.ssWorkSum;          // CPU: I1 and I2 share smaller-side
            case 2 -> y * w.twWorkPerSplit;
            default -> y * w.bsWorkPerSplit;
        };
    }

    /** Fitted constants for a device name, or null when it was not benchmarked. */
    static ModelCoefficients.Device fittedDevice(String gpuName) {
        if (gpuName == null) return null;
        String s = gpuName.toUpperCase(Locale.ROOT);
        for (ModelCoefficients.Device d : ModelCoefficients.GPU_DEVICES)
            if (s.contains(d.match.toUpperCase(Locale.ROOT))) return d;
        return null;
    }

    static double gpuMs(WeightWorkProfile w, int m, String gpuName, int cc) {
        ModelCoefficients.Device d = fittedDevice(gpuName);
        double speed = 1.0;
        if (d == null) {   // unknown device: the reference device, scaled by relative throughput
            d = ModelCoefficients.GPU_DEVICES[0];
            speed = gpuSpeed(gpuName) / gpuSpeed(d.match);
        }
        return d.a + d.b * w.splits + d.r[m] * kernelUnits(w, m, true, cc, d) / Math.max(1e-3, speed);
    }

    static double cpuMs(WeightWorkProfile w, int m, int threads) {
        ModelCoefficients.Device d = ModelCoefficients.CPU;
        return d.a + d.b * w.splits + d.r[m] * kernelUnits(w, m, false, 0, d) / Math.max(1, threads);
    }

    /**
     * Predictions for all four methods.
     *
     * @param gpu          the weight phase will run on a CUDA device
     * @param vramFree     free device memory now (bytes), used only when gpu
     * @param gpuName      CUDA device name (selects fitted constants)
     * @param cc           compute capability as 10*major + minor (e.g. 89), 0 if unknown
     * @param hostFree     host memory the JVM can still allocate (bytes)
     * @param threads      CPU worker threads
     */
    public static Estimate[] estimate(WeightWorkProfile w, boolean gpu, long vramFree,
                                      String gpuName, int cc, long hostFree, int threads) {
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
                ms = gpu ? gpuMs(w, m, gpuName, cc) : cpuMs(w, m, threads);
                if (gpu && m == 1) {
                    int b = prefixBlocksPerSm(w.maxLeafCount, cc);
                    int full = maxThreadsPerSm(cc) / WB_BLOCK;
                    if (b == 0) note = String.format(Locale.ROOT,
                        "gene trees up to %d leaves: prefix rows in global memory", w.maxLeafCount);
                    else if (b < full) note = String.format(Locale.ROOT,
                        "gene trees up to %d leaves: %d of %d blocks per SM", w.maxLeafCount, b, full);
                }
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
        // Order matters where one name contains another (GH200 before H200, A100 before A10,
        // A4000 before A40).
        // Roughly SMs x boost clock relative to the RTX 4090 (128 SMs, 2.52 GHz); the
        // 3070's value is the one measured on this workload.
        String[][] table = {
            {"B200", "1.2"}, {"GH200", "0.9"}, {"H200", "0.95"}, {"H100", "0.85"}, {"5090", "1.25"},
            {"L40", "1.05"}, {"4090", "1.0"}, {"5080", "0.7"}, {"4080", "0.6"}, {"A100", "0.55"},
            {"A6000", "0.47"}, {"A4000", "0.23"}, {"A40", "0.45"}, {"3090", "0.43"}, {"4070", "0.36"},
            {"A10", "0.38"}, {"3080", "0.36"}, {"V100", "0.38"}, {"2080", "0.28"}, {"3070", "0.22"},
            {"4060", "0.18"}, {"3060", "0.15"}, {"T4", "0.15"}, {"1080", "0.14"}, {"3050", "0.08"},
            {"1660", "0.08"},
        };
        for (String[] e : table) if (s.contains(e[0])) return Double.parseDouble(e[1]);
        return 0.5;
    }
}
