package astralx.autoconf;

import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

/**
 * Choice of the search-space mode ({@code --search-space auto}), made right
 * after the gene trees are parsed, from the {@link InputProfile} and the
 * machine's memory.
 *
 * <p>The rule is deliberately small, so that it can be stated in one line:
 * the broadest mode that fits in memory, S3, else S2, else S1 (with a note on
 * how much memory the broader modes would need).  An optional time factor
 * ({@code --auto-time-factor F}) additionally rejects a broader mode whose
 * predicted time exceeds F times that of S1.
 *
 * <p>Why the broadest mode: S3 raised the quartet score over S2 on 113 of 334
 * benchmark inputs, lowered it on one (1KP, by 1e-6), and took a median
 * 1.1x the time of S2.  It can take much longer when the greedy consensus of
 * the gene trees has large polytomies (11x S2 on 12,477 archaeal taxa with 52
 * gene trees, for a 1.1% higher quartet score).
 *
 * <p>The input profile still says whether the gene trees look saturated
 * (unseen-cluster mass below 0.04 and less than 5% missing data).  Such inputs
 * are reported, not narrowed: S1 found the same tree as the broader modes on
 * most of them, but on 6 of 14 saturated benchmark inputs with 3,000 or more
 * taxa a broader mode was 3-53 edges closer to the true tree (ASTRAL-MP's
 * 10,000-taxon true gene trees: RF rate 0.0043 with S1, 0.0014 with S3).
 */
public final class SearchSpaceSelector {
    private SearchSpaceSelector() {}

    public static final class Option {
        public final String code;            // S1 | S2 | S3
        public final long peakBytes;         // predicted host memory
        public final double timeVsS1;        // predicted time relative to S1 (rough)
        public final boolean fits;
        Option(String code, long peak, double t, boolean fits) {
            this.code = code; this.peakBytes = peak; this.timeVsS1 = t; this.fits = fits;
        }
    }

    public static final class Decision {
        public final String chosen;          // S1 | S2 | S3
        public final String confidence;      // clear | likely | precautionary | forced
        public final String situation;       // saturated | unsaturated
        public final List<String> reasons;
        public final Option[] options;
        public final long usableBytes;
        Decision(String chosen, String confidence, String situation, List<String> reasons,
                 Option[] options, long usable) {
            this.chosen = chosen; this.confidence = confidence; this.situation = situation;
            this.reasons = reasons; this.options = options; this.usableBytes = usable;
        }
        public String summary() {
            return String.format(Locale.ROOT, "%s (%s; %s): %s", chosen, situation, confidence,
                String.join("; ", reasons));
        }
    }

    /** Extra host memory of S2/S3 over S1 (bytes), from the code's own allocations. */
    public static long broaderModeExtraBytes(int n, boolean incomplete) {
        double pairs = (double) n * n;
        boolean packed = pairs > Integer.MAX_VALUE - 8;
        double perPair = packed ? ModelCoefficients.S2_PAIR_BYTES_PACKED
                                : ModelCoefficients.S2_PAIR_BYTES_UNPACKED;
        if (incomplete) perPair += ModelCoefficients.S2_PAIR_BYTES_COMPLETION;
        return (long) (perPair * pairs);
    }

    public static long s1Bytes(InputProfile p) {
        return (long) (ModelCoefficients.S1_MEM_B0 + ModelCoefficients.S1_MEM_BM * p.leafOccurrences);
    }

    public static Decision choose(InputProfile p, HardwareProfile hw, double timeFactor) {
        double u = p.unseenMass();
        double miss = p.missingFraction;

        long usable = usableBytes(hw);
        long s1 = s1Bytes(p);
        long extra = broaderModeExtraBytes(p.n, p.incompleteTrees > 0);
        double r2 = s2TimeRatio(p.n, miss);
        double r3 = Math.max(r2, s3TimeRatio(p.n, miss));
        Option o1 = new Option("S1", s1, 1.0, s1 <= usable);
        Option o2 = new Option("S2", s1 + extra, r2, s1 + extra <= usable
                               && (timeFactor <= 0 || r2 <= timeFactor));
        Option o3 = new Option("S3", (long) ((s1 + extra) * 1.05), r3, (long) ((s1 + extra) * 1.05) <= usable
                               && (timeFactor <= 0 || r3 <= timeFactor));
        Option[] opts = { o1, o2, o3 };

        List<String> why = new ArrayList<>();
        boolean saturated = u < ModelCoefficients.U_SATURATED && miss < ModelCoefficients.MISSING_SATURATED;
        String conf;
        if (saturated) {
            why.add(String.format(Locale.ROOT, "unseen-cluster mass %.3f < %.2f and missing data %.1f%%: "
                + "the gene trees contain most candidate clusters, so S1 often finds the same tree in less time, "
                + "but a broader mode still improved some large inputs of this kind "
                + "(--search-space S1 trades that for time)", u, ModelCoefficients.U_SATURATED, 100 * miss));
            conf = "precautionary";
        } else {
            List<String> causes = new ArrayList<>();
            if (u >= ModelCoefficients.U_SATURATED)
                causes.add(String.format(Locale.ROOT, "unseen-cluster mass %.3f >= %.2f", u, ModelCoefficients.U_SATURATED));
            if (miss >= ModelCoefficients.MISSING_SATURATED)
                causes.add(String.format(Locale.ROOT, "missing data %.1f%% >= %.0f%%", 100 * miss,
                    100 * ModelCoefficients.MISSING_SATURATED));
            why.add(String.join(", ", causes) + ": the gene trees may lack clusters of the species tree");
            // Clear when far from the saturation boundary on either count.
            conf = (u >= 2 * ModelCoefficients.U_SATURATED || miss >= 2 * ModelCoefficients.MISSING_SATURATED)
                ? "clear" : "likely";
        }
        String situation = saturated ? "saturated" : "unsaturated";

        if (o3.fits) return new Decision("S3", conf, situation, why, opts, usable);
        why.add("S3 " + notFit(o3, usable, timeFactor));
        if (o2.fits) return new Decision("S2", conf, situation, why, opts, usable);
        why.add("S2 " + notFit(o2, usable, timeFactor));
        return new Decision("S1", "forced", situation, why, opts, usable);
    }

    /** Rough time of S2 relative to S1, from the number of taxa and the missing-data fraction. */
    static double s2TimeRatio(int n, double missing) {
        return ModelCoefficients.S2_TIME_C * Math.pow(Math.max(n, 4), ModelCoefficients.S2_TIME_EXP)
            * Math.exp(ModelCoefficients.S2_TIME_MISS * missing);
    }

    /** Rough time of S3 relative to S1, from the number of taxa and the missing-data fraction. */
    static double s3TimeRatio(int n, double missing) {
        return ModelCoefficients.S3_TIME_C * Math.pow(Math.max(n, 4), ModelCoefficients.S3_TIME_EXP)
            * Math.exp(ModelCoefficients.S3_TIME_MISS * missing);
    }

    /** 10%-90% range of observed / scaled time in the benchmarks (low, high factors). */
    /** Whether the rough time ratios were calibrated for this many gene trees per taxon. */
    public static boolean ratioCalibrated(int n, int k) {
        double kn = (double) k / Math.max(n, 1);
        return kn >= ModelCoefficients.SCALED_KN_LO && kn <= ModelCoefficients.SCALED_KN_HI;
    }

    public static double[] scaledRange(double missing) {
        return missing < ModelCoefficients.MISSING_SATURATED
            ? new double[] { ModelCoefficients.SCALED_LO_COMPLETE, ModelCoefficients.SCALED_HI_COMPLETE }
            : new double[] { ModelCoefficients.SCALED_LO_INCOMPLETE, ModelCoefficients.SCALED_HI_INCOMPLETE };
    }

    private static String notFit(Option o, long usable, double timeFactor) {
        if (o.peakBytes > usable)
            return String.format(Locale.ROOT, "would need ~%s of memory, %s usable",
                MethodSelector.fmtBytes(o.peakBytes), MethodSelector.fmtBytes(usable));
        return String.format(Locale.ROOT, "predicted at %.1fx the time of S1, above --auto-time-factor %.1f",
            o.timeVsS1, timeFactor);
    }

    /** Host memory this run can use: the JVM heap limit, capped by available RAM. */
    static long usableBytes(HardwareProfile hw) {
        if (hw == null) return Runtime.getRuntime().maxMemory();
        long heap = hw.jvmMaxHeapBytes > 0 ? hw.jvmMaxHeapBytes : Long.MAX_VALUE;
        long ram = hw.freeRamBytes > 0 ? hw.freeRamBytes : hw.physicalRamBytes;
        long u = Math.min(heap, ram > 0 ? ram : heap);
        return (long) (0.9 * u);
    }
}
