package astralx.autoconf;

import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

/**
 * Choice of the search-space mode ({@code --search-space auto}), made right
 * after the gene trees are parsed, from the {@link InputProfile} and the
 * machine's memory.
 *
 * <p>The rule is deliberately small, so that it can be stated in a table:
 * <ol>
 *   <li><b>Saturated input</b> (few unseen clusters and little missing data):
 *       S1.  The gene trees themselves already contain the candidate clusters;
 *       broader modes returned the same tree in the benchmarks, at a multiple
 *       of the time.</li>
 *   <li><b>Strongly undersampled</b> (many unseen clusters, heavy missing data,
 *       few genes per taxon, or many polytomous gene trees): S3 if it fits in
 *       memory.</li>
 *   <li><b>Otherwise unsaturated</b>: S2 if it fits in memory.</li>
 *   <li>If the broader mode does not fit: the next narrower one, with a note on
 *       how much memory the broader mode would need.</li>
 * </ol>
 * An optional time factor ({@code --auto-time-factor F}) additionally rejects a
 * broader mode whose predicted time exceeds F times that of S1.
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
        public final String confidence;      // clear | likely
        public final String situation;       // saturated | unsaturated | strongly undersampled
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
        double kn = p.n == 0 ? 0 : (double) p.k / p.n;
        double poly = p.k == 0 ? 0 : (double) p.polytomousTrees / p.k;

        long usable = usableBytes(hw);
        long s1 = s1Bytes(p);
        long extra = broaderModeExtraBytes(p.n, p.incompleteTrees > 0);
        double r2 = ModelCoefficients.S2_TIME_RATIO_A + ModelCoefficients.S2_TIME_RATIO_B * u;
        double r3 = r2 * ModelCoefficients.S3_OVER_S2;
        Option o1 = new Option("S1", s1, 1.0, s1 <= usable);
        Option o2 = new Option("S2", s1 + extra, r2, s1 + extra <= usable
                               && (timeFactor <= 0 || r2 <= timeFactor));
        Option o3 = new Option("S3", (long) ((s1 + extra) * 1.05), r3, (long) ((s1 + extra) * 1.05) <= usable
                               && (timeFactor <= 0 || r3 <= timeFactor));
        Option[] opts = { o1, o2, o3 };

        List<String> why = new ArrayList<>();
        boolean saturated = u < ModelCoefficients.U_SATURATED && miss < ModelCoefficients.MISSING_SATURATED;
        if (saturated) {
            why.add(String.format(Locale.ROOT, "unseen-cluster mass %.3f < %.2f and missing data %.1f%%: "
                + "the gene trees already contain the candidate clusters", u,
                ModelCoefficients.U_SATURATED, 100 * miss));
            String conf = (u < ModelCoefficients.U_SATURATED / 2) ? "clear" : "likely";
            return new Decision("S1", conf, "saturated", why, opts, usable);
        }

        List<String> triggers = new ArrayList<>();
        if (u >= ModelCoefficients.U_HIGH) triggers.add(String.format(Locale.ROOT, "unseen-cluster mass %.2f", u));
        if (miss >= ModelCoefficients.MISSING_HIGH) triggers.add(String.format(Locale.ROOT, "missing data %.0f%%", 100 * miss));
        if (kn < ModelCoefficients.K_OVER_N_LOW) triggers.add(String.format(Locale.ROOT, "%.2f genes per taxon", kn));
        if (poly >= ModelCoefficients.POLYTOMOUS_TREES_HIGH) triggers.add(String.format(Locale.ROOT, "%.0f%% polytomous gene trees", 100 * poly));
        boolean strong = !triggers.isEmpty();
        String situation = strong ? "strongly undersampled" : "unsaturated";
        if (strong) why.add(String.join(", ", triggers));
        else why.add(String.format(Locale.ROOT, "unseen-cluster mass %.3f, missing data %.1f%%: "
            + "the gene trees may lack clusters of the species tree", u, 100 * miss));

        if (strong && o3.fits) return new Decision("S3", "likely", situation, why, opts, usable);
        if (o2.fits) {
            if (strong) why.add("S3 " + notFit(o3, usable, timeFactor));
            return new Decision("S2", "likely", situation, why, opts, usable);
        }
        why.add("S2 " + notFit(o2, usable, timeFactor));
        return new Decision("S1", "forced", situation, why, opts, usable);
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
