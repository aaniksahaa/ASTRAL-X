package astralx.autoconf;

import astralx.Config;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.List;
import java.util.Locale;

/**
 * Lazy choice of the intersection-computation method ({@code --intersection-method auto}).
 *
 * <p>The choice is made at the start of the weight phase, when the candidate
 * tripartitions Y, the unique gene-tree tripartitions and the device are all
 * known exactly.  Computing the work counts is linear in |Y| and |U|, so the
 * decision costs a small fraction of the weight computation it configures.
 *
 * <p>Rule: the method with the smallest predicted time among those whose data
 * fit in memory.  Near ties go to prefix sums, whose cost does not depend on
 * gene-tree shape.  The ratio between the runner-up and the chosen method
 * gives the confidence that is reported with the choice.
 */
public final class MethodSelector {
    private MethodSelector() {}

    /** Prefix sums wins any comparison within this factor (robust to tree shape). */
    static final double TIE = 1.10;

    public static final class Decision {
        public final CostModel.Estimate chosen;
        public final CostModel.Estimate[] ranked;   // fastest feasible first, infeasible last
        public final double margin;                  // runner-up time / chosen time
        public final String confidence;              // clear | likely | close call
        public final boolean gpu;
        public final double gpuSpeed;                // relative to an RTX 4090 (table value)
        public final boolean fitted;                 // constants measured on this device class

        Decision(CostModel.Estimate chosen, CostModel.Estimate[] ranked, double margin,
                 String confidence, boolean gpu, double gpuSpeed, boolean fitted) {
            this.chosen = chosen; this.ranked = ranked; this.margin = margin;
            this.confidence = confidence; this.gpu = gpu; this.gpuSpeed = gpuSpeed; this.fitted = fitted;
        }

        /** Where the constants come from, in words. */
        public String deviceText() {
            if (!gpu) return "CPU";
            return fitted ? "GPU, constants measured on this device class"
                          : String.format(Locale.ROOT, "GPU, RTX 4090 constants scaled by x%.2f", gpuSpeed);
        }

        public Config.WeightIntersectionMethod method() { return toConfig(chosen.method); }

        /** One-line summary for the log. */
        public String summary() {
            StringBuilder sb = new StringBuilder();
            sb.append(String.format(Locale.ROOT, "%s %s (%s; %s",
                chosen.code(), CostModel.NAME[chosen.method], confidence,
                gpu ? (fitted ? "GPU fitted" : String.format(Locale.ROOT, "GPU x%.2f", gpuSpeed)) : "CPU"));
            sb.append(")  predicted:");
            for (CostModel.Estimate e : ranked) {
                sb.append(' ').append(e.code()).append('=').append(fmtMs(e.ms));
                if (!e.feasible) sb.append("[no memory]");
                else if (gpu && !e.onGpu) sb.append("[CPU fallback]");
            }
            return sb.toString();
        }

        /** Human-readable lines, one per method, fastest first. */
        public List<String> table() {
            List<String> out = new ArrayList<>();
            for (CostModel.Estimate e : ranked) {
                String mem = e.onGpu
                    ? String.format(Locale.ROOT, "VRAM %s", fmtBytes(e.deviceBytes))
                    : (e.hostBytes > 0 ? "host " + fmtBytes(e.hostBytes) : "");
                out.add(String.format(Locale.ROOT, "%s %-28s %10s  %-14s %s",
                    e == chosen ? "*" : " ", e.code() + " " + CostModel.NAME[e.method],
                    fmtMs(e.ms), mem, e.note).stripTrailing());
            }
            return out;
        }

        /** The confidence with the comparison behind it, in words. */
        public String marginText() {
            if (Double.isInfinite(margin)) return confidence + "; the only feasible method";
            if (margin >= 1.0) {
                return String.format(Locale.ROOT, "%s; next best %s is %.1fx slower", confidence,
                    ranked.length > 1 ? ranked[1].code() : "-", margin);
            }
            // Prefix sums kept within the tie band although another method is predicted faster.
            CostModel.Estimate faster = null;
            for (CostModel.Estimate e : ranked) if (e != chosen && e.feasible && e.ms < chosen.ms) { faster = e; break; }
            double pct = 100 * (1 / margin - 1);
            return String.format(Locale.ROOT, "%s; %s predicted %s faster, within the tie band "
                + "where prefix sums are kept for robustness to tree shape", confidence,
                faster == null ? "-" : faster.code(),
                pct < 1 ? "less than 1%" : String.format(Locale.ROOT, "%.0f%%", pct));
        }
    }

    /**
     * @param cc compute capability as 10*major + minor (e.g. 89); 0 if unknown
     */
    public static Decision choose(WeightWorkProfile w, boolean gpu, long vramFree,
                                  String gpuName, int cc, long hostFree, int threads) {
        double speed = CostModel.gpuSpeed(gpuName);
        boolean fitted = gpu && CostModel.fittedDevice(gpuName) != null;
        CostModel.Estimate[] est = CostModel.estimate(w, gpu, vramFree, gpuName, cc, hostFree, threads);
        CostModel.Estimate[] ranked = est.clone();
        Arrays.sort(ranked, Comparator.<CostModel.Estimate>comparingInt(e -> e.feasible ? 0 : 1)
                                      .thenComparingDouble(e -> e.ms));
        CostModel.Estimate best = ranked[0];
        // Near tie with prefix sums: prefer prefix sums (shape-independent cost).
        CostModel.Estimate ps = est[1];
        if (best != ps && ps.feasible && ps.ms <= TIE * best.ms) best = ps;
        CostModel.Estimate runnerUp = null;
        for (CostModel.Estimate e : ranked) {
            if (e != best && e.feasible) { runnerUp = e; break; }
        }
        double margin = runnerUp == null ? Double.POSITIVE_INFINITY : runnerUp.ms / best.ms;
        String conf = margin >= 2.0 ? "clear" : margin >= 1.25 ? "likely" : "close call";
        // keep the chosen method first in the ranking
        List<CostModel.Estimate> order = new ArrayList<>(Arrays.asList(ranked));
        order.remove(best);
        order.add(0, best);
        return new Decision(best, order.toArray(new CostModel.Estimate[0]), margin, conf, gpu, speed, fitted);
    }

    static Config.WeightIntersectionMethod toConfig(int m) {
        return switch (m) {
            case 0 -> Config.WeightIntersectionMethod.SMALLER_SIDE_TRAVERSAL;
            case 1 -> Config.WeightIntersectionMethod.PREFIX_SUM;
            case 2 -> Config.WeightIntersectionMethod.SIMPLE_TREE_WALK;
            default -> Config.WeightIntersectionMethod.BITSET;
        };
    }

    static String fmtMs(double ms) {
        if (ms < 1000) return String.format(Locale.ROOT, "%.0f ms", ms);
        double s = ms / 1000;
        if (s < 120) return String.format(Locale.ROOT, "%.1f s", s);
        if (s < 7200) return String.format(Locale.ROOT, "%.1f min", s / 60);
        return String.format(Locale.ROOT, "%.1f h", s / 3600);
    }

    static String fmtBytes(long b) {
        if (b < (1L << 20)) return String.format(Locale.ROOT, "%.0f KB", b / 1024.0);
        if (b < (1L << 30)) return String.format(Locale.ROOT, "%.0f MB", b / 1048576.0);
        return String.format(Locale.ROOT, "%.1f GB", b / 1073741824.0);
    }
}
