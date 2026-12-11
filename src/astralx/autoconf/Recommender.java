package astralx.autoconf;

import astralx.Config;
import astralx.Logging;

import java.io.PrintStream;
import java.util.Locale;

/**
 * {@code --recommend}: report the configuration ASTRAL-X would choose for this
 * input on this machine, with the reasons and the predicted resources, without
 * running the inference.  Text by default; {@code --json} for machines.
 *
 * <p>The search-space decision uses the input profile (see
 * {@link SearchSpaceSelector}).  The intersection-method ranking uses the exact
 * work counts of the search space that was built: S1 by default (cheap), the
 * chosen mode with {@code --deep}.  When the chosen mode is broader than the
 * one built, its method times are extrapolated from S1 and marked as such.
 *
 * <p>Expected run time: the report is printed at the entry of the weight phase
 * of the built search space, so the time up to that point is measured. Adding the
 * predicted weight phase of the chosen method and the stages after it
 * ({@link ModelCoefficients#AFTER_WEIGHT_S}, plus a native rescoring when the
 * input has polytomies) gives the expected run time in the built space. Other
 * modes are scaled by the rough time ratios of the search-space options.
 */
public final class Recommender {
    private Recommender() {}

    public static void report(Config cfg, HardwareProfile hw, InputProfile p,
                              SearchSpaceSelector.Decision s, WeightWorkProfile builtWork,
                              boolean gpu, MethodSelector.Decision builtDecision) {
        String built = cfg.isRecommendDeep() ? s.chosen : "S1";
        boolean exact = built.equals(s.chosen);
        MethodSelector.Decision m = builtDecision;
        if (!exact) {
            double r = 1.0;
            for (SearchSpaceSelector.Option o : s.options) if (o.code.equals(s.chosen)) r = o.timeVsS1;
            WeightWorkProfile approx = builtWork.scaled(r);
            m = astralx.weight.WeightTable.selectMethod(approx, gpu, cfg);
        }
        Expected t = expected(s, built, Logging.elapsedSeconds(), builtDecision.chosen.ms / 1000.0,
                              p, cfg.getParseSeconds());
        PrintStream out = System.out;
        if (cfg.isRecommendJson()) out.println(json(cfg, hw, p, s, m, built, exact, gpu, t));
        else text(out, cfg, hw, p, s, m, built, exact, gpu, t);
        out.flush();
    }

    /** Expected wall time of a run: its parts in the built space and the total per mode. */
    static final class Expected {
        final double setupS, weightS, afterS;   // built space: measured, predicted, allowance
        final double[] totalS;                  // per search-space option (seconds)
        final double[] loS, hiS;                // 10%-90% range for scaled options (= totalS when built)

        Expected(double setupS, double weightS, double afterS, double[] totalS, double[] loS, double[] hiS) {
            this.setupS = setupS; this.weightS = weightS; this.afterS = afterS; this.totalS = totalS;
            this.loS = loS; this.hiS = hiS;
        }
    }

    static Expected expected(SearchSpaceSelector.Decision s, String built, double setupS,
                             double weightS, InputProfile p, double parseS) {
        double after = ModelCoefficients.AFTER_WEIGHT_S
            + (p.polytomousTrees > 0 ? Math.max(0.0, parseS) + ModelCoefficients.RESCORE_EXTRA_S : 0.0);
        double core = setupS + weightS;
        double rBuilt = 1.0;
        for (SearchSpaceSelector.Option o : s.options) if (o.code.equals(built)) rBuilt = o.timeVsS1;
        double[] band = SearchSpaceSelector.scaledRange(p.missingFraction);
        double[] total = new double[s.options.length], lo = new double[total.length], hi = new double[total.length];
        for (int i = 0; i < total.length; i++) {
            SearchSpaceSelector.Option o = s.options[i];
            boolean same = o.code.equals(built);
            double c = same ? core : core * o.timeVsS1 / rBuilt;
            total[i] = c + after;
            lo[i] = (same ? c : c * band[0]) + after;
            hi[i] = (same ? c : c * band[1]) + after;
        }
        return new Expected(setupS, weightS, after, total, lo, hi);
    }

    /** Human-readable duration: 850 ms, 3.4 s, 2.5 min, 1.3 h. */
    static String fmtSeconds(double sec) {
        if (sec < 1) return String.format(Locale.ROOT, "%.0f ms", sec * 1000);
        if (sec < 60) return String.format(Locale.ROOT, "%.1f s", sec);
        if (sec < 3600) return String.format(Locale.ROOT, "%.1f min", sec / 60);
        return String.format(Locale.ROOT, "%.1f h", sec / 3600);
    }

    // ── text ──────────────────────────────────────────────────────────────────

    private static void text(PrintStream o, Config cfg, HardwareProfile hw, InputProfile p,
                             SearchSpaceSelector.Decision s, MethodSelector.Decision m,
                             String built, boolean exact, boolean gpu, Expected t) {
        o.println();
        o.println("ASTRAL-X configuration report");
        o.println("=============================");
        o.printf(Locale.ROOT, "Input    %d taxa, %d gene trees, %.1f%% missing data (%d incomplete trees), "
            + "%d polytomous trees%n", p.n, p.k, 100 * p.missingFraction, p.incompleteTrees, p.polytomousTrees);
        o.printf(Locale.ROOT, "         gene-tree imbalance %.2f (0 balanced, 1 caterpillar); "
            + "unseen-cluster mass %.3f (share of gene-tree clusters seen in only one tree)%n",
            p.meanImbalance, p.unseenMass());
        o.printf(Locale.ROOT, "Machine  %s; %d CPU threads; usable host memory %s%n",
            gpu ? String.format(Locale.ROOT, "GPU %s, compute capability %d.%d (%s VRAM free; %s)",
                     hw.gpuName, hw.ccMajor, hw.ccMinor, MethodSelector.fmtBytes(hw.gpuFreeBytes),
                     m.fitted ? "cost constants measured on this GPU class"
                              : String.format(Locale.ROOT, "RTX 4090 constants scaled by x%.2f", m.gpuSpeed))
                : "no GPU in use (CPU computation)",
            hw.threads, MethodSelector.fmtBytes(s.usableBytes));
        o.println();
        o.printf(Locale.ROOT, "Search space         -> %s   (%s input; %s)%n", s.chosen, s.situation, s.confidence);
        for (String r : s.reasons) o.println("  why: " + r);
        o.println("  mode  memory (predicted)  time vs S1 (rough)  expected run time  fits");
        for (int i = 0; i < s.options.length; i++) {
            SearchSpaceSelector.Option op = s.options[i];
            String et = (op.code.equals(built) ? "" : "~") + fmtSeconds(t.totalS[i]);
            o.printf(Locale.ROOT, "  %-4s  %-18s  %-18s  %-17s  %s%s%n", op.code, MethodSelector.fmtBytes(op.peakBytes),
                String.format(Locale.ROOT, "%.1fx", op.timeVsS1), et, op.fits ? "yes" : "no",
                op.code.equals(s.chosen) ? "   <- chosen" : "");
        }
        o.printf(Locale.ROOT, "  expected run time in %s: %s measured up to the weight phase + %s predicted weight phase"
            + " + %s for the remaining stages%s%n", built, fmtSeconds(t.setupS), fmtSeconds(t.weightS),
            fmtSeconds(t.afterS), p.polytomousTrees > 0 ? " (incl. the native rescoring of input polytomies)" : "");
        if (p.missingFraction >= ModelCoefficients.MISSING_SATURATED)
            o.println("  (S1 on incomplete gene trees can leave unresolved nodes, whose exact final scoring"
                + " adds time not included in its estimate)");
        if (!m.fitted)
            o.println(gpu ? "  (weight phase rough: the cost constants were not measured on this GPU class)"
                          : "  (weight phase rough: the CPU cost constants are provisional)");
        if (!exact) {
            int ci = 0;
            for (int i = 0; i < s.options.length; i++) if (s.options[i].code.equals(s.chosen)) ci = i;
            double[] band = SearchSpaceSelector.scaledRange(p.missingFraction);
            o.printf(Locale.ROOT, "  (~ scaled from %s by the rough time ratio: %s likely takes %s-%s; in the benchmarks"
                + " 80%% of runs took %.2f-%.1fx the scaled time%s; --deep builds %s and measures it)%n",
                built, s.chosen, fmtSeconds(t.loS[ci]), fmtSeconds(t.hiS[ci]), band[0], band[1],
                p.missingFraction < ModelCoefficients.MISSING_SATURATED ? "" : " with this much missing data",
                s.chosen);
        }
        if (!SearchSpaceSelector.ratioCalibrated(p.n, p.k))
            o.printf(Locale.ROOT, "  (caution: %.3g gene trees per taxon, outside %.2f-%.0f, the range where the time"
                + " ratios were calibrated; the scaled (~) times can be several times too low: biological inputs"
                + " like this took 5-39x the scaled S3 time in the benchmarks)%n", (double) p.k / Math.max(p.n, 1),
                ModelCoefficients.SCALED_KN_LO, ModelCoefficients.SCALED_KN_HI);
        o.println();
        o.printf(Locale.ROOT, "Intersection method  -> %s %s   (%s)%n",
            m.chosen.code(), CostModel.NAME[m.chosen.method], m.marginText());
        o.printf(Locale.ROOT, "  predicted weight-phase time for %s (%s)%n", s.chosen,
            exact ? "exact work counts of the " + built + " search space"
                  : "extrapolated from the " + built + " search space; --deep builds " + s.chosen + " for exact counts");
        for (String line : m.table()) o.println("  " + line);
        o.println();
        o.println("Command (what the default auto mode does):");
        o.printf(Locale.ROOT, "  astralx -i %s -o <out.tre> --search-space %s --intersection-method %s%n",
            cfg.getInputFile(), s.chosen, m.chosen.code());
        o.println();
    }

    // ── JSON ──────────────────────────────────────────────────────────────────

    private static String json(Config cfg, HardwareProfile hw, InputProfile p,
                               SearchSpaceSelector.Decision s, MethodSelector.Decision m,
                               String built, boolean exact, boolean gpu, Expected t) {
        StringBuilder b = new StringBuilder();
        b.append("{\n");
        b.append("  \"input\": {");
        kv(b, "file", cfg.getInputFile()); b.append(", ");
        kv(b, "taxa", p.n); b.append(", "); kv(b, "gene_trees", p.k); b.append(", ");
        kv(b, "missing_fraction", p.missingFraction); b.append(", ");
        kv(b, "incomplete_trees", p.incompleteTrees); b.append(", ");
        kv(b, "polytomous_trees", p.polytomousTrees); b.append(", ");
        kv(b, "mean_imbalance", p.meanImbalance); b.append(", ");
        kv(b, "unseen_cluster_mass", p.unseenMass()); b.append("},\n");
        b.append("  \"machine\": {");
        kv(b, "gpu", gpu); b.append(", "); kv(b, "gpu_name", gpu ? hw.gpuName : ""); b.append(", ");
        kv(b, "gpu_speed_vs_rtx4090", m.gpuSpeed); b.append(", ");
        kv(b, "gpu_constants_measured", m.fitted); b.append(", ");
        kv(b, "compute_capability", hw.ccMajor + "." + hw.ccMinor); b.append(", ");
        kv(b, "vram_free_bytes", hw.gpuFreeBytes); b.append(", ");
        kv(b, "threads", hw.threads); b.append(", ");
        kv(b, "usable_host_bytes", s.usableBytes); b.append("},\n");
        b.append("  \"search_space\": {");
        kv(b, "chosen", s.chosen); b.append(", "); kv(b, "situation", s.situation); b.append(", ");
        kv(b, "confidence", s.confidence); b.append(", \"reasons\": [");
        for (int i = 0; i < s.reasons.size(); i++) { if (i > 0) b.append(", "); str(b, s.reasons.get(i)); }
        b.append("], \"options\": [");
        for (int i = 0; i < s.options.length; i++) {
            SearchSpaceSelector.Option op = s.options[i];
            if (i > 0) b.append(", ");
            b.append("{"); kv(b, "mode", op.code); b.append(", "); kv(b, "peak_host_bytes", op.peakBytes);
            b.append(", "); kv(b, "time_vs_s1", op.timeVsS1); b.append(", ");
            kv(b, "expected_time_s", t.totalS[i]); b.append(", ");
            kv(b, "expected_time_scaled", !op.code.equals(built)); b.append(", ");
            b.append("\"expected_time_range_s\": ["); num(b, t.loS[i]); b.append(", "); num(b, t.hiS[i]); b.append("], ");
            kv(b, "fits", op.fits); b.append("}");
        }
        b.append("], \"expected_time\": {");
        kv(b, "built_search_space", built); b.append(", ");
        kv(b, "scaled_time_calibrated", SearchSpaceSelector.ratioCalibrated(p.n, p.k)); b.append(", ");
        kv(b, "measured_until_weight_phase_s", t.setupS); b.append(", ");
        kv(b, "predicted_weight_phase_s", t.weightS); b.append(", ");
        kv(b, "after_weight_phase_s", t.afterS); b.append("}");
        b.append("},\n");
        b.append("  \"intersection_method\": {");
        kv(b, "for_search_space", s.chosen); b.append(", "); kv(b, "built_search_space", built); b.append(", ");
        kv(b, "exact_work_counts", exact); b.append(", ");
        kv(b, "chosen", m.chosen.code()); b.append(", "); kv(b, "name", CostModel.NAME[m.chosen.method]);
        b.append(", "); kv(b, "confidence", m.confidence); b.append(", ");
        kv(b, "runner_up_ratio", Double.isInfinite(m.margin) ? -1 : m.margin); b.append(", \"estimates\": [");
        for (int i = 0; i < m.ranked.length; i++) {
            CostModel.Estimate e = m.ranked[i];
            if (i > 0) b.append(", ");
            b.append("{"); kv(b, "method", e.code()); b.append(", "); kv(b, "name", CostModel.NAME[e.method]);
            b.append(", "); kv(b, "weight_phase_ms", e.ms); b.append(", "); kv(b, "on_gpu", e.onGpu);
            b.append(", "); kv(b, "device_bytes", e.deviceBytes); b.append(", "); kv(b, "host_bytes", e.hostBytes);
            b.append(", "); kv(b, "feasible", e.feasible); b.append(", "); kv(b, "note", e.note); b.append("}");
        }
        b.append("]},\n");
        b.append("  \"command\": ");
        str(b, String.format(Locale.ROOT, "astralx -i %s -o <out.tre> --search-space %s --intersection-method %s",
            cfg.getInputFile(), s.chosen, m.chosen.code()));
        b.append(",\n  \"model\": "); str(b, ModelCoefficients.SOURCE);
        b.append("\n}");
        return b.toString();
    }

    private static void kv(StringBuilder b, String k, Object v) {
        str(b, k); b.append(": ");
        if (v instanceof String s) str(b, s);
        else if (v instanceof Double d) b.append(Double.isFinite(d) ? String.format(Locale.ROOT, "%.6g", d) : "null");
        else b.append(v);
    }

    private static void num(StringBuilder b, double d) {
        b.append(Double.isFinite(d) ? String.format(Locale.ROOT, "%.6g", d) : "null");
    }

    private static void str(StringBuilder b, String s) {
        b.append('"');
        if (s != null) for (char c : s.toCharArray()) {
            switch (c) {
                case '"' -> b.append("\\\"");
                case '\\' -> b.append("\\\\");
                case '\n' -> b.append("\\n");
                case '\t' -> b.append("\\t");
                default -> { if (c < 0x20) b.append(String.format("\\u%04x", (int) c)); else b.append(c); }
            }
        }
        b.append('"');
    }
}
