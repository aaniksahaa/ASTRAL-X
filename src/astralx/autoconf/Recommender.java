package astralx.autoconf;

import astralx.Config;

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
        PrintStream out = System.out;
        if (cfg.isRecommendJson()) out.println(json(cfg, hw, p, s, m, built, exact, gpu));
        else text(out, cfg, hw, p, s, m, built, exact, gpu);
        out.flush();
    }

    // ── text ──────────────────────────────────────────────────────────────────

    private static void text(PrintStream o, Config cfg, HardwareProfile hw, InputProfile p,
                             SearchSpaceSelector.Decision s, MethodSelector.Decision m,
                             String built, boolean exact, boolean gpu) {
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
        o.println("  mode  memory (predicted)  time vs S1 (rough)  fits");
        for (SearchSpaceSelector.Option op : s.options) {
            o.printf(Locale.ROOT, "  %-4s  %-18s  %-18s  %s%s%n", op.code, MethodSelector.fmtBytes(op.peakBytes),
                String.format(Locale.ROOT, "%.1fx", op.timeVsS1), op.fits ? "yes" : "no",
                op.code.equals(s.chosen) ? "   <- chosen" : "");
        }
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
                               String built, boolean exact, boolean gpu) {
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
            b.append(", "); kv(b, "time_vs_s1", op.timeVsS1); b.append(", "); kv(b, "fits", op.fits); b.append("}");
        }
        b.append("]},\n");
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
