package astralx.autoconf;

import astralx.Config;
import astralx.Logging;
import astralx.cluster.ClusterTable;
import astralx.dp.DPTable;
import astralx.gpu.GPUWeightCalculator;
import astralx.partition.PartitionTable;
import astralx.tree.Tree;
import astralx.weight.WeightTable;

import java.util.List;
import java.util.Locale;
import java.util.function.Supplier;

/**
 * Exact check of the cross-tree transitions of an automatically chosen broad
 * search space (S2/S3), run after Phase 5b and before the weight phase.
 *
 * <p>The search space is chosen right after parsing, from a rough time ratio
 * that cannot foresee how many transitions Phase 5b adds. On most inputs the
 * cross-tree transitions make the weight phase a few times longer (median 1.7x
 * over S1, at most 13x in the benchmarks, where they also raised the quartet
 * score by up to 10%). With very many gene trees they can make it far longer:
 * on the 363-taxon avian dataset with 63,430 genes they multiply the candidate
 * tripartitions 37-fold (1.6 to 59 million) and the weight phase takes more than
 * 5.5 h on an RTX 4090, while the cross-tree-augmented analysis in the ASTRAL-X
 * paper found the same tree as the tree-local one.
 *
 * <p>Once Phase 5b has run, the weight phase can be predicted exactly, as the
 * method choice does. This check predicts it for the full table and, only when
 * that matters (a time factor is set, or the prediction exceeds
 * {@link ModelCoefficients#LONG_WEIGHT_PHASE_S}), for the local transitions of
 * the (completed) gene trees alone, rebuilt in seconds. With
 * {@code --auto-time-factor F} the local transitions are kept when the full
 * table would make the weight phase more than F times longer. Without it a long
 * prediction is only reported, with the faster alternative. The work counts of
 * the table that is kept are handed to the weight phase, so they are not
 * computed twice.
 */
public final class CrossTreeCheck {
    private CrossTreeCheck() {}

    public static DPTable apply(Config cfg, DPTable full, Supplier<DPTable> localBuilder,
                                PartitionTable partTable, ClusterTable clusterTable,
                                List<Tree> clusterTrees, List<Tree> partTrees, int n) {
        boolean gpu = (cfg.getComputeMode() == Config.ComputeMode.GPU) && GPUWeightCalculator.tryLoad();
        WeightWorkProfile wFull = WeightWorkProfile.compute(WeightTable.collectSplits(full),
            partTable, clusterTable, clusterTrees, partTrees, n);
        cfg.setPrecomputedWork(full, wFull);
        double factor = cfg.getMaxSearchSpaceTimeFactor();
        double tFull = WeightTable.selectMethod(wFull, gpu, cfg).chosen.ms / 1000.0;
        boolean longPhase = tFull >= ModelCoefficients.LONG_WEIGHT_PHASE_S;
        if (factor <= 0 && !longPhase) return full;

        long t0 = System.nanoTime();
        DPTable local = localBuilder.get();
        WeightWorkProfile wLocal = WeightWorkProfile.compute(WeightTable.collectSplits(local),
            partTable, clusterTable, clusterTrees, partTrees, n);
        double tLocal = WeightTable.selectMethod(wLocal, gpu, cfg).chosen.ms / 1000.0;
        double ratio = tFull / Math.max(tLocal, 1e-3);
        long checkMs = (System.nanoTime() - t0) / 1_000_000;
        Logging.info("[autoconf] crosstree Yfull=%d Ylocal=%d predFullS=%.1f predLocalS=%.1f ratio=%.2f factor=%.3g checkMs=%d",
            wFull.splits, wLocal.splits, tFull, tLocal, ratio, factor, checkMs);

        if (factor > 0 && ratio > factor) {
            cfg.setPrecomputedWork(local, wLocal);
            String was = cfg.getSearchSpaceDecision();
            cfg.setSearchSpaceDecision((was == null ? "auto" : was)
                + String.format(Locale.ROOT, "; transitions of the gene trees only (cross-tree: %.0fx the weight phase)", ratio));
            Logging.info("Search space (auto): the cross-tree transitions would make the weight phase %.1fx longer"
                + " (%s against %s); --auto-time-factor %.3g keeps only the transitions of the gene trees",
                ratio, Recommender.fmtSeconds(tFull), Recommender.fmtSeconds(tLocal), factor);
            return local;
        }
        if (longPhase && ratio >= 2)
            Logging.warn("Search space (auto): the weight phase is predicted to take %s. The cross-tree transitions"
                + " make it %.1fx longer than the transitions of the gene trees alone (%s). They usually improve"
                + " the tree; to trade that for time, use --auto-time-factor %.0f (keeps only the gene-tree"
                + " transitions when they are cheaper by more than that factor) or --search-space S1.",
                Recommender.fmtSeconds(tFull), ratio, Recommender.fmtSeconds(tLocal),
                Math.max(2, Math.floor(ratio / 2)));
        return full;
    }
}
