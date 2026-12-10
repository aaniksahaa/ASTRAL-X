package astralx.autoconf;

import astralx.cluster.Cluster;
import astralx.cluster.ClusterHash;
import astralx.cluster.ClusterTable;
import astralx.dp.BipartitionSplit;
import astralx.partition.Partition;
import astralx.partition.PartitionTable;
import astralx.tree.Tree;
import astralx.util.Threading;

import java.util.HashSet;
import java.util.List;
import java.util.Set;

/**
 * Exact operation counts of the four intersection-computation methods for the
 * weight-precomputation phase, evaluated on the actual candidate tripartitions
 * {@code Y} (the DP splits) and the actual deduplicated gene-tree tripartitions.
 *
 * <p>All four methods compute identical weights; they differ only in how much
 * work each candidate costs and how that work maps onto the hardware:
 * <ul>
 *   <li><b>I1 smaller-side traversal</b> (one GPU thread per candidate): for every
 *       unique binary gene-tree tripartition {@code (M1|M2|M3)} four intersections,
 *       each walking the smaller of the gene-tree side and the candidate side's
 *       range, i.e. {@code sum_j min(|M1_j|,r_A)+min(|M2_j|,r_A)+min(|M1_j|,r_B)+min(|M2_j|,r_B)}.
 *       Computed exactly for every candidate with sorted side sizes and prefix
 *       sums in {@code O(log U)} per candidate.  Because a warp waits for its slowest
 *       lane, the per-warp maximum is also reported.</li>
 *   <li><b>I2 prefix sums</b> (one GPU block per candidate): for every gene tree that
 *       owns at least one unique tripartition, one prefix scan over its leaves plus
 *       one O(1) evaluation per unique tripartition; the same for every candidate.</li>
 *   <li><b>I3 postorder propagation</b> (one thread per candidate): one stream token
 *       per gene-tree node, for every gene tree (no deduplication), plus row sums of
 *       {@code W} words for incomplete trees; the same for every candidate.</li>
 *   <li><b>I4 bitwise</b> (one thread per candidate): {@code 4W} word popcounts per
 *       unique binary tripartition (plus {@code 2W} for incomplete trees); the same
 *       for every candidate.</li>
 * </ul>
 * Memory footprints of the method-specific resident data are reported as well,
 * so that infeasible methods can be excluded before anything is allocated.
 */
public final class WeightWorkProfile {
    public static final int WB_BLOCK = 256;   // threads per block of the prefix-sum kernel

    public int n, W, k, numGpuTrees;
    public long splits;                 // |Y| scored (after reachability pruning)
    public long multiRangeSplitSides;
    public long uniqueBinary, uniquePoly; // U
    public long uniqueBinaryIncomplete;
    public long workTrees;              // gene trees owning >= 1 unique tripartition
    public long workTreeLeaves;         // sum of |L_g| over work trees
    public long workTreeBlockSteps;     // sum ceil(|L_g|/B) over work trees
    public long uniqueBlockSteps;       // sum ceil(U_g/B) over work trees
    public long treeTokens;             // sum over all trees of postorder tokens
    public long incompleteTrees;
    public long distinctSplitClusters;  // clusters referenced by Y
    public int maxLeafCount;

    // per-candidate (summed over Y) work
    public double ssWorkSum;            // I1 taxon visits, summed over Y
    public double ssWarpMaxSum;         // I1: sum over warps of 32 * max lane work
    public double psWorkPerSplit;       // I2 scan + node work per candidate
    public double twWorkPerSplit;       // I3 tokens (+ row words) per candidate
    public double bsWorkPerSplit;       // I4 popcount words per candidate

    // method-specific resident memory (bytes)
    public long memOrderings;           // orderings + inverse index (I1, I2)
    public long memSsParts, memPsCsr, memTwResident, memBsResident;
    public long memBitsetHostClusterBits;  // host bits for I3/I4 cluster pool

    public long millis;

    /**
     * A copy with the candidate set scaled by {@code r} (|Y|, the candidate-side
     * work and the clusters referenced), the gene-tree side unchanged: a rough
     * stand-in for a broader search space that has not been built.
     */
    public WeightWorkProfile scaled(double r) {
        WeightWorkProfile w = new WeightWorkProfile();
        w.n = n; w.W = W; w.k = k; w.numGpuTrees = numGpuTrees;
        w.splits = Math.round(splits * r);
        w.multiRangeSplitSides = Math.round(multiRangeSplitSides * r);
        w.uniqueBinary = uniqueBinary; w.uniquePoly = uniquePoly;
        w.uniqueBinaryIncomplete = uniqueBinaryIncomplete;
        w.workTrees = workTrees; w.workTreeLeaves = workTreeLeaves;
        w.workTreeBlockSteps = workTreeBlockSteps; w.uniqueBlockSteps = uniqueBlockSteps;
        w.treeTokens = treeTokens; w.incompleteTrees = incompleteTrees;
        w.distinctSplitClusters = Math.round(distinctSplitClusters * Math.sqrt(r));
        w.maxLeafCount = maxLeafCount;
        w.ssWorkSum = ssWorkSum * r; w.ssWarpMaxSum = ssWarpMaxSum * r;
        w.psWorkPerSplit = psWorkPerSplit; w.twWorkPerSplit = twWorkPerSplit;
        w.bsWorkPerSplit = bsWorkPerSplit;
        w.memOrderings = memOrderings; w.memSsParts = memSsParts; w.memPsCsr = memPsCsr;
        long clusterBits = (w.distinctSplitClusters + 1) * (long) W * Long.BYTES;
        w.memBitsetHostClusterBits = clusterBits;
        w.memTwResident = memTwResident - memBitsetHostClusterBits + clusterBits;
        w.memBsResident = memBsResident - memBitsetHostClusterBits + clusterBits;
        return w;
    }

    public static WeightWorkProfile compute(List<BipartitionSplit> splitList,
                                            PartitionTable partTable,
                                            ClusterTable clusterTable,
                                            List<Tree> clusterTrees,
                                            List<Tree> partTrees,
                                            int n) {
        long t0 = System.nanoTime();
        WeightWorkProfile w = new WeightWorkProfile();
        w.n = n;
        w.W = (n + 63) >>> 6;
        w.k = partTrees.size();
        boolean splitTrees = (clusterTrees != partTrees);
        w.numGpuTrees = splitTrees ? clusterTrees.size() + partTrees.size() : clusterTrees.size();
        w.splits = splitList.size();

        // ── gene-tree side: unique tripartitions ─────────────────────────────
        int numTrees = partTrees.size();
        long[] uniquePerTree = new long[numTrees];
        int ub = 0;
        for (PartitionTable.Entry e : partTable.entries()) {
            Partition p = e.exemplar;
            uniquePerTree[p.treeIndex]++;
            if (p.d == 3) {
                ub++;
                if (partTrees.get(p.treeIndex).leafCount != n) w.uniqueBinaryIncomplete++;
            } else w.uniquePoly++;
        }
        w.uniqueBinary = ub;
        // Histogram of the explicit side sizes of binary tripartitions (what I1
        // walks) and of the leaf counts of incomplete work trees (I1 row sums):
        // sum_j min(size_j, r) is then an O(1) lookup for any range length r.
        SizeHistogram sideHist = new SizeHistogram(n);
        for (PartitionTable.Entry e : partTable.entries()) {
            Partition p = e.exemplar;
            if (p.d != 3) continue;
            sideHist.add(p.leftEnd - p.leftStart);
            sideHist.add(p.rightEnd - p.rightStart);
        }
        SizeHistogram incHist = new SizeHistogram(n);
        for (int g = 0; g < numTrees; g++) {
            Tree t = partTrees.get(g);
            if (!t.isComplete) w.incompleteTrees++;
            w.treeTokens += 2L * t.leafCount - 1;   // binary-tree count; polytomies have fewer
            if (uniquePerTree[g] > 0) {
                w.workTrees++;
                w.workTreeLeaves += t.leafCount;
                w.workTreeBlockSteps += (t.leafCount + WB_BLOCK - 1) / WB_BLOCK;
                w.uniqueBlockSteps += (uniquePerTree[g] + WB_BLOCK - 1) / WB_BLOCK;
                w.maxLeafCount = Math.max(w.maxLeafCount, t.leafCount);
                if (t.leafCount != n) incHist.add(t.leafCount);
            }
        }
        sideHist.finish();
        incHist.finish();

        // ── candidate side: per-split I1 work, streamed per warp of 32 ────────
        int Y = splitList.size();
        int warps = (Y + 31) / 32;
        double[] warpSum = new double[warps];
        double[] warpMax = new double[warps];
        long[] multiSides = new long[warps];
        Threading.processRangeParallel(warps, wi -> {
            double s = 0, mx = 0;
            long ms = 0;
            int e = Math.min(Y, wi * 32 + 32);
            for (int idx = wi * 32; idx < e; idx++) {
                BipartitionSplit sp = splitList.get(idx);
                double work = 0;
                for (int side = 0; side < 2; side++) {
                    ClusterTable.Entry ce = clusterTable.get(side == 0 ? sp.lo : sp.hi);
                    if (ce == null) continue;
                    Cluster c = ce.exemplar;
                    if (c.isMultiRange()) {
                        ms++;
                        for (int r = 0; r < c.los.length; r++) {
                            int len = c.his[r] - c.los[r];
                            work += sideHist.sumMin(len) + incHist.sumMin(len);
                        }
                    } else {
                        int len = c.right - c.left;
                        work += sideHist.sumMin(len) + incHist.sumMin(len);
                    }
                }
                s += work;
                mx = Math.max(mx, work);
            }
            warpSum[wi] = s; warpMax[wi] = 32.0 * mx; multiSides[wi] = ms;
        });
        for (int wi = 0; wi < warps; wi++) {
            w.ssWorkSum += warpSum[wi];
            w.ssWarpMaxSum += warpMax[wi];
            w.multiRangeSplitSides += multiSides[wi];
        }
        // Distinct clusters referenced by Y (I3/I4 materialize one bitset each).
        // Exact up to 2M candidates (a transient set of at most ~100 MB); above
        // that the cluster-table size is used as an upper bound.
        if (Y <= 2_000_000) {
            Set<ClusterHash> distinct = new HashSet<>(Math.max(16, Y / 2));
            for (BipartitionSplit sp : splitList) {
                if (clusterTable.get(sp.lo) != null) distinct.add(sp.lo);
                if (clusterTable.get(sp.hi) != null) distinct.add(sp.hi);
            }
            w.distinctSplitClusters = distinct.size();
        } else {
            w.distinctSplitClusters = clusterTable.size();
        }

        // ── per-candidate work of the topology-independent methods ───────────
        w.psWorkPerSplit = w.workTreeLeaves + (double) (w.uniqueBinary + w.uniquePoly);
        w.twWorkPerSplit = w.treeTokens + 2.0 * w.W * w.incompleteTrees;
        w.bsWorkPerSplit = 4.0 * w.W * w.uniqueBinary + 2.0 * w.W * w.uniqueBinaryIncomplete;

        // ── resident memory (bytes) ───────────────────────────────────────────
        w.memOrderings  = (long) w.numGpuTrees * n * 2L * Integer.BYTES;
        w.memSsParts    = (w.uniqueBinary * 9L + w.uniquePoly * 8L) * Integer.BYTES;
        w.memPsCsr      = (w.uniqueBinary * 4L + w.uniquePoly * 8L + 2L * numTrees) * Integer.BYTES;
        long clusterBits = (w.distinctSplitClusters + 1) * (long) w.W * Long.BYTES;
        long geneLg      = (long) numTrees * w.W * Long.BYTES;
        w.memBitsetHostClusterBits = clusterBits;
        w.memTwResident = clusterBits + geneLg + w.treeTokens * Integer.BYTES;
        w.memBsResident = clusterBits + geneLg + 2L * w.uniqueBinary * w.W * Long.BYTES;
        w.millis = (System.nanoTime() - t0) / 1_000_000;
        return w;
    }

    /** Histogram over sizes 0..n answering sum_j min(size_j, r) in O(1). */
    static final class SizeHistogram {
        final long[] cnt; long[] cntLess; long[] sumLess; long total; long totalSum;
        SizeHistogram(int n) { cnt = new long[n + 2]; }
        void add(int size) { cnt[Math.max(0, Math.min(size, cnt.length - 1))]++; }
        void finish() {
            cntLess = new long[cnt.length + 1];
            sumLess = new long[cnt.length + 1];
            for (int v = 0; v < cnt.length; v++) {
                cntLess[v + 1] = cntLess[v] + cnt[v];
                sumLess[v + 1] = sumLess[v] + cnt[v] * v;
            }
            total = cntLess[cnt.length];
            totalSum = sumLess[cnt.length];
        }
        /** sum over recorded sizes s of min(s, r). */
        double sumMin(int r) {
            if (r <= 0 || total == 0) return 0;
            int rr = Math.min(r, cnt.length);
            return (double) sumLess[rr] + (double) r * (total - cntLess[rr]);
        }
    }

    public String toLogLine() {
        return String.format(java.util.Locale.ROOT,
            "n=%d W=%d k=%d gpuTrees=%d Y=%d multiRangeSides=%d Ubin=%d Upoly=%d UbinInc=%d "
            + "workTrees=%d workTreeLeaves=%d workTreeBlockSteps=%d uniqueBlockSteps=%d treeTokens=%d "
            + "incompleteTrees=%d splitClusters=%d maxLeaf=%d "
            + "ssWork=%.6e ssWarpMax=%.6e psWorkPerSplit=%.6e twWorkPerSplit=%.6e bsWorkPerSplit=%.6e "
            + "memOrderingsMB=%.1f memSsPartsMB=%.1f memPsCsrMB=%.1f memTwMB=%.1f memBsMB=%.1f profileMs=%d",
            n, W, k, numGpuTrees, splits, multiRangeSplitSides, uniqueBinary, uniquePoly,
            uniqueBinaryIncomplete, workTrees, workTreeLeaves, workTreeBlockSteps, uniqueBlockSteps,
            treeTokens, incompleteTrees, distinctSplitClusters, maxLeafCount,
            ssWorkSum, ssWarpMaxSum, psWorkPerSplit, twWorkPerSplit, bsWorkPerSplit,
            memOrderings / 1e6, memSsParts / 1e6, memPsCsr / 1e6, memTwResident / 1e6,
            memBsResident / 1e6, millis);
    }
}
