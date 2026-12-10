package astralx.autoconf;

import astralx.tree.Tree;
import astralx.tree.TreeNode;
import astralx.util.Threading;

import java.util.ArrayDeque;
import java.util.Arrays;
import java.util.List;
import java.util.SplittableRandom;

/**
 * Cheap, single-pass characterization of an input gene-tree set, used to
 * recommend a search-space mode and to predict resource usage.
 *
 * <p>Everything here is computed from the parsed gene trees in
 * {@code O(sum_i |L_i| log(sum_i |L_i|))} time and {@code O(sum_i |L_i|)}
 * transient memory, so it is negligible next to inference itself.
 *
 * <p>Statistics:
 * <ul>
 *   <li>{@code n}, {@code k}, {@code M = sum_i |L_i|}, the number of incomplete
 *       trees and the missing-data fraction {@code 1 - M/(n k)};</li>
 *   <li>the fraction of gene trees with polytomies;</li>
 *   <li>gene-tree imbalance: the Sackin index of each tree as stored, scaled to
 *       {@code [0,1]} between the most balanced and the caterpillar shape with
 *       the same number of leaves (0 = balanced, 1 = caterpillar);</li>
 *   <li>bipartition redundancy: every non-trivial bipartition of every gene tree
 *       (relative to its own leaf set) is hashed; {@code N} is the number of
 *       bipartition occurrences, {@code D} the number of distinct ones and
 *       {@code N1} the number seen in exactly one gene tree. The Good-Turing
 *       estimate {@code N1/N} is the probability that a bipartition of a new gene
 *       tree from the same distribution would be absent from the trees at hand,
 *       i.e. how far the tree-local candidate set is from saturation.</li>
 * </ul>
 */
public final class InputProfile {
    public final int n;
    public final int k;
    public final long leafOccurrences;      // M = sum_i |L_i|
    public final int incompleteTrees;
    public final double missingFraction;    // 1 - M/(n k)
    public final int polytomousTrees;
    public final double meanImbalance;      // mean scaled Sackin, 0 balanced .. 1 caterpillar
    public final double maxImbalance;
    public final long bipartitionOccurrences;   // N
    public final long distinctBipartitions;     // D
    public final long singletonBipartitions;    // N1
    public final long millis;

    private InputProfile(int n, int k, long m, int inc, int poly, double meanImb, double maxImb,
                         long bipN, long bipD, long bipN1, long millis) {
        this.n = n; this.k = k; this.leafOccurrences = m; this.incompleteTrees = inc;
        this.missingFraction = (n > 0 && k > 0) ? 1.0 - (double) m / ((double) n * k) : 0.0;
        this.polytomousTrees = poly;
        this.meanImbalance = meanImb; this.maxImbalance = maxImb;
        this.bipartitionOccurrences = bipN; this.distinctBipartitions = bipD;
        this.singletonBipartitions = bipN1; this.millis = millis;
    }

    /** Good-Turing unseen-bipartition mass N1/N (0 = saturated, 1 = every bipartition unique). */
    public double unseenMass() {
        return bipartitionOccurrences == 0 ? 0.0 : (double) singletonBipartitions / bipartitionOccurrences;
    }

    /** Distinct / total bipartitions (1/k = all trees identical, 1 = all bipartitions unique). */
    public double distinctRatio() {
        return bipartitionOccurrences == 0 ? 0.0 : (double) distinctBipartitions / bipartitionOccurrences;
    }

    public double meanLeaves() { return k == 0 ? 0 : (double) leafOccurrences / k; }

    /** Compute the profile of the first {@code k} trees of {@code trees}. */
    public static InputProfile compute(List<Tree> trees, int numGeneTrees, int n) {
        long t0 = System.nanoTime();
        int k = numGeneTrees;
        long m = 0;
        int inc = 0, poly = 0;
        long[] offsets = new long[k + 1];
        for (int g = 0; g < k; g++) {
            Tree t = trees.get(g);
            m += t.leafCount;
            if (!t.isComplete) inc++;
            if (t.hasPolytomy) poly++;
            // at most leafCount - 3 non-trivial bipartitions per unrooted tree
            offsets[g + 1] = offsets[g] + Math.max(0, t.leafCount - 3);
        }
        long cap = offsets[k];
        if (cap > Integer.MAX_VALUE - 16) {
            // Too many to hold in one array: hash a deterministic subset of
            // trees so that the profile stays cheap.  Statistics then describe
            // that subset (documented in the log line).
            cap = Integer.MAX_VALUE - 16;
        }
        final long capF = cap;

        // Random 64-bit value per taxon (fixed seed: deterministic profiles).
        long[] taxonHash = new long[n];
        SplittableRandom rnd = new SplittableRandom(0x5eed_a57a_1c0fL);
        for (int i = 0; i < n; i++) taxonHash[i] = rnd.nextLong() | 1L;

        final long[] keys = new long[(int) cap];
        int[] used = new int[k];               // keys written per tree
        double[] imb = new double[k];
        Threading.processRangeParallel(k, g -> {
            Tree t = trees.get(g);
            long base = offsets[g];
            if (base >= capF) { imb[g] = Double.NaN; return; }
            int L = t.leafCount;
            // prefix sums of taxon hashes along the postorder leaf array
            long[] pfx = new long[L + 1];
            for (int p = 0; p < L; p++) pfx[p + 1] = pfx[p] + taxonHash[t.postorderArray[p]];
            long whole = pfx[L];
            long leafSetTag = mix(whole ^ 0x9E3779B97F4A7C15L);
            long sackin = 0;
            int written = 0;
            int limit = (int) Math.min(L - 3L, capF - base);
            // iterative traversal of internal nodes
            ArrayDeque<TreeNode> st = new ArrayDeque<>();
            st.push(t.root);
            TreeNode rootSkip = null;
            if (!t.root.isLeaf() && !t.root.isPolytomous()) {
                // the two root edges of a rooted binary tree induce one bipartition
                rootSkip = t.root.right;
            }
            while (!st.isEmpty()) {
                TreeNode u = st.pop();
                if (u.isLeaf()) continue;
                int sz = u.rangeSize();
                sackin += sz;
                if (u != t.root && u != rootSkip && sz >= 2 && sz <= L - 2 && written < limit) {
                    long h = pfx[u.rangeEnd] - pfx[u.rangeStart];
                    long hc = whole - h;
                    long canon = Long.compareUnsigned(h, hc) <= 0 ? h : hc;
                    keys[(int) (base + written)] = mix(canon) ^ leafSetTag;
                    written++;
                }
                if (u.isPolytomous()) { for (TreeNode c : u.children) st.push(c); }
                else { st.push(u.left); st.push(u.right); }
            }
            used[g] = written;
            imb[g] = scaledSackin(sackin, L);
        });

        // Compact (trees may contribute fewer than L-3 keys: polytomies, small trees)
        long total = 0;
        for (int g = 0; g < k; g++) total += used[g];
        long[] all = new long[(int) total];
        int w = 0;
        for (int g = 0; g < k; g++) {
            if (offsets[g] >= capF) break;
            System.arraycopy(keys, (int) offsets[g], all, w, used[g]);
            w += used[g];
        }
        Arrays.parallelSort(all, 0, w);
        long distinct = 0, singletons = 0;
        int i = 0;
        while (i < w) {
            int j = i + 1;
            while (j < w && all[j] == all[i]) j++;
            distinct++;
            if (j - i == 1) singletons++;
            i = j;
        }
        double sum = 0, mx = 0; int cnt = 0;
        for (double v : imb) if (!Double.isNaN(v)) { sum += v; mx = Math.max(mx, v); cnt++; }
        long ms = (System.nanoTime() - t0) / 1_000_000;
        return new InputProfile(n, k, m, inc, poly, cnt == 0 ? 0 : sum / cnt, mx,
                                w, distinct, singletons, ms);
    }

    /** Sackin index scaled to [0,1] between the balanced minimum and the caterpillar maximum. */
    static double scaledSackin(long sackin, int L) {
        if (L < 4) return 0.0;
        int f = 31 - Integer.numberOfLeadingZeros(L);           // floor(log2 L)
        long min = (long) L * f + 2L * (L - (1L << f));
        long max = (long) L * (L + 1) / 2 - 1;
        if (max <= min) return 0.0;
        double v = (double) (sackin - min) / (double) (max - min);
        return Math.max(0.0, Math.min(1.0, v));
    }

    private static long mix(long z) {
        z = (z ^ (z >>> 33)) * 0xff51afd7ed558ccdL;
        z = (z ^ (z >>> 33)) * 0xc4ceb9fe1a85ec53L;
        return z ^ (z >>> 33);
    }

    /** One machine-readable log line (key=value pairs). */
    public String toLogLine() {
        return String.format(java.util.Locale.ROOT,
            "n=%d k=%d M=%d incompleteTrees=%d missingFraction=%.6f polytomousTrees=%d "
            + "meanImbalance=%.6f maxImbalance=%.6f bipN=%d bipDistinct=%d bipSingletons=%d "
            + "unseenMass=%.6f distinctRatio=%.6f profileMs=%d",
            n, k, leafOccurrences, incompleteTrees, missingFraction, polytomousTrees,
            meanImbalance, maxImbalance, bipartitionOccurrences, distinctBipartitions,
            singletonBipartitions, unseenMass(), distinctRatio(), millis);
    }
}
