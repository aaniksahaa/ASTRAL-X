package astralx.autoconf;

import astralx.tree.Tree;
import astralx.tree.TreeNode;
import astralx.util.Threading;

import java.util.Arrays;
import java.util.List;
import java.util.SplittableRandom;

/**
 * Cheap, single-pass characterization of an input gene-tree set, used to
 * recommend a search-space mode and to predict resource usage.
 *
 * <p>Everything here is computed from the parsed gene trees in
 * {@code O(M)} time, with {@code M = sum_i |L_i|}, plus a counting scatter of a bounded
 * sample of hash keys, so it is negligible next to inference itself.
 *
 * <p>Statistics:
 * <ul>
 *   <li>{@code n}, {@code k}, {@code M}, the number of incomplete trees and the
 *       missing-data fraction {@code 1 - M/(n k)};</li>
 *   <li>the fraction of gene trees with polytomies in the input (counted by the
 *       parser before inference refines them);</li>
 *   <li>gene-tree imbalance: the Sackin index of each tree as stored, scaled to
 *       {@code [0,1]} between the most balanced and the caterpillar shape with
 *       the same number of leaves (0 = balanced, 1 = caterpillar);</li>
 *   <li>candidate-cluster coverage.  Every non-trivial bipartition {@code A|B}
 *       of every gene tree contributes its two sides {@code A} and {@code B} as
 *       taxon subsets; these are exactly the clusters the tree-local search
 *       space takes from that tree (for an incomplete tree, together with their
 *       complements in the full taxon set, which have the same frequencies).
 *       {@code N} is the number of side occurrences, {@code D} the number of
 *       distinct sides and {@code N1} the number seen exactly once.  The
 *       Good-Turing estimate {@code N1/N} is the probability that a cluster of a
 *       new gene tree from the same distribution would be absent from the trees
 *       at hand: how far the tree-local candidate set is from saturation.  On
 *       complete trees it equals the same statistic computed on bipartitions.
 *       It is computed on the trees as inference uses them, so a polytomy
 *       contributes the clusters of its deterministic binary refinement.</li>
 * </ul>
 *
 * <p>Large inputs: sides are identified by 64-bit hashes and only the hashes
 * whose top {@code s} bits are zero are kept (a fixed fraction {@code 2^-s} of
 * the hash space, chosen so that at most {@link #KEY_BUDGET} keys are stored).
 * Every occurrence of a kept side is kept, so frequencies, and hence
 * {@code N1/N}, remain unbiased.
 */
public final class InputProfile {
    /** Maximum number of side hashes kept in memory (8 bytes each). */
    public static final long KEY_BUDGET = 1L << 24;

    public final int n;
    public final int k;
    public final long leafOccurrences;      // M = sum_i |L_i|
    public final int incompleteTrees;
    public final double missingFraction;    // 1 - M/(n k)
    public final int polytomousTrees;
    public final double meanImbalance;      // mean scaled Sackin, 0 balanced .. 1 caterpillar
    public final double maxImbalance;
    public final long sideOccurrences;      // N (sampled)
    public final long distinctSides;        // D (sampled)
    public final long singletonSides;       // N1 (sampled)
    public final int sampleShift;           // s: fraction 2^-s of the hash space kept
    public final long millis;

    private InputProfile(int n, int k, long m, int inc, int poly, double meanImb, double maxImb,
                         long sideN, long sideD, long sideN1, int shift, long millis) {
        this.n = n; this.k = k; this.leafOccurrences = m; this.incompleteTrees = inc;
        this.missingFraction = (n > 0 && k > 0) ? 1.0 - (double) m / ((double) n * k) : 0.0;
        this.polytomousTrees = poly;
        this.meanImbalance = meanImb; this.maxImbalance = maxImb;
        this.sideOccurrences = sideN; this.distinctSides = sideD;
        this.singletonSides = sideN1; this.sampleShift = shift; this.millis = millis;
    }

    /** Good-Turing unseen-cluster mass N1/N (0 = saturated, 1 = every cluster unique). */
    public double unseenMass() {
        return sideOccurrences == 0 ? 0.0 : (double) singletonSides / sideOccurrences;
    }

    /** Distinct / total sides (1/k = all trees identical, 1 = all clusters unique). */
    public double distinctRatio() {
        return sideOccurrences == 0 ? 0.0 : (double) distinctSides / sideOccurrences;
    }

    public double meanLeaves() { return k == 0 ? 0 : (double) leafOccurrences / k; }

    /** Compute the profile of the first {@code numGeneTrees} trees of {@code trees}. */
    public static InputProfile compute(List<Tree> trees, int numGeneTrees, int n) {
        return compute(trees, numGeneTrees, n, -1);
    }

    /**
     * As {@link #compute(List, int, int)}, with the number of polytomous input trees given
     * by the parser when it is known ({@code >= 0}). Inference refines input polytomies at
     * parse time, so the trees passed here may no longer show them.
     */
    public static InputProfile compute(List<Tree> trees, int numGeneTrees, int n,
                                       int polytomousInputTrees) {
        long t0 = System.nanoTime();
        final int k = numGeneTrees;
        long m = 0, total = 0;
        int inc = 0, poly = 0;
        for (int g = 0; g < k; g++) {
            Tree t = trees.get(g);
            m += t.leafCount;
            if (!t.isComplete) inc++;
            if (t.hasPolytomy) poly++;
            total += 2L * Math.max(0, t.leafCount - 3);   // two sides per non-trivial bipartition
        }
        if (polytomousInputTrees >= 0) poly = polytomousInputTrees;
        int s = 0;
        while ((total >>> s) > KEY_BUDGET) s++;
        final int shift = s;

        // Random 64-bit value per taxon (fixed seed: deterministic profiles).
        long[] taxonHash = new long[n];
        SplittableRandom rnd = new SplittableRandom(0x5eed_a57a_1c0fL);
        for (int i = 0; i < n; i++) taxonHash[i] = rnd.nextLong() | 1L;

        long[][] perTree = new long[k][];
        int[] used = new int[k];
        double[] imb = new double[k];
        Threading.processRangeParallel(k, g -> {
            Tree t = trees.get(g);
            int L = t.leafCount;
            long[] pfx = new long[L + 1];
            for (int p = 0; p < L; p++) pfx[p + 1] = pfx[p] + taxonHash[t.postorderArray[p]];
            long whole = pfx[L];
            int expect = (int) Math.min(Integer.MAX_VALUE - 8,
                Math.max(4, ((2L * Math.max(0, L - 3)) >>> shift) * 2 + 16));
            long[] buf = new long[expect];
            int written = 0;
            long sackin = 0;
            // explicit array stack: a tree has fewer than 2L nodes
            TreeNode[] st = new TreeNode[2 * L + 2];
            int top = 0;
            st[top++] = t.root;
            // the two root edges of a rooted binary tree induce one bipartition
            TreeNode rootSkip = (!t.root.isLeaf() && !t.root.isPolytomous()) ? t.root.right : null;
            while (top > 0) {
                TreeNode u = st[--top];
                if (u.isLeaf()) continue;
                int sz = u.rangeSize();
                sackin += sz;
                if (u != t.root && u != rootSkip && sz >= 2 && sz <= L - 2) {
                    long h = pfx[u.rangeEnd] - pfx[u.rangeStart];
                    long a = mix(h), b = mix(whole - h);
                    if (sampled(a, shift)) {
                        if (written == buf.length) buf = Arrays.copyOf(buf, buf.length * 2);
                        buf[written++] = a;
                    }
                    if (sampled(b, shift)) {
                        if (written == buf.length) buf = Arrays.copyOf(buf, buf.length * 2);
                        buf[written++] = b;
                    }
                }
                if (u.isPolytomous()) { for (TreeNode c : u.children) st[top++] = c; }
                else { st[top++] = u.left; st[top++] = u.right; }
            }
            perTree[g] = buf;
            used[g] = written;
            imb[g] = scaledSackin(sackin, L);
        });

        long[] ds = countSides(perTree, used, shift);
        long w = ds[0], distinct = ds[1], singletons = ds[2];
        double sum = 0, mx = 0; int cnt = 0;
        for (double v : imb) if (!Double.isNaN(v)) { sum += v; mx = Math.max(mx, v); cnt++; }
        long ms = (System.nanoTime() - t0) / 1_000_000;
        return new InputProfile(n, k, m, inc, poly, cnt == 0 ? 0 : sum / cnt, mx,
                                w, distinct, singletons, shift, ms);
    }

    /**
     * Counts the kept side hashes {@code buffers[g][0, used[g])}: returns {N, D, N1}.
     *
     * <p>The kept hashes are uniform on the 64-bit values whose top {@code shift} bits are
     * zero, so one counting scatter on the next few bits leaves about eight keys per
     * bucket, and equal keys always share a bucket. Each bucket is then sorted on its own
     * (insertion sort, or the library sort for the rare large bucket holding a frequent
     * side). This avoids a general sort of all keys, whose first call runs interpreted and
     * dominated the profile on small inputs.
     */
    static long[] countSides(long[][] buffers, int[] used, int shift) {
        long total = 0;
        for (int u : used) total += u;
        final int w = (int) Math.min(total, Integer.MAX_VALUE - 8);
        int bits = 1;
        while (bits < 28 && (8L << bits) < w) bits++;
        final int nb = 1 << bits, down = 64 - bits;
        int[] start = new int[nb + 1];
        int seen = 0;
        for (int g = 0; g < buffers.length && seen < w; g++) {
            long[] buf = buffers[g];
            int c = Math.min(used[g], w - seen);
            for (int i = 0; i < c; i++) start[(int) ((buf[i] << shift) >>> down) + 1]++;
            seen += c;
        }
        for (int q = 0; q < nb; q++) start[q + 1] += start[q];
        int[] next = Arrays.copyOf(start, nb);
        long[] keys = new long[w];
        seen = 0;
        for (int g = 0; g < buffers.length; g++) {
            long[] buf = buffers[g];
            int c = Math.min(used[g], w - seen);
            for (int i = 0; i < c; i++) {
                long x = buf[i];
                keys[next[(int) ((x << shift) >>> down)]++] = x;
            }
            seen += c;
            buffers[g] = null;
        }
        long distinct = 0, singletons = 0;
        for (int q = 0; q < nb; q++) {
            int lo = start[q], hi = start[q + 1];
            if (hi - lo <= 16) {
                for (int i = lo + 1; i < hi; i++) {
                    long x = keys[i];
                    int j = i - 1;
                    while (j >= lo && keys[j] > x) { keys[j + 1] = keys[j]; j--; }
                    keys[j + 1] = x;
                }
            } else {
                Arrays.sort(keys, lo, hi);
            }
            int i = lo;
            while (i < hi) {
                int j = i + 1;
                while (j < hi && keys[j] == keys[i]) j++;
                distinct++;
                if (j - i == 1) singletons++;
                i = j;
            }
        }
        return new long[] {w, distinct, singletons};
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

    /** True if the key lies in the kept fraction 2^-shift of the hash space (top bits zero). */
    private static boolean sampled(long key, int shift) {
        return shift == 0 || (key >>> (64 - shift)) == 0;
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
            + "meanImbalance=%.6f maxImbalance=%.6f sideN=%d sideDistinct=%d sideSingletons=%d "
            + "sampleShift=%d unseenMass=%.6f distinctRatio=%.6f profileVersion=3 profileMs=%d",
            n, k, leafOccurrences, incompleteTrees, missingFraction, polytomousTrees,
            meanImbalance, maxImbalance, sideOccurrences, distinctSides,
            singletonSides, sampleShift, unseenMass(), distinctRatio(), millis);
    }
}
