package astralx.autoconf;

import java.util.HashMap;
import java.util.Map;
import java.util.SplittableRandom;

/**
 * Checks of the side counting in the input profile against a hash-map count:
 * N, distinct sides and singletons, with and without hash-space sampling, and with
 * frequent sides that fill one bucket with thousands of copies.
 */
public final class InputProfileTest {
    public static void main(String[] args) {
        SplittableRandom rnd = new SplittableRandom(7);
        for (int shift : new int[] {0, 1, 5, 20}) {
            for (int heavy : new int[] {0, 3, 40}) {
                // 2,000 rare keys and `heavy` frequent keys with 3,000 copies each,
                // all with the top `shift` bits zero as the profile keeps them.
                int trees = 50;
                long[][] buf = new long[trees][];
                int[] used = new int[trees];
                long[] frequent = new long[heavy];
                for (int h = 0; h < heavy; h++) frequent[h] = rnd.nextLong() >>> shift;
                Map<Long, Integer> ref = new HashMap<>();
                for (int g = 0; g < trees; g++) {
                    buf[g] = new long[40 + heavy * 60 + 8];
                    for (int i = 0; i < 40; i++) {
                        long x = (i % 7 == 0 && g > 0) ? buf[g - 1][i] : rnd.nextLong() >>> shift;
                        buf[g][used[g]++] = x;
                    }
                    for (int h = 0; h < heavy; h++)
                        for (int c = 0; c < 60; c++) buf[g][used[g]++] = frequent[h];
                    for (int i = 0; i < used[g]; i++) ref.merge(buf[g][i], 1, Integer::sum);
                }
                long n = 0, n1 = 0;
                for (int v : ref.values()) { n += v; if (v == 1) n1++; }
                long[] got = InputProfile.countSides(buf, used, shift);
                String tag = "shift " + shift + ", heavy " + heavy;
                check(got[0] == n, tag + ": N " + got[0] + " vs " + n);
                check(got[1] == ref.size(), tag + ": distinct " + got[1] + " vs " + ref.size());
                check(got[2] == n1, tag + ": singletons " + got[2] + " vs " + n1);
            }
        }
        long[] empty = InputProfile.countSides(new long[][] {new long[0]}, new int[] {0}, 0);
        check(empty[0] == 0 && empty[1] == 0 && empty[2] == 0, "no sides");
        System.out.println("InputProfileTest: all checks passed");
    }

    private static void check(boolean ok, String what) {
        if (!ok) throw new AssertionError(what);
    }
}
