package astralx.autoconf;

/**
 * Checks of the cost model's device arithmetic against what the CUDA weight
 * kernel itself reports (prefix mode and shared memory per block in its log).
 */
public final class CostModelTest {
    public static void main(String[] args) {
        // RTX 4090 (8.9): angiosperms, largest gene tree 9,354 leaves -> SHARED, 75.1 KB per block,
        // one block per SM; 1,000-leaf trees -> 9.8 KB, thread-limited to 6 blocks.
        check(CostModel.prefixBlocksPerSm(9354, 89) == 1, "9354 leaves on 8.9: 1 block");
        check(CostModel.prefixBlocksPerSm(1000, 89) == 6, "1000 leaves on 8.9: 6 blocks");
        check(CostModel.prefixBlocksPerSm(48, 89) == 6, "48 leaves on 8.9: 6 blocks");
        check(CostModel.prefixBlocksPerSm(5000, 89) == 2, "5000 leaves on 8.9: 2 blocks");
        // Above ~12k leaves the two prefix rows exceed the 99 KB opt-in limit: global mode.
        check(CostModel.prefixBlocksPerSm(12000, 89) > 0, "12000 leaves on 8.9: still shared");
        check(CostModel.prefixBlocksPerSm(13000, 89) == 0, "13000 leaves on 8.9: global");
        // H100 (9.0) has 228 KB per SM: angiosperm trees leave room for two blocks.
        check(CostModel.prefixBlocksPerSm(9354, 90) == 2, "9354 leaves on 9.0: 2 blocks");
        check(CostModel.prefixBlocksPerSm(20000, 90) == 1, "20000 leaves on 9.0: 1 block");
        // Device lookup: measured classes by name, others scaled from the reference.
        check(CostModel.fittedDevice("NVIDIA GeForce RTX 4090") != null, "4090 fitted");
        check(CostModel.fittedDevice("NVIDIA GeForce RTX 3050 6GB Laptop GPU") == null, "3050 not fitted");
        check(CostModel.gpuSpeed("NVIDIA GH200 480GB") == 0.9, "GH200 before H200");
        check(CostModel.gpuSpeed("NVIDIA A100-SXM4-80GB") == 0.55, "A100 before A10");

        ModelCoefficients.Device ref = CostModel.fittedDevice("NVIDIA GeForce RTX 4090");
        check(CostModel.prefixPenalty(15000, 89, ref) == ref.psGlobal, "15000 leaves on 8.9: global factor");
        check(CostModel.prefixPenalty(10000, 89, ref) < ref.psGlobal, "10000 leaves on 8.9: shared curve");
        check(CostModel.prefixPenalty(15000, 90, ref) < ref.psGlobal, "15000 leaves on 9.0: still shared");
        check(CostModel.prefixPenalty(500, 89, ref) == 1.0, "small trees: no slowdown");

        double r1k = SearchSpaceSelector.s2TimeRatio(1000, 0), r75k = SearchSpaceSelector.s2TimeRatio(75000, 0);
        check(r1k > 2.0 && r1k < 2.2, "S2/S1 time at 1,000 taxa ~2.1");
        check(r75k > 2.9 && r75k < 3.2 && r75k > r1k, "S2/S1 time at 75,000 taxa ~3.0");
        double s3 = SearchSpaceSelector.s3TimeRatio(1000, 0), s3m = SearchSpaceSelector.s3TimeRatio(1000, 0.5);
        check(s3 > 2.5 && s3 < 2.8 && s3 > r1k, "S3/S1 time at 1,000 taxa ~2.65, above S2");
        check(s3m < 0.6 * s3, "missing data lowers the ratio");
        // genes per taxon where the scaled time ratio was calibrated (0.05-50)
        check(!SearchSpaceSelector.ratioCalibrated(48, 14446), "avian-48 (k/n 301) outside the calibrated range");
        check(!SearchSpaceSelector.ratioCalibrated(9524, 353), "angiosperms (k/n 0.037) outside");
        check(!SearchSpaceSelector.ratioCalibrated(12477, 52), "archaea (k/n 0.004) outside");
        check(SearchSpaceSelector.ratioCalibrated(1000, 1000), "1000 x 1000 inside");
        check(SearchSpaceSelector.ratioCalibrated(5000, 250), "k/n 0.05 inside (boundary)");
        check(SearchSpaceSelector.ratioCalibrated(37, 1850), "k/n 50 inside (boundary)");
        System.out.println("Cost model device arithmetic: PASS");
    }

    private static void check(boolean c, String label) {
        if (!c) throw new AssertionError("failed: " + label);
    }
}
