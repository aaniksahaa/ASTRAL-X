package astralx.autoconf;

import astralx.Config;
import astralx.gpu.GPUWeightCalculator;

import java.lang.management.ManagementFactory;

/**
 * The resources available to this run: CPU threads, physical and JVM memory,
 * and the CUDA device (if one will be used).
 */
public final class HardwareProfile {
    public final int threads;
    public final long physicalRamBytes;
    public final long freeRamBytes;
    public final long jvmMaxHeapBytes;
    public final boolean gpu;
    public final String gpuName;
    public final long gpuTotalBytes;
    public final long gpuFreeBytes;
    public final int ccMajor, ccMinor;

    private HardwareProfile(int threads, long ram, long freeRam, long heap, boolean gpu,
                            String name, long tot, long free, int maj, int min) {
        this.threads = threads; this.physicalRamBytes = ram; this.freeRamBytes = freeRam;
        this.jvmMaxHeapBytes = heap; this.gpu = gpu; this.gpuName = name;
        this.gpuTotalBytes = tot; this.gpuFreeBytes = free; this.ccMajor = maj; this.ccMinor = min;
    }

    public static HardwareProfile detect(Config cfg) {
        long ram = -1, freeRam = -1;
        try {
            var os = ManagementFactory.getOperatingSystemMXBean();
            if (os instanceof com.sun.management.OperatingSystemMXBean sun) {
                ram = sun.getTotalMemorySize();
                freeRam = sun.getFreeMemorySize();
            }
        } catch (Throwable ignored) {}
        long avail = readMemAvailable();
        if (avail > 0) freeRam = avail;
        boolean useGpu = cfg.getComputeMode() == Config.ComputeMode.GPU;
        String name = "none"; long tot = 0, free = 0; int maj = 0, min = 0;
        if (useGpu) {
            try {
                GPUWeightCalculator.Probe p = GPUWeightCalculator.probe();
                if (p.cudaAvailable()) {
                    name = p.deviceName();
                    tot = p.totalMiB() << 20;
                    free = p.freeMiB() << 20;
                    maj = p.computeMajor(); min = p.computeMinor();
                } else useGpu = false;
            } catch (Throwable t) { useGpu = false; }
        }
        return new HardwareProfile(Math.max(1, cfg.getThreadCount()), ram, freeRam,
            Runtime.getRuntime().maxMemory(), useGpu, name, tot, free, maj, min);
    }

    /** MemAvailable from /proc/meminfo (Linux), or -1. */
    private static long readMemAvailable() {
        try (java.io.BufferedReader br = new java.io.BufferedReader(
                new java.io.FileReader("/proc/meminfo"))) {
            String line;
            while ((line = br.readLine()) != null) {
                if (line.startsWith("MemAvailable:")) {
                    String[] parts = line.trim().split("\\s+");
                    return Long.parseLong(parts[1]) * 1024L;
                }
            }
        } catch (Exception ignored) {}
        return -1;
    }

    /** Memory the JVM may actually use: the smaller of the heap limit and physical RAM. */
    public long usableHostBytes() {
        long r = jvmMaxHeapBytes > 0 ? jvmMaxHeapBytes : Long.MAX_VALUE;
        if (physicalRamBytes > 0) r = Math.min(r, physicalRamBytes);
        return r;
    }

    public String toLogLine() {
        return String.format(java.util.Locale.ROOT,
            "threads=%d ramGB=%.1f freeRamGB=%.1f heapMaxGB=%.1f gpu=%s gpuName=\"%s\" cc=%d.%d "
            + "vramTotalMB=%d vramFreeMB=%d",
            threads, physicalRamBytes / 1e9, freeRamBytes / 1e9, jvmMaxHeapBytes / 1e9, gpu, gpuName,
            ccMajor, ccMinor, gpuTotalBytes >> 20, gpuFreeBytes >> 20);
    }
}
