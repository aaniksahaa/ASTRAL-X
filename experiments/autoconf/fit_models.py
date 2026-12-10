#!/usr/bin/env python3
"""Fit the intersection-method cost model and validate the automatic choice.

usage: fit_models.py runs.tsv[.gz] ... [--java ModelCoefficients.java] [--report report.md]
                     [--min-ms 0]

Input: tables written by collect.py (one row per run).

Model (per device class; GPU classes by name, CPU by thread count):
    weight-phase time = a + b*|Y| + r_m * units_m          (milliseconds)
where a + b*|Y| is the method-independent part (packing the candidate
splits, copying results back) and units_m is the dominant operation count
of method m, evaluated exactly on the run's candidates (WeightWorkProfile):
    I1 smaller-side traversal  sum over candidates of the per-warp maximum walk (GPU),
                               or the sum of walks (CPU);
    I2 prefix sums             |Y| * (leaf block-steps + node block-steps) * occupancy penalty
                               (GPU; a thread block builds two prefix rows per gene tree in
                               shared memory, so the block's sequential steps per tree are
                               ceil(L_g/256) + ceil(U_g/256), and fewer blocks fit on a
                               multiprocessor when gene trees are large);
    I3 postorder propagation   |Y| * postorder tokens of all gene trees;
    I4 bitwise                 |Y| * bitset words over all unique tripartitions.
On the CPU, I1 and I2 run the same code, and units are divided by the threads.

Validation: leave one set family out (all replicates and search spaces of one
simulation condition or one biological dataset), predict, choose, and compare
with the fastest method actually measured: regret = time(chosen) / time(best).
"""
import argparse
import glob
import math
import re
import sys

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

METHODS = ["I1", "I2", "I3", "I4"]
WB_BLOCK = 256
TIE = 1.10


# ── device facts used by the occupancy term (CUDA programming guide, table 21) ──
def smem_per_sm(cc):
    return {7.0: 96, 7.2: 96, 7.5: 64, 8.0: 164, 8.6: 100, 8.7: 164, 8.9: 100,
            9.0: 228, 10.0: 228, 12.0: 100}.get(round(cc, 1), 100) * 1024


def smem_optin(cc):
    return {7.0: 96, 7.2: 96, 7.5: 64, 8.0: 163, 8.6: 99, 8.7: 163, 8.9: 99,
            9.0: 227, 10.0: 227, 12.0: 99}.get(round(cc, 1), 99) * 1024


def max_threads_sm(cc):
    return {7.5: 1024, 8.6: 1536, 8.9: 1536, 12.0: 1536}.get(round(cc, 1), 2048)


def ps_blocks(max_leaf, cc, acc_bytes=8):
    """Resident prefix-sum blocks per SM; 0 = global-memory (large-L) mode (for notes)."""
    dyn = (2 * (max_leaf + 1) + 2 * WB_BLOCK) * 4
    stat = WB_BLOCK * acc_bytes
    if dyn + stat > smem_optin(cc):
        return 0
    per = dyn + stat + 1024
    return max(1, min(max_threads_sm(cc) // WB_BLOCK, smem_per_sm(cc) // per))


# Prefix sums: slowdown per block step as a function of the largest gene tree,
# tabulated at these sizes (leaves) and interpolated in log L, as in CostModel.java.
# The curve covers the shared-memory mode only (up to ~12.2k leaves on 100 KB/SM
# devices). Above the per-block opt-in limit the prefix rows live in global
# memory, which is a separate regime with its own factor (ps_glob), not a point
# on the curve.
PS_L = np.array([1024, 2048, 3072, 5120, 7680, 10240, 12288], float)


def ps_global(max_leaf, cc):
    """True where the kernel takes the global-memory path (same test as the CUDA host code)."""
    L = np.asarray(max_leaf, float)
    c = np.broadcast_to(np.asarray(cc, float), L.shape)
    return np.array([ps_blocks(int(l), cv) == 0 for l, cv in zip(L.ravel(), c.ravel())]).reshape(L.shape)


def ps_slowdown(max_leaf, cc, ps_g, ps_glob=1.0, forced_global=None):
    cc = np.broadcast_to(np.asarray(cc, float), np.shape(max_leaf))
    l = np.asarray(max_leaf, float) * (100 * 1024 / np.array([smem_per_sm(c) for c in np.atleast_1d(cc)]))
    lg = np.log(np.asarray(ps_g, float))
    out = np.exp(np.interp(np.log(np.clip(l, PS_L[0], PS_L[-1])), np.log(PS_L), lg))
    glob = ps_global(max_leaf, cc)
    if forced_global is not None:
        glob = glob | np.asarray(forced_global, bool)
    return np.where(glob, ps_glob, out)


# ── data ──────────────────────────────────────────────────────────────────────
def load(paths):
    frames = []
    for p in paths:
        d = pd.read_csv(p, sep="\t", low_memory=False)
        frames.append(d)
    d = pd.concat(frames, ignore_index=True)
    for c in d.columns:
        if c.startswith(("work_", "in_", "hw_", "kernel", "wt_ms", "fs_wt_ms", "p")) and d[c].dtype == object:
            if c in ("wt_path", "hw_gpuName", "ps_mode"):
                continue
            d[c] = pd.to_numeric(d[c], errors="coerce")
    for c in ("wall_s", "exit", "timeout", "threads"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    # an automatic choice is a run of the method it chose
    if "auto_I" in d:
        auto = d["I"].eq("auto") & d["auto_I"].isin(METHODS)
        d.loc[auto, "I"] = d.loc[auto, "auto_I"]
    d = d[d["I"].isin(METHODS)].copy()
    d["family"] = d["id"].str.replace(r"__r\d+$", "", regex=True)
    gpu = d.get("wt_path", pd.Series("", index=d.index)).fillna("").str.startswith("GPU")
    gpu |= d.get("sel_gpu", pd.Series("", index=d.index)).astype(str).eq("true")
    name = d.get("hw_gpuName", pd.Series("", index=d.index)).fillna("").astype(str)
    name = name.str.replace("NVIDIA GeForce ", "", regex=False).str.replace("NVIDIA ", "", regex=False)
    d["device"] = np.where(gpu, name, "CPU" + d["threads"].fillna(0).astype(int).astype(str))
    d["gpu"] = gpu
    d["cc"] = pd.to_numeric(d.get("hw_cc"), errors="coerce").fillna(8.9)
    # prefix-sum runs forced to the global path (ASTRALX_WEIGHT_FORCE_GLOBAL) although
    # the rows would fit shared memory: used for the fit, never as a choice.
    mode = d.get("ps_mode", pd.Series("", index=d.index)).fillna("").astype(str)
    d["forced_global"] = (mode == "GLOBAL") & ~ps_global(d["work_maxLeaf"].fillna(0), d["cc"])
    return d


def units(d, ps_g=None, ps_glob=1.0):
    """Kernel operation counts per row for each method (columns I1..I4)."""
    ps_g = np.ones(len(PS_L)) if ps_g is None else ps_g
    y = d["work_Y"].astype(float)
    steps = (d["work_workTreeBlockSteps"] + d["work_uniqueBlockSteps"]).astype(float)
    L = d["work_maxLeaf"].fillna(0).to_numpy(float)
    forced = d["forced_global"].to_numpy(bool) if "forced_global" in d else None
    pen = ps_slowdown(L, d["cc"].to_numpy(float), ps_g, ps_glob, forced)
    thr = d["threads"].clip(lower=1).astype(float)
    u = pd.DataFrame(index=d.index)
    u["I1"] = np.where(d["gpu"], d["work_ssWarpMax"], d["work_ssWork"] / thr)
    u["I2"] = np.where(d["gpu"], y * steps * pen, d["work_ssWork"] / thr)
    u["I3"] = np.where(d["gpu"], 1.0, 1.0 / thr) * y * d["work_twWorkPerSplit"]
    u["I4"] = np.where(d["gpu"], 1.0, 1.0 / thr) * y * d["work_bsWorkPerSplit"]
    return u


# ── fit ───────────────────────────────────────────────────────────────────────
def fit_device(d, fit_occupancy, smooth=0.5):
    """Joint log-space fit of a, b, r_I1..r_I4 and the prefix-sum slowdown curve on one device.

    The curve has one free value per knot above the first (g = 1 at 1,024 leaves); a
    first-difference penalty keeps knots without nearby data at their neighbours' level.
    It is fitted only when the device has prefix-sum runs with gene trees above 1,500
    leaves; otherwise g = 1 and the caller may substitute another device's curve.
    """
    d = d[(d["exit"] == 0) & d["wt_ms"].notna() & d["work_Y"].notna()].copy()
    meth = d["I"].map({m: i for i, m in enumerate(METHODS)}).to_numpy()
    y = d["work_Y"].to_numpy(float)
    t = d["wt_ms"].to_numpy(float).clip(min=1.0)
    fit_curve = bool(fit_occupancy and d["gpu"].all()
                     and ((d["I"] == "I2") & (d["work_maxLeaf"] > 1500)).any())
    is_glob = ps_global(d["work_maxLeaf"].fillna(0), d["cc"]) | d["forced_global"].to_numpy(bool)
    fit_glob = bool(fit_occupancy and d["gpu"].all() and ((d["I"] == "I2").to_numpy() & is_glob).any())
    nk = len(PS_L) - 1

    def curve(p):
        return np.concatenate([[1.0], np.exp(p[6:6 + nk])]) if fit_curve else np.ones(len(PS_L))

    def glob(p):
        return math.exp(p[-1]) if fit_glob else 1.0

    def predict(p):
        a, b = math.exp(p[0]), math.exp(p[1])
        r = np.exp(p[2:6])
        u = units(d, curve(p), glob(p))[METHODS].to_numpy(float)
        return a + b * y + r[meth] * u[np.arange(len(meth)), meth]

    def resid(p):
        res = np.log(predict(p)) - np.log(t)
        if fit_curve:
            lg = np.concatenate([[0.0], p[6:6 + nk]])
            res = np.concatenate([res, smooth * np.diff(lg)])
        return res

    u0 = units(d)[METHODS].to_numpy(float)[np.arange(len(meth)), meth]
    r0 = [np.median(t[meth == i] / np.maximum(u0[meth == i], 1)) if (meth == i).any() else 1e-9
          for i in range(4)]
    p0 = [math.log(100.0), math.log(1e-3)] + [math.log(max(v, 1e-15)) for v in r0]
    lo = [-10, -30] + [-60] * 4
    hi = [12, 5] + [5] * 4
    if fit_curve:
        p0 += [0.0] * nk
        lo += [-1.0] * nk
        hi += [math.log(50)] * nk
    if fit_glob:
        p0 += [math.log(10.0)]
        lo += [0.0]
        hi += [math.log(500)]
    res = least_squares(resid, p0, bounds=(lo, hi), loss="soft_l1", f_scale=0.3)
    p = res.x
    nrun = len(d)
    fit = {"a": math.exp(p[0]), "b": math.exp(p[1]),
           "r": dict(zip(METHODS, np.exp(p[2:6]))),
           "ps_g": curve(p), "ps_fitted": fit_curve,
           "ps_glob": glob(p), "ps_glob_fitted": fit_glob,
           "n_glob": int(((d["I"] == "I2").to_numpy() & is_glob).sum()),
           "n": nrun,
           "rmse_log": float(np.sqrt(np.mean(resid(p)[:nrun] ** 2))),
           "methods_seen": sorted(set(d["I"]))}
    return fit


def _predict_all(fit, dd):
    dd = dd.copy()
    dd["forced_global"] = False          # a choice is always costed in the mode the kernel would take
    u = units(dd, fit["ps_g"], fit["ps_glob"])
    out = pd.DataFrame(index=dd.index)
    base = fit["a"] + fit["b"] * dd["work_Y"].astype(float)
    for m in METHODS:
        out[m] = base + fit["r"][m] * u[m]
    return out


def choose(pred_row, tie_pref):
    best = min(METHODS, key=lambda m: pred_row[m])
    if tie_pref and best != tie_pref and pred_row[tie_pref] <= TIE * pred_row[best]:
        return tie_pref
    return best


# ── validation ────────────────────────────────────────────────────────────────
def groups(d):
    """(device, id, S) groups with every method finished or censored."""
    out = []
    d = d[~d["forced_global"]]
    for key, g in d.groupby(["device", "id", "S"]):
        if set(g["I"]) < set(METHODS):
            continue
        g = g.drop_duplicates("I", keep="last").set_index("I")
        done = g[g["exit"] == 0]
        if done.empty:
            continue
        out.append((key, g))
    return out


def regret_table(d, fits_by_fold, tie_prefs=("I2", "I3", None)):
    rows = []
    for (dev, sid, S), g in groups(d):
        fam = g["family"].iloc[0]
        fit = fits_by_fold(dev, fam)
        if fit is None:
            continue
        # The candidates (and so the work counts) do not depend on the method.
        pred = _predict_all(fit, g[g["exit"] == 0].iloc[[0]]).iloc[0]
        t = {m: (g.loc[m, "wt_ms"] if g.loc[m, "exit"] == 0 else float("inf")) for m in METHODS}
        tw = {m: (g.loc[m, "wall_s"] if g.loc[m, "exit"] == 0 else float("inf")) for m in METHODS}
        tbest = min(t.values()); wbest = min(tw.values())
        best = min(t, key=t.get)
        row = {"device": dev, "id": sid, "family": fam, "S": S, "best": best, "best_ms": tbest,
               "wall_best_s": wbest}
        for tp in tie_prefs:
            c = choose(pred, tp)
            tag = tp or "none"
            row["choice_" + tag] = c
            row["regret_" + tag] = t[c] / tbest
            row["wall_regret_" + tag] = tw[c] / wbest
        for m in METHODS:
            row["static_" + m] = t[m] / tbest
            row["wall_static_" + m] = tw[m] / wbest
            row["pred_" + m] = pred[m]
            row["obs_" + m] = t[m]
        rows.append(row)
    return pd.DataFrame(rows)


def summarize(rt, cols):
    out = []
    for c in cols:
        v = rt[c].replace([np.inf], np.nan)
        cens = rt[c].isin([np.inf]).sum()
        out.append({"rule": c, "groups": len(rt), "best_chosen": float((rt[c] <= 1.0 + 1e-9).mean()),
                    "median": float(v.median()), "p90": float(v.quantile(0.9)), "max": float(v.max()),
                    "censored": int(cens)})
    return pd.DataFrame(out)


# ── Java output ───────────────────────────────────────────────────────────────
def java_block(fits, source, cpu_fit=None):
    """The GENERATED block of ModelCoefficients.java (GPU classes, reference first)."""
    def arr(v):
        return "new double[] { " + ", ".join(f"{x:.4e}" for x in v) + " }"
    gpus = sorted([k for k in fits if not k.startswith("CPU")], key=lambda k: ("4090" not in k, k))
    out = ["    // BEGIN GENERATED (fit_models.py)",
           f'    static final String SOURCE = "{source}";',
           "    /** GPU classes with measured constants; the first is the reference for unknown devices. */",
           "    static final Device[] GPU_DEVICES = {"]
    for dev in gpus:
        f = fits[dev]
        match = re.sub(r"^(RTX|GTX|GeForce|Tesla)\s+", "", dev).split()[0] if dev else dev
        out.append(f'        // {dev}: {f["n"]} runs, log-RMSE {f["rmse_log"]:.3f}')
        g = "new double[] { " + ", ".join(f"{x:.3g}" for x in f["ps_g"]) + " }"
        out.append(f'        new Device("{match}", {f["a"]:.4g}, {f["b"]:.4e}, {arr([f["r"][m] for m in METHODS])},')
        out.append(f'            PS_L, {g}, {f["ps_glob"]:.3g}),')
    out.append("    };")
    out.append("    /** CPU path (all methods; I1 and I2 share the smaller-side code): units per thread. */")
    if cpu_fit:
        f = cpu_fit
        out.append(f'    // {f["n"]} runs, log-RMSE {f["rmse_log"]:.3f}')
        out.append(f'    static final Device CPU = new Device("CPU", {f["a"]:.4g}, {f["b"]:.4e},\n'
                   f'        {arr([f["r"][m] for m in METHODS])}, PS_L, CPU_PROVISIONAL.psG, 1.0);')
    else:
        out.append("    static final Device CPU = CPU_PROVISIONAL;")
    out.append("    // END GENERATED")
    return "\n".join(out)


def write_java(path, block):
    s = open(path).read()
    a = s.index("    // BEGIN GENERATED")
    b = s.index("    // END GENERATED") + len("    // END GENERATED")
    open(path, "w").write(s[:a] + block + s[b:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tables", nargs="+")
    ap.add_argument("--java")
    ap.add_argument("--report")
    ap.add_argument("--min-runs", type=int, default=12)
    a = ap.parse_args()
    paths = [p for t in a.tables for p in sorted(glob.glob(t))]
    d = load(paths)
    d = d[d["work_Y"].notna()]
    devices = [k for k, v in d.groupby("device").size().items() if v >= a.min_runs]
    print(f"{len(d)} runs; devices: " + ", ".join(f"{k} ({(d.device == k).sum()})" for k in devices))

    gpu_devs = [k for k in devices if not k.startswith("CPU")]
    ref_dev = next((k for k in gpu_devs if "4090" in k), gpu_devs[0] if gpu_devs else None)

    def borrow_curve(f, ref):
        # A GPU class without large-tree prefix-sum runs takes the reference curve,
        # as CostModel.java does for devices that were not benchmarked.
        if f is not None and ref is not None and not f["ps_fitted"] and ref["ps_fitted"]:
            f["ps_g"] = ref["ps_g"].copy()
        if f is not None and ref is not None and not f["ps_glob_fitted"] and ref["ps_glob_fitted"]:
            f["ps_glob"] = ref["ps_glob"]
        return f

    fits = {}
    for dev in [ref_dev] + [k for k in devices if k != ref_dev] if ref_dev else devices:
        f = fit_device(d[d.device == dev], fit_occupancy=True)
        if not dev.startswith("CPU") and dev != ref_dev:
            borrow_curve(f, fits.get(ref_dev))
        fits[dev] = f
        print(f"\n{dev}: n={f['n']} log-RMSE={f['rmse_log']:.3f} a={f['a']:.0f} ms b={f['b']:.3e} ms/split")
        print("   prefix-sum slowdown g(L) " + ("fitted" if f["ps_fitted"] else "not fitted") + ": "
              + ", ".join(f"{int(L)}:{g:.2f}" for L, g in zip(PS_L, f["ps_g"]))
              + f"; global mode x{f['ps_glob']:.1f} ("
              + (f"fitted on {f['n_glob']} runs)" if f["ps_glob_fitted"] else "not fitted)"))
        for m in METHODS:
            print(f"   {m} rate {f['r'][m]:.3e} ms/unit")

    # leave one family out
    cache = {}

    def fold(dev, fam):
        if dev not in devices:
            return None
        k = (dev, fam)
        if k not in cache:
            tr = d[(d.device == dev) & (d.family != fam)]
            f = fit_device(tr, fit_occupancy=True) if len(tr) >= a.min_runs else None
            if f is not None and not dev.startswith("CPU") and dev != ref_dev:
                borrow_curve(f, fold(ref_dev, fam))
            cache[k] = f
        return cache[k]

    rt = regret_table(d, fold)
    if rt.empty:
        print("no complete groups")
        return
    cols = ["regret_I2", "regret_I3", "regret_none", "static_I1", "static_I2", "static_I3", "static_I4"]
    print("\nLeave-one-family-out regret on the weight phase (time chosen / time of the fastest):")
    for dev, g in rt.groupby("device"):
        print(f"\n{dev}: {len(g)} groups")
        print(summarize(g, cols).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    wcols = ["wall_regret_I2", "wall_regret_I3", "wall_regret_none", "wall_static_I2", "wall_static_I3"]
    print("\nSame, on the whole run's wall time:")
    print(summarize(rt, wcols).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    worst = rt.sort_values("regret_I2", ascending=False).head(12)
    print("\nWorst cases (tie -> I2):")
    print(worst[["device", "id", "S", "best", "choice_I2", "regret_I2", "best_ms"]
                + [f"pred_{m}" for m in METHODS] + [f"obs_{m}" for m in METHODS]]
          .to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    if a.report:
        rt.to_csv(a.report, sep="\t", index=False)
    if a.java:
        cpu = [k for k in fits if k.startswith("CPU")]
        cpu_fit = fits[max(cpu, key=lambda k: fits[k]["n"])] if cpu else None
        gpu_fits = {k: v for k, v in fits.items() if not k.startswith("CPU")}
        src = (f"fit_models.py, {pd.Timestamp.now():%Y-%m-%d}: " + ", ".join(
            f"{k} {v['n']} runs" for k, v in fits.items()))
        write_java(a.java, java_block(gpu_fits, src, cpu_fit))


if __name__ == "__main__":
    main()
