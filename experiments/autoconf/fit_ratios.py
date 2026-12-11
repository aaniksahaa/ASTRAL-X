#!/usr/bin/env python3
"""Rough time of S2 and S3 relative to S1, for --recommend and --auto-time-factor.

usage: fit_ratios.py runs.tsv[.gz] ... [--min-s1 0.3] [--out ratios.tsv]

For every (host, set) with finished runs in S1, S2 and S3, the core time of each
search space is the fastest run's time up to the end of the weight phase (the
"Total time" of the log minus the inference DP and the final scoring, Phases 7
and 8), the part that --recommend scales. The ratios S2/S1 and S3/S1 are fitted
as

    ratio = c * n^a * exp(b * missing_fraction)

by least squares on the log scale (n taxa, missing fraction from the input
profile), and evaluated with each dataset family held out in turn. The printed
10%-90% range of observed / predicted, separately for complete inputs (< 5%
missing data) and incomplete ones, is the range --recommend prints around a
scaled estimate. Sets whose S1 core time is below --min-s1 seconds are left out
(their ratios are dominated by fixed costs).
"""
import argparse
import glob

import numpy as np
import pandas as pd

NUM = ["exit", "in_n", "in_k", "in_missingFraction", "in_profileVersion", "p7_ms", "p8_ms", "total_ms"]


def load(paths, aliases):
    d = pd.concat([pd.read_csv(p, sep="\t", low_memory=False) for p in paths], ignore_index=True)
    for kv in aliases:
        old, new = kv.split("=")
        d["host"] = d["host"].replace(old, new)
    for c in NUM:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d["core"] = (d["total_ms"] - d["p7_ms"].fillna(0) - d["p8_ms"].fillna(0)) / 1000
    return d[(d["exit"] == 0) & d["S"].isin(["S1", "S2", "S3"]) & d["core"].notna()]


def per_set(ok, min_s1):
    rows = []
    for (host, sid), g in ok.groupby(["host", "id"]):
        c = {S: g[g["S"] == S]["core"].min() for S in ("S1", "S2", "S3")}
        if any(pd.isna(v) for v in c.values()) or c["S1"] < min_s1:
            continue
        r = g[g["S"] == "S1"].sort_values("in_profileVersion").iloc[-1]
        rows.append({"host": host, "id": sid, "n": r["in_n"], "k": r["in_k"], "miss": r["in_missingFraction"],
                     "C1": c["S1"], "C2": c["S2"], "C3": c["S3"]})
    t = pd.DataFrame(rows).dropna(subset=["n", "miss"])
    t["r21"], t["r31"] = t["C2"] / t["C1"], t["C3"] / t["C1"]
    t["fam"] = (t["id"].str.replace(r"(__r\d+|-r\d+)$", "", regex=True)
                .str.replace(r"__n\d+-k\d+.*", "", regex=True).str.replace(r"__.*", "", regex=True))
    t["ln_n"] = np.log(t["n"])
    return t.reset_index(drop=True)


def fit(t, y, cols=("ln_n", "miss")):
    X = np.column_stack([np.ones(len(t))] + [t[c] for c in cols])
    b, *_ = np.linalg.lstsq(X, np.log(t[y]), rcond=None)
    return b


def predict(t, b, cols=("ln_n", "miss")):
    return np.exp(np.column_stack([np.ones(len(t))] + [t[c] for c in cols]) @ b)


def describe(name, e):
    e = np.asarray(e)
    within = np.mean(np.abs(np.log(e)) < np.log(1.25))
    within2 = np.mean(np.abs(np.log(e)) < np.log(2))
    print(f"  {name:34s} sets {len(e):3d}  median {np.median(e):.3f}  10%-90% {np.quantile(e, .1):.3f}-"
          f"{np.quantile(e, .9):.3f}  min {e.min():.2f}  max {e.max():.2f}  within 1.25x {within:.0%}  2x {within2:.0%}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tables", nargs="+")
    ap.add_argument("--min-s1", type=float, default=0.3)
    ap.add_argument("--host-alias", nargs="*", default=["bayzid-system-2=2kb"])
    ap.add_argument("--out")
    a = ap.parse_args()
    t = per_set(load([p for g in a.tables for p in sorted(glob.glob(g))], a.host_alias), a.min_s1)
    print(f"{len(t)} sets, {t['fam'].nunique()} families, hosts {t['host'].value_counts().to_dict()}")
    old21 = 1 + 0.139 * t["n"] ** 0.225
    for y, old in (("r21", old21), ("r31", old21 * 1.1)):
        b = fit(t, y)
        print(f"\n{y}: c = {np.exp(b[0]):.4f}, a = {b[1]:.4f}, b = {b[2]:.4f}  (all sets)")
        pred = np.empty(len(t))
        for fam in t["fam"].unique():
            m = (t["fam"] == fam).values
            pred[m] = predict(t[m], fit(t[~m], y))
        e = t[y] / pred
        e_old = t[y] / old
        for lab, sel in (("complete (< 5% missing)", t["miss"] < 0.05), ("incomplete", t["miss"] >= 0.05),
                         ("all", t["miss"] >= 0)):
            describe(f"family held out, {lab}", e[sel])
            describe(f"previous formula, {lab}", e_old[sel])
        t[f"e_{y}"] = e
    if a.out:
        t.to_csv(a.out, sep="\t", index=False)


if __name__ == "__main__":
    main()
