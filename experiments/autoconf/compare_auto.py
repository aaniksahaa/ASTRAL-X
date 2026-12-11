#!/usr/bin/env python3
"""End-to-end check of the automatic configuration against the measured alternatives.

usage: compare_auto.py runs.tsv[.gz] ... [--out auto.tsv]

For every (host, set) with a fully automatic run (S = auto, I = auto) and runs of
the same set with explicit search spaces, it reports
  * the choices (auto_S, auto_I) and whether auto_S follows the rule: the
    broadest mode, S3, unless it did not fit (then S2 or S1). With
    --rule saturation, the rule of builds before v9 (u < 0.04 and < 5% missing
    -> S1, else the broadest mode) is checked instead;
  * accuracy: quartet score of the auto run relative to the best score over
    S1-S3, and RF minus the best RF (in edges) where a reference exists;
  * time: wall time of the auto run relative to (a) the fastest run measured
    in the same search space and (b) the fastest run in S3.
Runs with I = auto in Phase A count as measurements of the method they chose.
When a set has several automatic runs (e.g. re-run with a newer build), the
latest by start time is used.
"""
import argparse
import glob

import numpy as np
import pandas as pd

U_SAT, MISS_SAT = 0.04, 0.05


def load(paths):
    d = pd.concat([pd.read_csv(p, sep="\t", low_memory=False).assign(table=p) for p in paths], ignore_index=True)
    for c in ("exit", "wall_s", "qscore", "rf_fn", "in_unseenMass", "in_missingFraction", "in_n"):
        if c in d:
            d[c] = pd.to_numeric(d[c], errors="coerce")
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tables", nargs="+")
    ap.add_argument("--out")
    ap.add_argument("--rule", choices=["broadest", "saturation"], default="broadest")
    ap.add_argument("--auto-tables", nargs="*", default=[],
                    help="take the automatic runs of a set from these tables when they have one "
                         "(e.g. re-runs with a newer build); explicit runs come from all tables")
    ap.add_argument("--host-alias", nargs="*", default=["bayzid-system-2=2kb"],
                    help="old=new host names to merge (tables written under the machine's hostname)")
    a = ap.parse_args()
    pref = {p for t in a.auto_tables for p in glob.glob(t)}
    d = load(sorted({p for t in list(a.tables) + list(a.auto_tables) for p in glob.glob(t)}))
    for kv in a.host_alias:
        old, new = kv.split("=")
        d["host"] = d["host"].replace(old, new)
    ok = d[d["exit"] == 0].copy()
    rows = []
    for (host, sid), g in ok.groupby(["host", "id"]):
        auto = g[(g["S"] == "auto") & (g["I"] == "auto")]
        if pref and auto["table"].isin(pref).any():
            auto = auto[auto["table"].isin(pref)]
        expl = g[g["S"].isin(["S1", "S2", "S3"])]
        if auto.empty or expl.empty:
            continue
        r0 = auto.sort_values("start_utc").iloc[-1] if "start_utc" in auto else auto.iloc[-1]
        S, I = r0.get("auto_S"), r0.get("auto_I")
        u, miss = r0.get("in_unseenMass"), r0.get("in_missingFraction")
        n = r0.get("in_n")
        saturated = bool(u < U_SAT and miss < MISS_SAT)
        expected = "S1" if (a.rule == "saturation" and saturated) else "S3"
        best_qs = expl["qscore"].max()
        best_rf = expl.groupby("S")["rf_fn"].median().min()
        t_same = expl[expl["S"] == S]["wall_s"].min() if isinstance(S, str) else np.nan
        t_s3 = expl[expl["S"] == "S3"]["wall_s"].min()
        edge = 1.0 / max(1.0, (n or 4) - 3)
        rows.append({
            "host": host, "id": sid, "n": n, "u": u, "miss": miss, "saturated": saturated,
            "auto_S": S, "auto_I": I, "rule_S": expected,
            "follows_rule": S == expected or (expected == "S3" and S in ("S2", "S1")),
            "narrowed": expected == "S3" and S in ("S2", "S1"),
            "qs_rel": r0["qscore"] / best_qs if best_qs else np.nan,
            "rf_vs_best_edges": (r0["rf_fn"] - best_rf) / edge if pd.notna(r0.get("rf_fn")) else np.nan,
            "wall_auto": r0["wall_s"],
            "time_vs_best_same_S": r0["wall_s"] / t_same if t_same else np.nan,
            "time_vs_best_S3": r0["wall_s"] / t_s3 if t_s3 else np.nan,
            "spaces_measured": ",".join(sorted(expl["S"].unique())),
        })
    t = pd.DataFrame(rows)
    if t.empty:
        print("no automatic runs with explicit counterparts yet")
        return
    pd.set_option("display.width", 250)
    cols = ["host", "id", "n", "u", "miss", "saturated", "auto_S", "auto_I", "rule_S", "qs_rel", "rf_vs_best_edges",
            "wall_auto", "time_vs_best_same_S", "time_vs_best_S3"]
    print(t.sort_values(["host", "id"])[cols].to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    print(f"\n{len(t)} sets; auto_S as the rule says: {int((t.auto_S == t.rule_S).sum())}, "
          f"narrowed by memory: {int(t.narrowed.sum())}, other: {int((~t.follows_rule).sum())}")
    q = t["qs_rel"]
    print(f"quartet score / best over S1-S3: min {q.min():.6f}, below 1 - 1e-6 in {int((q < 1 - 1e-6).sum())} sets")
    w = t["time_vs_best_same_S"].dropna()
    print(f"wall time / fastest measured run in the chosen space: median {w.median():.3f}, "
          f"p90 {w.quantile(0.9):.3f}, max {w.max():.3f}")
    s3 = t["time_vs_best_S3"].dropna()
    print(f"wall time / fastest S3 run: median {s3.median():.3f}, min {s3.min():.3f}, max {s3.max():.3f}")
    if a.out:
        t.to_csv(a.out, sep="\t", index=False)


if __name__ == "__main__":
    main()
