#!/usr/bin/env python3
"""Search-space choice: accuracy, time and memory of S1-S3 per input, and the rules.

usage: analyze_space.py runs.tsv[.gz] ... [--out sets.tsv] [--tree-depth 2]

Per (host, set) it takes, for each search space, the best finished run over the
intersection methods (methods return identical trees, so RF and quartet score do
not depend on the method; time does), and the input profile of the set
(profileVersion >= 2 rows only for the unseen-cluster mass; version 3 counts
polytomous trees before the parse-time refinement, version 2 after it).

Then it reports
  * whether a broader space helped: RF(S1) - min(RF(S2), RF(S3)) on sets with a
    true reference, and the relative quartet-score gain on all sets;
  * the outcome of the rule of SearchSpaceSelector (the broadest mode, S3; memory
    is not limiting offline) and of the rule of builds before v9 (saturated -> S1,
    else S3): RF of the chosen space minus the best RF, time over S1;
  * a shallow decision tree on interpretable features (u, missing fraction,
    genes per taxon, log n, polytomous share) that predicts "a broader space
    reduces RF by more than one edge", as a check on the hand-written rules;
  * the S2/S1 and S3/S2 time ratios against u (for the rough time estimate).
"""
import argparse
import glob
import math

import numpy as np
import pandas as pd

# Saturation as SearchSpaceSelector reports it (ModelCoefficients.U_SATURATED /
# MISSING_SATURATED). Builds before v9 chose S1 for saturated inputs; the rule now
# is the broadest mode that fits (S3; memory is not limiting offline).
U_SAT, MISS_SAT = 0.04, 0.05


def load(paths):
    frames = []
    for p in paths:
        d = pd.read_csv(p, sep="\t", low_memory=False)
        frames.append(d)
    d = pd.concat(frames, ignore_index=True)
    for c in d.columns:
        if c.startswith(("in_", "work_", "p")) and d[c].dtype == object:
            d[c] = pd.to_numeric(d[c], errors="coerce")
    for c in ("wall_s", "exit", "maxrss_mb", "rf_fn", "rf_fp", "qscore", "rf_taxa"):
        if c in d:
            d[c] = pd.to_numeric(d[c], errors="coerce")
    return d


def per_set(d):
    ok = d[d["exit"] == 0]
    rows = []
    for (host, sid), g in d.groupby(["host", "id"]):
        prof = g[g.get("in_profileVersion", pd.Series(dtype=float)) >= 2]
        prof = prof if len(prof) else g
        p = prof.iloc[0]
        r = {"host": host, "id": sid, "n": p.get("in_n"), "k": p.get("in_k"),
             "u": p.get("in_unseenMass") if len(g[g.get("in_profileVersion") >= 2]) or
             not (p.get("in_incompleteTrees", 0) > 0) else np.nan,
             "miss": p.get("in_missingFraction"), "inc": p.get("in_incompleteTrees"),
             "poly": (p.get("in_polytomousTrees", 0) or 0) / max(1, p.get("in_k", 1)),
             "imb": p.get("in_meanImbalance")}
        go = ok[(ok["host"] == host) & (ok["id"] == sid)]
        for S in ("S1", "S2", "S3"):
            x = go[go["S"] == S]
            if x.empty:
                continue
            r[f"wall_{S}"] = x["wall_s"].min()
            r[f"rss_{S}"] = x["maxrss_mb"].min()
            r[f"rf_{S}"] = x["rf_fn"].median()
            r[f"qs_{S}"] = x["qscore"].max()
        rows.append(r)
    s = pd.DataFrame(rows)
    s["kn"] = s["k"] / s["n"]
    s["edge"] = 1.0 / (s["n"] - 3).clip(lower=1)
    return s


def rule(row):
    return "S3"


def old_rule(row):
    if row["u"] < U_SAT and row["miss"] < MISS_SAT:
        return "S1"
    return "S3"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tables", nargs="+")
    ap.add_argument("--out")
    ap.add_argument("--tree-depth", type=int, default=2)
    a = ap.parse_args()
    paths = [p for t in a.tables for p in sorted(glob.glob(t))]
    s = per_set(load(paths))
    have = s.dropna(subset=["rf_S1", "rf_S2"])
    have = have.copy()
    have["rf_broad"] = have[["rf_S2", "rf_S3"]].min(axis=1)
    have["gain_edges"] = (have["rf_S1"] - have["rf_broad"]) / have["edge"]
    have["helps"] = have["gain_edges"] > 1.0 + 1e-9
    if {"qs_S1", "qs_S2"} <= set(have.columns):
        have["qs_gain"] = (have[["qs_S2", "qs_S3"]].max(axis=1) - have["qs_S1"]) / have["qs_S1"]
    have["t21"] = have["wall_S2"] / have["wall_S1"]
    have["t32"] = have.get("wall_S3") / have["wall_S2"] if "wall_S3" in have else np.nan
    have["rf_best"] = have[["rf_S1", "rf_S2", "rf_S3"]].min(axis=1)

    def outcome(fn, tag):
        pick = have.apply(fn, axis=1)
        rf = [r[f"rf_{p}"] if not pd.isna(r.get(f"rf_{p}")) else r["rf_S2"] for p, (_, r) in zip(pick, have.iterrows())]
        loss = (np.array(rf, dtype=float) - have["rf_best"].values) / have["edge"].values
        t = [r[f"wall_{p}"] / r["wall_S1"] if not pd.isna(r.get(f"wall_{p}")) else np.nan
             for p, (_, r) in zip(pick, have.iterrows())]
        have[f"{tag}"] = pick.values
        have[f"{tag}_loss_edges"] = loss
        have[f"{tag}_time"] = t
        tt = pd.Series(t, dtype=float)
        print(f"{tag} outcome: RF loss vs best space (edges): max {np.nanmax(loss):.2f}, total {np.nansum(loss):.0f}, "
              f"sets with loss > 1 edge: {int((loss > 1 + 1e-9).sum())}; time vs S1: median {tt.median():.2f}, "
              f"max {tt.max():.2f}")

    pd.set_option("display.width", 250)
    print(f"\nsets: {len(have)}; broader space reduces RF by > 1 edge in {int(have['helps'].sum())}")
    outcome(rule, "rule")
    outcome(old_rule, "old_rule")
    cols = ["host", "id", "n", "k", "u", "miss", "kn", "rf_S1", "rf_S2", "rf_S3", "gain_edges",
            "t21", "old_rule", "old_rule_loss_edges", "rule_loss_edges", "rule_time"]
    print(have.sort_values("u")[cols].to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    sat = have[(have["u"] < U_SAT) & (have["miss"] < MISS_SAT)]
    print(f"saturated: {len(sat)} sets, broader helps in {int(sat['helps'].sum())} "
          f"({int(sat[sat['n'] >= 3000]['helps'].sum())} of {int((sat['n'] >= 3000).sum())} with n >= 3000); "
          f"S2/S1 time {sat['t21'].min():.2f}-{sat['t21'].max():.2f}")

    try:
        from sklearn.tree import DecisionTreeClassifier, export_text
        X = have[["u", "miss", "kn", "n", "poly"]].copy()
        X["log10_n"] = np.log10(X.pop("n"))
        X["log10_kn"] = np.log10(X.pop("kn"))
        ok = X.notna().all(axis=1)
        if ok.sum() >= 8 and have.loc[ok, "helps"].nunique() == 2:
            t = DecisionTreeClassifier(max_depth=a.tree_depth, min_samples_leaf=3,
                                       class_weight="balanced", random_state=0)
            t.fit(X[ok], have.loc[ok, "helps"])
            print(f"\ndecision tree (depth {a.tree_depth}) for 'broader space reduces RF by > 1 edge':")
            print(export_text(t, feature_names=list(X.columns), decimals=3))
            print(f"training accuracy {t.score(X[ok], have.loc[ok, 'helps']):.3f} on {int(ok.sum())} sets")
    except ImportError:
        pass

    c = have[(have["miss"] < MISS_SAT)].dropna(subset=["t21", "u"])
    if len(c) >= 4:
        A = np.vstack([np.ones(len(c)), c["u"]]).T
        coef, *_ = np.linalg.lstsq(A, c["t21"], rcond=None)
        print(f"\nS2/S1 wall time, complete inputs: {coef[0]:.2f} + {coef[1]:.2f} u "
              f"(n = {len(c)}; median S3/S2 {have['t32'].median():.2f})")
    if a.out:
        have.to_csv(a.out, sep="\t", index=False)


if __name__ == "__main__":
    main()
