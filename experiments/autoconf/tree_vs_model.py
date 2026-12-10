#!/usr/bin/env python3
"""Shallow decision trees for the intersection method, as a baseline for the cost model.

usage: tree_vs_model.py runs.tsv[.gz] ... [--device 4090|3070] [--depths 2 3]

For every (host, set, search space) with all four methods timed (explicit runs, or
runs with I = auto counted as the method they chose), the label is the method with
the shortest weight phase. A decision tree is trained on five input features
(log2 taxa, log2 genes, mean imbalance, leaves per gene tree, log2 |Y|), weighted by
log(slowest / fastest) so that groups where the choice matters count more, and is
evaluated with each dataset family held out in turn. Regret is the weight-phase
time of the predicted method over that of the fastest. Compare with the cost
model's leave-one-family-out regret from fit_models.py --report.
"""
import argparse
import glob

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, export_text

METHODS = ["I1", "I2", "I3", "I4"]
FEATS = ["log2n", "log2k", "imb", "leaf_per_tree", "log2Y"]


def groups(d):
    for c in ["exit", "p6_ms", "in_n", "in_k", "in_meanImbalance", "work_Y", "work_workTreeLeaves"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d["Ieff"] = np.where(d["I"] == "auto", d.get("auto_I"), d["I"])
    ok = d[(d["exit"] == 0) & d["Ieff"].isin(METHODS)]
    rows = []
    for (host, sid, S), x in ok.groupby(["host", "id", "S"]):
        if x["Ieff"].nunique() < 4:
            continue
        t = x.groupby("Ieff")["p6_ms"].min()
        r = x.iloc[0]
        rows.append({"host": host, "id": sid, "S": S, "best": t.idxmin(),
                     **{f"t_{m}": t[m] for m in METHODS},
                     "log2n": np.log2(r.in_n), "log2k": np.log2(r.in_k), "imb": r.in_meanImbalance,
                     "leaf_per_tree": r.work_workTreeLeaves / r.in_k, "log2Y": np.log2(r.work_Y)})
    g = pd.DataFrame(rows)
    g["fam"] = (g["id"].str.replace(r"(__r\d+|-r\d+)$", "", regex=True)
                .str.replace(r"__n\d+-k\d+.*", "", regex=True))
    return g


def regret(g, pred):
    T = g[[f"t_{m}" for m in METHODS]].values
    best = T.min(1)
    return np.array([T[i, METHODS.index(p)] / best[i] for i, p in enumerate(pred)])


def summary(name, r):
    print(f"{name:32s} groups {len(r):4d}  best {np.mean(r <= 1.0001):4.0%}  median {np.median(r):.3f}  "
          f"p90 {np.quantile(r, 0.9):.3f}  max {r.max():.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tables", nargs="+")
    ap.add_argument("--hosts", nargs="*", help="keep only these hosts (one device class)")
    ap.add_argument("--depths", nargs="*", type=int, default=[2, 3])
    a = ap.parse_args()
    paths = [p for t in a.tables for p in sorted(glob.glob(t))]
    d = pd.concat([pd.read_csv(p, sep="\t", low_memory=False) for p in paths], ignore_index=True)
    g = groups(d)
    if a.hosts:
        g = g[g["host"].isin(a.hosts)]
    g = g.reset_index(drop=True)
    print(f"{len(g)} groups, {g['fam'].nunique()} families; fastest: {g['best'].value_counts().to_dict()}")
    summary("always I2", regret(g, ["I2"] * len(g)))
    X, y = g[FEATS].values, g["best"].values
    T = g[[f"t_{m}" for m in METHODS]].values
    w = np.log(T.max(1) / T.min(1)) + 0.05
    for depth in a.depths:
        pred = np.empty(len(g), dtype=object)
        for fam in g["fam"].unique():
            m = (g["fam"] == fam).values
            clf = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=5, random_state=0)
            pred[m] = clf.fit(X[~m], y[~m], sample_weight=w[~m]).predict(X[m])
        r = regret(g, pred)
        summary(f"tree depth {depth}, family held out", r)
        worst = g.assign(pred=pred, regret=r).sort_values("regret").tail(3)
        print(worst[["host", "id", "S", "best", "pred", "regret"]].to_string(index=False))
        clf = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=5, random_state=0).fit(X, y, sample_weight=w)
        print(export_text(clf, feature_names=FEATS, decimals=2))


if __name__ == "__main__":
    main()
