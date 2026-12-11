#!/usr/bin/env python3
"""Check --recommend against the automatic runs it describes.

usage: compare_recommend.py --rec GRID_DIR --auto GRID_DIR[,GRID_DIR...] [--rec ... --auto ...] [--out t.tsv]

GRID_DIR is a grid.sh output directory. In --rec directories each run used
`--recommend --json` (with or without --deep); in --auto directories each run used
`--search-space auto --intersection-method auto`. Runs are matched by set id
(runs/<id>/auto-auto/). Several --auto directories can be given for one --rec
directory, separated by commas: the first one that has the set is used (for example
the re-runs of a new build first, then the older runs). For every set with both, it
reports
  * agreement: the search space and the intersection method in the report versus
    the ones the automatic run chose (the run's first weight phase);
  * time: the report's expected run time of the chosen search space versus the
    run's measured time, on the clock of the log timestamps (the "Total time" line,
    which leaves out JVM start-up) and as the wall time of /usr/bin/time;
  * whether that expected time was measured in the built space (--deep, or S1
    chosen) or scaled by the rough ratio from S1.
"""
import argparse
import json
import os
import re
import sys

TS = re.compile(r"^\[\s*(\d+)ms\]")
SS = re.compile(r"Search space \(auto\): (S\d)")
IM = re.compile(r"Intersection method \(auto\): (I\d)")
WALL = re.compile(r"Elapsed \(wall clock\) time.*: (.*)$")


def wall_seconds(path):
    try:
        for line in open(path, errors="replace"):
            m = WALL.search(line)
            if m:
                s = 0.0
                for part in m.group(1).strip().split(":"):
                    s = s * 60 + float(part)
                return s
    except OSError:
        pass
    return None


def read_report(log):
    """The JSON object printed by --recommend --json (stdout, interleaved with the log on stderr)."""
    lines = open(log, errors="replace").read().splitlines()
    for i, line in enumerate(lines):
        if line == "{":
            for j in range(i + 1, len(lines)):
                if lines[j] == "}":
                    try:
                        return json.loads("\n".join(lines[i:j + 1]))
                    except json.JSONDecodeError:
                        break
    return None


def read_auto(log):
    S = I = None
    t_end = None
    for line in open(log, errors="replace"):
        if S is None:
            m = SS.search(line)
            if m:
                S = m.group(1)
        if I is None:
            m = IM.search(line)
            if m:
                I = m.group(1)
        if "Total time:" in line:
            m = TS.match(line)
            if m:
                t_end = int(m.group(1)) / 1000.0
    return S, I, t_end


def runs(grid):
    base = os.path.join(grid, "runs")
    if not os.path.isdir(base):
        return {}
    out = {}
    for sid in os.listdir(base):
        d = os.path.join(base, sid, "auto-auto")
        if os.path.isfile(os.path.join(d, "DONE")) and os.path.isfile(os.path.join(d, "log.txt")):
            out[sid] = d
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rec", action="append", required=True)
    ap.add_argument("--auto", action="append", required=True)
    ap.add_argument("--out")
    a = ap.parse_args()
    if len(a.rec) != len(a.auto):
        sys.exit("give one --auto directory per --rec directory")
    rows = []
    for rec_dir, auto_dirs in zip(a.rec, a.auto):
        auto = {}
        for auto_dir in reversed(auto_dirs.split(",")):
            auto.update(runs(auto_dir))
        for sid, d in sorted(runs(rec_dir).items()):
            if sid not in auto:
                continue
            rep = read_report(os.path.join(d, "log.txt"))
            if rep is None:
                continue
            S_run, I_run, t_run = read_auto(os.path.join(auto[sid], "log.txt"))
            ss = rep["search_space"]
            opt = {o["mode"]: o for o in ss["options"]}
            chosen = ss["chosen"]
            et = opt.get(chosen, {}).get("expected_time_s")
            rng = opt.get(chosen, {}).get("expected_time_range_s") or [None, None]
            rows.append({
                "rec": rec_dir, "auto": os.path.dirname(os.path.dirname(os.path.dirname(auto[sid]))), "id": sid, "n": rep["input"]["taxa"], "k": rep["input"]["gene_trees"],
                "poly": rep["input"]["polytomous_trees"] > 0,
                "built": ss["expected_time"]["built_search_space"],
                "S_rec": chosen, "S_run": S_run, "I_rec": rep["intersection_method"]["chosen"], "I_run": I_run,
                "measured_in_built": not opt.get(chosen, {}).get("expected_time_scaled", True),
                "expected_s": et, "expected_lo_s": rng[0], "expected_hi_s": rng[1],
                "expected_S1_s": opt.get("S1", {}).get("expected_time_s"),
                "after_s": ss["expected_time"].get("after_weight_phase_s"),
                "miss": rep["input"].get("missing_fraction"), "situation": ss.get("situation"),
                "conf_S": ss.get("confidence"), "conf_I": rep["intersection_method"].get("confidence"),
                "run_s": t_run, "run_wall_s": wall_seconds(os.path.join(auto[sid], "time.txt")),
                "rec_wall_s": wall_seconds(os.path.join(d, "time.txt")),
            })
    if not rows:
        print("no matched sets yet")
        return
    print(f"{'id':48s} {'n':>6s} {'built':>5s} {'S rec/run':>9s} {'I rec/run':>9s} "
          f"{'expected':>9s} {'run':>9s} {'ratio':>6s}")
    for r in rows:
        ratio = r["run_s"] / r["expected_s"] if r["run_s"] and r["expected_s"] else float("nan")
        r["ratio"] = ratio
        print(f"{r['id'][:48]:48s} {r['n']:6d} {r['built']:>5s} {r['S_rec']+'/'+str(r['S_run']):>9s} "
              f"{r['I_rec']+'/'+str(r['I_run']):>9s} {r['expected_s'] or float('nan'):9.2f} "
              f"{r['run_s'] or float('nan'):9.2f} {ratio:6.2f}")
    import math
    for tag, sel in (("measured in the built space", lambda r: r["measured_in_built"]),
                     ("scaled from S1", lambda r: not r["measured_in_built"])):
        g = [r for r in rows if sel(r) and r["ratio"] == r["ratio"]]
        if not g:
            continue
        rs = sorted(r["ratio"] for r in g)
        within = sum(abs(math.log(x)) < math.log(1.25) for x in rs) / len(rs)
        print(f"\n{tag}: {len(g)} sets; run/expected median {rs[len(rs) // 2]:.3f}, "
              f"min {rs[0]:.3f}, max {rs[-1]:.3f}; within 1.25x: {within:.0%}")
        if tag == "scaled from S1":
            rr = [r for r in g if r["expected_lo_s"] is not None]
            if rr:
                inside = sum(r["expected_lo_s"] <= r["run_s"] <= r["expected_hi_s"] for r in rr)
                print(f"  inside the printed range: {inside}/{len(rr)}")
    nS = sum(r["S_rec"] == r["S_run"] for r in rows)
    nI = sum(r["I_rec"] == r["I_run"] for r in rows)
    print(f"agreement with the automatic run: search space {nS}/{len(rows)}, method {nI}/{len(rows)}")
    off = [r for r in rows if r["I_rec"] != r["I_run"]]
    if off:
        print("method differs on: " + ", ".join(f"{r['id']} ({r['conf_I']})" for r in off))
    if a.out:
        keys = list(rows[0].keys())
        with open(a.out, "w") as f:
            f.write("\t".join(keys) + "\n")
            for r in rows:
                f.write("\t".join(str(r[k]) for k in keys) + "\n")


if __name__ == "__main__":
    main()
